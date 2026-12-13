"""Exact tokenizer helper for chat template token counting without model weights or GPU.

Uses .train-venv with transformers.AutoTokenizer (local_files_only) and replicates
the exact apply_chat_template(tokenize=False, add_generation_prompt=True) + encode
used in mlx_infer.
"""

import atexit
from collections import OrderedDict
import hashlib
import json
import logging
import os
import select
import subprocess  # nosec B404
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

from backend.config import BASE_DIR, MLX_MODEL_DIR

logger = logging.getLogger(__name__)


def _find_model_dir(model_name: Optional[str] = None) -> Optional[Path]:
    from backend.model_resolver import resolve_mlx_model_dir
    p = resolve_mlx_model_dir(model_name)
    if p.exists() and (p / "tokenizer.json").exists():
        return p
    return None


def _find_train_python() -> Optional[Path]:
    candidates = [
        BASE_DIR / ".train-venv" / "bin" / "python",
    ]
    for p in candidates:
        if p.exists() and os.access(p, os.X_OK):
            return p
    return None


class TokenizerWorkerClient:
    """Persistent, thread-safe helper client to communicate with tokenizer worker."""

    _MAX_CACHE_ENTRIES = 512

    def __init__(self, model_dir: Path, python_path: Path):
        self.model_dir = model_dir
        self.python_path = python_path
        self.timeout_seconds: float = float(os.getenv("TOKENIZER_WORKER_TIMEOUT", "5.0"))
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.RLock()
        self._read_buffer: bytes = b""
        self._count_cache: "OrderedDict[str, int]" = OrderedDict()
        atexit.register(self.close)

    @staticmethod
    def _cache_key(messages: List[Dict[str, str]]) -> str:
        serialized = json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def _cache_get(self, key: str) -> Optional[int]:
        cached = self._count_cache.get(key)
        if cached is not None:
            self._count_cache.move_to_end(key)
        return cached

    def _cache_set(self, key: str, count: int) -> None:
        self._count_cache[key] = int(count)
        self._count_cache.move_to_end(key)
        while len(self._count_cache) > self._MAX_CACHE_ENTRIES:
            self._count_cache.popitem(last=False)

    def _start_worker(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self.close()
        cmd = [
            str(self.python_path),
            "-m", "backend.token_counter",
            "--server",
            "--model-dir", str(self.model_dir),
        ]
        self._proc = subprocess.Popen(  # nosec B603
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
            cwd=str(BASE_DIR),
        )
        self._read_buffer = b""
        if sys.platform != "win32":
            os.set_blocking(self._proc.stdin.fileno(), False)

    def _write_req(self, data: bytes, deadline: float) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("Tokenizer worker is not running")
        fd = self._proc.stdin.fileno()
        total_written = 0
        while total_written < len(data):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Tokenizer worker stdin write timed out")
            if sys.platform != "win32":
                _, w, _ = select.select([], [fd], [], max(0.0, remaining))
                if not w:
                    raise TimeoutError("Tokenizer worker stdin write timed out")
            try:
                written = os.write(fd, data[total_written:])
            except BlockingIOError:
                continue
            if written == 0:
                raise RuntimeError("Tokenizer worker stdin closed")
            total_written += written

    def _read_line(self, deadline: float) -> str:
        if self._proc is None or self._proc.stdout is None:
            raise RuntimeError("Tokenizer worker is not running")
        fd = self._proc.stdout.fileno()
        while b"\n" not in self._read_buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Tokenizer worker response timed out")
            if sys.platform != "win32":
                r, _, _ = select.select([fd], [], [], max(0.0, remaining))
                if not r:
                    raise TimeoutError("Tokenizer worker response timed out")
            chunk = os.read(fd, 4096)
            if not chunk:
                raise RuntimeError("Tokenizer worker closed unexpectedly")
            self._read_buffer += chunk

        line, self._read_buffer = self._read_buffer.split(b"\n", 1)
        return line.decode("utf-8")

    def _communicate(self, payload: str) -> str:
        timeout = getattr(self, "timeout_seconds", 5.0)
        deadline = time.monotonic() + timeout
        self._start_worker()
        req_bytes = payload.encode("utf-8") + b"\n"
        self._write_req(req_bytes, deadline)
        return self._read_line(deadline)

    def count(self, messages: List[Dict[str, str]]) -> int:
        with self._lock:
            cache_key = None
            try:
                cache_key = self._cache_key(messages)
            except (TypeError, ValueError):
                cache_key = None
            if cache_key is not None:
                cached = self._cache_get(cache_key)
                if cached is not None:
                    return cached
            try:
                payload = json.dumps({"messages": messages}, ensure_ascii=False)
                resp_line = self._communicate(payload)
                try:
                    resp = json.loads(resp_line)
                except json.JSONDecodeError as exc:
                    raise RuntimeError(f"Tokenizer worker returned invalid JSON: {resp_line!r}") from exc
                if not isinstance(resp, dict):
                    raise ValueError(f"Tokenizer worker returned non-dict response: {resp!r}")
                if "error" in resp:
                    raise RuntimeError(resp["error"])
                if "count" not in resp:
                    raise ValueError("Missing 'count' in worker response")
                count_val = resp["count"]
                if isinstance(count_val, bool) or not isinstance(count_val, int) or count_val < 0:
                    raise ValueError(f"Invalid count received: {count_val!r}")
                result = int(count_val)
                if cache_key is not None:
                    self._cache_set(cache_key, result)
                return result
            except Exception as exc:
                self.close()
                logger.warning("Tokenizer worker count failed, restarting on next call: %s", exc)
                raise

    def count_batch(self, batch: List[List[Dict[str, str]]]) -> List[int]:
        if not batch:
            return []
        with self._lock:
            results: List[Optional[int]] = [None] * len(batch)
            miss_indices: List[int] = []
            miss_keys: List[Optional[str]] = []
            miss_payload: List[List[Dict[str, str]]] = []
            for idx, msgs in enumerate(batch):
                key: Optional[str]
                try:
                    key = self._cache_key(msgs)
                except (TypeError, ValueError):
                    key = None
                if key is not None:
                    cached = self._cache_get(key)
                    if cached is not None:
                        results[idx] = cached
                        continue
                miss_indices.append(idx)
                miss_keys.append(key)
                miss_payload.append(msgs)
            if not miss_payload:
                return [int(r) for r in results]  # type: ignore[arg-type]
            try:
                payload = json.dumps({"batch": miss_payload}, ensure_ascii=False)
                resp_line = self._communicate(payload)
                try:
                    resp = json.loads(resp_line)
                except json.JSONDecodeError as exc:
                    raise RuntimeError(f"Tokenizer worker returned invalid JSON: {resp_line!r}") from exc
                if not isinstance(resp, dict):
                    raise ValueError(f"Tokenizer worker returned non-dict response: {resp!r}")
                if "error" in resp:
                    raise RuntimeError(resp["error"])
                if "counts" not in resp:
                    raise ValueError("Missing 'counts' in worker response")
                counts_val = resp["counts"]
                if not isinstance(counts_val, (list, tuple)) or len(counts_val) != len(miss_payload):
                    raise ValueError(
                        f"Batch cardinality mismatch: expected {len(miss_payload)}, "
                        f"got {len(counts_val) if isinstance(counts_val, (list, tuple)) else 'non-sequence'}"
                    )
                for c in counts_val:
                    if isinstance(c, bool) or not isinstance(c, int) or c < 0:
                        raise ValueError(f"Invalid count in batch response: {c!r}")
                for idx, key, c in zip(miss_indices, miss_keys, counts_val):
                    val = int(c)
                    results[idx] = val
                    if key is not None:
                        self._cache_set(key, val)
                return [int(r) for r in results]  # type: ignore[arg-type]
            except Exception as exc:
                self.close()
                logger.warning("Tokenizer worker batch failed: %s", exc)
                raise

    def close(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
            self._read_buffer = b""
        if proc is not None:
            try:
                if proc.stdin and not proc.stdin.closed:
                    proc.stdin.close()
            except Exception:  # nosec B110
                pass
            try:
                if proc.stdout and not proc.stdout.closed:
                    proc.stdout.close()
            except Exception:  # nosec B110
                pass
            try:
                proc.terminate()
                proc.wait(timeout=0.2)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=0.2)
                except Exception:  # nosec B110
                    pass


_worker_clients: Dict[str, TokenizerWorkerClient] = {}
_client_lock = threading.Lock()


def get_exact_token_counter(model_name: Optional[str] = None) -> Optional[Callable[[List[Dict[str, str]]], int]]:
    """Return exact tokenizer counting callable for the specified model, or None if unavailable."""
    if sys.platform == "win32":
        return None

    model_dir = _find_model_dir(model_name)
    train_py = _find_train_python()
    if not model_dir or not train_py:
        return None

    key = str(model_dir.resolve())
    with _client_lock:
        if key not in _worker_clients:
            _worker_clients[key] = TokenizerWorkerClient(model_dir, train_py)
        worker = _worker_clients[key]

    def counter(messages: List[Dict[str, str]]) -> int:
        return worker.count(messages)

    counter.count_batch = worker.count_batch  # type: ignore[attr-defined]
    return counter


def _run_server(model_dir: Path) -> None:
    """Run persistent JSON-RPC server on stdin/stdout using transformers.AutoTokenizer."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)  # nosec B615

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            if "messages" in req:
                prompt = tokenizer.apply_chat_template(
                    req["messages"],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                count = len(tokenizer.encode(prompt))
                print(json.dumps({"count": count}), flush=True)
            elif "batch" in req:
                counts = []
                for msgs in req["batch"]:
                    prompt = tokenizer.apply_chat_template(
                        msgs,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                    counts.append(len(tokenizer.encode(prompt)))
                print(json.dumps({"counts": counts}), flush=True)
            else:
                print(json.dumps({"error": "Unknown request payload"}), flush=True)
        except Exception as exc:
            print(json.dumps({"error": str(exc)}), flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Exact tokenizer counter worker")
    parser.add_argument("--server", action="store_true", help="Run as stdio server")
    parser.add_argument("--model-dir", type=Path, default=MLX_MODEL_DIR, help="Base model directory")
    args = parser.parse_args()

    if args.server:
        _run_server(args.model_dir)
    else:
        print("Usage: python -m backend.token_counter --server --model-dir <dir>")
