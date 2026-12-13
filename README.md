# Study Agent

Study Agent is a source-grounded learning web application. Learners ask questions, open cited source passages and originals, generate practice sets and flashcards, extract exercises, and plan study schedules. The browser interface is also labelled **ARYM — Adaptive Revision Yields Mastery**. One FastAPI backend in `backend/` serves the primary interface in `frontend/`.

## Project Structure

- `backend/` — FastAPI server, RAG/search pipeline, Q&A, practice/flashcards, study materials, timetable vision/planner, accounts, and local MLX/Ollama runtimes.
- `frontend/` — Primary web UI (HTML, CSS, JavaScript).
- `scripts/` — Separated by role: `scripts/ops/` (dev launcher, service/backup/history checks), `scripts/data/` (corpus ingestion, retrieval tree, migrations), `scripts/evaluation/` (offline evaluation & readiness audits).
- `launchers/` — Platform quick-start scripts grouped under `launchers/macos/` and `launchers/windows/`.
- `requirements/` — Platform/dev/MLX requirement and constraint files (primary `requirements.txt` and `run.py` stay at root).
- `samples/` — Public sample assets (`samples/timetables/`).
- `docs/` — Technical documentation (`docs/setup/`, `docs/governance/`, and architecture/testing guides).
- Local-only ignored directories: `evaluation/` (benchmarks & latency/human-vs-AI evaluation suites), `tests/` (`tests/backend/`, `tests/frontend/`), `deliverables/` (reports & slides), `src/` (source documents), and `data/` (local databases & model weights).

## Use the live website (no installation needed)

- **Live Web App:** **[https://study-agent.tail88c52d.ts.net/](https://study-agent.tail88c52d.ts.net/)**
- **Health & API Docs:** [`/api/health`](https://study-agent.tail88c52d.ts.net/api/health) · [`/docs`](https://study-agent.tail88c52d.ts.net/docs)

Open the live URL directly in your browser without installing Python or model weights on your computer:

1. Open [https://study-agent.tail88c52d.ts.net/](https://study-agent.tail88c52d.ts.net/) and sign in (or create an account if self-registration is enabled on the host).
2. Ask grounded questions across the hosted library or your own uploaded documents, inspect citations, generate topic flashcards/quizzes and document study sets, search or extract workbook exercises to PDF, or build an `.ics` study schedule from a timetable image.
3. Account uploads, conversation histories, and confirmed study schedules stay isolated per account on the backend host across restarts.

> [!NOTE]
> Live availability depends on the operator's persistent native model host staying online. Public Git contains application code and technical documentation only; private course libraries, databases, vectors, and model weights remain hosted server-side and are not bundled in Git.

## Choose how to run it

| Mode | What you need | Where processing and data live |
| --- | --- | --- |
| **Live hosted website** | A modern browser and account login at [https://study-agent.tail88c52d.ts.net/](https://study-agent.tail88c52d.ts.net/) | On the operator's backend host; personal uploads leave your browser and are stored privately for your account |
| **Self-hosted local setup (full AI)** | Git/ZIP, Python 3.12 (+ Python 3.13 MLX runtime on Apple Silicon macOS, or Ollama on Windows) and local model weights | Fully on your own machine (`http://127.0.0.1:8000`); no external cloud model calls |
| **Search-only developer demo** | Python web dependencies and public synthetic fixtures | Isolated `data/team-demo` FTS5 index on your machine; no model downloads |

## What you can do

- **Source-grounded Q&A (`💬 Hỏi đáp`):** Ask questions against an indexed library, selected document/page, or account-private upload (`.pdf`, `.docx`, `.pptx`, `.txt`, `.md`, `.png`, `.jpeg`, `.webp` up to 100 MB), keep attachment scope in follow-ups, switch between **Nhanh** (Fast) and **Kiểm tra kỹ** (Careful), and open supporting passages or exact original PDF pages.
- **Topic Practice, Flashcards & Exercise Extraction (`✍️ Tạo bài tập`):** Generate topic quizzes and flashcards (`1–10` questions/cards across `easy`, `medium`, `hard`), track mistakes in **Ôn tập**, generate quiz/flashcard sets from uploaded files (with single-mode `0` counts allowed for either mode), search/extract source exercises by topic or page range, and export answer-keyed PDFs.
- **Timetable Extraction & Study Planner (`📅 Lịch học`):** Recognize timetable images via local vision/OCR, review and edit drafts, add weekly routines and task deadlines, generate non-conflicting study proposals, lock/reschedule sessions, and export RFC-5545 `.ics` calendars or `.zip` lesson bundles.

An answer must preserve the source's conditions and acknowledge insufficient evidence. A citation identifier, exact quotation, or successful model call alone does not establish factual correctness without inspecting the cited passage.

## Install and run locally on your own machine

Follow one of the setups below if you want to run your own private instance locally.

### Option A: Full local setup on macOS (Apple Silicon — Native MLX)

Requires Git, **Python 3.12** (web backend), and **Python 3.13** (native Apple Silicon MLX runtime). Ollama is not the macOS QA target; inference runs locally via MLX **Qwen3.5 9B 4-bit** and **BGE-M3**.

```bash
git clone https://github.com/ng-wngkh07/Assistant-Team06.git
cd Assistant-Team06

# 1. Web backend environment (Python 3.12)
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements/requirements-dev.txt
.venv/bin/python -m pip check

# 2. Native MLX model worker environment (Python 3.13)
python3.13 -m venv .train-venv
.train-venv/bin/python -m pip install -r requirements/requirements-mlx.txt
.train-venv/bin/python -m pip check

# 3. Download pinned local Qwen3.5 9B 4-bit (~5.95 GB) and BGE-M3 (~1.14 GB) weights
.train-venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('mlx-community/Qwen3.5-9B-4bit', revision='8b2b98c00a6b4d291155e4890773ca8f769aee53', local_dir='data/models/qwen3.5-9b-4bit')"
.train-venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('mlx-community/bge-m3-mlx-fp16', revision='a37eddded9a6a1273a87fb8b0da0d1cdbd98aeec', local_dir='data/models/bge-m3-mlx-fp16')"

# 4. Configure source/data paths, verify readiness, and launch
cp .env.example .env
.venv/bin/python scripts/ops/dev.py check --profile local --require-model
.venv/bin/python scripts/ops/dev.py serve --profile local --open-browser
```

You can also start a local macOS session with `launchers/macos/Start Study Agent.command`, or run a detached background service using [scripts/ops/backend_service.py](scripts/ops/backend_service.py) and the reusable templates in [launchers/macos/backend-quick-start/](launchers/macos/backend-quick-start/README.md). See [macOS setup](docs/setup/README_MAC.md) for optional Apple Vision/Tesseract OCR setup and troubleshooting.

### Option B: Full local setup on Windows 10/11 (Local Ollama)

Requires Windows 10/11 64-bit PowerShell and Git (or the [main ZIP](https://github.com/ng-wngkh07/Assistant-Team06/archive/refs/heads/main.zip) extracted locally). The setup script installs Python 3.12, Ollama, Tesseract OCR, and local Ollama models (MLX is unsupported on Windows):

```powershell
git clone https://github.com/ng-wngkh07/Assistant-Team06.git
cd Assistant-Team06

powershell -NoProfile -ExecutionPolicy Bypass -File .\launchers\windows\setup_windows.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File .\launchers\windows\start_windows.ps1 -Profile local
```

Open **http://127.0.0.1:8000** (or launch later with `launchers\windows\Start Study Agent.bat`). See [Windows setup](docs/setup/README_WINDOWS.md) for environment customization and troubleshooting.

### Option C: Quick search-only demo (no model download)

Run the web interface and SQLite FTS5 keyword search over the public synthetic debugging fixtures without downloading model weights:

- **macOS:**
  ```bash
  git clone https://github.com/ng-wngkh07/Assistant-Team06.git
  cd Assistant-Team06
  python3.12 -m venv .venv
  .venv/bin/python -m pip install -r requirements.txt
  .venv/bin/python scripts/ops/dev.py serve --profile demo --open-browser
  ```
- **Windows:**
  ```powershell
  powershell -NoProfile -ExecutionPolicy Bypass -File .\launchers\windows\setup_windows.ps1 -DemoOnly
  powershell -NoProfile -ExecutionPolicy Bypass -File .\launchers\windows\start_windows.ps1 -Profile demo
  ```

Open **http://127.0.0.1:8000**. Stop any local foreground server with `Ctrl+C`.

## Sources, accounts & self-hosting online

- **Library & storage configuration:** By default, `--profile local` uses configured `AGENT_SRC_DIR` (`src`) and `AGENT_DATA_DIR` (`data`) from `.env` or environment variables (see [.env.example](.env.example) and [configuration](docs/configuration.md)). Missing/empty shared libraries report honestly without seeding sample data. Operators with a verified knowledge pack archive can import it explicitly via `python scripts/ops/dev.py --install-pack --profile local` with `KNOWLEDGE_PACK_PATH` and `KNOWLEDGE_PACK_SHA256` ([knowledge packs](docs/knowledge-packs.md)).
- **Shared vs. private uploads:** Local guest mode can optionally save uploads into shared `AGENT_SRC_DIR`; signed-in uploads remain in durable account-isolated storage (`STUDY_ACCOUNTS_DIR`) and are never promoted into shared retrieval or model training automatically ([usage](docs/usage.md), [persistence](docs/service-persistence.md)).
- **Auto-watch for new local files:** Export `STUDY_SRC_AUTO_WATCH=1` before launch to detect settled new files in `AGENT_SRC_DIR` incrementally (off by default); changed or missing indexed files stay excluded until reviewed/re-indexed.
- **Publishing your own local backend over HTTPS:** Keep the backend bound to `127.0.0.1:8000` with `STUDY_ACCOUNTS_REQUIRED=1`, `STUDY_ALLOW_REGISTRATION=0`, `STUDY_SECURE_COOKIES=1`, and `FORWARDED_ALLOW_IPS=127.0.0.1,::1`, then expose a single HTTPS origin using Cloudflare Quick Tunnel (`*.trycloudflare.com`), Tailscale Funnel (`*.ts.net`), or DuckDNS + Caddy TLS. Follow [deployment](docs/deployment.md) and the [native host runbook](docs/native-host-pilot.md) before sharing your own link.

## Models and release limits

Apple Silicon uses pinned local **Qwen3.5 9B 4-bit through MLX** and native BGE-M3 with an 8192-token operational context. Windows uses local Ollama. Model execution stays on the backend host, with no external model API or automatic cloud fallback.

The selected base currently has **no accepted active adapter**; sequential single-function adapters remain unactivated (`HOLD`) in `qa-9b.json`, `practice-9b.json`, and `planner-9b.json` until passing paired quality, safety, and latency acceptance gates. Adding or indexing documents updates retrieval only, not model weights. Operators can audit adapter readiness read-only with `python scripts/evaluation/audit_adapter_readiness.py --root . --strict` and inspect corpus/model health with `python scripts/ops/dev.py check --profile local`. See [model selection](docs/model-selection.md), [local performance](docs/local-performance.md), and [RAG and LoRA requirements](docs/lora-architecture.md).

The account/persistence and request-admission layer targets a ~20-user single-host pilot with per-account `dialogue.lock` isolation, bounded FIFO inference queueing (`acquire_inference`), sliding-window rate limits, early body caps, HTTP/HTTPS security headers, per-account upload quotas, and `/api/health` readiness probes. Full production release checks are tracked independently in [Definition of Done](docs/governance/DEFINITION_OF_DONE.md).

## Documentation and contributions

- [All guides](docs/README.md): learner, operator, developer, and data/model workflows.
- [Usage](docs/usage.md), [study planning](docs/study-planning.md), and [timetable workflow](docs/timetable-workflow.md).
- [macOS setup](README_MAC.md), [Windows setup](README_WINDOWS.md), [configuration](docs/configuration.md), and [service persistence](docs/service-persistence.md).
- [Deployment](docs/deployment.md), [native host pilot](docs/native-host-pilot.md), and [web deployment assessment](docs/web-deployment.md).
- [Architecture](docs/architecture.md), [testing](docs/testing.md), [contributing](CONTRIBUTING.md), and [changelog](CHANGELOG.md).

Changes affecting installation, configuration, workflows, or use must update `README.md`, `CONTRIBUTING.md`, and affected guides in the same change (or explain why an entry file is unaffected). See the [documentation rule](docs/documentation.md#required-documentation-updates). The [public debugging fixtures](tests/fixtures/EXTENDED_CORPUS.md) cover twelve synthetic subjects and a fictional timetable for testing only.

## License

Code uses the [MIT license](LICENSE). Documents, images, and model weights retain their own licenses and access restrictions. Keep credentials and private runtime assets outside public Git; see [Security](SECURITY.md).
