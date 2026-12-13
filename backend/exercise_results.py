"""Short-lived server-side snapshots of ordered exercise search results."""

from collections import OrderedDict
from dataclasses import dataclass
from secrets import token_urlsafe
from threading import Lock
from time import monotonic
from typing import Any

from backend.document_lookup import DocumentLookup


@dataclass(frozen=True)
class ExerciseResult:
    topic: str
    items: list[dict[str, Any]]
    source_revisions: dict[int, tuple]
    expires_at: float


class ExerciseResultStore:
    """Bound the results for one account in the web server process."""

    _TTL_SECONDS = 15 * 60
    _MAX_RESULTS = 16

    def __init__(self):
        self._results: OrderedDict[str, ExerciseResult] = OrderedDict()
        self._lock = Lock()

    def save(self, topic: str, items: list[dict[str, Any]], lookup: DocumentLookup) -> str | None:
        doc_ids = {
            source["doc_id"]
            for item in items
            for source in (item.get("source"), item.get("answer_source"))
            if isinstance(source, dict) and isinstance(source.get("doc_id"), int)
        }
        revisions = {}
        for doc_id in doc_ids:
            revision = lookup.inspect_document_status(doc_id=doc_id, include_revision=True).get("revision")
            if revision is None:
                return None
            revisions[doc_id] = revision

        result_id = token_urlsafe(24)
        with self._lock:
            self._results[result_id] = ExerciseResult(topic, items, revisions, monotonic() + self._TTL_SECONDS)
            if len(self._results) > self._MAX_RESULTS:
                self._results.popitem(last=False)
        return result_id

    def get(self, result_id: str) -> ExerciseResult | None:
        with self._lock:
            result = self._results.get(result_id)
            if result is not None and result.expires_at <= monotonic():
                del self._results[result_id]
                return None
            return result
