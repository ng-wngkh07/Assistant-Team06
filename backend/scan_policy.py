"""Independent agreement for retrieval only. Human approval stays separate."""
import hashlib
import json
import unicodedata


def _eligible(entry):
    text = entry.get("text")
    return (
        entry.get("ocr_type") == "vision_llm"
        and entry.get("is_verified") is False
        and entry.get("is_blank") is False
        and entry.get("has_uncertainty") is False
        and entry.get("handwriting_suspected") is False
        and not any(entry.get(k) for k in (
            "verified_by", "verified_at", "review_schema", "revisions",
            "pending_region_ids", "unresolved", "verification_notes", "disclaimer",
        ))
        and entry.get("full_page_text_reviewed") is not False
        and isinstance(text, str) and len(text.strip()) >= 20
        and isinstance(entry.get("raw_text"), str)
        and unicodedata.normalize("NFC", entry["raw_text"]).split() == text.split()
        and all(entry.get(k) for k in ("source_hash", "source_relpath", "page_num",
                                      "cache_key", "image_hash", "model_digest"))
    )


def _digest(entry):
    payload = {k: v for k, v in entry.items() if k != "consensus_hash"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def accept_scan(entry, png):
    if (entry.get("status") != "CAPTURED_PENDING_REVIEW" or not _eligible(entry)
            or hashlib.sha256(png).hexdigest() != entry["image_hash"]):
        return
    from backend.scan_consensus import check_scan
    if entry.get("scan_preparation"):
        # Reproduce the exact inference image from the immutable source.
        from backend.scan_deskew import prepare_scan
        png, details = prepare_scan(png)
        if entry["scan_preparation"] != {**details, "sha256": hashlib.sha256(png).hexdigest()}:
            return
    proof = check_scan(png, entry["text"])
    if proof:
        candidate = dict(entry, status="AUTO_RETRIEVAL", needs_review=False, consensus=proof)
        candidate["consensus_hash"] = _digest(candidate)
        if retrieval_approved(candidate):
            entry.update(candidate)


def retrieval_approved(entry):
    if entry.get("status") != "AUTO_RETRIEVAL":
        return False
    proof = entry.get("consensus")
    return (
        _eligible(entry) and entry.get("needs_review") is False
        and isinstance(proof, dict) and proof.get("engine") == "apple_vision"
        and proof.get("matched") is True and proof.get("language_correction") is False
        and proof.get("recognition_level") == "accurate"
        and type(proof.get("min_confidence")) in (int, float)
        and 0.95 <= proof["min_confidence"] <= 1
        and entry.get("consensus_hash") == _digest(entry)
    )
