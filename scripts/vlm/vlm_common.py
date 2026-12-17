"""Shared, dependency-free helpers for the VLM dataset contract.

Used by the trainer (cluster), the dummy-data maker and the local inference
client (Mac), so that every stage builds exactly the same prompt.

Dataset contract (one JSON object per line in ``train.jsonl`` / ``val.jsonl``)::

    {"id": str,
     "images": [{"label": "SE", "path": "relative/path.png"},
                {"label": "BSD sum", ...}, {"label": "BSD slope x", ...},
                {"label": "BSD slope y", ...}, {"label": "EDS", ...}],
     "question": str,
     "answer": str}   # compact JSON: {"contrast_cause": ..., "evidence": [...],
                      #                "next_measurement": ...}

Image paths are relative to the directory that holds the JSONL file.
Each channel goes to the model as its own image, preceded by its label.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

CHANNEL_ORDER = ["SE", "BSD sum", "BSD slope x", "BSD slope y", "EDS"]
CLASSES = ["topography", "composition", "both", "undetermined"]


def load_jsonl(path: str | Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def validate_record(rec: dict) -> None:
    """Raise ValueError if a record breaks the contract."""
    for key in ("id", "images", "question", "answer"):
        if key not in rec:
            raise ValueError(f"record missing key {key!r}: {rec.get('id')}")
    if not isinstance(rec["images"], list) or not rec["images"]:
        raise ValueError(f"record {rec['id']}: images must be a non-empty list")
    for im in rec["images"]:
        if set(im) != {"label", "path"}:
            raise ValueError(f"record {rec['id']}: image entries need exactly label+path")
    ans = json.loads(rec["answer"])
    if ans.get("contrast_cause") not in CLASSES:
        raise ValueError(f"record {rec['id']}: bad contrast_cause {ans.get('contrast_cause')!r}")


def user_parts(rec: dict) -> list[tuple[str, str]]:
    """Ordered (kind, value) parts of the user turn.

    kind is "text" (value = literal text) or "image" (value = relative path).
    The chat template concatenates parts with no separator, so the newlines
    live in the text parts.
    """
    parts: list[tuple[str, str]] = []
    for i, im in enumerate(rec["images"]):
        prefix = "" if i == 0 else "\n"
        parts.append(("text", f"{prefix}{im['label']}:\n"))
        parts.append(("image", im["path"]))
    parts.append(("text", "\n" + rec["question"]))
    return parts


_CAUSE_RE = re.compile(r'"contrast_cause"\s*:\s*"([A-Za-z_]+)"')


def parse_answer(text: str) -> dict | None:
    """Parse a model reply into a dict. Returns None if nothing usable.

    Tries strict JSON on the first {...} span, then falls back to a regex for
    contrast_cause so that a truncated reply can still be scored.
    """
    if text is None:
        return None
    text = text.strip()
    if "</think>" in text:  # tolerate a stray reasoning block
        text = text.split("</think>")[-1].strip()
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    m = _CAUSE_RE.search(text)
    if m:
        return {"contrast_cause": m.group(1), "_partial": True}
    return None


def gold_cause(rec: dict) -> str:
    return json.loads(rec["answer"])["contrast_cause"]


def score(preds: list[dict]) -> dict:
    """preds: list of {"id", "gold", "pred"} with pred possibly None."""
    n = len(preds)
    correct = sum(1 for p in preds if p["pred"] == p["gold"])
    parsed = sum(1 for p in preds if p["pred"] is not None)
    per_class = {}
    for c in CLASSES:
        sub = [p for p in preds if p["gold"] == c]
        if sub:
            per_class[c] = round(sum(p["pred"] == c for p in sub) / len(sub), 3)
    return {
        "n": n,
        "exact_match": round(correct / n, 4) if n else None,
        "parse_rate": round(parsed / n, 4) if n else None,
        "per_class_acc": per_class,
    }
