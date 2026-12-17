"""One frozen version of src/fimi/query.py (and the schema) for every row of the parser comparison.

src/fimi/query.py is being edited by other agents while these experiments run (prompt text, schema
descriptions). Every prompt, schema, score and the rule-parser baseline in this study therefore come from a copy
frozen once, at outputs/parser_llm/data/frozen/, identified by the sha256 of both files (written to
SHA256SUMS and into every metrics JSON).

    .venv/bin/python -I scripts/parser_llm/frozen.py --freeze     # copy the live files (only when (re)starting)
    .venv/bin/python -I scripts/parser_llm/frozen.py              # show frozen vs live fingerprints
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FROZEN = ROOT / "outputs" / "parser_llm" / "data" / "frozen"
LIVE = {"query.py": ROOT / "src" / "fimi" / "query.py", "query_spec.schema.json": ROOT / "schemas" / "query_spec.schema.json"}
_MOD = None


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fingerprint() -> dict:
    return {name: sha256(FROZEN / name) for name in LIVE}


def live_fingerprint() -> dict:
    return {name: sha256(p) for name, p in LIVE.items()}


def load_query():
    """The frozen fimi.query module (stdlib + jsonschema only, so it loads standalone)."""
    global _MOD
    if _MOD is None:
        spec = importlib.util.spec_from_file_location("fimi_query_frozen", FROZEN / "query.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["fimi_query_frozen"] = mod
        dwb, sys.dont_write_bytecode = sys.dont_write_bytecode, True   # keep frozen/ to the two files
        spec.loader.exec_module(mod)
        sys.dont_write_bytecode = dwb
        # the frozen schema file must be what the frozen code generates
        assert json.loads((FROZEN / "query_spec.schema.json").read_text()) == mod.json_schema(), "frozen schema/code mismatch"
        _MOD = mod
    return _MOD


def freeze() -> dict:
    FROZEN.mkdir(parents=True, exist_ok=True)
    for name, p in LIVE.items():
        shutil.copy2(p, FROZEN / name)
    fp = fingerprint()
    (FROZEN / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n, h in fp.items()))
    return fp


if __name__ == "__main__":
    if "--freeze" in sys.argv:
        print("frozen:", json.dumps(freeze(), indent=1))
    else:
        fr, lv = fingerprint(), live_fingerprint()
        print(json.dumps({"frozen": fr, "live": lv, "live_equals_frozen": fr == lv}, indent=1))
