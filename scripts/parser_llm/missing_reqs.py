"""Print the declared runtime requirements of the packages in a pip --target directory that are not importable
from the current environment (helper for hpc/parser_setup.sbatch). Packages the shared env already provides
(torch, transformers, triton, ...) are never listed, so they are never re-installed."""
import importlib.metadata as md
import re
import sys
from pathlib import Path

SKIP = {"torch", "transformers", "triton", "mlx", "mlx-lm", "numpy", "pydantic", "sentencepiece", "typing-extensions",
        "typing_extensions"}

pylib = Path(sys.argv[1])
out = set()
for d in pylib.glob("*.dist-info"):
    dist = md.Distribution.at(d)
    for r in dist.requires or []:
        low = r.lower()
        if "extra ==" in low or (";" in r and ("darwin" in low or "win32" in low)):
            continue
        name = re.split(r"[ ;<>=!~\[(]", r, maxsplit=1)[0].strip()
        if not name or name.lower() in SKIP:
            continue
        try:
            md.version(name)
        except md.PackageNotFoundError:
            out.add(name)
print(" ".join(sorted(out)))
