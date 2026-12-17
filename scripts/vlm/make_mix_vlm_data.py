"""Build the 50/50 v1 + v2 training set of the round-two mix run (synthetic data only).

Train: the v1 examples of generator workers 0-14 plus the v2 examples of workers 15-29, so the two
halves share no scene seeds and each worker keeps its own class quota. Val: v1 and v2 val
interleaved, so the first 200 lines (used for the training-time val loss and generation eval) are
100 + 100. Image paths are rewritten relative to the mix directory and ids get a v1_/v2_ prefix.

    python scripts/vlm/make_mix_vlm_data.py DATA_ROOT
    # reads DATA_ROOT/vlm_real (v1) and DATA_ROOT/vlm_v2, writes DATA_ROOT/vlm_mix/{train,val}.jsonl
"""
import json
import sys
from collections import Counter
from pathlib import Path


def rows(d, split, tag, keep=lambda w: True):
    res = []
    for line in open(d / f"{split}.jsonl"):
        r = json.loads(line)
        w = int(r["id"].split("_")[1])
        if not keep(w):
            continue
        r["id"] = f"{tag}_{r['id']}"
        for im in r["images"]:
            im["path"] = f"../{d.name}/{im['path']}"
        res.append(r)
    return res


def main(root):
    v1, v2, out = root / "vlm_real", root / "vlm_v2", root / "vlm_mix"
    out.mkdir(exist_ok=True)
    tr = rows(v1, "train", "v1", lambda w: w < 15) + rows(v2, "train", "v2", lambda w: w >= 15)
    a, b = rows(v1, "val", "v1"), rows(v2, "val", "v2")
    val = [x for pair in zip(a, b) for x in pair]
    for name, rr in (("train", tr), ("val", val)):
        with open(out / f"{name}.jsonl", "w") as fh:
            for r in rr:
                fh.write(json.dumps(r) + "\n")
    cnt = Counter((r["id"][:2], json.loads(r["answer"])["contrast_cause"]) for r in tr)
    print("train", len(tr), dict(cnt), "val", len(val))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
