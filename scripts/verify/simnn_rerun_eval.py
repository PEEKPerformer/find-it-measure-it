"""Verification: rerun scripts/eval_recon_real.py with the committed smoke checkpoint, writing to
outputs/verify/simnn/real (the committed outputs/nn/real is not touched), then diff the scores
against outputs/nn/real/eval_real.json.  Run: .venv/bin/python -I scripts/verify/simnn_rerun_eval.py"""
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "verify" / "simnn" / "real"


def run():
    spec = importlib.util.spec_from_file_location("eval_recon_real", ROOT / "scripts" / "eval_recon_real.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.main(["--ckpt", str(ROOT / "outputs/nn/runs/smoke/best.pt"), "--out", str(OUT), "--label", "verify rerun"])


def diff():
    a = json.loads((ROOT / "outputs/nn/real/eval_real.json").read_text())
    b = json.loads((OUT / "eval_real.json").read_text())
    rows = []
    for f in a["fields"]:
        sa, sb = a["fields"][f]["score"], b["fields"][f]["score"]
        rows.append(f"{f}: n_pixels committed {sa['n_pixels']} rerun {sb['n_pixels']}")
        for meth in sa["methods"]:
            ha, hb = sa["methods"][meth]["holdout"], sb["methods"][meth]["holdout"]
            line = f"  {meth:15s} all r {ha['r']:.3f}->{hb['r']:.3f} rmse {ha['rmse_nm']:.2f}->{hb['rmse_nm']:.2f} gain {ha['gain']:.3f}->{hb['gain']:.3f}"
            for bd in sa["bands"]:
                line += f" | {bd} {ha['band'][bd]['r']:.3f}->{hb['band'][bd]['r']:.3f}/{ha['band'][bd]['rmse_nm']:.2f}->{hb['band'][bd]['rmse_nm']:.2f}"
            rows.append(line)
        ua, ub = a["fields"][f]["neural_uncertainty_vs_afm"], b["fields"][f]["neural_uncertainty_vs_afm"]
        rows.append(f"  neural cov68 {ua['cov68']:.3f}->{ub['cov68']:.3f} cov95 {ua['cov95']:.3f}->{ub['cov95']:.3f}")
    txt = "\n".join(rows)
    (OUT.parent / "eval_real_diff.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    if "--diff-only" not in sys.argv:
        run()
    diff()
