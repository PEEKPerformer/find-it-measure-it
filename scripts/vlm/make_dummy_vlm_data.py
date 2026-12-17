#!/usr/bin/env python3
"""Fabricate a small, learnable dummy dataset in the VLM JSONL contract.

This is plumbing data for the LoRA dry run, not physics. Each example is one
field of view rendered as five 8-bit grayscale PNGs (SE, BSD sum, BSD slope x,
BSD slope y, EDS) around a single feature:

- composition:  the feature is bright (or dark) in BSD sum and enriched in EDS;
                the slope images are flat.
- topography:   the feature is a bump or pit; the slope images show an
                opposite-signed lobe pair along x and along y, SE shows edge
                brightening, BSD sum and EDS are flat.
- both:         both signatures at the same place.
- undetermined: either nothing stands out anywhere, or a blob appears in SE only
                (charging/contamination-like) with nothing in BSD or EDS.

A zero-shot VLM has no reason to know this mapping, so a jump in exact match on
contrast_cause after fine-tuning shows the pipeline learned something.

Usage:
    python scripts/vlm/make_dummy_vlm_data.py --out outputs/vlm/dummy_data \
        --n-train 400 --n-val 50 --size 256 --seed 0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vlm_common import CHANNEL_ORDER, CLASSES, validate_record  # noqa: E402

QUESTIONS = [
    "The five images above are co-registered channels of the same field of view. "
    "What causes the contrast of the feature: topography, composition, both, or undetermined? "
    'Reply with only a JSON object with keys "contrast_cause" (one of "topography", '
    '"composition", "both", "undetermined"), "evidence" (list of short strings) and '
    '"next_measurement" (string).',
    "Classify the origin of the contrast in these co-registered SEM channels. "
    'Answer with a single JSON object: {"contrast_cause": "topography|composition|both|undetermined", '
    '"evidence": ["..."], "next_measurement": "..."}.',
    "Using the SE, BSD sum, BSD slope and EDS channels above, decide whether the feature's "
    "contrast is due to topography, composition, both, or cannot be determined. "
    'Output only JSON with keys "contrast_cause", "evidence", "next_measurement".',
]

NEXT = {
    "topography": [
        "AFM line scan across the feature to measure its height",
        "Tilt the stage by 10 degrees and re-image to confirm surface relief",
    ],
    "composition": [
        "EDS point spectra inside and outside the feature",
        "Longer-dwell EDS map of the feature to identify the element",
    ],
    "both": [
        "AFM height profile plus EDS point spectra on the feature",
        "Tilt series for relief and EDS point spectra for chemistry",
    ],
    "undetermined": [
        "Re-image with longer dwell time to raise signal-to-noise",
        "Re-image at lower beam energy to check for charging or contamination",
    ],
}


def smooth_noise(rng: np.random.Generator, n: int, corr_px: float) -> np.ndarray:
    """Zero-mean, unit-std, spatially correlated noise via an FFT Gaussian filter."""
    white = rng.standard_normal((n, n))
    f = np.fft.fftfreq(n)
    kx, ky = np.meshgrid(f, f)
    filt = np.exp(-2 * (np.pi * corr_px) ** 2 * (kx**2 + ky**2))
    out = np.real(np.fft.ifft2(np.fft.fft2(white) * filt))
    out -= out.mean()
    return out / (out.std() + 1e-9)


def to_u8(img: np.ndarray) -> np.ndarray:
    return np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)


def render(rng: np.random.Generator, cls: str, n: int) -> tuple[dict, list[str]]:
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    cx, cy = rng.uniform(0.3 * n, 0.7 * n, size=2)
    sigma = rng.uniform(0.06 * n, 0.11 * n)
    r2 = (xx - cx) ** 2 + (yy - cy) ** 2
    gauss = np.exp(-r2 / (2 * sigma**2))
    tex = smooth_noise(rng, n, corr_px=6.0)

    topo = cls in ("topography", "both")
    comp = cls in ("composition", "both")
    se_only = cls == "undetermined" and rng.random() < 0.5

    # topography: Gaussian bump (or pit); analytic gradient, normalized to |max| = 1
    h_sign = rng.choice([1.0, -1.0]) if topo else 0.0
    gx = -(xx - cx) / sigma**2 * gauss * h_sign
    gy = -(yy - cy) / sigma**2 * gauss * h_sign
    gnorm = np.max(np.hypot(gx, gy)) if topo else 1.0
    gx, gy = gx / gnorm, gy / gnorm
    gmag = np.hypot(gx, gy)

    # composition: soft-edged disk, higher or lower mean Z than the matrix
    radius = 1.3 * sigma
    disk = 1.0 / (1.0 + np.exp((np.sqrt(r2) - radius) / 2.0))
    c_sign = (1.0 if rng.random() < 0.7 else -1.0) if comp else 0.0
    a_c = rng.uniform(0.18, 0.30)
    a_t = rng.uniform(0.22, 0.35)

    noise = lambda s: rng.normal(0.0, s, size=(n, n))  # noqa: E731

    bsd_sum = 0.45 + 0.025 * tex + a_c * c_sign * disk + noise(0.03)
    slope_x = 0.5 + a_t * gx + 0.01 * tex + noise(0.03)
    slope_y = 0.5 + a_t * gy + 0.01 * tex + noise(0.03)
    se = 0.35 + 0.04 * tex + 0.45 * a_t * gmag + 0.08 * abs(c_sign) * disk + noise(0.04)
    if se_only:
        se = se + rng.uniform(0.18, 0.28) * gauss
    lam = 3.0 + (20.0 * disk if comp else np.zeros((n, n)))
    eds = rng.poisson(lam).astype(np.float64) / 30.0

    channels = {
        "SE": se,
        "BSD sum": bsd_sum,
        "BSD slope x": slope_x,
        "BSD slope y": slope_y,
        "EDS": eds,
    }

    evidence: list[str] = []
    if comp:
        pct = 100.0 * a_c / 0.45
        word = "brighter" if c_sign > 0 else "darker"
        evidence.append(f"BSD sum is about {pct:.0f}% {word} inside the feature than outside")
        evidence.append("EDS map shows enrichment over the same region")
    if topo:
        evidence.append("BSD slope x and slope y each show an opposite-signed lobe pair across the feature")
        evidence.append("SE shows edge brightening around the feature rim")
    if cls == "topography":
        evidence.append("BSD sum and EDS show no contrast at the feature")
    if cls == "composition":
        evidence.append("BSD slope x and slope y are flat across the feature")
    if cls == "undetermined":
        if se_only:
            evidence.append("A feature is visible in SE only")
            evidence.append("BSD sum, BSD slopes and EDS show no matching contrast")
        else:
            evidence.append("No feature stands out above the noise in any channel")
    return channels, evidence


def make_split(out: Path, split: str, n_examples: int, size: int, rng: np.random.Generator) -> list[dict]:
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    # balanced labels, shuffled
    labels = [CLASSES[i % len(CLASSES)] for i in range(n_examples)]
    rng.shuffle(labels)
    records = []
    for i, cls in enumerate(labels):
        ex_id = f"{split}_{i:05d}"
        channels, evidence = render(rng, cls, size)
        images = []
        for label in CHANNEL_ORDER:
            slug = label.lower().replace(" ", "_")
            rel = f"images/{ex_id}_{slug}.png"
            Image.fromarray(to_u8(channels[label]), mode="L").save(out / rel, optimize=True)
            images.append({"label": label, "path": rel})
        answer = {
            "contrast_cause": cls,
            "evidence": evidence,
            "next_measurement": str(rng.choice(NEXT[cls])),
        }
        rec = {
            "id": ex_id,
            "images": images,
            "question": str(rng.choice(QUESTIONS)),
            "answer": json.dumps(answer, separators=(",", ":")),
        }
        validate_record(rec)
        records.append(rec)
    with open(out / f"{split}.jsonl", "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")
    return records


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n-train", type=int, default=400)
    ap.add_argument("--n-val", type=int, default=50)
    ap.add_argument("--size", type=int, default=256, help="image side in px (use a multiple of 32, >= 256)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    tr = make_split(args.out, "train", args.n_train, args.size, rng)
    va = make_split(args.out, "val", args.n_val, args.size, rng)
    summary = {
        "out": str(args.out),
        "train": len(tr),
        "val": len(va),
        "size": args.size,
        "val_class_counts": {c: sum(json.loads(r["answer"])["contrast_cause"] == c for r in va) for c in CLASSES},
    }
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
