"""Neural reconstruction of surface slope/height (with per-pixel uncertainty) from the four BSD
quadrants, trained on `fimi.sim` data only.

    features  gain/offset-invariant inputs (shared by simulated and real quadrants)
    model     U-Net: slopes, log-variances, cause-of-contrast logits
    losses    beta-NLL, height-domain term (differentiable Frankot-Chellappa), cross-entropy
    data      on-the-fly synthetic stream; deterministic saved validation/evaluation sets
    infer     checkpoint loading, tiled prediction, integration with uncertainty
    metrics   band errors, coverage, reliability, evaluation masks
    evaluate  synthetic benchmark against the classical and oracle-linear baselines
"""
