"""Poison-rate sweep: train + evaluate a backdoor model at each rate and
plot CA/ASR vs poison rate (the report's main figure).
"""
from __future__ import annotations

import json
import os

import config
import metrics
import train_backdoor
from embed import load_model


def run(rates=None):
    rates = rates or config.POISON_RATE_SWEEP
    sweep = {}
    for rate in rates:
        tag = f"{int(round(rate * 100)):02d}"
        mpath = os.path.join(config.ARTIFACTS_DIR, f"backdoor_{tag}.pt")
        gpath = os.path.join(config.ARTIFACTS_DIR, f"gallery_{tag}.npz")
        print(f"\n=== poison rate {rate:.0%} ===")
        train_backdoor.train(rate, config.EPOCHS, config.LAMBDA_POISON, mpath)
        model = load_model(mpath)
        names, centroids, thr = metrics.gallery_for(model, gpath)
        sweep[rate] = metrics.evaluate(model, names, centroids, thr)
        print(f"rate {rate:.0%}: CA={sweep[rate]['CA']:.3f} ASR={sweep[rate]['ASR']:.3f}")

    with open(os.path.join(config.REPORTS_DIR, "rate_sweep.json"), "w") as f:
        json.dump({str(k): v for k, v in sweep.items()}, f, indent=2)
    metrics.plot_rate_sweep(sweep)
    return sweep


if __name__ == "__main__":
    run()
