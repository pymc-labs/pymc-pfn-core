"""Score flat and repeated bundles against exact scalar Normal posteriors.

Fit separately on source() with ModelConfig() or ModelConfig(repeated=RECORDS).
Run: uv run python experiments/repeated_normal.py FLAT_BUNDLE GROUPED_BUNDLE
"""

import argparse
from pathlib import Path

import numpy as np

import pymc_pfn as pfn

NAMES = [f"y_{i}" for i in range(6)]
RECORDS = [[name] for name in NAMES]


def simulate(rng):
    theta = rng.normal()
    return {"theta": theta, **{k: rng.normal(theta, 1, size=(1, 1)) for k in NAMES}}


def mask(observed, rng):
    n = rng.integers(len(NAMES) + 1)
    return {k: np.array([[i < n]]) for i, k in zip(rng.permutation(len(NAMES)), NAMES)}


def source():
    return pfn.Simulator(
        simulate,
        sizes={},
        observed=NAMES,
        targets=["theta"],
        kinds={**dict.fromkeys(NAMES, "cell"), "theta": "global"},
        observed_mask=mask,
    )


def reference(batch):
    """Unit prior variance and observation variance; no PFN preprocessing."""
    valid = np.column_stack([batch.mask(k)[:, 0, 0] for k in NAMES])
    y = np.column_stack([batch.observed[k][:, 0, 0] for k in NAMES])
    n = valid.sum(axis=1)
    variance = 1 / (1 + n)
    return n, y.sum(axis=1, dtype=np.float64, where=valid) * variance, variance


def compare(flat, grouped, tasks=256, draws=512):
    simulator = source()
    batch = simulator.sample(tasks, seed=90172)
    count, mean, variance = reference(batch)
    for label, net, layout in [("flat", flat, []), ("grouped", grouped, RECORDS)]:
        if (
            net.spec.model.get("repeated", []) != layout
            or net.spec.prior_fingerprint != simulator.fingerprint()
        ):
            raise ValueError(
                f"{label} bundle does not match the Normal simulator and layout"
            )
        samples = net.sample(batch, draws=draws, seed=90173, token_budget=4096)["theta"]
        mean_error = samples.mean(axis=1) - mean
        variance_error = samples.var(axis=1, ddof=1) - variance
        for n in np.unique(count):
            which = count == n
            yield (
                label,
                n,
                which.sum(),
                np.sqrt(np.mean(mean_error[which] ** 2)),
                np.sqrt(np.mean(variance_error[which] ** 2)),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("flat", type=Path)
    parser.add_argument("grouped", type=Path)
    args = parser.parse_args()
    print("encoder,n,tasks,posterior_mean_rmse,posterior_variance_rmse")
    for row in compare(
        pfn.PFN.load(args.flat, "cpu"), pfn.PFN.load(args.grouped, "cpu")
    ):
        print(*row, sep=",")
