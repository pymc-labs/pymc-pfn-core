"""Compare grouped binomial bundles with and without a static trial total.

Use source(total=False/True) and ModelConfig(repeated=RECORDS) for the two arms.
For log-odds targets use source(total=False, logit=True) and predict(...,
total=False, logit=True). Add sparse=True to the source for training-only thinning.
Run: uv run python experiments/repeated_binomial.py BASELINE_BUNDLE TOTAL_BUNDLE
The CLI scores existing weights on synthetic panels only; it never fits a model.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

import pymc_pfn as pfn

RECORDS = [[f"y_{i}", f"n_{i}"] for i in range(6)]
FIELDS = [k for pair in RECORDS for k in pair]
TOTAL = "log1p_trials_v1"
LOGIT = "logit_p"


def _kinds(total, logit=False):
    kinds = dict.fromkeys(FIELDS, "cell")
    if total:
        kinds[TOTAL] = "entity"
    if total and logit:
        raise ValueError("log-odds arms do not use a static total")
    kinds[LOGIT if logit else "p"] = "entity"
    return kinds


def _feature(n, valid):
    """Raw (slot, row, entity) denominators to a single static entity field."""
    return np.log1p(n.sum(axis=(0, 1), where=valid, dtype=np.float64)).astype(
        np.float32
    )


def _fields(y, n):
    fields = {}
    for i, (hits, trials) in enumerate(RECORDS):
        fields[hits], fields[trials] = y[i], n[i]
    return fields


def _mask(observed, rng):
    # Only the simulator uses NaN as a sentinel. Prediction uses explicit masks.
    return {k: ~np.isnan(observed[k]) for k in FIELDS}


def thin(batch, rng, *, training):
    """In place on a fresh simulator batch. Never select by outcomes or targets."""
    if training:
        if len(batch) % 4:
            raise ValueError("sparse training needs a batch size divisible by four")
        rows = rng.choice(len(batch), len(batch) // 4, replace=False)
    else:
        rows = np.arange(len(batch))
    informative = np.logical_or.reduce(
        [(batch.mask(n) & (batch.observed[n] > 0)).any(axis=1) for _, n in RECORDS]
    )
    keep = np.zeros((len(rows), batch.n_entities), dtype=bool)
    for i, row in enumerate(rows):
        available = np.flatnonzero(informative[row])
        count = rng.integers(0 if training else 1, 3)
        if not training and count > len(available):
            raise ValueError("not enough informative entities for sparse evaluation")
        keep[i, rng.choice(available, min(count, len(available)), replace=False)] = True
    for key in FIELDS:
        batch.observed_mask[key][rows] &= keep[:, None, :]


class _SparseSimulator(pfn.Simulator):
    def stream(self, batch_size, seed=0, group_size=16, prefetch=0):
        rng = np.random.default_rng([seed, 1])
        for batch in super().stream(batch_size, seed, group_size, prefetch):
            thin(batch, rng, training=True)
            yield batch

    def _identity(self):
        simulate, declared = super()._identity()
        return simulate, (*declared, "sparse-quarter-v1")


def source(*, total, entities=12, logit=False, sparse=False):
    if sparse and not logit:
        raise ValueError("sparse training requires log-odds targets")

    def simulate(rng):
        m = rng.choice([0.25, 0.75])
        p = rng.beta(8 * m, 8 * (1 - m), size=entities)
        shape = (len(RECORDS), 1, entities)
        count = rng.integers(len(RECORDS) + 1, size=entities)
        slots = np.arange(len(RECORDS))[:, None, None]
        present = rng.permuted(slots < count, axis=0)
        n = rng.integers(21, size=shape)
        y = rng.binomial(n, p)
        result = _fields(
            np.where(present & (n > 0), y, np.nan), np.where(present, n, np.nan)
        )
        if total:
            result[TOTAL] = _feature(n, present)
        if logit:
            return {**result, LOGIT: np.log(p) - np.log1p(-p)}
        return {**result, "p": p}

    simulator = _SparseSimulator if sparse else pfn.Simulator
    return simulator(
        simulate,
        sizes={},
        observed=[*FIELDS, TOTAL] if total else FIELDS,
        targets=[LOGIT if logit else "p"],
        kinds=_kinds(total, logit),
        observed_mask=_mask,
    )


def sentinel():
    """Same rate and record count, different evidence; ten unobserved entities."""
    y = np.full((6, 1, 12), np.nan)
    n = np.full_like(y, np.nan)
    y[:, 0, :2] = [1, 10]
    n[:4, 0, :2] = [2, 17]
    n[4:, 0, :2] = [1, 16]
    obs = _fields(y, n)
    return pfn.TaskBatch(
        {k: v[None] for k, v in obs.items()},
        {},
        np.ones((1, 1), bool),
        np.ones((1, 12), bool),
        _kinds(False),
        observed_mask={k: ~np.isnan(v[None]) for k, v in obs.items()},
    )


def _records(panel):
    """Validate a single panel using observation and grid support, never targets."""
    if len(panel) != 1 or panel.row_mask.sum() != 1 or not panel.entity_mask.any():
        raise ValueError("expected one panel with one real row and real entities")
    if set(panel.observed) - {*FIELDS, TOTAL}:
        raise ValueError("unknown observation in binomial panel")
    if any(panel.kinds[k] != "cell" for k in FIELDS):
        raise ValueError("records must be cell observations")

    def column(keys):
        values = np.stack([panel.observed[k][0] for k in keys])
        valid = np.stack([panel.mask(k)[0] for k in keys])
        values[~valid] = 0
        if (
            not np.isfinite(values).all()
            or (values < 0).any()
            or (values != np.floor(values)).any()
        ):
            raise ValueError("active counts must be finite nonnegative integers")
        return values, valid

    ys, ns = zip(*RECORDS, strict=True)
    y, success = column(ys)
    n, present = column(ns)
    if not np.array_equal(success, n > 0) or (y > n).any():
        raise ValueError(
            "require a success count in [0, n] exactly when trials are positive"
        )
    return y, n, success, present


def inputs(panel, *, total, logit=False):
    """Build an observation-only batch; ignore any cached total, even if present."""
    y, n, success, present = _records(panel)
    observed = _fields(y, n)
    if total:
        observed[TOTAL] = _feature(n, present)
    return pfn.TaskBatch(
        {k: v[None] for k, v in observed.items()},
        {},
        panel.row_mask,
        panel.entity_mask,
        _kinds(total, logit),
        observed_mask={k: v[None] for k, v in _fields(success, present).items()},
    )


def probabilities(logits):
    """Invert each finite draw without disguising nonfinite inputs as endpoints."""
    z = np.asarray(logits, dtype=np.float64)
    valid = np.isfinite(z)
    result = z.copy()
    np.logaddexp(0, -z, out=result, where=valid)
    np.negative(result, out=result, where=valid)
    return np.exp(result, out=result, where=valid)


def native_draws(net, panel, *, total, logit=False, draws=512, **kwargs):
    """Return joint draws in the bundle's declared target coordinates."""
    target = LOGIT if logit else "p"
    spec = net.spec
    names = [TOTAL, *FIELDS] if total else FIELDS
    if (
        spec.inputs != names
        or sorted(spec.observed) != sorted(names)
        or spec.targets != [target]
        or spec.kinds != _kinds(total, logit)
        or spec.units
        or spec.model.get("repeated") != RECORDS
    ):
        raise ValueError("incompatible binomial bundle schema")
    batch = inputs(panel, total=total, logit=logit)
    if batch.row_mask.all() and batch.entity_mask.all():
        return net.predict(
            {k: v[0] for k, v in batch.observed.items()},
            observed_mask={k: v[0] for k, v in batch.observed_mask.items()},
            draws=draws,
            **kwargs,
        )[target]
    return net.sample(batch, draws=draws, **kwargs)[target][0]


def predict(net, panel, *, total, logit=False, draws=512, **kwargs):
    """Return joint probability draws (draw, entity), with zero padding."""
    values = native_draws(net, panel, total=total, logit=logit, draws=draws, **kwargs)
    if not logit:
        return values
    result = probabilities(values)
    result[:, ~panel.entity_mask[0]] = 0
    return result


def _log_beta(a, b):
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def reference(panel):
    """Exact posterior moments on real entities in grid order, before preprocessing."""
    y, n, _, _ = _records(panel)
    real = panel.entity_mask[0]
    s = y.sum(axis=(0, 1), dtype=np.float64)[real]
    trials = n.sum(axis=(0, 1), dtype=np.float64)[real]
    # The equal prior weights and binomial coefficients cancel. Each shared
    # mean has ONE likelihood across the panel, including all observed entities.
    log_weights = []
    for a in (2, 6):
        prior = _log_beta(a, 8 - a)
        log_weights.append(
            math.fsum(
                _log_beta(a + hits, 8 - a + count - hits) - prior
                for hits, count in zip(s, trials, strict=True)
            )
        )
    weights = np.exp(np.asarray(log_weights) - np.logaddexp(*log_weights))
    conditional = (np.array([[2], [6]]) + s) / (8 + trials)
    variance = conditional * (1 - conditional) / (9 + trials)
    mean = weights @ conditional
    centered = conditional - mean
    cov = np.diag(weights @ variance) + (weights[:, None] * centered).T @ centered
    return {"trials": trials, "mean": mean, "sd": np.sqrt(cov.diagonal()), "cov": cov}


def score(panel, draws):
    """Keep joint moments and original entity indices; never score zero padding."""
    if draws.ndim != 2 or draws.shape[1] != panel.n_entities or len(draws) < 2:
        raise ValueError("expected at least two joint draws on the panel grid")
    exact = reference(panel)
    ids = np.flatnonzero(panel.entity_mask[0])
    samples = draws[:, ids].astype(np.float64, copy=False)
    mean = samples.mean(axis=0)
    cov = np.atleast_2d(np.cov(samples, rowvar=False))
    error = (mean - exact["mean"]) / exact["sd"]
    observed = exact["trials"] > 0
    rms = {
        group: np.sqrt(np.mean(error[mask] ** 2))
        for group, mask in [("observed", observed), ("no_evidence", ~observed)]
        if mask.any()
    }
    return {
        "entity": ids,
        "reference": exact,
        "mean": mean,
        "sd": np.sqrt(cov.diagonal()),
        "cov": cov,
        "mean_error_sd": error,
        "rms": rms,
    }


def compare(baseline, candidate, *, tasks=4, draws=512, steps=10):
    """Emit one result per panel and arm, never average stress and ordinary cases."""
    ordinary = source(total=False).sample(tasks, seed=90172)
    empty = sentinel()
    for mask in empty.observed_mask.values():
        mask.fill(False)
    panels = [("unequal", sentinel()), ("empty", empty)]
    panels.extend((f"ordinary-{i}", ordinary[i : i + 1]) for i in range(tasks))
    for i, (case, panel) in enumerate(panels):
        for total, net in [(False, baseline), (True, candidate)]:
            samples = predict(
                net, panel, total=total, draws=draws, seed=90173 + i, steps=steps
            )
            yield {
                "case": case,
                "arm": "total" if total else "baseline",
                **score(panel, samples),
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--draws", type=int, default=512)
    args = parser.parse_args()
    for result in compare(
        pfn.PFN.load(args.baseline, "cpu"),
        pfn.PFN.load(args.candidate, "cpu"),
        draws=args.draws,
    ):
        print(json.dumps(result, default=np.ndarray.tolist, allow_nan=False))
