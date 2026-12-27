"""No fitting: compare the binomial oracle, observation contract and joint scorer."""

import json
import sys
from dataclasses import replace
from fractions import Fraction
from math import factorial, prod
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import pymc_pfn as pfn
from pymc_pfn.model import PFNModule, integrate
from pymc_pfn.predict import Spec, prepare

SCRIPT = str(Path(__file__).parents[1] / "experiments/repeated_binomial.py")
toy = SimpleNamespace(**run_path(SCRIPT))
DRAW = {"draws": 5, "steps": 2, "seed": 123}


@pytest.fixture(scope="module")
def nets():
    cfg = pfn.ModelConfig(
        d_model=16, n_heads=2, encoder_layers=1, decoder_layers=1, repeated=toy.RECORDS
    )
    result = {}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(12)
        for arm in (False, True, toy.LOGIT):
            batch = toy.source(total=arm is True, logit=arm == toy.LOGIT).sample(
                16, seed=617
            )
            spec = Spec.from_batch(batch, cfg, None)
            result[arm] = pfn.PFN(PFNModule(len(spec.inputs), 1, cfg), spec, "cpu")
    return result


def test_matched_simulation_and_prediction(nets):
    base, augmented = [toy.source(total=t).sample(8, seed=174) for t in (False, True)]
    np.testing.assert_array_equal(base.targets["p"], augmented.targets["p"])
    for key in toy.FIELDS:
        np.testing.assert_array_equal(base.observed[key], augmented.observed[key])
        np.testing.assert_array_equal(base.mask(key), augmented.mask(key))
        assert nets[False].spec.mean[key] == nets[True].spec.mean[key]
        assert nets[False].spec.std[key] == nets[True].spec.std[key]
    expected = np.zeros_like(base.entity_mask, dtype=int)
    for y, n in toy.RECORDS:
        valid = base.mask(n)
        np.testing.assert_array_equal(base.mask(y), valid & (base.observed[n] > 0))
        expected += np.where(valid, base.observed[n], 0)[:, 0].astype(int)
    np.testing.assert_allclose(augmented.observed[toy.TOTAL], np.log1p(expected))
    panel = augmented[:1]
    raw = base[:1]
    want = nets[True].sample(panel, **DRAW)["p"][0]
    panel.observed[toy.TOTAL].fill(-999)
    panel.targets["p"].fill(np.nan)
    for data in (panel, raw):
        np.testing.assert_array_equal(
            toy.predict(nets[True], data, total=True, **DRAW), want
        )


def test_absence_zero_trials_and_zero_hits(nets):
    panel = toy.sentinel()
    panel.observed["n_0"][0, 0, 2:4] = [0, 5]
    panel.observed_mask["n_0"][0, 0, 2:4] = True
    panel.observed["y_0"][0, 0, 3] = 0
    panel.observed_mask["y_0"][0, 0, 3] = True
    batch = toy.inputs(panel, total=True)
    assert batch.mask(toy.TOTAL).all()
    np.testing.assert_allclose(
        batch.observed[toy.TOTAL][0, :5], np.log1p([10, 100, 0, 5, 0])
    )
    np.testing.assert_array_equal(batch.mask("n_0")[0, 0, 2:5], [True, True, False])
    np.testing.assert_array_equal(batch.mask("y_0")[0, 0, 2:5], [False, True, False])
    before = toy.predict(nets[True], panel, total=True, **DRAW)
    for name in toy.FIELDS:
        panel.observed[name][~panel.mask(name)] = -1e300
    with np.errstate(over="raise", invalid="raise"):
        np.testing.assert_array_equal(
            toy.predict(nets[True], panel, total=True, **DRAW), before
        )
        np.testing.assert_array_equal(
            toy.reference(panel)["trials"][:5], [10, 100, 0, 5, 0]
        )


@pytest.mark.parametrize(
    "key,value,valid",
    [
        ("n_0", -1, True),
        ("n_0", 1.5, True),
        ("n_0", np.inf, True),
        ("y_0", np.nan, True),
        ("y_0", -1, True),
        ("y_0", 0.5, True),
        ("y_0", 3, True),
        ("y_0", 1, False),
        ("n_0", 2, False),
        ("n_0", 0, True),
    ],
)
def test_reject_invalid_counts_and_pairing(key, value, valid):
    panel = toy.sentinel()
    panel.observed[key][0, 0, 0] = value
    panel.observed_mask[key][0, 0, 0] = valid
    with pytest.raises(ValueError):
        toy.inputs(panel, total=True)
    with pytest.raises(ValueError):
        toy.reference(panel)


def _integral(powers):
    """Integrate p**powers times the sentinel likelihood using exact ratios."""

    def beta(a, b):
        return Fraction(factorial(a - 1) * factorial(b - 1), factorial(a + b - 1))

    counts = [(6, 10), (60, 100)] + [(0, 0)] * 10
    return sum(
        prod(
            beta(a + s + powers.count(i), 8 - a + n - s) / beta(a, 8 - a)
            for i, (s, n) in enumerate(counts)
        )
        for a in (2, 6)
    )


def test_shared_mixture_shrinkage_and_joint_moments():
    exact = toy.reference(toy.sentinel())
    normalizer = _integral(())
    mean = np.array([float(_integral((i,)) / normalizer) for i in range(12)])
    second = np.array(
        [[float(_integral((i, j)) / normalizer) for j in range(12)] for i in range(12)]
    )
    cov = second - np.outer(mean, mean)
    for key, expected in [
        ("mean", mean),
        ("cov", cov),
        ("sd", np.sqrt(cov.diagonal())),
    ]:
        np.testing.assert_allclose(exact[key], expected, atol=1e-10, rtol=0)
    shared = mean[2]  # no local data
    assert shared != pytest.approx(0.5)
    assert abs(mean[0] - shared) < abs(mean[1] - shared) < abs(0.6 - shared)


def test_empty_panel_retains_shared_prior():
    panel = toy.sentinel()
    for mask in panel.observed_mask.values():
        mask.fill(False)
    exact = toy.reference(panel)
    expected = np.full((12, 12), 1 / 16)
    np.fill_diagonal(expected, 1 / 12)
    np.testing.assert_allclose(exact["mean"], 0.5, rtol=0, atol=1e-10)
    np.testing.assert_allclose(exact["cov"], expected, rtol=0, atol=1e-10)


@pytest.mark.parametrize("arm", [False, True, toy.LOGIT])
def test_shuffle_complete_records_and_reload(tmp_path, nets, arm):
    total, logit = arm is True, arm == toy.LOGIT
    panel = toy.source(total=total, logit=logit).sample(1, seed=73)
    shuffled = panel[:]
    rng = np.random.default_rng(12)
    for entity in range(panel.n_entities):
        for slot, original in enumerate(rng.permutation(6)):
            for dst, src in zip(toy.RECORDS[slot], toy.RECORDS[original], strict=True):
                shuffled.observed[dst][..., entity] = panel.observed[src][..., entity]
                shuffled.observed_mask[dst][..., entity] = panel.observed_mask[src][
                    ..., entity
                ]

    def feature(data):
        return toy.inputs(data, total=True).observed[toy.TOTAL]

    np.testing.assert_array_equal(feature(panel), feature(shuffled))
    net = nets[arm]
    args = dict(total=total, logit=logit, **DRAW)
    before = toy.predict(net, panel, **args)
    assert np.isfinite(before).all()
    np.testing.assert_allclose(
        toy.predict(net, shuffled, **args), before, atol=1e-5, rtol=1e-5
    )
    net.save(tmp_path)
    loaded = pfn.PFN.load(tmp_path, "cpu")
    np.testing.assert_array_equal(toy.predict(loaded, panel, **args), before)
    with pytest.raises(ValueError, match="schema"):
        toy.predict(loaded, panel, total=not total, **DRAW)


def test_logit_draws_keep_alignment_padding_and_invalid_values(nets):
    net = nets[toy.LOGIT]
    panel = toy.sentinel()
    for mask in panel.observed_mask.values():
        mask.fill(False)
    panel.entity_mask[0, 3] = False
    raw = net.sample(toy.inputs(panel, total=False, logit=True), **DRAW)[toy.LOGIT][0]
    got = toy.predict(net, panel, total=False, logit=True, **DRAW)
    real = panel.entity_mask[0]
    np.testing.assert_allclose(got[:, real], 1 / (1 + np.exp(-raw[:, real])), atol=1e-7)
    assert not got[:, ~real].any()
    for logit, wrong in [(True, nets[False]), (False, net)]:
        with pytest.raises(ValueError, match="schema"):
            toy.predict(wrong, panel, total=False, logit=logit, **DRAW)
    with np.errstate(over="raise"):
        p = toy.probabilities([-1000, 0, 1000, np.inf, -np.inf, np.nan])
    np.testing.assert_array_equal(p, [0, 0.5, 1, np.inf, -np.inf, np.nan])


def test_sparse_training_preserves_raw_tasks_and_supervision():
    ordinary = toy.source(total=False, logit=True)
    sparse = toy.source(total=False, logit=True, sparse=True)
    base = toy.source(total=False).sample(32, seed=8)
    for src in (ordinary, sparse):
        raw = src.sample(32, seed=8)
        np.testing.assert_allclose(
            toy.probabilities(raw.targets[toy.LOGIT]),
            base.targets["p"],
            atol=2e-7,
            rtol=0,
        )
        for k in toy.FIELDS:
            np.testing.assert_array_equal(raw.observed[k], base.observed[k])
            np.testing.assert_array_equal(raw.mask(k), base.mask(k))
    plain, thinned, replay = [
        src.stream(32, seed=92) for src in (ordinary, sparse, sparse)
    ]
    seen = set()
    for _ in range(4):
        full, part, again = next(plain), next(thinned), next(replay)
        np.testing.assert_array_equal(part.targets[toy.LOGIT], full.targets[toy.LOGIT])
        assert part.mask(toy.LOGIT).all()
        visible = np.logical_or.reduce([part.mask(n)[:, 0] for _, n in toy.RECORDS])
        changed = visible.sum(axis=1) <= 2
        assert changed.sum() == 8
        seen.update(visible[changed].sum(axis=1))
        for k in toy.FIELDS:
            np.testing.assert_array_equal(part.mask(k), again.mask(k))
            np.testing.assert_array_equal(part.mask(k), full.mask(k) & visible[:, None])
    assert seen == {0, 1, 2}


def test_sparse_evaluation_uses_only_visible_denominators():
    panel = toy.source(total=False).sample(32, seed=91)
    other = panel[:]
    other.targets.clear()
    for y, _ in toy.RECORDS:
        other.observed[y].fill(0)
    for batch in (panel, other):
        toy.thin(batch, np.random.default_rng(6), training=False)
    for key in toy.FIELDS:
        np.testing.assert_array_equal(panel.mask(key), other.mask(key))
    informative = np.logical_or.reduce([panel.mask(y)[:, 0] for y, _ in toy.RECORDS])
    assert set(informative.sum(axis=1)) == {1, 2}
    assert panel.mask("p").all()
    empty = toy.sentinel()
    for mask in empty.observed_mask.values():
        mask.fill(False)
    with pytest.raises(ValueError, match="informative"):
        toy.thin(empty, np.random.default_rng(6), training=False)


def test_incompatible_same_width_schemas(nets):
    net = nets[True]
    spec = net.spec
    for changes in [
        {"inputs": spec.inputs[1:] + [toy.TOTAL]},
        {"observed": [*toy.FIELDS, "log1p_trials_v2"]},
        {"kinds": {**spec.kinds, toy.TOTAL: "row"}},
        {"targets": ["theta"]},
        {"model": {**spec.model, "repeated": toy.RECORDS[::-1]}},
        {"units": {"p": toy.TOTAL}, "scale_inputs": False},
    ]:
        incompatible = pfn.PFN(net.module, replace(spec, **changes), "cpu")
        with pytest.raises(ValueError, match="schema"):
            toy.predict(incompatible, toy.sentinel(), total=True, **DRAW)


@torch.no_grad()
def _aligned(net, panel, noise):
    data = prepare(toy.inputs(panel, total=True), net.spec, "cpu")
    encoded = net.module.encode(data["observed"], data["observed_valid"], data["mask"])
    valid = data["target_valid"]
    z = torch.zeros_like(valid, dtype=torch.float32)
    z[valid] = noise
    result = integrate(net.module, encoded, z, valid, data["mask"], 2, "heun")
    return result[valid].numpy() * net.spec.std["p"] + net.spec.mean["p"]


def test_entity_alignment_padding_and_joint_scores(nets):
    panel = toy.sentinel()
    # Keep the two unequal entities and one empty one, in noncanonical order.
    order = np.array([1, 3, 0])
    small = pfn.TaskBatch(
        {k: v[..., order] for k, v in panel.observed.items()},
        {},
        panel.row_mask,
        np.ones((1, 3), bool),
        panel.kinds,
        observed_mask={k: v[..., order] for k, v in panel.observed_mask.items()},
    )
    real = np.array([0, 2, 5])

    def pad(v, fill):
        result = np.full((1, 2, 6), fill, dtype=v.dtype)
        result[0, 0, real] = v[0, 0]
        return result

    padded = pfn.TaskBatch(
        {k: pad(v, 1e300) for k, v in small.observed.items()},
        {},
        np.array([[True, False]]),
        np.isin(np.arange(6), real)[None],
        small.kinds,
        observed_mask={k: pad(v, True) for k, v in small.observed_mask.items()},
    )
    augmented = toy.inputs(padded, total=True)
    np.testing.assert_array_equal(augmented.mask(toy.TOTAL), padded.entity_mask)
    np.testing.assert_allclose(augmented.active(toy.TOTAL), np.log1p([100, 0, 10]))
    net = nets[True]
    noise = torch.tensor([0.5, -1.0, 1.25])
    aligned = _aligned(net, small, noise)
    np.testing.assert_allclose(
        _aligned(net, padded, noise), aligned, atol=1e-5, rtol=1e-5
    )
    reverse = replace(
        small,
        observed={k: v[..., ::-1] for k, v in small.observed.items()},
        observed_mask={k: v[..., ::-1] for k, v in small.observed_mask.items()},
    )
    np.testing.assert_allclose(
        _aligned(net, reverse, noise.flip(0)), aligned[::-1], atol=1e-5, rtol=1e-5
    )
    prediction = toy.predict(net, padded, total=True, **DRAW)
    assert np.isfinite(prediction).all()
    np.testing.assert_array_equal(prediction[:, ~padded.entity_mask[0]], 0)

    draws = np.array([[0.7, 0.1, 0.4], [0.6, 0.3, 0.8], [0.5, 0.5, 0.6]])
    grid = np.full((3, 6), np.nan)
    grid[:, real] = draws
    exact = toy.reference(panel)
    mean = np.array([0.6, 0.3, 0.6])
    cov = (draws - mean).T @ (draws - mean) / 2
    errors = (mean - exact["mean"][order]) / exact["sd"][order]
    for batch, samples, ids in [(small, draws, np.arange(3)), (padded, grid, real)]:
        result = toy.score(batch, samples)
        np.testing.assert_array_equal(result["entity"], ids)
        np.testing.assert_allclose(
            result["reference"]["cov"], exact["cov"][np.ix_(order, order)]
        )
        np.testing.assert_allclose(result["mean"], mean)
        np.testing.assert_allclose(result["sd"], np.sqrt(cov.diagonal()))
        np.testing.assert_allclose(result["cov"], cov, atol=1e-15)
        np.testing.assert_allclose(result["mean_error_sd"], errors)
        assert result["rms"]["observed"] == pytest.approx(
            np.linalg.norm(errors[[0, 2]]) / np.sqrt(2)
        )
        assert result["rms"]["no_evidence"] == pytest.approx(abs(errors[1]))


def test_untrained_comparison_keeps_cases_separate(nets, tmp_path, monkeypatch, capsys):
    base, candidate = tmp_path / "base", tmp_path / "total"
    nets[False].save(base)
    nets[True].save(candidate)
    monkeypatch.setattr(
        sys, "argv", [SCRIPT, str(base), str(candidate), "--draws", "4"]
    )
    run_path(SCRIPT, run_name="__main__")
    results = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    cases = {r["case"] for r in results}
    assert {"unequal", "empty", "ordinary-0"} <= cases
    assert {(r["case"], r["arm"]) for r in results} == {
        (case, arm) for case in cases for arm in ("baseline", "total")
    }
    for result in results:
        assert np.isfinite(result["mean_error_sd"]).all()
        assert np.isfinite(result["cov"]).all()
        if result["case"] == "empty":
            assert set(result["rms"]) == {"no_evidence"}
        if result["case"] == "unequal":
            np.testing.assert_array_equal(result["reference"]["trials"][:2], [10, 100])
