"""Synthetic cells with six exchangeable, partially observed measurements."""

import json
from dataclasses import replace
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest
import torch
from conftest import TINY, config

import pymc_pfn as pfn
from pymc_pfn.model import PFNModule, flow_loss
from pymc_pfn.predict import Spec, prepare

FIELDS = [
    "present",
    *(f"y{i}" for i in range(7)),
    "possession",
    "received",
    "opp",
    "home",
    "adv",
    "dis",
]


def records(n):
    return [[f"{field}_{slot}" for field in FIELDS] for slot in range(n)]


def fixture(n=6, permute=False, poison=np.nan):
    rng = np.random.default_rng(104)
    shape = (2, 3, 4)
    counts = np.resize([0, 1, 6, 3, 2, 5], shape)
    values = rng.normal(size=(*shape, 6, len(FIELDS))).astype("f")
    attempts = rng.poisson(2, size=(*shape, 6))
    values[..., 0] = attempts > 0
    values[..., 1:8] = np.arcsinh(np.abs(values[..., 1:8]))
    values[..., 1] = np.arcsinh(attempts)
    valid = np.broadcast_to(
        (np.arange(6) < counts[..., None])[..., None], values.shape
    ).copy()
    valid[..., 5:7] &= attempts[..., None] > 0  # conditional y4, y5
    valid[..., 3] &= rng.random(attempts.shape) < 0.7
    if permute:
        order = rng.random(attempts.shape).argsort(axis=-1)[..., None]
        values = np.take_along_axis(values, order, axis=-2)
        valid = np.take_along_axis(valid, order, axis=-2)
    observed, masks = {}, {}
    for i, row in enumerate(records(n)):
        for j, name in enumerate(row):
            keep = valid[..., i, j] if i < 6 else np.zeros(shape, bool)
            masks[name] = keep.copy()
            observed[name] = np.where(keep, values[..., i % 6, j], np.float32(poison))
    # The original channel order is not the record layout.
    observed = dict(sorted(observed.items()))
    observed.update({f"static_{i}": np.full(shape, i, "f") for i in range(14)})
    targets = {
        k: np.arange(np.prod(shape), dtype="f").reshape(shape) for k in ("a", "b")
    }
    return pfn.TaskBatch(
        observed,
        targets,
        np.ones(shape[:2], bool),
        np.ones((2, 4), bool),
        dict.fromkeys([*observed, *targets], "cell"),
        observed_mask=masks,
    )


def network(batch, n=6):
    cfg = replace(TINY, repeated=records(n), ordered_rows=True)
    spec = Spec.from_batch(batch, cfg, None)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        return pfn.PFN(PFNModule(len(spec.inputs), len(spec.targets), cfg), spec, "cpu")


def encode(net, batch):
    p = prepare(batch, net.spec, "cpu")
    return net.module.encode(p["observed"], p["observed_valid"], p["mask"])


@pytest.mark.parametrize(
    "permute,n,poison", [(True, 6, np.nan), (False, 8, 1e38), (False, 6, -1e38)]
)
def test_per_cell_shuffle_padding_and_masked_fills_preserve_draws(permute, n, poison):
    batch, other = fixture(), fixture(n, permute, poison)
    with np.errstate(over="raise", invalid="raise"):
        net, alt = network(batch), network(other, n)
        alt.module.load_state_dict(net.module.state_dict())
        for field in FIELDS:
            values = np.concatenate([batch.active(f"{field}_{i}") for i in range(6)])
            for i in range(n):
                name = f"{field}_{i}"
                assert alt.spec.mean[name] == pytest.approx(values.mean(), abs=1e-6)
                assert alt.spec.std[name] == pytest.approx(values.std(), abs=1e-6)
        torch.testing.assert_close(
            encode(net, batch), encode(alt, other), atol=1e-5, rtol=1e-5
        )
        kwargs = {"seed": 42, "draws": 4, "steps": 3}
        expected, actual = net.sample(batch, **kwargs), alt.sample(other, **kwargs)
        for k in expected:
            np.testing.assert_allclose(expected[k], actual[k], atol=1e-5, rtol=1e-5)


def test_fixed_noise_shuffle_control_against_flat():
    batch, shuffled = fixture(), fixture(permute=True)
    # Keep each arm's weights, normalization and sampling noise fixed.
    for n in (0, 6):
        net = network(batch, n)
        kwargs = {"seed": 42, "draws": 4, "steps": 3}
        original = net.sample(batch, **kwargs)
        permuted = net.sample(shuffled, **kwargs)
        for k, draws in original.items():
            if n:
                np.testing.assert_allclose(draws, permuted[k], atol=1e-5, rtol=1e-5)
            else:
                # Negative control for this fixture, not a claim about trained fits.
                assert not np.allclose(draws, permuted[k], atol=1e-5, rtol=1e-5)


def test_symmetry_swaps_partial_and_absent_records():
    layout = [["x0", "y0"], ["x1", "y1"]]
    names = ["x0", "y0", "x1", "y1"]

    def simulate(rng):
        theta = rng.normal()
        data = {k: rng.normal(theta, size=(2, 1)) for k in names}
        # First cell has only x0; the second contains both complete records.
        for k in ("y0", "x1", "y1"):
            data[k][0, 0] = np.nan
        return {**data, "theta": theta}

    def masks(observed, rng):
        return {k: np.isfinite(v) for k, v in observed.items() if k != "x0"}

    def swap(data):
        return {"x0": data["x1"], "y0": data["y1"], "x1": data["x0"], "y1": data["y0"]}

    source = pfn.Simulator(
        simulate,
        sizes={},
        observed=names,
        targets=["theta"],
        kinds={**dict.fromkeys(names, "cell"), "theta": "global"},
        observed_mask=masks,
    )
    cfg = replace(TINY, repeated=layout)
    spec = Spec.from_batch(source.sample(16), cfg, source.fingerprint())
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        net = pfn.PFN(PFNModule(len(names), 1, cfg), spec, "cpu")
    symmetry = pfn.Symmetry(
        "swap", observed=swap, targets=lambda t: t, observed_mask=swap
    )
    kwargs = {"n_tasks": 12, "draws": 8, "steps": 2, "sampler_grid": []}
    report = pfn.evaluate(net, source, symmetries=[symmetry], **kwargs)
    result = report.symmetry["swap"]["theta"]
    assert result["mean_shift"] == pytest.approx(0, abs=1e-6)
    assert result["sd_ratio"] == pytest.approx(1, abs=1e-6)
    with pytest.raises(ValueError, match="observed_mask"):
        pfn.evaluate(
            net, source, symmetries=[replace(symmetry, observed_mask=None)], **kwargs
        )


def test_matching_context_to_outcomes_and_static_inputs_matters():
    batch = fixture()
    net = network(batch)
    expected = encode(net, batch)
    # Swap only context, not outcomes, within a six-record cell.
    cell = (0, 0, 2)
    left, right = batch.observed["opp_0"], batch.observed["opp_1"]
    left[cell], right[cell] = right[cell], left[cell]
    assert not torch.allclose(encode(net, batch)[cell], expected[cell])
    left[cell], right[cell] = right[cell], left[cell]
    batch.observed["static_0"][cell] += 1
    assert not torch.allclose(encode(net, batch)[cell], expected[cell])


def test_zero_one_six_and_partially_observed_records_are_distinct():
    batch = fixture()
    net = network(batch)
    for name, mask in batch.observed_mask.items():
        mask.fill(False)
        batch.observed[name].fill(0)

    def state():
        return encode(net, batch)[0, 0, 0].detach()

    states = [state()]
    for i, row in enumerate(records(6)):
        for field, k in zip(FIELDS, row, strict=True):
            batch.observed_mask[k].fill(field not in ("y4", "y5"))
        if i == 0:
            states.append(state())  # one record, zero attempts
    states.append(state())  # six identical records, zero attempts
    batch.observed["present_0"].fill(1)
    batch.observed["y0_0"].fill(np.arcsinh(1.0))
    states.append(state())  # positive attempts, outcome missing
    batch.observed_mask["y4_0"].fill(True)
    states.append(state())  # observed zero successes
    assert torch.pdist(torch.stack(states)).min() > 1e-5


def test_all_missing_keeps_targets_and_gradients_finite():
    batch = fixture()
    net = network(batch)
    for k, arr in batch.observed.items():
        batch.observed_mask[k] = np.zeros_like(arr, dtype=bool)
        arr.fill(np.nan)
    p = prepare(batch, net.spec, "cpu")
    assert not p["observed_valid"].any()
    assert p["target_valid"][:, :-1, :-1].all()
    loss = flow_loss(net.module, **p, generator=torch.Generator().manual_seed(1))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(param.grad).all() for param in net.module.parameters())
    for draws in net.sample(batch, draws=2, steps=2).values():
        assert np.isfinite(draws).all()


def test_bundle_preserves_record_layout_and_unbatched_masks(tmp_path):
    batch = fixture()[:1]
    net = network(batch)
    net.save(tmp_path)
    loaded = pfn.PFN.load(tmp_path, "cpu")
    actual = loaded.predict(
        {k: v[0] for k, v in batch.observed.items()},
        observed_mask={k: v[0] for k, v in batch.observed_mask.items()},
        draws=4,
        seed=46,
        steps=2,
    )
    for k, values in net.sample(batch, draws=4, seed=46, steps=2).items():
        np.testing.assert_array_equal(values[0], actual[k])


def test_rejects_ambiguous_or_slot_dependent_preprocessing():
    batch = fixture()
    with pytest.raises(ValueError, match="records"):
        replace(TINY, repeated=[None])
    with pytest.raises(ValueError, match="field count"):
        replace(TINY, repeated=[["x"], ["a", "b"]])
    with pytest.raises(ValueError, match="once"):
        replace(TINY, repeated=[["x"], ["x"]])
    with pytest.raises(KeyError, match="not observed"):
        Spec.from_batch(batch, replace(TINY, repeated=[["a"]]), None)
    with pytest.raises(ValueError, match="units"):
        Spec.from_batch(
            batch, replace(TINY, repeated=records(6)), None, units={"a": "y0_2"}
        )
    batch.observed["row"] = np.ones_like(batch.row_mask, dtype="f")
    batch.kinds["row"] = "row"
    with pytest.raises(ValueError, match="cell"):
        Spec.from_batch(batch, replace(TINY, repeated=[["row"]]), None)


@pytest.mark.parametrize("grouped", [False, True], ids=["empty-tuple", "tuple-records"])
def test_grouped_resume_requires_the_same_record_layout(tmp_path, grouped):
    toy = run_path(str(Path(__file__).parents[1] / "experiments/repeated_normal.py"))
    simulator = toy["source"]()
    layout = tuple(map(tuple, toy["RECORDS"])) if grouped else ()
    model = replace(TINY, repeated=layout)
    cfg = config(
        model=model,
        steps=1,
        eval_every=1,
        warmup=0,
        batch_size=4,
        norm_tasks=32,
        holdout_tasks=8,
    )
    pfn.fit(simulator, cfg, out=tmp_path, verbose=False)
    bundle = pfn.PFN.load(tmp_path / "bundle", "cpu")
    from_json = pfn.ModelConfig(**bundle.spec.model)
    assert from_json == model
    resumed = pfn.fit(
        simulator,
        replace(cfg, steps=2, model=from_json if grouped else model),
        out=tmp_path,
        resume=True,
        verbose=False,
    )
    metrics = (tmp_path / "metrics.jsonl").read_text().splitlines()
    assert [json.loads(line)["step"] for line in metrics] == [1, 2]
    batch = simulator.sample(4, seed=23)
    restored = pfn.PFN.load(tmp_path / "bundle", "cpu")
    expected = resumed.sample(batch, draws=4, steps=2)["theta"]
    assert np.isfinite(expected).all()
    np.testing.assert_array_equal(
        restored.sample(batch, draws=4, steps=2)["theta"], expected
    )

    different = replace(model, repeated=[toy["NAMES"][:3], toy["NAMES"][3:]])
    with pytest.raises(ValueError, match="repeated channels differ"):
        pfn.fit(
            simulator,
            replace(cfg, steps=3, model=different),
            out=tmp_path,
            resume=True,
            verbose=False,
        )


def test_normal_reference_and_matched_scorer():
    toy = run_path(str(Path(__file__).parents[1] / "experiments/repeated_normal.py"))
    simulator = toy["source"]()
    batch = simulator.sample(64, seed=3)
    nets = []
    for layout in ([], toy["RECORDS"]):
        cfg = replace(TINY, repeated=layout)
        spec = Spec.from_batch(batch, cfg, simulator.fingerprint())
        nets.append(pfn.PFN(PFNModule(len(spec.inputs), 1, cfg), spec, "cpu"))

    # Known data, independent of how the simulator generates its masks.
    for i, name in enumerate(toy["NAMES"]):
        valid = batch.observed_mask[name][:3, 0, 0]
        valid[:] = i < np.array([0, 1, 6])
        batch.observed[name][:3, 0, 0] = np.where(valid, i + 2.0, np.nan)
    n, mean, variance = toy["reference"](batch[:3])
    np.testing.assert_array_equal(n, [0, 1, 6])
    np.testing.assert_allclose(mean, [0, 1, 27 / 7])
    np.testing.assert_allclose(variance, [1, 1 / 2, 1 / 7])

    # Untrained networks exercise scoring, not posterior calibration.
    rows = list(toy["compare"](*nets, tasks=32, draws=4))
    flat = {n: count for arm, n, count, *_ in rows if arm == "flat"}
    grouped = {n: count for arm, n, count, *_ in rows if arm == "grouped"}
    assert flat == grouped and sum(flat.values()) == 32
    assert all(np.isfinite(row[-2:]).all() for row in rows)
