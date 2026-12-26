"""Observation missingness never removes a target or enters normalization."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch
from conftest import TINY

import pymc_pfn as pfn
from pymc_pfn import scaling
from pymc_pfn.audit import audit
from pymc_pfn.evaluation import nuts_posterior, sample_grouped
from pymc_pfn.model import PFNModule
from pymc_pfn.predict import Spec, prepare


def simulate(rng, rows):
    return {"x": rng.normal(size=(rows, 2)), "y": rng.normal(size=2)}


def hide(obs, rng):
    assert set(obs) == {"x"}
    return {"x": np.broadcast_to([True, False], obs["x"].shape)}


def source(mask=None):
    return pfn.Simulator(
        simulate,
        observed=["x"],
        targets=["y"],
        sizes={"rows": [2, 4]},
        kinds={"x": "cell", "y": "entity"},
        observed_mask=mask,
    )


def test_source_masks_survive_mixed_padding_slice_and_snapshot(tmp_path):
    plain, masked = source(), source(hide)
    assert masked.fingerprint() != plain.fingerprint()
    batch = pfn.concat([plain.sample(4), masked.sample(4)])
    batch.save(tmp_path / "batch.npz")
    loaded = pfn.TaskBatch.load(tmp_path / "batch.npz")
    np.testing.assert_array_equal(loaded[:4].mask("x")[:, :, 1], batch.row_mask[:4])
    assert not loaded[4:].mask("x")[:, :, 1].any()
    assert loaded.mask("y").all()
    for bad, error in [
        ({"y": batch.entity_mask}, KeyError),
        ({"x": batch.observed["x"]}, TypeError),
        ({"x": batch.row_mask}, ValueError),
    ]:
        with pytest.raises(error):
            replace(batch, observed_mask=bad)


def test_masked_scale_reference_cannot_contaminate_other_entities():
    batch = source(hide).sample(5)
    units = {"x": "x", "y": "x"}
    spec = Spec.from_batch(batch, TINY, None, units)
    net = pfn.PFN(PFNModule(len(spec.inputs), 1, TINY), spec, "cpu")
    expected = sample_grouped(net, batch, draws=3, steps=2)["y"]
    batch.observed["x"][~batch.mask("x")] = np.nan
    scaled, factors = scaling.apply(batch, units, batch.kinds)
    for name in ["log_scale[x]", "center[x]"]:
        assert not scaled.mask(name)[:, 1].any()
        assert scaled.mask(name)[:, 0].all()
    assert (factors["y"][:, 1] == 1).all()
    assert torch.isfinite(prepare(batch, spec, "cpu")["observed"]).all()
    np.testing.assert_array_equal(
        sample_grouped(net, batch, draws=3, steps=2)["y"], expected
    )


def test_flat_v1_predictions_without_optional_fields(tmp_path):
    batch = source().sample(4, seed=7)
    spec = Spec.from_batch(batch, TINY, None)
    net = pfn.PFN(PFNModule(1, 1, TINY), spec, "cpu")
    expected = net.sample(batch, draws=4, steps=2)["y"]
    net.save(tmp_path)
    path = tmp_path / "spec.json"
    raw = json.loads(path.read_text())
    for key in ("units", "scale_inputs", "inputs"):
        raw.pop(key)
    raw["model"].pop("repeated", None)
    path.write_text(json.dumps(raw))
    legacy = pfn.PFN.load(tmp_path, "cpu")
    np.testing.assert_array_equal(expected, legacy.sample(batch, draws=4, steps=2)["y"])


def test_nuts_rejects_missing_data_inside_the_real_grid(prior):
    batch = prior.sample(1, seed=5)
    batch.observed_mask["x"] = np.ones_like(batch.observed["x"], dtype=bool)
    batch.observed_mask["x"][0, 0, 0] = False
    with pytest.raises(ValueError, match="per-observation missingness in 'x'"):
        nuts_posterior(prior, batch, 0)


def test_no_observations_warns_in_audit_but_cannot_define_normalization():
    empty = source(lambda obs, rng: {"x": np.zeros_like(obs["x"], dtype=bool)})
    report = audit(empty, n=8)
    assert report.ok and report.warnings
    with pytest.raises(ValueError, match="no active"):
        Spec.from_batch(empty.sample(8), TINY, None)
