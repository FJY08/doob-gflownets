import csv
import json
import pytest
import numpy as np
from analysis.aggregate import read, group, by_seed, hg_curves, mismatch
from analysis.diversity import diversity
from experiments.backend import read_spec
from experiments.integrity import complete_curve, read_metrics, validate_checkpoint, IDENTITY_FIELDS
from paper.tables.export import export, table
from scripts.reproduce import verify


def test_manifest_and_selection():
    assert len(verify()["figures"]) == 18
    scores = read("selection.csv")
    assert len(scores) == 702
    groups = group(scores, "suite", "family", "method")
    assert len(groups) == 45
    for (suite, family, method), rows in groups.items():
        cells = group(rows, "pb", "lr")
        values = {key: np.mean(by_seed(rs, "score")) for key, rs in cells.items()}
        winners = [k for k, rs in cells.items() if all(r["selected"] == "1" for r in rs)]
        assert len(winners) == 1 and values[winners[0]] <= min(values.values()) + 1e-12
        cfg = read_spec(suite)
        for row in cfg["confirmation"]:
            if row["family"] == family and row["method"] == method:
                assert (row["pb"], str(row["lr"])) == winners[0]


@pytest.mark.parametrize(
    "suite,endpoint,expected", [("hg24", 96, 0.0734882149355), ("hg1000", 2000, 0.20356628613148)]
)
def test_confirmation(suite, endpoint, expected):
    curves = list(hg_curves(suite))
    assert len(curves) == 10 * len(read_spec(suite)["paper_betas"])
    row = next(
        r for r in curves if r["method"] == "c0" and r["family"] == "k4" and r["beta"] == endpoint
    )
    assert row["mean_tv"] == pytest.approx(expected, abs=1e-10)


def test_tables_and_diagnostics():
    for n in range(3, 18):
        parts = list(table(n))
        assert parts and all(list(data) for _, data in parts)
    paired = read("slopes/paired.csv")
    assert len(paired) == 360 and sum(float(r["paired_tv_reduction"]) > 0 for r in paired) == 359
    gaps = list(mismatch())
    assert len(gaps) == 28 and all(x["delta_pp"] == 0 for x in gaps if x["method"] == "ppo")


def test_long_code_endpoints():
    rows = read("ecc/longer.csv")
    settings = {("c0", "1"), ("c0", "8"), ("ppo", ""), ("ga", "")}
    assert len(rows) == 24
    assert all(r["updates"] == "5000" and r["training_proposals"] == "160000" for r in rows)
    for length in ("192", "256"):
        runs = group([r for r in rows if r["length"] == length], "method", "ratio")
        assert set(runs) == settings
        for batch in runs.values():
            assert sorted(r["seed"] for r in batch) == ["97271", "97272", "97273"]

    longer = list(dict(table(13))["_longer"])
    assert len(longer) == 8
    c8 = next(r for r in longer if r["length"] == "192" and r["ratio"] == "8")
    assert c8["mean_valid_calibration_bler_mean"] == pytest.approx(0.084070245425)
    assert c8["degree_entropy_bits_mean"] == pytest.approx(4.30156038657)
    assert c8["valid_mean"] == 64


def test_table_14_export(tmp_path):
    # Printed mean and sample SD for proposal BLER, selected test BLER and entropy.
    expected = [
        ("192", "c0", "1", 0.0854, 0.0001, 0.0777, 0.0014, 4.46, 0.21),
        ("192", "c0", "8", 0.0841, 0.0013, 0.0751, 0.0020, 4.30, 0.13),
        ("192", "ppo", "", 0.0696, 0.0076, 0.0650, 0.0071, 2.18, 1.76),
        ("192", "ga", "", 0.0698, 0.0007, 0.0647, 0.0004, 2.59, 0.07),
        ("256", "c0", "1", 0.0702, 0.0008, 0.0630, 0.0011, 3.92, 0.26),
        ("256", "c0", "8", 0.0695, 0.0007, 0.0629, 0.0006, 3.66, 0.16),
        ("256", "ppo", "", 0.0576, 0.0053, 0.0535, 0.0014, 1.18, 2.05),
        ("256", "ga", "", 0.0574, 0.0006, 0.0516, 0.0017, 1.57, 0.35),
    ]
    export(14, tmp_path)
    with (tmp_path / "table_14.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(expected)
    metrics = ("mean_valid_calibration_bler", "selected_test_bler", "degree_entropy_bits")
    for row, reference, overview in zip(rows, expected, dict(table(13))["_longer"], strict=True):
        assert row["updates"] == "5000"
        assert (row["length"], row["method"], row["ratio"]) == reference[:3]
        # The CSV keeps full precision. Round only for comparison with the paper.
        assert row == {key: str(overview[key]) for key in row}
        printed = [
            round(float(row[f"{metric}_{stat}"]), digits)
            for metric, digits in zip(metrics, (4, 4, 2))
            for stat in ("mean", "sd")
        ]
        assert printed == list(reference[3:])


def test_diversity():
    rng = np.random.default_rng(7)
    batch = rng.integers(0, 2, (8, 8, 16))
    assert diversity(batch) == pytest.approx(diversity(batch[:, :, ::-1]))
    collapsed = diversity(batch[[1] * 8])
    assert collapsed == pytest.approx(dict(degree_entropy=0.0, wl_vendi_h2=1.0))


def test_bad_records(tmp_path):
    row = dict(beta=0, full_terminal_tv=0.1)
    with pytest.raises(ValueError, match="incomplete"):
        complete_curve([row], [0.0, 96.0], "test")
    with pytest.raises(ValueError, match="duplicate"):
        complete_curve([row, row], [0.0, 96.0], "test")
    file = tmp_path / "metrics.json"
    file.write_text(json.dumps([row]))
    with pytest.raises(ValueError, match="SHA-256"):
        read_metrics(file, [0.0], "incorrect")
    identity = {k: None for k in IDENTITY_FIELDS}
    payload = dict(
        model={}, meta=dict(step=12, config=dict(identity, task="other", mode="training"))
    )
    with pytest.raises(ValueError, match="task mismatch"):
        validate_checkpoint(payload, dict(identity, task="expected"), spec=dict(steps=15000))
