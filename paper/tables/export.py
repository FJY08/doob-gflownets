"""Machine-readable inputs to the quantitative tables. Values are unrounded."""

import csv
import json
from statistics import mean, stdev
from analysis.aggregate import group, read, by_seed, mismatch
from experiments.backend import ROOT


def summarize(rows, keys, metrics, repeats=1):
    keys = keys.split()
    for ids, batch in group(rows, *keys).items():
        result = dict(zip(keys, ids))
        for m in metrics.split():
            values = by_seed(batch, m, repeats=repeats)
            result[m + "_mean"] = mean(values)
            result[m + "_sd"] = stdev(values)
        yield result


def table(number):
    if number == 3:
        yield (
            "",
            summarize(
                [r for r in read("selection.csv") if r["selected"] == "1"],
                "suite family method pb lr recipe",
                "score",
            ),
        )
    if number == 4:
        maps = json.loads((ROOT / "configs/hypergrid/maps.json").read_text())
        yield "", [dict(v, centers_integer=json.dumps(v["centers_integer"])) for v in maps.values()]
    if number == 5:
        yield (
            "",
            summarize(
                [r for r in read("hg8d/reward_per_seed.csv") if float(r["beta"]) == 48],
                "method",
                "mean_reward target_mean binned_reward_TV",
            ),
        )
    if number == 6:
        yield (
            "",
            summarize(
                [r for r in read("hg8d/three_pb_results.csv") if float(r["beta"]) in (0, 48)],
                "pb beta",
                "mean_reward binned_reward_TV",
            ),
        )
    if number == 7:
        yield "", read("oracle/mse_ladder.csv")
    if number == 8:
        yield "", read("oracle/oracle_bounds.csv")
    if number == 9:
        yield (
            "",
            summarize(
                [r for r in read("basis/sensitivity.csv") if r["region"] == "far_OOD"],
                "map variant",
                "mean_tv",
            ),
        )
    if number == 10:
        yield "", read("slopes/intervention_means.csv")
    if number == 11:
        yield (
            "",
            summarize(
                read("slopes/per_bound.csv"),
                "map B method",
                "slope_beta96_target24 tv_far48_5_to_96",
            ),
        )
    if number == 12:
        yield (
            "",
            summarize(
                [
                    r
                    for r in read("tfbind8/per_seed_metrics.csv")
                    if float(r["beta"]) in (48, 96, 384)
                ],
                "method beta",
                "terminal_tv mean_raw_reward target_mean_raw_reward entropy target_entropy",
            ),
        )
    if number == 13:
        for name, metric, repeats in [
            ("quality", "test_bler", 1),
            ("diversity", "degree_entropy wl_vendi_h2", 4),
            ("validity", "valid_fraction", 4),
            ("awgn", "new_score", 1),
        ]:
            yield "_" + name, summarize(read(f"ecc/{name}.csv"), "method ratio", metric, repeats)
        yield (
            "_rates",
            summarize(read("ecc/rates.csv"), "nb rate ratio", "selected_test_bler valid_fraction"),
        )
        yield "_matched", read("ecc/quality_band.csv")
        yield "_mismatch", mismatch()
        yield (
            "_longer",
            summarize(
                read("ecc/longer.csv"),
                "length updates method ratio",
                "selected_test_bler mean_valid_calibration_bler degree_entropy_bits valid",
            ),
        )
    if number == 14:
        yield (
            "",
            summarize(
                [
                    r
                    for r in read("ecc/longer.csv")
                    if r["length"] == "256" and (r["method"] != "c0" or r["ratio"] == "8")
                ],
                "length updates method ratio",
                "selected_test_bler",
            ),
        )
    if number == 15:
        yield "", read("ecc/noise.csv")
    if number == 16:
        rows = [
            dict(r, wall_hours=float(r["recorded_run_wall_seconds"]) / 3600)
            for r in read("ecc/timing.csv")
        ]
        yield (
            "",
            summarize(
                rows,
                "method",
                "training_requests training_valid_requests training_mc_frames wall_hours",
            ),
        )
    if number == 17:

        def paired():
            for key, rr in group(read("doob_pb.csv"), "B", "family", "method", "beta").items():
                if len(group(rr, "task")) != 4 or any(
                    len(group(m, "seed")) != 5 or len(m) != 5 for m in group(rr, "task").values()
                ):
                    raise ValueError("Expected five paired seeds per confirmation map")
                yield dict(
                    zip(["B", "family", "method", "beta"], key),
                    **{k: mean(float(r[k]) for r in rr) for k in ("conditioned", "independent")},
                )

        yield "", paired()


def export(number, folder):
    for suffix, rows in table(number):
        rows = list(rows)
        path = folder / f"table_{number:02}{suffix}.csv"
        if not rows:
            raise ValueError(f"No rows for {path.name}")
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
