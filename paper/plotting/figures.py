"""Rebuild the paper panels with Matplotlib, without model checkpoints."""

from statistics import mean, stdev
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from analysis.aggregate import by_seed, group, read, hg_curves, mismatch
from experiments.backend import ROOT

NAMES = {
    "c0": "Convex Doob",
    "p0": "Flexible Doob",
    "layer": "Layer",
    "logit": "Logit",
    "hybrid": "Layer + Logit",
    "ppo": "PPO",
    "evolution": "GA",
    "peg": "PEG (matched)",
    "UF": "Unconstrained",
    "SF": "Bounded slope",
    "CM": "Convex monotone",
    "target": "Target",
}
METHODS = list(NAMES)[:5]
COL = dict(
    zip(
        NAMES,
        [
            "#0072B2",
            "#D55E00",
            "#009E73",
            "#CC79A7",
            "#555555",
            "#986D20",
            "#81539D",
            "#111111",
            "#888888",
            "#8050C0",
            "#009E73",
            "#111111",
        ],
    )
)
STYLE = dict(zip(NAMES, ["-", "-", "--", ":", "-.", "--", "-.", ":", "--", ":", "-.", "-"]))
BETA = r"Inverse temperature $\beta$"
RATIO = r"Inverse-temperature ratio $\beta/\beta_{\rm train}$"
PEAKS = ["Four peaks", "Sixteen peaks"]
FAMILIES = ["k4", "k16"]
TEMP = [0, 8, 24, 48]
TC = ["#DB9500", "#168BCE", "#009E73", "#945EC0"]


def plotline(ax, x, y, m, sd=None, dots=False):
    y = np.array(y)
    ax.plot(
        x,
        y,
        STYLE[m],
        lw=1.7 if m in ("c0", "p0") else 1.1,
        c=COL[m],
        marker="o" if dots else None,
        ms=3,
        label=NAMES[m],
    )
    if sd is not None:
        ax.fill_between(x, y - sd, y + sd, color=COL[m], alpha=0.105, lw=0)


def legend(fig, methods, ncol=5):
    fig.legend(
        handles=[
            Line2D([], [], color=COL[m], ls=STYLE[m], lw=1.7, label=NAMES[m]) for m in methods
        ],
        loc="upper center",
        ncol=ncol,
        frameon=False,
        columnspacing=1.1,
        handlelength=1.9,
    )


def series(rows, x, y):
    data = group(rows, x)
    keys = sorted(data, key=lambda k: float(k[0]))
    vals = [[float(r[y]) for r in data[k]] for k in keys]
    return (
        np.array([float(k[0]) for k in keys]),
        np.array([mean(v) for v in vals]),
        np.array([stdev(v) for v in vals]),
    )


def grid(r, c, size, **kw):
    fig, axes = plt.subplots(r, c, figsize=size, squeeze=False, **kw)
    fig.subplots_adjust(top=0.82 if r == 1 else 0.88, wspace=0.27, hspace=0.45)
    return fig, axes


def main_result(wide, runs):
    f, a = grid(1, 2, (8.1, 2.95), sharey=True)
    data = list(hg_curves("hg1000" if wide else "hg24", runs))
    limit = 2000 if wide else 96
    ticks = [0, 24, 100, 1000, 2000] if wide else [0, 24, 48, 72, 96]
    for i, ax in enumerate(a[0]):
        boundary = 1000 if wide else 24
        ax.axvspan(0, boundary, color="#eef2f6", zorder=-2)
        ax.axvline(boundary, color=".55", lw=0.7, ls=":")
        for m in METHODS:
            rows = [
                r
                for r in data
                if r["family"] == FAMILIES[i] and r["method"] == m and r["beta"] <= limit
            ]
            plotline(
                ax,
                [r["beta"] for r in rows],
                [r["mean_tv"] for r in rows],
                m,
                np.array([r["map_sd"] for r in rows]),
            )
        if wide:
            ax.set_xscale("symlog", linthresh=24)
        ax.set(
            xticks=ticks,
            xticklabels=ticks,
            xlim=(0, limit),
            ylim=(0, 1),
            xlabel=BETA,
            title=PEAKS[i],
        )
    a[0, 0].set_ylabel("Exact terminal TV")
    legend(f, METHODS)
    return f


def coverage():
    rows = read("coverage.csv")
    f, a = grid(1, 2, (8.3, 3), sharey=True)
    variants = ["c0", "p0", "UF", "CM", "SF"]
    for j, ax in enumerate(a[0]):
        for m in variants:
            x, y, s = series(
                [
                    r
                    for r in rows
                    if r["task"] == FAMILIES[j] + "_equal" and r["method"] == m.upper()
                ],
                "B",
                "tv",
            )
            plotline(ax, x, y, m, s, True)
        ax.set(
            title=PEAKS[j],
            ylim=(0, 1.02),
            xticks=[2, 6, 12, 18, 24],
            xlabel=r"Training upper bound $B$",
        )
    a[0, 0].set_ylabel("Mean OOD terminal TV")
    legend(f, variants)
    return f


def selection():
    f, a = grid(3, 3, (10, 6.9))
    data = read("selection.csv")
    settings = (
        [(b, fam) for fam in FAMILIES for b in ("hg6", "hg12", "hg24")]
        + [("hg1000", fam) for fam in FAMILIES]
        + [("tfbind8", "tfbind8")]
    )
    choices = ["fixed", "state_only", "temperature_conditioned"]
    for ax, (suite, fam) in zip(a.flat, settings):
        cell = [r for r in data if r["suite"] == suite and r["family"] == fam]
        for (m, pb, lr), rs in group(cell, "method", "pb", "lr").items():
            x = (
                METHODS.index(m)
                + (choices.index(pb) - 1) * 0.20
                + (-0.045 if lr == "0.001" else 0.045)
            )
            y = by_seed(rs, "score")
            ax.errorbar(
                x,
                mean(y),
                yerr=stdev(y),
                fmt="os^"[choices.index(pb)],
                ms=4,
                mfc=COL[m] if lr == "0.001" else "white",
                color=COL[m],
                lw=0.8,
            )
            if rs[0]["selected"] == "1":
                ax.scatter(
                    x,
                    mean(y),
                    marker="*",
                    s=68,
                    facecolor="#edb526",
                    edgecolor="k",
                    lw=0.4,
                    zorder=5,
                )
        ax.set(
            xticks=range(5),
            xticklabels=["Convex", "Flexible", "Layer", "Logit", "L + L"],
            title="TF-Bind-8, B = 48" if fam == "tfbind8" else f"{fam[1:]} peaks, B = {suite[2:]}",
        )
        ax.tick_params(labelsize=8)
        ax.set_ylim(bottom=0)
    f.supylabel("ID selection TV", x=0.055)
    f.legend(
        handles=[
            Line2D([], [], marker=m, color="k", ls="none", label=l, ms=5)
            for m, l in zip("os^*", ["Fixed", "State only", "Conditional", "Selected"])
        ],
        loc="upper center",
        frameon=False,
        ncol=4,
    )
    f.text(0.5, 0.935, r"Filled: learning rate $10^{-3}$     Open: $3\times10^{-4}$", ha="center")
    return f


def maps():
    f, a = grid(2, 5, (9.5, 4.35))
    for i, fam in enumerate(FAMILIES):
        for j, tag in enumerate(["equal", "test1", "test2", "test3", "test4"]):
            x = np.load(ROOT / f"configs/hypergrid/maps/{fam}_{tag}.npy")
            image = a[i, j].imshow(
                x.reshape((16,) * 4).transpose(3, 1, 2, 0).reshape(256, 256),
                origin="lower",
                vmin=0,
                vmax=1,
                cmap="viridis",
                interpolation="nearest",
            )
            a[i, j].set(
                xticks=[], yticks=[], title="Development" if j == 0 else f"Confirmation {j}"
            )
        a[i, 0].set_ylabel(PEAKS[i])
    f.colorbar(image, ax=list(a.flat), fraction=0.02, label="Utility")
    return f


def time_budget():
    rows = read("time.csv")
    f, a = grid(2, 2, (7.6, 4.9), sharex=True, sharey=True)
    for (i, j), ax in np.ndenumerate(a):
        for m in METHODS:
            x, y, s = series(
                [r for r in rows if r["task"] == FAMILIES[i] + "_test1" and r["method"] == m],
                "point",
                ["id_mean_tv", "ood_mean_tv"][j],
            )
            x = x * 36
            plotline(ax, x, y, m, s)
        ax.set(xticks=[0, 90, 180, 270, 360], ylim=(0, 1))
        if i == 0:
            ax.set_title(["ID  [0, 24]", "OOD  (24, 96]"][j])
        if j == 0:
            ax.set_ylabel(PEAKS[i] + "\nMean exact TV")
    f.supxlabel("Cumulative training time on RTX 5080 (s)", y=-0.005)
    legend(f, METHODS)
    return f


def histograms(number):
    tf = number == 15
    pb = number == 11
    key = "pb" if pb else "method"
    values = read(
        "tfbind8/histograms_per_seed.csv"
        if tf
        else "hg8d/three_pb_histograms.csv"
        if pb
        else "hg8d/histogram_per_seed.csv"
    )
    target = read("tfbind8/target_histograms.csv" if tf else "hg8d/target_histogram.csv")
    stats = read("tfbind8/per_seed_metrics.csv" if tf else "hg8d/reward_per_seed.csv")
    samples = read("hg8d/three_pb_results.csv") if pb else stats
    methods = ["fixed", "state_only", "conditional"] if pb else METHODS
    titles = {"fixed": "Fixed", "state_only": "State only", "conditional": "Conditional"}
    betas = [48, 96, 384] if tf else TEMP
    f, a = grid(1, 4, (9, 2.6), sharey=True) if pb else grid(2, 3, (8, 4.7), sharey=True)
    if pb:
        f.subplots_adjust(top=0.72)
    for ax, m in zip(a.flat, ["target"] + methods):
        for b, color in zip(betas, TC):
            rows = [
                r
                for r in (target if m == "target" else values)
                if float(r["beta"]) == b and (m == "target" or r[key] == m)
            ]
            n = 80 if tf else 50
            probs = np.array([float(r["probability"]) for r in rows]).reshape(-1, n).mean(0)
            assert np.isclose(probs.sum(), 1)
            edges = np.linspace(0, 1, n + 1)
            ax.stairs(n * probs, edges, color=color, lw=1.2)
            if m == "target":
                mu = mean(
                    float(r["target_mean_raw_reward" if tf else "target_mean"])
                    for r in stats
                    if float(r["beta"]) == b
                )
            else:
                mu = mean(
                    float(r["mean_raw_reward" if tf else "mean_reward"])
                    for r in samples
                    if float(r["beta"]) == b and r[key] == m
                )
            ax.axvline(mu, color=color, lw=0.6, ls="--")
        if tf and m != "target":
            target_probs = np.array(
                [float(r["probability"]) for r in target if float(r["beta"]) == 384]
            )
            ax.stairs(n * target_probs, edges, color="black", lw=0.75)
            ax.axvline(
                mean(float(r["target_mean_raw_reward"]) for r in stats if float(r["beta"]) == 384),
                color="black",
                ls=":",
                lw=0.8,
            )
        ax.set(xlim=(0.5 if tf else 0, 1), ylim=(0, None), title=titles.get(m, NAMES.get(m)))
    for ax in a[:, 0]:
        ax.set_ylabel("Density")
    f.supxlabel("Raw reward" if tf else "Reward score U", y=-0.04)
    f.legend(
        handles=[Line2D([], [], color=c, label=f"β = {b}") for b, c in zip(betas, TC)],
        loc="upper center",
        ncol=len(betas),
        frameon=False,
    )
    return f


def geometry():
    f, a = grid(1, 2, (7.8, 3.1))
    ax = a[0, 0]
    beta = np.linspace(0, 12, 241)
    x = 0.2 * beta
    y = np.logaddexp(0, 0.8 * beta) - np.log(2) - 0.5 * beta
    ax.plot(x, y, c="k", label="Exact target")
    ax.plot(x, -0.1 * beta, c=COL["logit"], ls=":", label="Fixed ray (illustrative)")
    ax.set(xlabel="log[P(A)/P(C)]", ylabel="log[P(B)/P(C)]", title="Toy log-odds")
    ax.legend(frameon=False)
    ax = a[0, 1]
    rows = read("hg8d/reward_per_seed.csv")
    for m in ["target", "logit", "c0"]:
        x, y, s = series(
            [r for r in rows if r["method"] == ("c0" if m == "target" else m)],
            "beta",
            "target_mean" if m == "target" else "mean_reward",
        )
        plotline(ax, x, y, m, s, True)
    ax.axvspan(0, 24, color="#eef2f6", zorder=-2)
    ax.set(xlabel=BETA, ylabel="Mean terminal reward", title="Observed response in 8D", xticks=TEMP)
    ax.legend(frameon=False)
    return f


def kscan():
    f, a = grid(2, 3, (8.2, 4.15), sharex=True, sharey=True)
    rows = read("basis/k_sweep.csv")
    for (i, j), ax in np.ndenumerate(a):
        reg = ["ID", "near_OOD", "far_OOD"][j]
        x, y, s = series(
            [r for r in rows if r["map"] == FAMILIES[i] + "_equal" and r["region"] == reg],
            "K",
            "mean_tv",
        )
        plotline(ax, x, y, "c0", s, True)
        ax.set(xticks=[1, 4, 8, 12, 16, 20, 24], ylim=(0, 0.45))
        if i == 0:
            ax.set_title(["ID  [0, 24]", "Near OOD  (24, 48]", "Far OOD  (48, 96]"][j])
        if j == 0:
            ax.set_ylabel(PEAKS[i] + "\nMean exact TV")
    f.supxlabel("Number of basis functions K", y=-0.02)
    return f


def tfbind():
    f, a = grid(1, 2, (7.5, 3.1))
    f.subplots_adjust(top=0.74)
    rows = read("tfbind8/per_seed_metrics.csv")
    for ax, metric in zip(a[0], ["terminal_tv", "mean_raw_reward"]):
        ax.axvspan(-0.15, 0.32, color="#eef2f6")
        for m in METHODS + (["target"] if metric != "terminal_tv" else []):
            x, y, s = series(
                [
                    r
                    for r in rows
                    if r["method"] == ("c0" if m == "target" else m)
                    and float(r["beta"]) in (48, 96, 384)
                ],
                "beta",
                "target_mean_raw_reward" if m == "target" else metric,
            )
            ax.errorbar(range(3), y, yerr=s, c=COL[m], ls=STYLE[m], marker="o", ms=3, capsize=3)
        ax.set(
            xticks=range(3),
            xticklabels=["48\nID boundary", "96\nOOD", "384\nOOD"],
            ylabel="Exact terminal TV" if metric == "terminal_tv" else "Mean raw reward",
        )
    legend(f, METHODS + ["target"], 3)
    return f


def ecc(number):
    count = {4: 4, 16: 1, 17: 3, 18: 2}[number]
    f, a = grid(1, count, ({4: 13, 16: 5.5, 17: 9.5, 18: 7.5}[number], 3.4))
    axes = a[0]
    f.subplots_adjust(top=0.74, wspace=0.36)
    ticks = ["0", ".25", ".5", "1", "2", "4", "8"]
    if number == 17:
        for n, ax in zip([12, 16, 24], axes):
            x, y, s = series(
                [r for r in read("ecc/rates.csv") if int(r["nb"]) == n],
                "ratio",
                "selected_test_bler",
            )
            ax.axvspan(-0.15, 3, color="#eef2f6", zorder=-2)
            plotline(ax, range(7), y, "c0", s, True)
            ax.set(
                title=f"Rate { {12: '1/3', 16: '1/2', 24: '2/3'}[n] }   (n = {4 * n})",
                xticks=range(7),
                xticklabels=ticks,
            )
        axes[0].set_ylabel("Selected-code test BLER")
        f.supxlabel(RATIO, y=-0.045)
        return f
    panels = {
        4: [
            ("quality", "test_bler", "Selected-code BLER"),
            ("diversity", "degree_entropy", "Degree entropy (bits)"),
            ("diversity", "wl_vendi_h2", "WL Vendi score"),
        ],
        16: [("validity", "valid_fraction", "Valid-code fraction")],
        18: [
            ("awgn", "new_score", "BLER or failure score"),
            ("awgn", "new_score", "Selected-code BLER"),
        ],
    }
    for j, (file, metric, label) in enumerate(panels[number]):
        ax = axes[j]
        ax.axvspan(-0.15, 3, color="#eef2f6", zorder=-2)
        ax.axvline(3, color=".65", ls=":", lw=0.65)
        grouped = group(read(f"ecc/{file}.csv"), "method", "ratio")
        for m in list(NAMES)[:8]:
            pts = [
                (
                    ratio,
                    by_seed(rows, metric, repeats=4 if file in ("validity", "diversity") else 1),
                )
                for (method, ratio), rows in grouped.items()
                if method == m
            ]
            if not pts:
                continue
            if len(pts) == 1:
                v = pts[0][1]
                ax.axhline(mean(v), ls=STYLE[m], c=COL[m], lw=1.1)
                if number == 4 and j > 0:
                    ax.axhspan(
                        mean(v) - stdev(v), mean(v) + stdev(v), color=COL[m], alpha=0.07, lw=0
                    )
            else:
                vals = [r[1] for r in sorted(pts, key=lambda r: float(r[0]))]
                y = np.array([mean(v) for v in vals])
                s = np.array([stdev(v) for v in vals])
                if (number == 4 and j == 0) or number == 18:
                    s[y > (0.15 if number == 4 else 0.026)] = np.nan
                plotline(ax, range(7), y, m, s, True)
                if number == 4 and j == 0:
                    for index in np.flatnonzero(y > 0.151):
                        ax.plot(
                            index + (-0.07 if m == "logit" else 0.07),
                            0.149,
                            marker="^",
                            color=COL[m],
                            ms=4,
                        )
        ax.set(xticks=range(7), xticklabels=ticks, xlim=(-0.15, 6.15), ylabel=label)
    if number == 4:
        axes[0].set_ylim(0.103, 0.151)
        axes[0].text(0.04, 0.89, "▲  Off scale", transform=axes[0].transAxes, fontsize=8)
        for ax, title in zip(
            axes, ["Code quality", "Degree diversity", "Local connectivity", "Channel mismatch"]
        ):
            ax.set_title(title)
        ax = axes[3]
        rows = list(mismatch())
        for (m, r), vals in group(rows, "method", "ratio").items():
            vals.sort(key=lambda v: v["mode"])
            if m == "ppo":
                ax.axhline(0, c=COL[m], ls="--")
                continue
            x = [v["mode"] for v in vals]
            y = np.array([v["delta_pp"] for v in vals])
            s = np.array([v["sd"] for v in vals])
            ax.plot(
                x,
                y,
                c=COL[m],
                ls="--" if r == "1" else STYLE[m],
                marker="o" if r else None,
                ms=3,
                label="Convex " + r + "×" if r else "GA",
            )
            ax.fill_between(x, y - s, y + s, color=COL[m], alpha=0.08, lw=0)
        ax.set(
            xlabel=r"Mismatch strength $\lambda$",
            xticks=[0, 0.3, 0.6, 0.9],
            ylabel="BLER minus PPO (pp)",
        )
        ax.legend(frameon=False, loc="lower left", fontsize=8)
        axes[1].set_xlabel(RATIO)
    if number == 18:
        axes[0].set_yscale("log")
        axes[0].set_title("Full range")
        axes[1].set(title="Quality zoom", ylim=(0.012, 0.026))
        axes[1].text(0.03, 0.93, "PPO off scale", transform=axes[1].transAxes, fontsize=8)
    if number != 4:
        f.supxlabel(RATIO, y=-0.045)
    legend(f, list(NAMES)[: 7 if number == 18 else 8], 4)
    return f


def render(number, folder, runs=None):
    if number in (5, 12):
        # These are standalone TikZ diagrams, not statistical plots.
        from shutil import copyfile

        name = {5: "anchor_propagation", 12: "basis_positioning"}[number]
        copyfile(ROOT / f"paper/plotting/tikz/{name}.pdf", folder / f"figure_{number:02}.pdf")
        return
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral"],
            "mathtext.fontset": "stix",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )
    if number in (1, 2):
        fig = main_result(number == 2, runs)
    elif number in (4, 16, 17, 18):
        fig = ecc(number)
    elif number in (9, 11, 15):
        fig = histograms(number)
    else:
        fig = {
            3: coverage,
            6: selection,
            7: maps,
            8: time_budget,
            10: geometry,
            13: kscan,
            14: tfbind,
        }[number]()
    for ext in ("pdf", "png"):
        fig.savefig(
            folder / f"figure_{number:02}.{ext}", dpi=180, bbox_inches="tight", pad_inches=0.08
        )
    plt.close(fig)
