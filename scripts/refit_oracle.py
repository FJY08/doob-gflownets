"""Refit the saved exact-response windows; not an OOD training experiment.

Numerical functions are preserved from the archived DICTIONARY-01 diagnostic.
Independent full-DAG oracle-window extraction is outside this entry point.
"""

from pathlib import Path
import argparse, json
import numpy as np
from scipy.special import expit, softmax
import cvxpy as cp

R = Path(__file__).resolve().parents[1]
B = np.arange(0, 48.01, 0.5)
FIT = np.arange(0, 97, 4)
MU = np.array([0.5, 1, 2, 3, 4, 6, 8, 12, 16, 20, 28, 40])
TAU = 0.5 + 0.25 * MU


def center(x):
    return x - x.mean(-1, keepdims=True)


def basis(tau):
    x = B[:, None]
    a = expit(-MU / tau)
    bb = (tau * (np.logaddexp(0, (x - MU) / tau) - np.logaddexp(0, -MU / tau)) - x * a) / (1 - a)
    return np.column_stack([B, bb, np.zeros(len(B))])


def value_grad(x, phi, ys, ixs):
    pc = phi - phi.mean(0)
    f = 0
    grad = np.zeros_like(x)
    for ix, y in zip(ixs, ys):
        r = center(pc @ x[ix].T) - (y - y.mean(0))
        w = 1 / (len(ys) * len(phi) * len(ix))
        f += w * (r * r).sum()
        np.add.at(grad, ix, 2 * w * center(r).T @ pc)
    return float(f), grad


def cert(x, phi, ys, ixs, mode):
    f, g = value_grad(x, phi, ys, ixs)
    gap = float((g * x).sum() - (g.min(1).sum() if mode == "simplex" else np.minimum(g, 0).sum()))
    guard = 1e-10 * (1 + f + max(abs(y).max() for y in ys) ** 2 + abs(g).max(1).sum())
    assert gap >= -guard
    gap = max(0, gap)
    return dict(
        upper=f,
        lower=max(0, f - gap - guard),
        gap=gap,
        guard=float(guard),
        certified=bool(gap <= 1e-6 + 1e-4 * f),
    )


def profile(x, phi, ys, ixs):
    bases = [(y[FIT] - center(phi[FIT] @ x[ix].T)).mean(0) for y, ix in zip(ys, ixs)]
    return [center(phi @ x[ix].T) + base for ix, base in zip(ixs, bases)]


def mse(pred, ys, ind):
    return float(np.mean([np.mean((p[ind] - y[ind]) ** 2) for p, y in zip(pred, ys)]))


def evaluate(pred, ys):
    return dict(
        fit_mse=mse(pred, ys, FIT),
        id_rmse=np.sqrt(mse(pred, ys, np.flatnonzero(B <= 12))),
        ood_rmse=np.sqrt(mse(pred, ys, np.flatnonzero(B > 12))),
        ood_local_tv=float(
            np.mean(
                [
                    np.mean(
                        0.5 * abs(softmax(p[B > 12], axis=1) - softmax(y[B > 12], axis=1)).sum(1)
                    )
                    for p, y in zip(pred, ys)
                ]
            )
        ),
    )


def solve(phi, ys, ixs, n, mode):
    x = cp.Variable((n, phi.shape[1]))
    pc = phi[FIT] - phi[FIT].mean(0)
    terms = []
    for ix, y in zip(ixs, ys):
        a = len(ix)
        cent = np.eye(a) - np.ones((a, a)) / a
        yc = y[FIT] - y[FIT].mean(0)
        terms.append(cp.sum_squares(pc @ x[ix, :].T @ cent - yc) / (len(ys) * len(FIT) * a))
    con = [x >= 0, cp.sum(x, axis=1) == 1] if mode == "simplex" else [x >= 0, x <= 1]
    prob = cp.Problem(cp.Minimize(sum(terms)), con)
    prob.solve(
        solver="OSQP", eps_abs=1e-8, eps_rel=1e-8, max_iter=200000, polishing=True, verbose=False
    )
    assert x.value is not None
    raw = x.value.copy()
    fixed = np.maximum(raw, 0)
    if mode == "simplex":
        fixed /= fixed.sum(1, keepdims=True)
    else:
        fixed = np.minimum(fixed, 1)
    repair = float(abs(raw - fixed).max())
    assert repair <= 1e-6
    c = cert(fixed, phi[FIT], [y[FIT] for y in ys], ixs, mode)
    c.update(solver_status=prob.status, iterations=int(prob.solver_stats.num_iters), repair=repair)
    return fixed, raw, c


def tiny():
    phi = basis(TAU)
    ixs = [np.array([0, 1, 2]), np.array([1, 2, 3])]
    rng = np.random.default_rng(97001)
    x = rng.dirichlet(np.ones(14), 4)
    ys = [center(phi @ x[ix].T) + np.array([0.1, -0.2, 0.1]) for ix in ixs]
    f, g = value_grad(x, phi[FIT], [y[FIT] for y in ys], ixs)
    assert f < 1e-25
    q = np.cumsum(x, 1)[:, :-1]
    ps = phi[:, :-1] - phi[:, 1:]
    assert max(abs(phi @ x.T - ps @ q.T).flat) < 1e-12
    z = rng.dirichlet(np.ones(14), 4)
    v = rng.normal(size=z.shape)
    eps = 1e-6
    fp = value_grad(z + eps * v, phi[FIT], [y[FIT] for y in ys], ixs)[0]
    fm = value_grad(z - eps * v, phi[FIT], [y[FIT] for y in ys], ixs)[0]
    gg = value_grad(z, phi[FIT], [y[FIT] for y in ys], ixs)[1]
    assert abs((fp - fm) / (2 * eps) - (gg * v).sum()) < 1e-6
    for p, mode in [(phi, "simplex"), (ps, "box")]:
        fit, raw, c = solve(p, ys, ixs, 4, mode)
        assert c["upper"] < 1e-7 and c["lower"] < 1e-9
    return "PASS"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--task", choices=["k4_equal", "k16_equal", "all"], default="all")
    a = p.parse_args()
    if a.output.exists():
        p.error("Choose a new output directory")
    a.output.mkdir(parents=True)
    root = R / "configs/hypergrid/oracle_windows"
    bank = json.loads((root / "probes.json").read_text())
    rows = []
    assert tiny() == "PASS"
    for task in bank if a.task == "all" else [a.task]:
        probes = bank[task]
        ixs = [np.array(i) for i in probes["indices"]]
        for kind, mode in [("C0", "simplex"), ("SF", "box"), ("WidthCap", "simplex")]:
            with np.load(root / f"{task}_{kind}.npz") as old:
                phi = old["phi"]
                ys = [old[f"target_{i}"] for i in range(len(ixs))]
                x, raw, certificate = solve(phi, ys, ixs, len(probes["children"]), mode)
                assert certificate["certified"]
                pred = profile(x, phi, ys, ixs)
            record = dict(task=task, kind=kind, **evaluate(pred, ys), **certificate)
            rows.append(record)
            np.savez_compressed(
                a.output / f"{task}_{kind}.npz",
                coefficients=x,
                raw=raw,
                phi=phi,
                **{f"target_{i}": v for i, v in enumerate(ys)},
                **{f"pred_{i}": v for i, v in enumerate(pred)},
            )
            print(json.dumps(record), flush=True)
    (a.output / "results.json").write_text(
        json.dumps(dict(status="PASS", cvxpy=cp.__version__, rows=rows), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
