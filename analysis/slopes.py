"""Exact potential derivatives and controlled extrapolation interventions on CPU."""

import numpy as np
import torch
from scipy.special import expit, logsumexp, softmax
from doob_gfn.finite.evaluation import target_law, ordered_push


class ExactDP:
    """Fixed uniform-backward-policy log flow, first derivative, and curvature.

    Terminal boundary: L=beta*U, dL/dbeta=U, d²L/dbeta²=0.
    Parent derivative is the exact conditional mean of child derivatives;
    parent curvature follows the law of total variance.
    """

    def __init__(self, graph):
        self.graph = graph
        self.layers = [
            np.flatnonzero(graph.dag.rank[: graph.n] == depth)
            for depth in np.unique(graph.dag.rank[: graph.n])
        ]
        incoming = graph.dag.backward_mask.sum(-1)
        self.logpb = -np.log(np.maximum(incoming[graph.children], 1))
        self.cache = {}
        self.limiting_slope = np.zeros(graph.dag.m, dtype=np.float64)
        self.limiting_slope[graph.n :] = graph.utility
        for ids in self.layers[::-1]:
            self.limiting_slope[ids] = np.max(
                np.where(graph.mask[ids], self.limiting_slope[graph.children[ids]], -np.inf), axis=1
            )

    def evaluate(self, beta, *, cache=True):
        beta = float(beta)
        if not np.isfinite(beta) or beta < 0:
            raise ValueError("Evaluation beta must be finite and nonnegative")
        if beta in self.cache:
            return self.cache[beta]
        graph = self.graph
        field = np.full(graph.dag.m, -np.inf, dtype=np.float64)
        field[graph.n :] = beta * graph.utility
        slope = np.zeros(graph.dag.m, dtype=np.float64)
        slope[graph.n :] = graph.utility
        curvature = np.zeros(graph.dag.m, dtype=np.float64)
        for ids in self.layers[::-1]:
            children = graph.children[ids]
            raw = np.where(graph.mask[ids], field[children] + self.logpb[ids], -np.inf)
            field[ids] = logsumexp(raw, axis=1)
            probability = np.exp(raw - field[ids, None])
            slope[ids] = (probability * slope[children]).sum(1)
            curvature[ids] = (
                probability * (curvature[children] + (slope[children] - slope[ids, None]) ** 2)
            ).sum(1)
        root_gap = abs(field[graph.root] - logsumexp(beta * graph.utility))
        if root_gap > 1e-9:
            raise AssertionError(f"Exact root log partition mismatch: {root_gap}")
        probabilities = np.exp(
            np.where(
                graph.mask, field[graph.children] + self.logpb - field[: graph.n, None], -np.inf
            )
        )
        visitation = np.zeros(graph.dag.m, dtype=np.float64)
        visitation[graph.root] = 1.0
        for ids in self.layers:
            for action in range(graph.actions):
                legal = graph.mask[ids, action]
                np.add.at(
                    visitation,
                    graph.children[ids[legal], action],
                    visitation[ids[legal]] * probabilities[ids[legal], action],
                )
        target = target_law(graph, beta)
        target_tv = float(0.5 * np.abs(visitation[graph.n :] - target).sum())
        if target_tv > 1e-10 or np.max(np.abs(probabilities.sum(1) - 1)) > 1e-10:
            raise AssertionError(f"Exact DP target/flow validation failed: {target_tv}")
        result = dict(
            beta=beta,
            field=field,
            slope=slope,
            curvature=curvature,
            probabilities=probabilities,
            visitation=visitation,
            terminal_law=target,
            exact_target_tv=target_tv,
            root_log_partition_error=root_gap,
        )
        if cache:
            self.cache[beta] = result
        return result

    def weights(self, beta=24.0, *, action_weighting="target", parent_weighting="target"):
        result = self.evaluate(beta)
        if action_weighting not in ("target", "uniform") or parent_weighting not in (
            "target",
            "uniform",
        ):
            raise ValueError("Weighting must be target or uniform")
        parents = (
            result["visitation"][: self.graph.n]
            if parent_weighting == "target"
            else np.ones(self.graph.n, dtype=np.float64)
        )
        actions = (
            result["probabilities"]
            if action_weighting == "target"
            else self.graph.mask / self.graph.mask.sum(1, keepdims=True)
        )
        return dict(
            reference_beta=float(beta),
            parent=parents / parents.sum(),
            action=actions,
            terminal=result["terminal_law"],
            action_weighting=action_weighting,
            parent_weighting=parent_weighting,
        )


class CachedPotential:
    """Shared-child-field architectures only: C0, P0, SF, UF, CM.

    C0/SF/UF/CM finite slopes use the derivative of their actual basis.
    P0 uses the JVP of the entire field, including the finite-beta residual.
    Its sigmoid(q_raw) is exposed only as the limiting slope.
    """

    def __init__(self, model, method, chunk_size=4096):
        self.model, self.policy = model, model.policy
        self.graph = self.policy.grid
        self.method = method.upper()
        self.chunk_size = int(chunk_size)
        if self.method not in ("C0", "P0", "SF", "UF", "CM"):
            raise ValueError(
                "A shared child potential is required; direct logit/layer models are excluded"
            )
        if self.graph.device.type != "cpu" or any(
            p.device.type != "cpu" for p in model.parameters()
        ):
            raise ValueError("This diagnostic is CPU-only")
        model.eval()
        self.cache = {}
        with torch.no_grad():
            self.h = torch.cat(
                [
                    self.policy.encoder(self.graph.ft[i : i + self.chunk_size])
                    for i in range(0, self.graph.dag.m, self.chunk_size)
                ]
            ).detach()
            self.base_logits = (
                torch.cat(
                    [
                        self.policy.base(self.h[i : min(i + self.chunk_size, self.graph.n)])
                        for i in range(0, self.graph.n, self.chunk_size)
                    ]
                )
                .double()
                .numpy()
            )
            if self.method == "P0":
                self.coefficients = None
                self.limiting_slope = (
                    torch.sigmoid(self.policy.q_raw(self.h)).flatten().double().numpy()
                )
            else:
                transform = self.policy.coefficients
                self.coefficients = torch.cat(
                    [
                        transform(self.policy.eta(self.h[i : i + self.chunk_size]))
                        for i in range(0, self.graph.dag.m, self.chunk_size)
                    ]
                ).detach()
                self.limiting_slope = self.coefficients[:, :-1].double().numpy().sum(1)

    def basis_derivative(self, beta):
        if self.coefficients is None:
            raise ValueError("P0 has no fixed finite basis derivative")
        mu = self.policy.mu.detach().double().numpy()
        tau = 0.5 + 0.25 * mu
        baseline = expit(-mu / tau)
        return np.r_[1.0, (expit((float(beta) - mu) / tau) - baseline) / (1.0 - baseline), 0.0]

    def jvp(self, beta, ids=None):
        ids = np.arange(self.graph.dag.m) if ids is None else np.asarray(ids, dtype=int)
        values, slopes = [], []
        for start in range(0, len(ids), self.chunk_size):
            h = self.h[ids[start : start + self.chunk_size]].detach()
            b = torch.tensor([float(beta)], dtype=h.dtype)
            with torch.enable_grad():
                value, derivative = torch.autograd.functional.jvp(
                    lambda x: self.policy.field_from_h(h, x).reshape(-1),
                    b,
                    torch.ones_like(b),
                    create_graph=False,
                    strict=True,
                )
            values.append(value.detach().double().numpy())
            slopes.append(derivative.detach().double().numpy())
        return dict(field=np.concatenate(values), slope=np.concatenate(slopes))

    def evaluate(self, beta):
        beta = float(beta)
        if not np.isfinite(beta) or beta < 0:
            raise ValueError("Evaluation beta must be finite and nonnegative")
        if beta in self.cache:
            return self.cache[beta]
        if self.coefficients is not None:
            with torch.no_grad():
                b = torch.tensor([beta], dtype=self.h.dtype)
                field = (self.policy.basis(b) @ self.coefficients.T)[0].double().numpy()
            slope = self.coefficients.double().numpy() @ self.basis_derivative(beta)
            result = dict(field=field, slope=slope)
        else:
            result = self.jvp(beta)
        if not all(np.isfinite(value).all() for value in result.values()):
            raise FloatingPointError("Nonfinite learned field or finite-beta derivative")
        self.cache[beta] = result
        return result

    def logits(self, beta):
        raw = self.base_logits + self.evaluate(beta)["field"][self.graph.children]
        return np.where(self.graph.mask, raw, -np.inf)

    def terminal_tv(self, beta):
        probability = softmax(self.logits(beta), axis=1)
        law = ordered_push(probability, self.graph)
        return float(0.5 * np.abs(law - target_law(self.graph, float(beta))).sum())

    def verify_native_logits(self, betas=(0.0, 24.0, 96.0), ids=None):
        graph = self.graph
        ids = (
            np.unique(
                np.r_[np.arange(min(graph.n, 32)), np.linspace(0, graph.n - 1, 256, dtype=int)]
            )
            if ids is None
            else np.asarray(ids, dtype=int)
        )
        largest = 0.0
        with torch.no_grad():
            for beta in betas:
                actual = self.policy.logits(ids, [float(beta)])[0].double().numpy()
                predicted = self.logits(beta)[ids]
                legal = graph.mask[ids]
                largest = max(largest, float(np.max(np.abs(actual[legal] - predicted[legal]))))
        if largest > 2e-4:
            raise AssertionError(f"Cached field/logit reconstruction mismatch: {largest}")
        return largest


def slope_error_metrics(graph, learned, exact, weights):
    """Canonical node/child errors plus gauge-invariant sibling-centered error."""
    error = np.asarray(learned, dtype=np.float64) - np.asarray(exact, dtype=np.float64)
    if error.shape != (graph.dag.m,) or not np.isfinite(error).all():
        raise ValueError("Expected one finite derivative per ordinary or terminal node")
    ordinary_mask = np.arange(graph.n) != graph.root
    ordinary, terminal = error[: graph.n][ordinary_mask], error[graph.n :]
    child = np.where(graph.mask, error[graph.children], 0.0)
    aw, pw = weights["action"], weights["parent"]
    centered = np.where(graph.mask, child - (aw * child).sum(1, keepdims=True), 0.0)
    return dict(
        ordinary_mae=float(np.abs(ordinary).mean()),
        ordinary_rmse=float(np.sqrt(np.mean(ordinary**2))),
        terminal_mae=float(np.abs(terminal).mean()),
        terminal_rmse=float(np.sqrt(np.mean(terminal**2))),
        ordinary_weighted_rmse=float(
            np.sqrt(np.sum(pw[ordinary_mask] * ordinary**2) / np.sum(pw[ordinary_mask]))
        ),
        terminal_weighted_rmse=float(np.sqrt(np.sum(weights["terminal"] * terminal**2))),
        child_weighted_rmse=float(np.sqrt(np.sum(pw * np.sum(aw * child**2, axis=1)))),
        sibling_centered_rmse=float(np.sqrt(np.sum(pw * np.sum(aw * centered**2, axis=1)))),
        canonical_root_error=float(error[graph.root]),
    )


def forward_loglaw(graph, layers, logp):
    visits = np.full(graph.dag.m, -np.inf)
    visits[graph.root] = 0.0
    for ids in layers:
        for a in range(graph.actions):
            valid = graph.mask[ids, a]
            parents = ids[valid]
            np.logaddexp.at(visits, graph.children[parents, a], visits[parents] + logp[parents, a])
    law = visits[graph.n :]
    assert abs(logsumexp(law)) < 1e-10
    return law


def diagnose(model, method, B):
    g = model.policy.grid
    dp = ExactDP(g)
    tb = dp.evaluate(B)
    tt = dp.evaluate(96.0)
    true = tt["field"][g.children] + dp.logpb
    logp = np.where(g.mask, true - tt["field"][: g.n, None], -np.inf)
    p = tt["probabilities"]
    d = tt["visitation"][: g.n]
    target = tt["terminal_law"]
    logtarget = 96 * g.utility - logsumexp(96 * g.utility)
    weights = dp.weights(24.0)

    def metrics(raw):
        raw = np.where(g.mask, raw, -np.inf)
        logq = raw - logsumexp(raw, axis=1)[:, None]
        ratio = np.zeros_like(raw)
        ratio[g.mask] = logp[g.mask] - logq[g.mask]
        local = (p * ratio).sum(1)
        path = float(d @ local)
        law = forward_loglaw(g, dp.layers, logq)
        terminal = float(target @ (logtarget - law))
        tv = float(0.5 * np.abs(np.exp(law) - target).sum())
        assert local.min() > -1e-9 and -1e-9 <= terminal <= path + 1e-8
        assert tv <= np.sqrt(max(0, terminal) / 2) + 1e-9
        return dict(
            path_kl=path, terminal_kl=terminal, conditional_path_kl_gap=path - terminal, tv=tv
        )

    cache = CachedPotential(model, method)
    nativegap = cache.verify_native_logits((B, 96.0))
    gb = cache.evaluate(B)["field"]
    gt = cache.evaluate(96.0)["field"]
    a = cache.limiting_slope
    u = dp.limiting_slope
    raw = cache.base_logits + gt[g.children]
    boundary = cache.base_logits + gb[g.children] - (tb["field"][g.children] + dp.logpb)
    linear = ((96.0 - B) * (a - u))[g.children]
    nonlinear = (gt - gb - (96.0 - B) * a - (tt["field"] - tb["field"] - (96.0 - B) * u))[
        g.children
    ]
    identity = float(np.max(np.abs((raw - true - boundary - linear - nonlinear)[g.mask])))
    assert identity < 1e-10
    variants = dict(
        original=raw,
        correct_boundary=raw - boundary,
        correct_asymptotic_slope=raw - linear,
        correct_nonlinear_tail=raw - nonlinear,
        oracle_increment=raw - linear - nonlinear,
    )

    slope = slope_error_metrics(g, cache.evaluate(96.0)["slope"], tt["slope"], weights)
    return dict(
        B=B,
        beta=96.0,
        method=method,
        slope=slope,
        native_logit_max_error=nativegap,
        variants={k: metrics(v) for k, v in variants.items()},
    )
