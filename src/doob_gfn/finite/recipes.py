"""Only the four band allocation counts vary; within-band draws stay original."""

import copy
import numpy as np

QUOTAS = {
    "narrow_uniform": (),
    "warm70": (14, 2, 2, 2),
    "original": (10, 4, 3, 3),
}
NEW_RECIPES = tuple(name for name in QUOTAS if name != "original")
BANDS = ((0, 24), (24, 96), (96, 384), (384, 1000))


def make_schedule(seed, recipe="original"):
    counts = QUOTAS[recipe]
    draw_ss, band_ss, _ = np.random.SeedSequence([91541, int(seed)]).spawn(3)
    draws, bands = np.random.default_rng(draw_ss), np.random.default_rng(band_ss)
    if recipe == "narrow_uniform":
        u = draws.random((15000, 4, 2), dtype=np.float64)
        return np.where(u[:, :, 0] < 0.1, 0.0, 24 * u[:, :, 1]), np.full(15000, -1, dtype=np.int64)
    template = np.repeat(np.arange(4), counts)
    order = np.concatenate([bands.permutation(template) for _ in range(750)])
    u = draws.random((15000, 4, 2), dtype=np.float64)
    table = np.empty((15000, 4), dtype=np.float64)
    for t, band in enumerate(order):
        lo, hi = BANDS[band]
        table[t] = (
            np.where(u[t, :, 0] < 0.2, 0.0, 24 * u[t, :, 1])
            if band == 0
            else np.exp(np.log(lo) + u[t, :, 1] * np.log(hi / lo))
        )
    return table, order


class Streams:
    def __init__(self, seed, namespace=4, max_length=61, recipe="original"):
        self.recipe, self.seed = recipe, int(seed)
        self.table, self.band_order = make_schedule(seed, recipe)
        self.next_index = 0
        self.namespace, self.max_length = int(namespace), int(max_length)
        self.rollout = np.random.default_rng(np.random.SeedSequence([91805, namespace, seed]))

    def draw(self):
        index = self.next_index
        if index >= len(self.table):
            raise IndexError("Registered 15000 updates exhausted")
        self.next_index += 1
        return self.table[index].astype(np.float32), self.rollout.random((128, self.max_length))

    def state_dict(self):
        return dict(
            next_index=self.next_index,
            recipe=self.recipe,
            counts=QUOTAS[self.recipe],
            seed=self.seed,
            namespace=self.namespace,
            max_length=self.max_length,
            rollout=copy.deepcopy(self.rollout.bit_generator.state),
        )

    def load_state_dict(self, state):
        expected = (self.recipe, QUOTAS[self.recipe], self.seed, self.namespace, self.max_length)
        actual = (
            state["recipe"],
            tuple(state["counts"]),
            state["seed"],
            state["namespace"],
            state["max_length"],
        )
        if expected != actual:
            raise ValueError("Stream recipe or identity mismatch")
        if not 0 <= state["next_index"] <= 15000:
            raise ValueError("Invalid stream cursor")
        self.next_index = state["next_index"]
        self.rollout.bit_generator.state = copy.deepcopy(state["rollout"])
