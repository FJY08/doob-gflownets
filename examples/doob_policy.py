"""Evaluate a shared child once per temperature, then gather it for both parents."""

import torch
from doob_gfn import ConvexDoob, FlexibleDoob, doob_log_probs


def main():
    torch.manual_seed(7)
    embeddings = torch.randn(4, 16)
    # Child 1 can be reached from either parent. The last slot of row 1 is padding.
    indices = torch.tensor([[0, 1, 2], [1, 3, 0]])
    legal = torch.tensor([[True, True, True], [True, True, False]])
    base = torch.randn(2, 3)
    betas = torch.tensor([0.0, 8.0, 24.0, 48.0])
    for model in (ConvexDoob(16), FlexibleDoob(16)):
        field = model(embeddings, betas)
        log_p = doob_log_probs(base, field[:, indices], legal)
        torch.testing.assert_close(field[0], torch.zeros_like(field[0]))
        print(type(model).__name__, "probabilities for parent 0 at", betas.tolist())
        print(log_p[:, 0].exp().detach())


if __name__ == "__main__":
    main()
