# Temperature-Conditional GFlowNets via Convex Doob Potentials

**Junyu Fan · Tiago da Silva · Salem Lahlou**

[Quick start](#quick-start) · [Model API](#model-api) · [Figures and tables](paper/index.md) · [Training](docs/reproduction.md) · [Citation](CITATION.cff)

Train one GFlowNet to sample at many inverse temperatures. A Doob policy adds a temperature-dependent potential for each successor to a set of base logits. This repository includes the Convex and Flexible parameterizations, three conditioning baselines and experiments on HyperGrid, TF-Bind-8 and QC-LDPC code design.

![Exact terminal total variation for the five methods on four- and sixteen-peak HyperGrid. The shaded area ends at the training boundary of 24.](paper/assets/figure_01.png)

**Figure 1.** Exact terminal total variation distance (lower is better). Models train on the shaded interval. Each line averages five seeds on each of four held-out maps, then averages the maps. Bands show one sample standard deviation across map means.

## Quick start

Use Python 3.10 or later. The examples run on CPU without external datasets. Run commands from the repository root.

```bash
git clone https://github.com/FJY08/doob-gflownets.git
cd doob-gflownets
python -m pip install -e ".[paper,test]"
python examples/doob_policy.py
python examples/tiny_hypergrid.py
python scripts/reproduce.py --figure 1
```

The first example evaluates two parents with a shared child. The second trains on a 5 × 5 grid for 300 updates, reloads the weights and prints exact TV before and after training. Figure 1 is rebuilt from the included reference measurements in `outputs/paper/figure_01.pdf`.

## Model API

Install just the model package with `python -m pip install -e .`. The two heads accept the same successor embeddings and vector of inverse temperatures.

```python
import torch
from doob_gfn import ConvexDoob, FlexibleDoob, doob_log_probs

# Four unique successors, two parents, three action slots per parent.
h = torch.randn(4, 64)
child = torch.tensor([[0, 1, 2], [1, 3, 0]])
legal = torch.tensor([[True, True, True], [True, True, False]])
base = torch.randn(2, 3)
beta = torch.tensor([0., 8., 24., 48.])

for head in (ConvexDoob(64), FlexibleDoob(64)):
    potential = head(h, beta)                           # [4 temperatures, 4 children]
    log_pf = doob_log_probs(base, potential[:, child], legal)
    assert log_pf.shape == (4, 2, 3)
```

Both potentials vanish at zero. Convex Doob uses a simplex over a linear term, anchored soft hinges and a zero term, keeping the slope in [0, 1]. Flexible Doob combines a linear term with a bounded residual. In the finite-DAG experiments STOP leads to a terminal copy with a learned potential. The reward enters the trajectory-balance objective.

## Reproduce the experiments

```bash
python scripts/reproduce.py --verify
python scripts/reproduce.py --all
python -m pytest -q
```

- [Paper index](paper/index.md) maps all 18 figures and the numerical tables to data, code and available reruns. The plots use the included measurements. Tables export to CSV.
- [Training guide](docs/reproduction.md) covers single runs, checkpoint resume, ID-only selection, the basis sweep, slope diagnostics, the 8D controls and short-code training.
- [Data and scope](docs/data.md) explains the inputs and remaining limits. TF-Bind-8 training needs a separately obtained benchmark array. Some appendix experiments provide results only.

The reusable package lives in [src/doob_gfn](src/doob_gfn). The [task adapters](experiments), [registered configurations](configs) and [analysis code](analysis) are included in the checkout. Generated files go under `outputs/`. Historical checkpoints and private training logs are excluded.

## Citation and license

Please cite *Temperature-Conditional GFlowNets via Convex Doob Potentials*, by Junyu Fan, Tiago da Silva and Salem Lahlou. Machine-readable citation metadata is in [CITATION.cff](CITATION.cff).

Code is distributed under the [MIT License](LICENSE). External datasets and dependencies retain their own terms.
