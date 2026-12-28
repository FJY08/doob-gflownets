# Paper figures and tables

Numbering follows the two-column manuscript. Run these commands from the repository root after installing `.[paper]`.

```bash
python scripts/reproduce.py --figure 4
python scripts/reproduce.py --table 10
python scripts/reproduce.py --all --output outputs/paper
```

The [manifest](manifest.json) checks the SHA-256 digests of the configs, reference results and diagrams before rendering. Outputs use the names `figure_NN.pdf`, `figure_NN.png` and `table_NN.csv`. Figures 5 and 12 use the included vector PDFs. Table 13 exports several CSVs, one per comparison. Repeated commands replace the corresponding generated files in the output directory.

The [plots](plotting/figures.py) use a common layout and can differ in typography and panel arrangement from the PDF. The [table exporter](tables/export.py) keeps full available precision and includes extra columns for checking the calculations. Figures 1 and 2 also accept fresh confirmation matrices via `--runs`. Other figure and table commands read the archived data below. See the [training guide](../docs/reproduction.md) for independent reruns.

## Figures

| Figure | Measurement or diagram | Source | Available rerun |
| --- | --- | --- | --- |
| 1 | Exact terminal TV, training bound 24 | [hg24](results/hg24/tv.csv) | Train, evaluate, aggregate and plot |
| 2 | Exact terminal TV, training bound 1,000 | [hg1000](results/hg1000/tv.csv) | Same as Figure 1 |
| 3 | Training range and three shape ablations | [Coverage](results/coverage.csv) | Train with `--bound` and optional `--ablation` |
| 4 | Rayleigh quality, diversity and mismatch | [ECC](results/ecc) | Short-code training, library sampling, selection and paired analysis |
| 5 | Anchor propagation | [TikZ](plotting/tikz/anchor_propagation.tex) | Standalone diagram |
| 6 | ID-only model selection | [Development scores](results/selection.csv) | Development matrix and selection |
| 7 | 4D utilities | [Ten maps](../configs/hypergrid/maps) | Replot directly from utility vectors |
| 8 | Exact TV under a training-time budget | [Time measurements](results/time.csv) | RTX 5080 timing script, matched at 36-second checkpoints |
| 9 | 8D reward marginals | [Histograms](results/hg8d/histogram_per_seed.csv) | 8D training and reference enumeration |
| 10 | Bending log-odds and 8D reward response | [Means](results/hg8d/reward_per_seed.csv) | Analytic toy example and 8D training |
| 11 | Logit backward-policy controls | [Three policies](results/hg8d/three_pb_histograms.csv) | Fixed, state-only and conditional |
| 12 | Basis centers and widths | [TikZ](plotting/tikz/basis_positioning.tex) | Standalone diagram |
| 13 | Dictionary size from 1 to 24 | [Per-seed sweep](results/basis/k_sweep.csv) | Train with `--dictionary` |
| 14–15 | TF-Bind-8 exact TV and reward distributions | [TF-Bind-8](results/tfbind8) | Train with separate score input |
| 16 | Validity by temperature | [Per library](results/ecc/validity.csv) | Short-code library evaluation |
| 17 | Joint conditioning on code rate | [Rate sweep](results/ecc/rates.csv) | Reference results only |
| 18 | AWGN selected-code BLER and failures | [AWGN](results/ecc/awgn.csv) | Short-code training and selection |

For the two editable diagrams, compile the corresponding .tex file from [plotting/tikz](plotting/tikz) with a LaTeX engine supporting TikZ. Keep local builds outside the checked reference directory.

## Tables and algorithms

| Table | Content | Source and scope |
| --- | --- | --- |
| 1–2 | Baseline logits and computational cost | Analytical tables. Inspect [finite-DAG actors](../src/doob_gfn/finite/models.py) and the [shared potential API](../src/doob_gfn/potentials). No CSV. |
| 3 | Selected backward policies and learning rates | [Selection](results/selection.csv), 702 development runs across nine settings |
| 4 | Map parameters | [Map definitions](../configs/hypergrid/maps.json) |
| 5–6 | 8D mean rewards and histogram TV | [Reward statistics](results/hg8d), 50 bins, 16,384 draws per seed and temperature |
| 7–8 | Trained and oracle errors, numerical bounds | [Oracle summaries](results/oracle). The [refit script](../scripts/refit_oracle.py) starts at saved response windows. |
| 9 | Placement and width | [Sensitivity](results/basis/sensitivity.csv), far OOD at 50, 52, …, 96 |
| 10 | Slope error and response interventions at 96 | [Interventions](results/slopes/intervention_means.csv), [per-run TV and KL](results/slopes/components.csv), [D.5 weighting and replacements](../docs/reproduction.md#slope-errors-and-response-interventions) |
| 11 | Convex slope error by training bound | [Per bound](results/slopes/per_bound.csv), far OOD at 48.5, 49, …, 96. The [boundary correlations](results/slopes/boundary.csv) use weights at the training bound. |
| 12 | TF-Bind-8 | [Exact metrics](results/tfbind8/per_seed_metrics.csv) |
| 13 | QC-LDPC overview | [ECC results](results/ecc), including [matched-quality measurements](results/ecc/quality_band.csv), [F.7 sampling details](../docs/reproduction.md#diversity-at-matched-quality) and [both longer codes](results/ecc/longer.csv) |
| 14 | Lengths 192 and 256, 5,000 updates | [Three seeds per setting](results/ecc/longer.csv). Mean proposal BLER, selected-code test BLER and degree-composition entropy for Convex Doob at 1× and 8×, PPO and GA. |
| 15 | Lifting and training simulation noise | [Noise controls](results/ecc/noise.csv), one training seed |
| 16 | Candidate counts, actual frames and runtime | [Resource records](results/ecc/timing.csv), training counters exclude initialization and monitoring, recorded wall time includes both |
| 17 | Conditioned vs. independent backward policies | [Paired TV](results/doob_pb.csv), five seeds on each of four maps per row |

Algorithms 1 and 2 are implemented through the [policy heads](../src/doob_gfn/potentials/__init__.py) and [trajectory sampler and TB update](../src/doob_gfn/finite/training.py). The [5 × 5 example](../examples/tiny_hypergrid.py) runs the loop end to end.

For Appendix F.11, run `python scripts/reproduce.py --table 14` to write all eight rows to `table_14.csv` in paper order, with the mean and sample standard deviation of each metric. The Table 13 overview also exports `table_13_longer.csv`, which includes valid proposal counts. Both use the [same endpoint and evaluation protocol](../docs/reproduction.md#longer-codes). The [earlier 1,000-update measurements](results/ecc/archive/length256_1000.csv) are kept separately and excluded from both exports.

The 4D and TF-Bind-8 results use full terminal probabilities. The 8D TV is computed on reward histograms. In the main QC-LDPC figure, quality is measured on the selected code, while degree entropy and the two-round Weisfeiler–Lehman Vendi score use all 64 raw proposals. In Appendix F.11, mean proposal BLER and degree entropy use only valid proposals within each library. The selected code is tested independently. [Aggregation code](../analysis/aggregate.py) averages repeats within seeds before calculating sample standard deviations.
