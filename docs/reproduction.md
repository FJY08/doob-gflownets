# Running the experiments

Run the commands from a Linux checkout with `python -m pip install -e ".[paper,test]"`. The archived experiments used NVIDIA RTX 5000 Ada and RTX 5080 GPUs for HyperGrid and QC-LDPC, and an RTX 5080 for TF-Bind-8 and the timed comparison. The CPU checks were developed with Python 3.12, PyTorch 2.13, NumPy 2.5 and Matplotlib 3.11. Different runtimes, kernels and hardware can change sampling and training trajectories even at a fixed seed.

For an offline audit, start with `python scripts/reproduce.py --all`. This verifies the assets and reads the [reference measurements](../paper/results) without training or downloading weights. See [data and scope](data.md) for input requirements.

## HyperGrid and TF-Bind-8

Run one short CPU job on an actual 4D confirmation map. Each training and evaluation command takes a fresh directory. Use only your own or trusted checkpoints.

```bash
python scripts/train.py --experiment hg24 --map k4_test1 --method convex_doob \
  --pb state_only --seed 95301 --steps 1 --device cpu --betas 0,24,96 \
  --output outputs/demo
python scripts/evaluate.py outputs/demo/final.pt --betas 0,24,96 --output outputs/eval
python scripts/train.py --experiment hg24 --map k4_test1 --method convex_doob \
  --pb state_only --seed 95301 --steps 2 --device cpu --betas 0,24,96 \
  --resume-from outputs/demo/final.pt --output outputs/resumed
```

The resumed step count is the total desired number of updates. The final checkpoint includes optimizer and random-stream state. `metrics.csv` and `metrics.json` contain the evaluations, `laws.npy` holds terminal probabilities in increasing temperature order and `status.json` includes the configuration, source digests and metrics checksum. Exact evaluation propagates probability through every legal edge of the DAG.

For a full run, omit `--steps` and `--betas` to use 15,000 updates and the registered full grid. The default device is CUDA. The [configurations](../configs) specify exact ID and evaluation grids and the complete development and confirmation matrices.

| Switch | Options |
| --- | --- |
| `--experiment` | `hg6`, `hg12`, `hg24`, `hg1000`, `tfbind8` |
| `--map` | `k4_equal` and `k16_equal` for development, `k4_test1` through `k4_test4` and their `k16` counterparts for confirmation, or `tfbind8` |
| `--method` | `convex_doob`, `flexible_doob`, `layer`, `logit`, `hybrid` (Layer + Logit). The CSVs use `c0` and `p0` for Convex and Flexible. |
| `--pb` | `fixed` (uniform), `state_only`, `temperature_conditioned`. Doob with a temperature-conditioned backward policy requires the separate `--pb-control` flag for Appendix G. |
| `--lr` | 0.001 or 0.0003 |

### Development and confirmation

```bash
python scripts/matrix.py --experiment hg24 --stage development --dry-run --output outputs/dev
python scripts/matrix.py --experiment hg24 --stage confirmation --index 0 --dry-run --output outputs/confirm
```

Remove `--dry-run` to train. Each 4D suite has 156 development runs and 200 confirmation runs. TF-Bind-8 has 78 and 15, respectively, and needs the [benchmark input](data.md). With no index, runs execute sequentially. For distributed execution, give each worker a different zero-based index and the same output root.

After all development runs, recompute selection if desired.

```bash
python scripts/matrix.py --experiment hg24 --stage select --runs outputs/dev --output outputs/selection.json
python scripts/matrix.py --experiment hg24 --stage confirmation --selection outputs/selection.json \
  --output outputs/fresh --dry-run
```

The score is the mean exact ID TV across the registered ID grid, then across three development seeds. Omit `--selection` for the published choices. The paper-figure validator requires those choices, matching map and seed identities, complete endpoint grids and valid metric digests. For a full confirmation matrix with the published choices, run

```bash
python scripts/reproduce.py --figure 1 --runs outputs/confirm --output outputs/redrawn
```

Use `hg1000` and Figure 2 for the wide setting. If a fresh search picks different hyperparameters, keep that matrix separate from the published comparison. For Figure 8, `python scripts/time_budget.py --dry-run --output outputs/timing` prints the dedicated 360-second plan. The timing runner checks the GPU model and competing compute jobs.

### Controlled studies

Coverage uses two development maps, bounds 2, 4, …, 24 and seeds 96501–96503. To run the unmodified Convex model at bound 24 and measure the response interventions, use

```bash
python scripts/train.py --experiment hg24 --map k16_equal --method convex_doob \
  --bound 24 --seed 96501 --output outputs/coverage
python scripts/diagnose.py outputs/coverage/final.pt --output outputs/diagnostics.json
```

To try a shape ablation, add `--ablation UF` (unconstrained), `CM` (convex monotone) or `SF` (bounded slope, nonconvex). Flexible Doob is a separate method.

For the dictionary study, replace `--bound 24` with `--dictionary k1` through `k24`, `uniform_centers` or `fixed_width` and use seeds 98411–98413. The [sweep](../paper/results/basis/k_sweep.csv) records whether a run was reused. Each configuration is counted once. Refit the saved oracle windows with

```bash
python -m pip install -e ".[oracle]"
python scripts/refit_oracle.py --task k4_equal --output outputs/refit
```

### Slope errors and response interventions

Appendix D.5 uses the [exact recursion and diagnostics](../analysis/slopes.py) with a uniform backward policy. In Tables 10 and 11, evaluate the learned and exact potential derivatives at **β = 96**. Use the exact forward policy at **β = 24** for both centering and weighting, keeping these weights fixed across models and training bounds.

1. For each decision state, compute the learned minus exact derivative for each legal successor, including the terminal copy reached by stopping.
2. Subtract the action-probability-weighted mean error at that state. Average the squared centered errors using those same action probabilities.
3. Weight each state by its exact visitation probability divided by the sum of visitation probabilities over all decision states. Take the square root of the weighted average to obtain `sibling_centered_rmse` for one checkpoint. Average the three seed RMSEs before multiplying by 1,000 for display.

Table 10 retains the learned policy at the training bound B. For each successor, the linear increment is $(96-B)$ times its limiting slope. The nonlinear remainder is the full potential increment from B to 96 minus this linear increment. Replace either increment or both with their exact counterparts, then propagate the resulting policy to compute terminal TV at 96. The [partial replacements](../paper/results/slopes/components.csv) cover the sixteen-peak map at B = 24. The [full replacement](../paper/results/slopes/paired.csv) covers all 360 models. These diagnostics use exact OOD information. The reported KL direction is from the exact distribution to the learned or intervened distribution.

Table 11 pairs the fixed-weight slope error with mean far-OOD TV at β = 48.5, 49, …, 96. For the separate [boundary diagnostic](../paper/results/slopes/boundary.csv), compute both derivatives and weights at β = B. For each map, correlate the three-seed means over the 12 bounds using Spearman's rank correlation. The rows with `seed=three_seed_means` and `tv_metric=tv_far48_5_to_96` give the two correlations quoted in D.5.

### 8D HyperGrid

```bash
python scripts/train_8d.py --method logit --pb conditional --seed 71 --device cpu \
  --steps 1 --output outputs/8d-demo
```

Full runs use seeds 71–73 and 15,000 steps. Only the full endpoint triggers the 16,384-sample evaluation at each of 0, 8, 24 and 48. The 8D entry uses `fixed` for the five-method comparison and additionally accepts `state_only` and `conditional` for Logit. The default uses the bundled target. Add `--reference enumerate` to enumerate the complete 8D target in chunks.

## QC-LDPC

Run a small, end-to-end CPU check of the 8 × 16 base matrix with lifting factor 4.

```bash
python experiments/qc_ldpc/runner.py --mode train --cpu-smoke --method c0 --out outputs/code
python experiments/qc_ldpc/evaluate_libraries.py --method c0 --smoke \
  --run outputs/code --out outputs/library
python experiments/qc_ldpc/baseline.py --method ppo --channel rayleigh \
  --cpu-smoke --out outputs/ppo
```

For CPU checks the GFlowNet takes three updates, PPO or GA two, and simulation uses 64 frames. These settings exercise the code paths and have no statistical interpretation. The smoke evaluator uses one four-candidate library. To run the paper schedule, remove both smoke flags and use a CUDA device. Full training and evaluation can take hours. Use a new output directory for each method, channel and seed.

- Choose `c0`, `p0`, `layer`, `logit` or `hybrid` in `runner.py`. Use `baseline.py` for `ppo` or `evolution` (GA). Pass `--channel rayleigh` or `--channel awgn` and `--seed` 97271, 97272 or 97273. GFlowNet runs support `--stop-after` and `--resume` in the original run directory.
- Training uses 5,000 updates of 32 proposals and 16,384 frames per simulated code. Invalid proposals skip channel simulation. The 36-temperature bank and stratified choice of four scoring temperatures per update are defined in [runner.py](../experiments/qc_ldpc/runner.py) and [train.py](../experiments/qc_ldpc/core/experiments/ecc_temperature_dynamic/train.py).
- Run `evaluate_libraries.py` with the same method. It draws four libraries of 64 proposals per setting. For GA this means sampling the final archive uniformly with replacement. For Rayleigh Convex at 1× it also constructs degree-matched PEG matrices. Add `--mismatch` to reselect at six additional strengths on the same Rayleigh libraries for Convex (1× and 8×), PPO or GA.
- Calibration uses 65,536 frames per distinct valid lifted matrix. Each library independently selects its best candidate, then tests it on 262,144 fresh frames for Rayleigh or 1,048,576 for AWGN. An empty valid set receives score 1 with a null test BLER. The public evaluator tests the requested winners only. Historical evaluation batches also included additional budgets and previous winners, so the simulation draws may differ.
- The [long-code and noise records](../paper/results/ecc) use a distinct budget of one library per seed, 262,144 calibration frames per distinct valid matrix and 1,048,576 independent test frames per winner. Their training launchers are outside this release.

### Diversity at matched quality

Appendix F.7 pools the four existing Rayleigh libraries of 64 proposals separately for each training seed and setting (Convex Doob at 1× or 8×, PPO, GA). Retain valid proposals with **calibration BLER in [0.115, 0.120)**, using the original 65,536-frame estimates. Repeated draws keep their multiplicity. The yield is the eligible count divided by 256. The band was chosen after inspecting the counts.

Compare samples of 16 eligible proposals drawn uniformly without replacement. All 12 setting–seed pairs have at least 16 eligible proposals.

- **Degree-composition entropy.** Compute the exact expected empirical Shannon entropy in bits. If a column-degree histogram occurs $c$ times among $N$ eligible proposals, its count $X$ in a sample of 16 follows a hypergeometric distribution with population size $N$, category size $c$ and sample size 16. Sum $-\mathbb{E}[(X/16)\log_2(X/16)]$ over histogram categories, with zero contribution at $X=0$.
- **WL Vendi score.** Use the [normalized Weisfeiler–Lehman kernel](../analysis/diversity.py) with separate check and variable labels and two refinement rounds. Average the Vendi scores of 256 independently drawn subsets of size 16 per setting and seed.
- **Independent quality check.** Each distinct valid lifted code receives 262,144 fresh test frames. Average these test scores over the full eligible set, counting repeated draws. Only the calibration scores determine eligibility.

Run `python scripts/reproduce.py --table 13` to export the [per-seed measurements](../paper/results/ecc/quality_band.csv) as `table_13_matched.csv`. Group by `case` and report the mean and sample standard deviation over three training seeds. The `wl_rarefaction_mcse` column measures uncertainty from subsampling within one seed. The archive contains the resulting measurements and excludes the original candidate pools.

### Longer codes

Appendix F.11 compares two ways of increasing the code length on Rayleigh at 5.5 dB. The length-192 codes use a 12 × 24 base matrix with lift 8. The length-256 codes use an 8 × 16 base matrix with lift 16. For each length, Convex Doob, PPO and GA use the same three seeds (97271–97273). Each run uses 5,000 updates of 32 training proposals, or 160,000 in total, plus separate initialization and monitoring. Each simulated valid training code uses 16,384 frames. The length-256 runs continued from the original 1,000-update checkpoints. Some runs used both RTX 5000 Ada and A100 GPUs, so these tables make no hardware-matched timing comparison.

Each seed contributes a separate 64-proposal library per setting. Convex at 1× and 8× uses the same trained model with different sampling temperatures. The [per-seed file](../paper/results/ecc/longer.csv) counts valid proposals without replacing invalid draws. Within each library, `mean_valid_calibration_bler` averages the calibration scores of valid proposals, including repeated draws. The code with the lowest calibration BLER goes to independent testing for `selected_test_bler`. The Shannon entropy `degree_entropy_bits` uses the distribution of column-degree histograms among valid proposals. Average these metrics over the three seeds with equal weight and use the sample standard deviation.

Run `python scripts/reproduce.py --table 14` to generate `table_14.csv` with four rows per length in paper order (Convex Doob 1×, Convex Doob 8×, PPO, GA). The CSV retains full precision. For the printed table, round both BLER columns to four decimal places and entropy to two.
