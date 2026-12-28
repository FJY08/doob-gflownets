# Data and scope

## Included files

- The ten 4D HyperGrid utility vectors share a finite DAG. Its topology and the independent TF-Bind-8 topology are stored as numeric NumPy arrays. Their checksums and the registered conditions are in [configs](../configs).
- [8D assets](../configs/hypergrid/eight_d) contain the landscape and exact reward-marginal reference. The 100 million terminal states are enumerated in chunks only when requested.
- [Oracle windows](../configs/hypergrid/oracle_windows) contain the probe graph indices, design matrices and exact response arrays. The oracle script starts with these windows. Recreating the original window selection and recovering trained errors from old weights are outside that script.
- [Reference measurements](../paper/results) contain compact project-generated CSVs. Some preserve individual seed or library measurements, others record aggregate statistics. See the [index](../paper/index.md). These files support offline plots and numerical checks.

## TF-Bind-8

The experiments use the TF-Bind-8 benchmark obtained through Design-Bench (Trabucco et al., 2022). Obtain the complete benchmark under its applicable data terms. Raw scores are excluded here. The released TV, mean rewards and binned histograms are sufficient to replot the paper.

Use a local NumPy score vector containing one raw score for each of the 65,536 terminals. If it is already in lexicographic order over alphabet indices 0, 1, 2, 3 (last position varying fastest), run

```bash
python scripts/prepare_tfbind8.py /path/to/raw_rewards.npy
```

For unordered scores, also pass `--indices /path/to/indices.npy` with integer shape `[65536, 8]` in the same order as the scores. The script checks the digest of the ordered little-endian float64 scores against [the registered configuration](../configs/tfbind8/tfbind8.json) before writing `data/tfbind8/raw_rewards.npy`. A subset, a transformed score vector or a different terminal order cannot serve as this input. The training utility is `log(max(raw, 0.001) / 0.001) / log(1000)`.

## Availability

Historical checkpoints, optimizer states, original ECC candidate pools, simulator traces and scheduler logs are excluded. Use new training outputs for checkpoint diagnostics. The matched-quality analysis, jointly trained rate sweep, longer codes, lifting/noise comparisons and runtime breakdown are provided as measurements. The short-code trainer does not implement those extensions. No external download or cluster login is required to run the CPU examples or render any paper figure.

The code license is [MIT](../LICENSE). The license does not grant rights to third-party datasets. Install the dependencies declared in [pyproject.toml](../pyproject.toml) under their own terms. Only load checkpoints that you trust. In particular the 8D and ECC runners deserialize optimizer and RNG state with Python pickle.
