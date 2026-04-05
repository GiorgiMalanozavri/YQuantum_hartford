# YQuantum 2026 — Capgemini × The Hartford Challenge

## GOALCWRU Team

Insurance portfolio optimization on QuEra's Bloqade stack. This project takes The Hartford investment dataset, reduces it to an 8-qubit portfolio selection problem, solves the exact classical baseline, and then runs Bloqade-based QAOA with deterministic angle optimization.

## What This Repo Does

- Selects one representative asset per sector using Sharpe ratio
- Builds a Markowitz-style QUBO with optional insurance penalties for capital charge and liquidity
- Computes the exact classical optimum under the hard `K = 4` budget constraint
- Calibrates the smallest safe penalty that makes the penalized QUBO agree with the exact constrained optimum
- Optimizes `p = 1, 2, 3` QAOA layers with an exact 8-qubit simulator to avoid shot-noise during training
- Samples the learned angles back through Bloqade / PyQrack for hardware-style distributions
- Generates shareable plots for the correlation structure, energy landscape, and QAOA convergence

## Current Headline Result

For the base model, the exact classical optimum is:

```text
10110001
```

which corresponds to:

```text
['EqIntl', 'EqUS', 'HYCr', 'Infra']
```

With the current deterministic QAOA optimizer:

- `p = 2` places about `8.54%` exact probability on the true optimum
- `p = 3` improves that to about `10.51%`

In Bloqade sampling, the raw most-frequent bitstring can still be infeasible because the standard mixer plus soft penalty leaks probability outside the `K = 4` sector. For that reason, the script reports both the raw top states and the top feasible decoded states.

## Project Layout

```text
.
├── portfolio_qaoa.py              # Main end-to-end pipeline
├── requirements.txt               # Minimal Python dependencies
├── notebooks/
│   └── full_pipeline.py           # Thin wrapper around the main pipeline
├── data/
│   ├── investment_dataset_full.xlsx
│   └── investment_dataset_full_assets_.csv
├── docs/
│   ├── technical_reference.pdf
│   ├── technical_reference.tex
│   └── qubo_formulas.html
├── plots/
│   ├── atom_layout.png
│   ├── correlation_heatmap.png
│   ├── energy_landscape.png
│   └── loss_curves.png
└── bloqade_tutorial.ipynb
```

## How To Run

From the workspace root:

```bash
cd /Users/giorgimalania/yquantum
source venv312/bin/activate
python yquantum-project/portfolio_qaoa.py
```

Or create a fresh environment from inside the repo:

```bash
cd /Users/giorgimalania/yquantum/yquantum-project
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python portfolio_qaoa.py
```

The script writes plots into `plots/` and prints:

- the exact constrained classical optimum
- the penalized-QUBO optimum for each model variant
- exact QAOA probabilities for `p = 1, 2, 3`
- Bloqade-sampled frequencies for the learned angles

## Interpreting Bitstrings

The qubit order is:

| Bit | Label | Sector |
|---|---|---|
| 0 | `EqIntl` | Equities International |
| 1 | `IGCr` | Investment Grade Credit |
| 2 | `EqUS` | Equities US |
| 3 | `HYCr` | High Yield Credit |
| 4 | `Cash` | Cash |
| 5 | `GovB` | Government Bonds |
| 6 | `RE` | Real Estate |
| 7 | `Infra` | Infrastructure |

So `10110001` means:

- include `EqIntl`
- exclude `IGCr`
- include `EqUS`
- include `HYCr`
- exclude `Cash`
- exclude `GovB`
- exclude `RE`
- include `Infra`

## Method Summary

1. Compute Sharpe ratio within each sector and keep the best asset.
2. Build the base QUBO:

   \[
   \min_x \; q \, x^\top \Sigma x - \mu^\top x
   \]

3. Add optional diagonal penalties for capital charge and illiquidity.
4. Solve the exact hard-budget problem by enumerating only feasible `K = 4` portfolios.
5. Compute the minimum penalty strength needed so the penalized QUBO preserves that exact solution.
6. Scale the QUBO so Bloqade rotation angles are meaningful.
7. Optimize QAOA angles exactly on the 8-qubit statevector.
8. Sample the learned circuit through Bloqade to obtain realistic measurement distributions.

## Generated Plots

### Correlation Heatmap

![Correlation heatmap](plots/correlation_heatmap.png)

### Energy Landscape

![Energy landscape](plots/energy_landscape.png)

### QAOA Convergence

![Loss curves](plots/loss_curves.png)

## Notes

- The exact optimizer is used only because this problem has 8 qubits; it gives a much cleaner training signal than shot-noisy COBYLA.
- The sampled Bloqade section is intentionally kept after exact training so the project stays aligned with the neutral-atom hardware story.
- If you want stricter budget preservation during QAOA itself, the next logical upgrade is a cardinality-preserving mixer instead of relying only on a soft penalty.
