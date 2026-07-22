# Quantum Portfolio Optimization (YQuantum 2026)

**Capgemini and The Hartford Challenge. CWRU team.**

Insurance portfolio selection solved on QuEra's neutral-atom quantum stack. The pipeline takes a real Hartford investment dataset, reduces it to an 8-qubit portfolio problem, computes the exact classical optimum as ground truth, and then trains QAOA to recover that optimum on Bloqade.

> **Headline result:** p=3 QAOA places about 10.5% probability mass on the exact optimal portfolio, up from about 8.5% at p=2, with penalty strengths calibrated so the soft-constrained QUBO provably preserves the hard-budget solution.

## What it does

- Selects one representative asset per sector by Sharpe ratio to fit the problem into 8 qubits
- Builds a Markowitz-style QUBO with optional insurance penalties for capital charge and liquidity
- Solves the exact classical optimum under a hard K=4 budget constraint by enumerating feasible portfolios
- Calibrates the smallest penalty that keeps the penalized QUBO agreeing with that exact optimum
- Trains p=1,2,3 QAOA layers on an exact 8-qubit statevector simulator (no shot noise during optimization)
- Samples the learned angles back through Bloqade and PyQrack for realistic hardware-style distributions
- Generates plots for correlation structure, energy landscape, and QAOA convergence

## Why the design choices

- **Exact optimizer during training, not COBYLA.** With only 8 qubits, an exact statevector gives a clean gradient signal instead of fighting shot noise. This is a deliberate tradeoff, not a shortcut.
- **Soft penalty plus honest reporting.** The standard mixer leaks probability outside the K=4 feasible set, so the raw top bitstring can be infeasible. The script reports both raw top states and top *feasible decoded* states rather than hiding the leakage.
- **Bloqade sampling kept after exact training.** This keeps the project aligned with the neutral-atom hardware story rather than stopping at a pure simulation.

## Results

For the base model, the exact constrained optimum is `10110001`, which decodes to:

`['EqIntl', 'EqUS', 'HYCr', 'Infra']`

| QAOA depth | Probability on true optimum |
|-----------|-----------------------------|
| p = 2     | about 8.54%                 |
| p = 3     | about 10.51%                |

![QAOA convergence](plots/loss_curves.png)
![Correlation heatmap](plots/correlation_heatmap.png)
![Energy landscape](plots/energy_landscape.png)

## Bitstring encoding

Qubit order maps to sectors as follows:

| Bit | Label  | Sector                   |
|-----|--------|--------------------------|
| 0   | EqIntl | Equities International    |
| 1   | IGCr   | Investment Grade Credit   |
| 2   | EqUS   | Equities US               |
| 3   | HYCr   | High Yield Credit         |
| 4   | Cash   | Cash                      |
| 5   | GovB   | Government Bonds          |
| 6   | RE     | Real Estate               |
| 7   | Infra  | Infrastructure            |

So `10110001` includes EqIntl, EqUS, HYCr, and Infra.

## Method

1. Compute Sharpe ratio within each sector, keep the best asset.
2. Build the base QUBO: minimize `q * x^T Sigma x - mu^T x`.
3. Add optional diagonal penalties for capital charge and illiquidity.
4. Solve the exact hard-budget problem by enumerating feasible K=4 portfolios.
5. Compute the minimum penalty strength that preserves that exact solution.
6. Scale the QUBO so Bloqade rotation angles are meaningful.
7. Optimize QAOA angles exactly on the 8-qubit statevector.
8. Sample the learned circuit through Bloqade for realistic measurement distributions.

See `docs/technical_reference.pdf` for the full formulation.

## Run it

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python portfolio_qaoa.py
```

The script writes plots to `plots/` and prints the exact constrained optimum, the penalized-QUBO optimum per model variant, exact QAOA probabilities for p=1,2,3, and Bloqade-sampled frequencies.

## Stack

Python, Bloqade, PyQrack, NumPy, QAOA, QUBO formulation

## Repo layout

```
portfolio_qaoa.py          # end-to-end pipeline
requirements.txt
notebooks/full_pipeline.py # thin wrapper around the pipeline
data/                      # Hartford investment dataset
docs/                      # technical reference (PDF and LaTeX)
plots/                     # generated figures
bloqade_tutorial.ipynb
```

## Next steps

The clearest upgrade is a cardinality-preserving mixer instead of relying on a soft penalty, which would keep QAOA inside the K=4 feasible set during optimization rather than correcting for leakage after sampling.
