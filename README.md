# YQuantum 2026 — Capgemini × The Hartford Challenge

## GOALCWRU Team

### Insurance Portfolio Optimization with Bloqade QAOA

This repository contains our complete solution for the YQuantum 2026 hackathon challenge: optimizing insurance premium investment portfolios using quantum computing on QuEra's Bloqade platform.

## Project Structure

```
├── notebooks/
│   └── full_pipeline.py        # Complete code pipeline (copy into Jupyter cells)
├── docs/
│   └── technical_reference.pdf # 21-page technical reference with all formulas
│   └── technical_reference.tex # LaTeX source
│   └── qubo_formulas.html      # Interactive formula reference
├── figures/
│   └── atom_layout.png         # 2D atom geometry visualization
└── README.md
```

## Approach Summary

1. **Asset Selection**: Selected 8 representative assets (one per sector) using Sharpe ratio
2. **QUBO Formulation**: Markowitz mean-variance with budget constraint penalty and insurance-specific penalties (capital charge + liquidity)
3. **Ising Mapping**: Converted QUBO to Ising Hamiltonian with verified h and J coefficients
4. **QUBO Scaling**: Identified that raw coefficients produce 3-degree rotations; scaled by 50x for 155-degree rotations without changing the problem
5. **QAOA on Bloqade**: Implemented p=1,2,3 layer QAOA using squin kernels with COBYLA optimization
6. **Results**: p=2 achieves 21.3% probability on near-optimal portfolio (55x better than random)
7. **Noise Analysis**: Depolarizing noise sweep showing performance degradation
8. **Atom Geometry**: MDS-based 2D layout mapping correlations to physical distances

## Key Results

| Layers (p) | Top Bitstring | Probability | vs Random |
|-----------|--------------|-------------|-----------|
| p=1       | 10110000     | 18.9%       | 48x       |
| p=2       | 10110000     | 21.3%       | 55x       |
| p=3       | 10110000     | 6.8%        | 17x       |

## Requirements

- Python 3.10+
- bloqade-circuit
- numpy, pandas, scipy, matplotlib, openpyxl
- scikit-learn (for atom geometry MDS)

## Setup

```bash
python3.12 -m venv venv
source venv/bin/activate
pip install numpy pandas scipy matplotlib openpyxl jupyter bloqade-circuit scikit-learn
```
