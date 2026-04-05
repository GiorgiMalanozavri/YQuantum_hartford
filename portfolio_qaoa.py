"""
YQuantum 2026 — Capgemini x The Hartford Challenge
GOALCWRU Team
Improved end-to-end portfolio optimization pipeline
"""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List
import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from bloqade import squin
from bloqade.pyqrack import StackMemorySimulator


SEED = 2026
SECTOR_ORDER = [
    "Equities Intl",
    "IG Credit",
    "Equities US",
    "HY Credit",
    "Cash",
    "Gov Bonds",
    "Real Estate",
    "Infrastructure",
]
LABEL_MAP = {
    "Equities Intl": "EqIntl",
    "IG Credit": "IGCr",
    "Equities US": "EqUS",
    "HY Credit": "HYCr",
    "Cash": "Cash",
    "Gov Bonds": "GovB",
    "Real Estate": "RE",
    "Infrastructure": "Infra",
}


@dataclass
class PortfolioSpace:
    states: np.ndarray
    bitstrings: List[str]
    hamming_weights: np.ndarray


class ExactQAOA:
    """Small exact simulator for deterministic QAOA training on 8 qubits."""

    def __init__(self, costs: np.ndarray, n_qubits: int):
        self.costs = costs.astype(float)
        self.n_qubits = n_qubits
        self.dim = len(costs)
        self.plus_state = np.ones(self.dim, dtype=complex) / np.sqrt(self.dim)

    def apply_rx_layer(self, state: np.ndarray, beta: float) -> np.ndarray:
        cos_beta = np.cos(beta)
        sin_beta = -1j * np.sin(beta)
        out = state.copy()
        for qubit in range(self.n_qubits):
            out = out.reshape((2,) * self.n_qubits)
            out = np.moveaxis(out, qubit, 0)
            amp0 = out[0].copy()
            amp1 = out[1].copy()
            out[0] = cos_beta * amp0 + sin_beta * amp1
            out[1] = sin_beta * amp0 + cos_beta * amp1
            out = np.moveaxis(out, 0, qubit).reshape(-1)
        return out

    def state_from_params(self, params: np.ndarray, p: int) -> np.ndarray:
        gammas = params[:p]
        betas = params[p:]
        state = self.plus_state.copy()
        for gamma, beta in zip(gammas, betas):
            state *= np.exp(-1j * gamma * self.costs)
            state = self.apply_rx_layer(state, beta)
        return state

    def expected_cost(self, params: np.ndarray, p: int) -> float:
        probabilities = np.abs(self.state_from_params(params, p)) ** 2
        return float(np.dot(probabilities, self.costs))

    def probabilities(self, params: np.ndarray, p: int) -> np.ndarray:
        return np.abs(self.state_from_params(params, p)) ** 2


def print_section(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def normalize(values: np.ndarray) -> np.ndarray:
    span = values.max() - values.min()
    if np.isclose(span, 0.0):
        return np.zeros_like(values, dtype=float)
    return (values - values.min()) / span


def build_portfolio_space(n_qubits: int) -> PortfolioSpace:
    states = np.array(list(itertools.product([0, 1], repeat=n_qubits)), dtype=int)
    bitstrings = ["".join(map(str, row)) for row in states]
    hamming_weights = states.sum(axis=1)
    return PortfolioSpace(states=states, bitstrings=bitstrings, hamming_weights=hamming_weights)


def evaluate_states(
    space: PortfolioSpace,
    Q: np.ndarray,
    mu: np.ndarray,
    cov_matrix: np.ndarray,
    labels: List[str],
) -> List[Dict[str, object]]:
    states_float = space.states.astype(float)
    costs = np.einsum("bi,ij,bj->b", states_float, Q, states_float)
    returns = np.einsum("bi,i->b", states_float, mu.astype(float))
    risks_sq = np.einsum("bi,ij,bj->b", states_float, cov_matrix, states_float)
    risks = np.sqrt(np.maximum(risks_sq, 0.0))

    rows = []
    for idx, bitstring in enumerate(space.bitstrings):
        rows.append(
            {
                "bitstring": bitstring,
                "num_selected": int(space.hamming_weights[idx]),
                "cost": float(costs[idx]),
                "port_return": float(returns[idx]),
                "port_risk": float(risks[idx]),
                "assets": [labels[j] for j, bit in enumerate(space.states[idx]) if bit == 1],
            }
        )
    rows.sort(key=lambda row: row["cost"])
    return rows


def select_assets(
    assets: pd.DataFrame,
    cov_df: pd.DataFrame,
    corr_df: pd.DataFrame,
) -> Dict[str, object]:
    risk_free = assets.loc[assets["sector"] == "Cash", "exp_return"].mean()
    assets = assets.copy()
    assets["sharpe"] = (assets["exp_return"] - risk_free) / assets["volatility"]

    selected_ids = []
    labels = []
    selected_rows = []
    for sector in SECTOR_ORDER:
        best = assets.loc[assets["sector"] == sector].sort_values("sharpe", ascending=False).iloc[0]
        selected_ids.append(best["asset_id"])
        labels.append(LABEL_MAP[sector])
        selected_rows.append(best)

    selected = pd.DataFrame(selected_rows).set_index("asset_id").loc[selected_ids]
    mu = selected["exp_return"].to_numpy(dtype=float)
    cov_matrix = cov_df.loc[selected_ids, selected_ids].to_numpy(dtype=float)
    corr_matrix = corr_df.loc[selected_ids, selected_ids].to_numpy(dtype=float)

    return {
        "assets": assets,
        "risk_free": risk_free,
        "selected_ids": selected_ids,
        "selected": selected,
        "mu": mu,
        "cov_matrix": cov_matrix,
        "corr_matrix": corr_matrix,
        "labels": labels,
    }


def build_base_qubo(
    mu: np.ndarray,
    cov_matrix: np.ndarray,
    q_risk: float,
    diagonal_adjustment: np.ndarray | None = None,
) -> np.ndarray:
    Q = q_risk * cov_matrix.copy()
    np.fill_diagonal(Q, np.diag(Q) - mu)
    if diagonal_adjustment is not None:
        np.fill_diagonal(Q, np.diag(Q) + diagonal_adjustment)
    return Q


def exact_feasible_portfolios(
    space: PortfolioSpace,
    Q: np.ndarray,
    mu: np.ndarray,
    cov_matrix: np.ndarray,
    labels: List[str],
    budget: int,
) -> List[Dict[str, object]]:
    rows = evaluate_states(space, Q, mu, cov_matrix, labels)
    return [row for row in rows if row["num_selected"] == budget]


def minimum_budget_penalty(space: PortfolioSpace, Q_base: np.ndarray, budget: int) -> float:
    base_costs = np.einsum("bi,ij,bj->b", space.states, Q_base, space.states)
    feasible_mask = space.hamming_weights == budget
    feasible_best = float(base_costs[feasible_mask].min())

    required = 0.0
    for idx, base_cost in enumerate(base_costs):
        gap = feasible_best - float(base_cost)
        if gap <= 0:
            continue
        budget_gap = int(space.hamming_weights[idx] - budget)
        if budget_gap == 0:
            continue
        required = max(required, gap / (budget_gap * budget_gap))

    if required == 0.0:
        return 0.0

    # Small safety margin so the penalized optimum is strictly budget-feasible.
    return required * 1.02 + 1e-9


def add_budget_penalty(Q_base: np.ndarray, budget: int, penalty_strength: float) -> np.ndarray:
    Q = Q_base.copy()
    n = len(Q)

    # Important: x^T Q x already counts i<j terms twice, so the symmetric
    # off-diagonal entry for lambda * (sum x_i - B)^2 must be +lambda, not +2*lambda.
    for i in range(n):
        Q[i, i] += penalty_strength * (1 - 2 * budget)
    for i in range(n):
        for j in range(i + 1, n):
            Q[i, j] += penalty_strength
            Q[j, i] += penalty_strength
    return Q


def qubo_to_ising(Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(Q)
    h = -0.5 * Q.sum(axis=1)
    J = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            J[i, j] = 0.5 * Q[i, j]
    return h, J


def choose_scale(Q: np.ndarray, target_max_rotation_deg: float = 155.0) -> float:
    h, J = qubo_to_ising(Q)
    max_coeff = max(np.max(np.abs(h)), np.max(np.abs(J)))
    if np.isclose(max_coeff, 0.0):
        return 1.0
    target_radians = np.deg2rad(target_max_rotation_deg)
    return target_radians / (2 * max_coeff)


def make_bloqade_qaoa(Q_scaled: np.ndarray, gammas: List[float], betas: List[float]):
    h, J = qubo_to_ising(Q_scaled)
    n = len(Q_scaled)
    edge_u = []
    edge_v = []
    edge_w = []
    for i in range(n):
        for j in range(i + 1, n):
            if np.isclose(J[i, j], 0.0):
                continue
            edge_u.append(i)
            edge_v.append(j)
            edge_w.append(float(J[i, j]))
    num_edges = len(edge_u)
    h_list = h.tolist()

    @squin.kernel
    def qaoa_kernel():
        q = squin.qalloc(n)
        for i in range(n):
            squin.h(q[i])

        for layer in range(len(gammas)):
            gamma = gammas[layer]
            beta = betas[layer]

            for edge_id in range(num_edges):
                u = edge_u[edge_id]
                v = edge_v[edge_id]
                weight = edge_w[edge_id]
                squin.h(q[v])
                squin.cz(q[u], q[v])
                squin.rx(2 * gamma * weight, q[v])
                squin.cz(q[u], q[v])
                squin.h(q[v])

            for i in range(n):
                squin.rz(2 * gamma * h_list[i], q[i])

            for i in range(n):
                squin.rx(2 * beta, q[i])

        return squin.broadcast.measure(q)

    return qaoa_kernel


def sample_bloqade_distribution(
    Q_scaled: np.ndarray,
    gammas: List[float],
    betas: List[float],
    shots: int,
) -> Counter:
    kernel = make_bloqade_qaoa(Q_scaled, gammas, betas)
    simulator = StackMemorySimulator(min_qubits=len(Q_scaled))
    task = simulator.task(kernel)
    counts: Counter = Counter()
    for _ in range(shots):
        result = task.run()
        bitstring = "".join(str(measurement.value) for measurement in result)
        counts[bitstring] += 1
    return counts


def wrap_angles(params: np.ndarray, p: int) -> np.ndarray:
    params = np.array(params, dtype=float)
    params[:p] = np.mod(params[:p], 2 * np.pi)
    params[p:] = np.mod(params[p:], np.pi)
    return params


def interpolate_angles(previous_params: np.ndarray, p: int) -> np.ndarray:
    prev_p = len(previous_params) // 2
    prev_gammas = previous_params[:prev_p]
    prev_betas = previous_params[prev_p:]
    old_grid = np.linspace(0.0, 1.0, prev_p)
    new_grid = np.linspace(0.0, 1.0, p)
    gamma_seed = np.interp(new_grid, old_grid, prev_gammas)
    beta_seed = np.interp(new_grid, old_grid, prev_betas)
    return np.concatenate([gamma_seed, beta_seed])


def optimize_qaoa_exact(
    exact_qaoa: ExactQAOA,
    p_max: int,
    rng: np.random.Generator,
) -> Dict[int, Dict[str, object]]:
    results: Dict[int, Dict[str, object]] = {}

    for p in range(1, p_max + 1):
        print(f"\n--- Deterministic QAOA optimization for p={p} ---")
        bounds = [(0, 2 * np.pi)] * p + [(0, np.pi)] * p
        candidates = []

        if p == 1:
            for _ in range(10):
                candidates.append(np.concatenate([rng.uniform(0, 2 * np.pi, p), rng.uniform(0, np.pi, p)]))
        else:
            warm_start = interpolate_angles(results[p - 1]["params"], p)
            candidates.append(warm_start)
            for scale in [0.05, 0.15, 0.35, 0.75]:
                for _ in range(4):
                    noise = np.concatenate([rng.normal(0.0, scale, p), rng.normal(0.0, scale / 2, p)])
                    candidates.append(wrap_angles(warm_start + noise, p))
            for _ in range(6):
                candidates.append(np.concatenate([rng.uniform(0, 2 * np.pi, p), rng.uniform(0, np.pi, p)]))

        best_cost = float("inf")
        best_params = None
        best_history: List[float] = []

        for start_id, x0 in enumerate(candidates, start=1):
            history: List[float] = []

            def objective(x: np.ndarray) -> float:
                value = exact_qaoa.expected_cost(wrap_angles(x, p), p)
                history.append(value)
                return value

            phase1 = minimize(
                objective,
                wrap_angles(x0, p),
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 350},
            )
            x_mid = wrap_angles(phase1.x, p)
            phase2 = minimize(
                objective,
                x_mid,
                method="Powell",
                bounds=bounds,
                options={"maxiter": 350, "xtol": 1e-4, "ftol": 1e-4},
            )

            params = wrap_angles(phase2.x, p)
            final_cost = exact_qaoa.expected_cost(params, p)
            if final_cost < best_cost:
                best_cost = final_cost
                best_params = params
                best_history = history.copy()
                print(f"  Start {start_id:2d}: {final_cost:.6f} (new best)")

        probabilities = exact_qaoa.probabilities(best_params, p)
        results[p] = {
            "params": best_params,
            "expected_cost": best_cost,
            "history": best_history,
            "probabilities": probabilities,
        }

    return results


def print_portfolios(title: str, rows: List[Dict[str, object]], top_n: int = 5) -> None:
    print(title)
    for idx, row in enumerate(rows[:top_n], start=1):
        print(
            f"#{idx:2d} | {row['bitstring']} | BaseCost: {row['cost']:.6f} | "
            f"K={row['num_selected']} | Return: {row['port_return']:.4f} | "
            f"Risk: {row['port_risk']:.4f} | {row['assets']}"
        )


def print_distribution_summary(
    title: str,
    probabilities: np.ndarray,
    space: PortfolioSpace,
    Q_primary: np.ndarray,
    primary_cost_label: str,
    labels: List[str],
    budget: int,
    Q_secondary: np.ndarray | None = None,
    secondary_cost_label: str | None = None,
    shots: int | None = None,
) -> None:
    order = np.argsort(-probabilities)
    print(title)
    for idx in order[:5]:
        bitstring = space.bitstrings[idx]
        x = space.states[idx]
        prob = probabilities[idx] if shots is None else probabilities[idx] / shots
        primary_cost = float(x @ Q_primary @ x)
        cost_text = f"{primary_cost_label}: {primary_cost:.6f}"
        if Q_secondary is not None and secondary_cost_label is not None:
            secondary_cost = float(x @ Q_secondary @ x)
            cost_text += f" | {secondary_cost_label}: {secondary_cost:.6f}"
        assets = [labels[j] for j, bit in enumerate(x) if bit == 1]
        unit = "Prob" if shots is None else "Freq"
        print(
            f"  {bitstring} | {unit}: {prob:.4f} | {cost_text} | "
            f"K={int(space.hamming_weights[idx])} | {assets}"
        )

    feasible_mask = space.hamming_weights == budget
    feasible_indices = order[feasible_mask[order]][:5]
    print("  Top feasible states:")
    for idx in feasible_indices:
        bitstring = space.bitstrings[idx]
        x = space.states[idx]
        prob = probabilities[idx] if shots is None else probabilities[idx] / shots
        primary_cost = float(x @ Q_primary @ x)
        cost_text = f"{primary_cost_label}: {primary_cost:.6f}"
        if Q_secondary is not None and secondary_cost_label is not None:
            secondary_cost = float(x @ Q_secondary @ x)
            cost_text += f" | {secondary_cost_label}: {secondary_cost:.6f}"
        assets = [labels[j] for j, bit in enumerate(x) if bit == 1]
        unit = "Prob" if shots is None else "Freq"
        print(f"    {bitstring} | {unit}: {prob:.4f} | {cost_text} | {assets}")


def plot_correlation_heatmap(corr_matrix: np.ndarray, labels: List[str], output_path: Path) -> None:
    plt.figure(figsize=(8, 6))
    plt.imshow(corr_matrix, cmap="RdBu_r", vmin=-1, vmax=1)
    plt.colorbar(label="Correlation")
    plt.xticks(range(len(labels)), labels, rotation=45)
    plt.yticks(range(len(labels)), labels)
    plt.title("Correlation Between Selected Assets")
    for i in range(len(labels)):
        for j in range(len(labels)):
            plt.text(j, i, f"{corr_matrix[i, j]:.2f}", ha="center", va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_energy_landscape(costs: np.ndarray, feasible_costs: np.ndarray, output_path: Path) -> None:
    plt.figure(figsize=(10, 4))
    plt.plot(np.sort(costs), ".-", markersize=2, label="All bitstrings")
    plt.plot(np.sort(feasible_costs), "o-", markersize=3, linewidth=1, label="Feasible only")
    plt.xlabel("Rank within set")
    plt.ylabel("Penalized cost")
    plt.title("Penalized QUBO Energy Landscape")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_loss_curves(
    qaoa_results: Dict[int, Dict[str, object]],
    optimal_cost: float,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(1, len(qaoa_results), figsize=(5 * len(qaoa_results), 4))
    if len(qaoa_results) == 1:
        axes = [axes]

    for ax, p in zip(axes, sorted(qaoa_results)):
        history = qaoa_results[p]["history"]
        ax.plot(history, linewidth=1.4)
        ax.axhline(
            optimal_cost,
            color="red",
            linestyle="--",
            alpha=0.7,
            label="Best feasible penalized objective",
        )
        ax.set_title(f"p={p}")
        ax.set_xlabel("Objective evaluations")
        ax.set_ylabel("Expected scaled penalized cost")
        ax.legend(fontsize=8)

    plt.suptitle("Deterministic QAOA Optimization")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main() -> None:
    rng = np.random.default_rng(SEED)
    project_root = Path(__file__).resolve().parent
    data_path = project_root / "data" / "investment_dataset_full.xlsx"
    plots_dir = project_root / "plots"
    figures_dir = project_root / "figures"
    plots_dir.mkdir(exist_ok=True)
    figures_dir.mkdir(exist_ok=True)

    print_section("SECTION 1: Loading Data")
    xlsx = pd.ExcelFile(data_path)
    assets = pd.read_excel(xlsx, "assets")
    cov_df = pd.read_excel(xlsx, "covariance", index_col=0)
    corr_df = pd.read_excel(xlsx, "correlation", index_col=0)
    scenarios = pd.read_excel(xlsx, "scenarios")
    print(f"Assets: {assets.shape}")
    print(f"Covariance: {cov_df.shape}")
    print(f"Scenarios: {scenarios.shape}")

    print_section("SECTION 2: Asset Selection via Sharpe Ratio")
    selected_info = select_assets(assets, cov_df, corr_df)
    selected = selected_info["selected"]
    selected_ids = selected_info["selected_ids"]
    labels = selected_info["labels"]
    mu = selected_info["mu"]
    cov_matrix = selected_info["cov_matrix"]
    corr_matrix = selected_info["corr_matrix"]
    risk_free = selected_info["risk_free"]

    print(f"Risk-free rate: {risk_free:.4f}")
    print("\nSelected representative asset per sector:")
    for sector, asset_id, label in zip(SECTOR_ORDER, selected_ids, labels):
        row = selected.loc[asset_id]
        print(
            f"  {sector:16s} | {label:7s} | {asset_id} | Sharpe: {row['sharpe']:.4f} | "
            f"Return: {row['exp_return']:.4f} | Vol: {row['volatility']:.4f}"
        )

    print_section("SECTION 3: Correlation Heatmap")
    plot_correlation_heatmap(corr_matrix, labels, plots_dir / "correlation_heatmap.png")
    print("Saved: plots/correlation_heatmap.png")

    n = len(labels)
    budget = 4
    q_risk = 0.5
    gamma_cap = 0.02
    eta_liq = 0.02
    space = build_portfolio_space(n)

    print_section("SECTION 4: Exact Classical Solver")
    capital_norm = normalize(selected["capital_charge"].to_numpy(dtype=float))
    illiquidity_norm = 1.0 - normalize(selected["liquidity"].to_numpy(dtype=float))

    model_diagonals = {
        "Base": np.zeros(n),
        "Capital": gamma_cap * capital_norm,
        "Liquidity": eta_liq * illiquidity_norm,
        "Both": gamma_cap * capital_norm + eta_liq * illiquidity_norm,
    }

    models: Dict[str, Dict[str, object]] = {}
    for model_name, diagonal_adjustment in model_diagonals.items():
        Q_base = build_base_qubo(mu, cov_matrix, q_risk, diagonal_adjustment)
        feasible_rows = exact_feasible_portfolios(space, Q_base, mu, cov_matrix, labels, budget)
        penalty_strength = minimum_budget_penalty(space, Q_base, budget)
        Q_penalized = add_budget_penalty(Q_base, budget, penalty_strength)
        penalized_rows = evaluate_states(space, Q_penalized, mu, cov_matrix, labels)
        penalized_feasible_rows = [row for row in penalized_rows if row["num_selected"] == budget]

        exact_best = feasible_rows[0]
        penalized_best = penalized_rows[0]
        penalized_feasible_best = penalized_feasible_rows[0]
        models[model_name] = {
            "Q_base": Q_base,
            "Q_penalized": Q_penalized,
            "feasible_rows": feasible_rows,
            "penalized_rows": penalized_rows,
            "penalized_feasible_rows": penalized_feasible_rows,
            "penalty_strength": penalty_strength,
            "exact_best": exact_best,
            "penalized_feasible_best": penalized_feasible_best,
        }

        print(
            f"{model_name:10s} | lambda*: {penalty_strength:.6f} | "
            f"Exact feasible: {exact_best['bitstring']} | Penalized optimum: {penalized_best['bitstring']}"
        )
        print(
            f"            BaseCost: {exact_best['cost']:.6f} | Return: {exact_best['port_return']:.4f} | "
            f"Risk: {exact_best['port_risk']:.4f} | {exact_best['assets']}"
        )
        print(
            f"            Penalized feasible cost of same optimum: {penalized_feasible_best['cost']:.6f}"
        )

    base_model = models["Base"]
    Q_base = base_model["Q_base"]
    Q_penalized = base_model["Q_penalized"]
    feasible_rows = base_model["feasible_rows"]
    penalized_rows = base_model["penalized_rows"]
    penalized_feasible_rows = base_model["penalized_feasible_rows"]

    print("\nTop exact feasible portfolios (hard budget constraint, base objective):")
    print_portfolios("", feasible_rows, top_n=10)

    all_penalized_costs = np.array([row["cost"] for row in penalized_rows], dtype=float)
    feasible_base_costs = np.array([row["cost"] for row in feasible_rows], dtype=float)
    feasible_penalized_costs = np.array([row["cost"] for row in penalized_feasible_rows], dtype=float)
    print("\nEnergy landscape summary:")
    print(f"  Base feasible optimum:              {feasible_rows[0]['cost']:.6f}")
    print(f"  Penalized feasible optimum:         {penalized_feasible_rows[0]['cost']:.6f}")
    print(f"  Penalized unconstrained optimum:    {penalized_rows[0]['cost']:.6f}")
    print(
        f"  Base feasible gap 1->2:             "
        f"{feasible_rows[1]['cost'] - feasible_rows[0]['cost']:.6f}"
    )
    print(
        "  Gap ratio (base feasible):         "
        f"{(feasible_rows[1]['cost'] - feasible_rows[0]['cost']) / (feasible_base_costs.max() - feasible_base_costs.min()) * 100:.2f}%"
    )

    plot_energy_landscape(all_penalized_costs, feasible_penalized_costs, plots_dir / "energy_landscape.png")
    print("Saved: plots/energy_landscape.png")

    print_section("SECTION 5: QUBO Scaling and Ising Coefficients")
    scale = choose_scale(Q_penalized)
    Q_scaled = Q_penalized * scale
    h_scaled, J_scaled = qubo_to_ising(Q_scaled)
    print(f"Budget penalty strength: {base_model['penalty_strength']:.6f}")
    print(f"Scale factor:            {scale:.4f}")
    print(f"h values:                {np.round(h_scaled, 4)}")
    print(f"Max RZ rotation at gamma=1: {np.degrees(2 * np.max(np.abs(h_scaled))):.1f} degrees")
    print(f"Max ZZ rotation at gamma=1: {np.degrees(2 * np.max(np.abs(J_scaled))):.1f} degrees")

    print_section("SECTION 6: Deterministic QAOA Optimization")
    scaled_costs = np.einsum("bi,ij,bj->b", space.states, Q_scaled, space.states)
    exact_qaoa = ExactQAOA(scaled_costs, n)
    qaoa_results = optimize_qaoa_exact(exact_qaoa, p_max=3, rng=rng)

    optimal_feasible_bitstring = feasible_rows[0]["bitstring"]
    optimal_index = space.bitstrings.index(optimal_feasible_bitstring)
    feasible_mask = space.hamming_weights == budget

    for p in sorted(qaoa_results):
        probabilities = qaoa_results[p]["probabilities"]
        feasible_mass = float(probabilities[feasible_mask].sum())
        optimal_prob = float(probabilities[optimal_index])
        best_feasible_idx = int(np.argmax(np.where(feasible_mask, probabilities, -1.0)))

        print(f"\np={p} exact expectation: {qaoa_results[p]['expected_cost']:.6f}")
        print(f"  Probability on exact optimum {optimal_feasible_bitstring}: {optimal_prob:.4f}")
        print(f"  Total feasible probability mass:                  {feasible_mass:.4f}")
        print(f"  Top feasible decoded portfolio: {space.bitstrings[best_feasible_idx]}")
        print_distribution_summary(
            title="  Exact probability distribution:",
            probabilities=probabilities,
            space=space,
            Q_primary=Q_penalized,
            primary_cost_label="PenCost",
            labels=labels,
            budget=budget,
            Q_secondary=Q_base,
            secondary_cost_label="BaseCost",
        )

    plot_loss_curves(
        qaoa_results,
        penalized_feasible_rows[0]["cost"] * scale,
        plots_dir / "loss_curves.png",
    )
    print("Saved: plots/loss_curves.png")

    print_section("SECTION 7: Bloqade Sampling with Exact-Trained Angles")
    bloqade_shots = 1000
    for p in sorted(qaoa_results):
        params = qaoa_results[p]["params"]
        gammas = params[:p].tolist()
        betas = params[p:].tolist()
        counts = sample_bloqade_distribution(Q_scaled, gammas, betas, shots=bloqade_shots)
        probabilities = np.array([counts[bitstring] for bitstring in space.bitstrings], dtype=float)
        print(f"\np={p} Bloqade samples")
        print_distribution_summary(
            title="  Sampled distribution:",
            probabilities=probabilities,
            space=space,
            Q_primary=Q_penalized,
            primary_cost_label="PenCost",
            labels=labels,
            budget=budget,
            Q_secondary=Q_base,
            secondary_cost_label="BaseCost",
            shots=bloqade_shots,
        )

    print_section("PIPELINE COMPLETE")


if __name__ == "__main__":
    main()
