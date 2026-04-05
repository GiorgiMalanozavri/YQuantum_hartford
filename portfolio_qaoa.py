"""
YQuantum 2026 — Capgemini x The Hartford Challenge
GOALCWRU Team
Complete Portfolio Optimization Pipeline
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import itertools
from collections import Counter
from scipy.optimize import minimize
from bloqade import squin
from bloqade.pyqrack import StackMemorySimulator

# ================================================================
# SECTION 1: DATA LOADING
# ================================================================
print("=" * 60)
print("SECTION 1: Loading Data")
print("=" * 60)

xlsx = pd.ExcelFile('investment_dataset_full.xlsx')
assets = pd.read_excel(xlsx, 'assets')
cov_df = pd.read_excel(xlsx, 'covariance', index_col=0)
corr_df = pd.read_excel(xlsx, 'correlation', index_col=0)
scenarios = pd.read_excel(xlsx, 'scenarios')

print(f"Assets: {assets.shape}")
print(f"Covariance: {cov_df.shape}")
print(f"Scenarios: {scenarios.shape}")

# ================================================================
# SECTION 2: ASSET SELECTION (Sharpe Ratio)
# ================================================================
print("\n" + "=" * 60)
print("SECTION 2: Asset Selection via Sharpe Ratio")
print("=" * 60)

risk_free = assets[assets['sector'] == 'Cash']['exp_return'].mean()
assets['sharpe'] = (assets['exp_return'] - risk_free) / assets['volatility']

print(f"Risk-free rate: {risk_free:.4f}")
print("\nBest Sharpe per sector:")
for sector in assets['sector'].unique():
    subset = assets[assets['sector'] == sector].sort_values('sharpe', ascending=False)
    best = subset.iloc[0]
    print(f"  {sector:20s} | {best['asset_id']} | Sharpe: {best['sharpe']:.4f} | "
          f"Return: {best['exp_return']:.4f} | Vol: {best['volatility']:.4f}")

selected_ids = ['A025', 'A043', 'A004', 'A047', 'A007', 'A018', 'A045', 'A038']
selected = assets[assets['asset_id'].isin(selected_ids)].set_index('asset_id').loc[selected_ids]

mu = selected['exp_return'].values
cov_matrix = cov_df.loc[selected_ids, selected_ids].values
corr_matrix = corr_df.loc[selected_ids, selected_ids].values

n = 8
labels = ['EqIntl', 'IGCr', 'EqUS', 'HYCr', 'Cash', 'GovB', 'RE', 'Infra']

# ================================================================
# SECTION 3: CORRELATION HEATMAP
# ================================================================
print("\n" + "=" * 60)
print("SECTION 3: Correlation Heatmap")
print("=" * 60)

plt.figure(figsize=(8, 6))
plt.imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1)
plt.colorbar(label='Correlation')
plt.xticks(range(8), labels, rotation=45)
plt.yticks(range(8), labels)
plt.title('Correlation Between Selected Assets')
for i in range(8):
    for j in range(8):
        plt.text(j, i, f'{corr_matrix[i,j]:.2f}', ha='center', va='center', fontsize=8)
plt.tight_layout()
plt.savefig('plots/correlation_heatmap.png', dpi=150)
plt.close()
print("Saved: plots/correlation_heatmap.png")

# ================================================================
# SECTION 4: QUBO CONSTRUCTION
# ================================================================
print("\n" + "=" * 60)
print("SECTION 4: QUBO Construction")
print("=" * 60)

q_risk = 0.5
budget = 4
penalty = 0.01

Q = np.zeros((n, n))
for i in range(n):
    for j in range(n):
        Q[i,j] += q_risk * cov_matrix[i,j]
        if i != j:
            Q[i,j] += 2 * penalty
    Q[i,i] += -mu[i] + penalty * (1 - 2 * budget)

print("QUBO matrix Q:")
print(np.round(Q, 6))

# ================================================================
# SECTION 5: INSURANCE PENALTIES (4 Model Variants)
# ================================================================
print("\n" + "=" * 60)
print("SECTION 5: Insurance Penalties")
print("=" * 60)

capital_charges = selected['capital_charge'].values
capital_norm = (capital_charges - capital_charges.min()) / (capital_charges.max() - capital_charges.min())

liquidity = selected['liquidity'].values
liquidity_norm = (liquidity - liquidity.min()) / (liquidity.max() - liquidity.min())
illiquidity_norm = 1 - liquidity_norm

gamma_cap = 0.02
eta_liq = 0.02

print("Asset penalties:")
for i in range(n):
    print(f"  {labels[i]:8s} | Capital: {capital_charges[i]:.3f} (norm: {capital_norm[i]:.2f}) | "
          f"Liquidity: {liquidity[i]} (illiq: {illiquidity_norm[i]:.2f})")

models = {}
for model_name, use_cap, use_liq in [('Base', False, False),
                                       ('Capital', True, False),
                                       ('Liquidity', False, True),
                                       ('Both', True, True)]:
    Q_model = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            Q_model[i,j] += q_risk * cov_matrix[i,j]
            if i != j:
                Q_model[i,j] += 2 * penalty
        Q_model[i,i] += -mu[i] + penalty * (1 - 2 * budget)
        if use_cap:
            Q_model[i,i] += gamma_cap * capital_norm[i]
        if use_liq:
            Q_model[i,i] += eta_liq * illiquidity_norm[i]

    best_cost = float('inf')
    best_bs = None
    for bits in itertools.product([0,1], repeat=n):
        x = np.array(bits)
        cost = x @ Q_model @ x
        if cost < best_cost:
            best_cost = cost
            best_bs = ''.join(map(str, bits))

    k = sum(int(b) for b in best_bs)
    assets_in = [labels[j] for j in range(n) if best_bs[j] == '1']
    models[model_name] = {'Q': Q_model, 'best_bs': best_bs, 'best_cost': best_cost, 'assets': assets_in}
    print(f"\n{model_name:10s} | Optimal: {best_bs} K={k} | Cost: {best_cost:.6f}")
    print(f"            Assets: {assets_in}")

# ================================================================
# SECTION 6: CLASSICAL BRUTE FORCE (Base Model)
# ================================================================
print("\n" + "=" * 60)
print("SECTION 6: Classical Brute Force")
print("=" * 60)

results = []
for bits in itertools.product([0, 1], repeat=n):
    x = np.array(bits)
    cost = x @ Q @ x
    port_return = (x * mu).sum()
    port_risk = np.sqrt(x @ cov_matrix @ x) if sum(bits) > 0 else 0
    results.append({
        'bitstring': ''.join(map(str, bits)),
        'cost': cost,
        'num_selected': sum(bits),
        'port_return': port_return,
        'port_risk': port_risk
    })

results.sort(key=lambda r: r['cost'])

print("TOP 10 PORTFOLIOS:")
for i, r in enumerate(results[:10]):
    assets_in = [labels[j] for j in range(n) if r['bitstring'][j] == '1']
    print(f"#{i+1:2d} | {r['bitstring']} | Cost: {r['cost']:.6f} | K={r['num_selected']} | "
          f"Return: {r['port_return']:.4f} | Risk: {r['port_risk']:.4f} | {assets_in}")

# Energy landscape
all_costs = [r['cost'] for r in results]
print(f"\nEnergy Landscape:")
print(f"  Best: {min(all_costs):.6f}")
print(f"  Gap 1->2: {results[1]['cost'] - results[0]['cost']:.6f}")
print(f"  Gap ratio: {(results[1]['cost'] - results[0]['cost'])/(max(all_costs)-min(all_costs))*100:.2f}%")

# ================================================================
# SECTION 7: ISING CONVERSION + SCALING
# ================================================================
print("\n" + "=" * 60)
print("SECTION 7: Ising Conversion and QUBO Scaling")
print("=" * 60)

scale = 50
Q_s = Q * scale

h = np.zeros(n)
for i in range(n):
    h[i] = -(1/2) * sum(Q_s[i,j] for j in range(n))
J = np.zeros((n, n))
for i in range(n):
    for j in range(i+1, n):
        J[i,j] = Q_s[i,j] / 2

print(f"Scale factor: {scale}")
print(f"h values: {np.round(h, 4)}")
print(f"Max RZ rotation at alpha=1: {2*max(abs(h)):.4f} rad = {np.degrees(2*max(abs(h))):.1f} degrees")
print(f"Max RX rotation at alpha=1: {2*J.max():.4f} rad = {np.degrees(2*J.max()):.1f} degrees")

# ================================================================
# SECTION 8: BLOQADE QAOA
# ================================================================
print("\n" + "=" * 60)
print("SECTION 8: Bloqade QAOA")
print("=" * 60)

def make_qaoa(Q_scaled, gamma, beta):
    n = len(Q_scaled)
    h_list = [-(1/2) * sum(Q_scaled[i,j] for j in range(n)) for i in range(n)]
    edge_u, edge_v, edge_w = [], [], []
    for i in range(n):
        for j in range(i+1, n):
            edge_u.append(i)
            edge_v.append(j)
            edge_w.append(Q_scaled[i,j] / 2)
    num_edges = len(edge_u)

    @squin.kernel
    def qaoa_kernel():
        q = squin.qalloc(n)
        for i in range(n):
            squin.h(q[i])
        for layer in range(len(gamma)):
            for e in range(num_edges):
                squin.h(q[edge_v[e]])
                squin.cz(q[edge_u[e]], q[edge_v[e]])
                squin.rx(2 * gamma[layer] * edge_w[e], q[edge_v[e]])
                squin.cz(q[edge_u[e]], q[edge_v[e]])
                squin.h(q[edge_v[e]])
            for i in range(n):
                squin.rz(2 * gamma[layer] * h_list[i], q[i])
            for i in range(n):
                squin.rx(2 * beta[layer], q[i])
        return squin.broadcast.measure(q)
    return qaoa_kernel

# Test
test = make_qaoa(Q_s, [0.5], [0.5])
sim = StackMemorySimulator(min_qubits=8)
task = sim.task(test)
r = task.run()
print(f"Bloqade test: {''.join(str(rv.value) for rv in r)}")

# ================================================================
# SECTION 9: QAOA OPTIMIZATION (p=1, 2, 3)
# ================================================================
print("\n" + "=" * 60)
print("SECTION 9: QAOA Optimization")
print("=" * 60)

cost_history = {}
qaoa_results = {}

for p in [1, 2, 3]:
    print(f"\n--- Optimizing p={p} ---")

    best_fun = float('inf')
    best_params = None
    best_hist = None

    for trial in range(5):
        history = []

        def make_objective(n_layers, hist_ref):
            def objective(params):
                gamma = params[:n_layers].tolist()
                beta = params[n_layers:].tolist()
                kernel = make_qaoa(Q_s, gamma, beta)
                sim = StackMemorySimulator(min_qubits=n)
                task = sim.task(kernel)
                total_cost = 0
                shots = 300
                for _ in range(shots):
                    r = task.run()
                    bs = ''.join(str(rv.value) for rv in r)
                    x = np.array([int(c) for c in bs])
                    total_cost += x @ Q_s @ x
                avg = total_cost / shots
                hist_ref.append(avg)
                return avg
            return objective

        x0 = np.random.uniform(0, 2*np.pi, 2*p)
        res = minimize(make_objective(p, history), x0, method='COBYLA',
                       options={'maxiter': 150})

        if res.fun < best_fun:
            best_fun = res.fun
            best_params = res.x
            best_hist = history.copy()
            print(f"  Trial {trial+1}: {res.fun:.4f} (new best)")

    cost_history[p] = best_hist

    # Final distribution
    kernel = make_qaoa(Q_s, best_params[:p].tolist(), best_params[p:].tolist())
    sim = StackMemorySimulator(min_qubits=n)
    task = sim.task(kernel)

    counts = Counter()
    for _ in range(2000):
        r = task.run()
        bs = ''.join(str(rv.value) for rv in r)
        counts[bs] += 1

    qaoa_results[p] = counts

    print(f"\n  p={p} Top 5:")
    for bs, count in counts.most_common(5):
        x = np.array([int(c) for c in bs])
        cost = x @ Q @ x
        assets_in = [labels[j] for j in range(n) if bs[j] == '1']
        print(f"    {bs} | {count}/2000 ({count/20:.1f}%) | Cost: {cost:.4f} | {assets_in}")

# ================================================================
# SECTION 10: PLOTS
# ================================================================
print("\n" + "=" * 60)
print("SECTION 10: Generating Plots")
print("=" * 60)

# Loss curves
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for idx, p in enumerate([1, 2, 3]):
    if p in cost_history:
        axes[idx].plot(cost_history[p], linewidth=1.5)
        axes[idx].set_title(f'p={p}')
        axes[idx].set_xlabel('Iteration')
        axes[idx].set_ylabel('Expected Cost (scaled)')
plt.suptitle('QAOA Optimization Convergence', fontsize=14)
plt.tight_layout()
plt.savefig('plots/loss_curves.png', dpi=150)
plt.close()
print("Saved: plots/loss_curves.png")

# Energy landscape
plt.figure(figsize=(10, 4))
plt.plot(sorted(all_costs), '.-', markersize=2)
plt.xlabel('Rank')
plt.ylabel('QUBO Cost')
plt.title('Energy Landscape (all 256 bitstrings)')
plt.axhline(y=all_costs[0], color='r', linestyle='--', label=f'Optimal: {min(all_costs):.4f}')
plt.legend()
plt.tight_layout()
plt.savefig('plots/energy_landscape.png', dpi=150)
plt.close()
print("Saved: plots/energy_landscape.png")

print("\n" + "=" * 60)
print("PIPELINE COMPLETE")
print("=" * 60)
