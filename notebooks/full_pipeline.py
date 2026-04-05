"""
YQuantum 2026 - Capgemini x The Hartford Challenge
GOALCWRU Team
Complete Portfolio Optimization Pipeline
"""

# ============================================================
# CELL 1: IMPORTS AND DATA LOADING
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import itertools
from collections import Counter
from scipy.optimize import minimize
from bloqade import squin
from bloqade.pyqrack import StackMemorySimulator

# Load all data from the Hartford workbook
xlsx = pd.ExcelFile('investment_dataset_full.xlsx')
assets = pd.read_excel(xlsx, 'assets')
cov_df = pd.read_excel(xlsx, 'covariance', index_col=0)
corr_df = pd.read_excel(xlsx, 'correlation', index_col=0)
scenarios = pd.read_excel(xlsx, 'scenarios')

print(f"Assets: {assets.shape}")
print(f"Covariance: {cov_df.shape}")
print(f"Scenarios: {scenarios.shape}")

# ============================================================
# CELL 2: SHARPE RATIO AND ASSET SELECTION
# ============================================================

# Risk-free rate = average Cash return
risk_free = assets[assets['sector'] == 'Cash']['exp_return'].mean()
assets['sharpe'] = (assets['exp_return'] - risk_free) / assets['volatility']

# Best Sharpe per sector
print("Best asset per sector:")
for sector in assets['sector'].unique():
    subset = assets[assets['sector'] == sector].sort_values('sharpe', ascending=False)
    best = subset.iloc[0]
    print(f"  {sector:20s} | {best['asset_id']} | Sharpe: {best['sharpe']:.4f} | Return: {best['exp_return']:.4f} | Vol: {best['volatility']:.4f}")

# Select our 8 assets
selected_ids = ['A025', 'A043', 'A004', 'A047', 'A007', 'A018', 'A045', 'A038']
selected = assets[assets['asset_id'].isin(selected_ids)].set_index('asset_id').loc[selected_ids]

mu = selected['exp_return'].values
cov_matrix = cov_df.loc[selected_ids, selected_ids].values
corr_matrix = corr_df.loc[selected_ids, selected_ids].values

n = 8
labels = ['EqIntl', 'IGCr', 'EqUS', 'HYCr', 'Cash', 'GovB', 'RE', 'Infra']

print(f"\nReturns: {np.round(mu, 4)}")
print(f"Covariance symmetric: {np.allclose(cov_matrix, cov_matrix.T)}")

# ============================================================
# CELL 3: CORRELATION HEATMAP
# ============================================================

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
plt.savefig('figures/correlation_heatmap.png', dpi=150)
plt.show()

# ============================================================
# CELL 4: QUBO CONSTRUCTION
# ============================================================

q_risk = 0.5    # risk aversion
budget = 4      # select 4 out of 8
penalty = 0.01  # budget constraint penalty

Q = np.zeros((n, n))
for i in range(n):
    for j in range(n):
        Q[i,j] += q_risk * cov_matrix[i,j]
        if i != j:
            Q[i,j] += 2 * penalty
    Q[i,i] += -mu[i] + penalty * (1 - 2 * budget)

print("QUBO matrix:")
print(np.round(Q, 6))

# ============================================================
# CELL 5: INSURANCE PENALTIES
# ============================================================

# Capital charges and liquidity from the dataset
capital_charges = selected['capital_charge'].values
capital_norm = (capital_charges - capital_charges.min()) / (capital_charges.max() - capital_charges.min())

liquidity = selected['liquidity'].values
liquidity_norm = (liquidity - liquidity.min()) / (liquidity.max() - liquidity.min())
illiquidity_norm = 1 - liquidity_norm

print("Insurance penalties:")
for i in range(n):
    print(f"  {labels[i]:8s} | Capital: {capital_charges[i]:.3f} (norm: {capital_norm[i]:.2f}) | "
          f"Liquidity: {liquidity[i]} (illiq: {illiquidity_norm[i]:.2f})")

# Build 4 model variants
gamma_cap = 0.02
eta_liq = 0.02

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
    print(f"\n{model_name:10s} | {best_bs} K={k} | Cost: {best_cost:.6f} | {assets_in}")

# ============================================================
# CELL 6: CLASSICAL BRUTE FORCE
# ============================================================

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

print("TOP 10 PORTFOLIOS (Classical Brute Force):")
for i, r in enumerate(results[:10]):
    assets_in = [labels[j] for j in range(n) if r['bitstring'][j] == '1']
    print(f"#{i+1:2d} | {r['bitstring']} | Cost: {r['cost']:.6f} | K={r['num_selected']} | "
          f"Return: {r['port_return']:.4f} | Risk: {r['port_risk']:.4f} | {assets_in}")

# ============================================================
# CELL 7: ENERGY LANDSCAPE ANALYSIS
# ============================================================

all_costs = [r['cost'] for r in results]

print(f"\nEnergy landscape:")
print(f"  Best cost:  {all_costs[0]:.6f}")
print(f"  2nd best:   {all_costs[1]:.6f}")
print(f"  Gap 1->2:   {all_costs[1]-all_costs[0]:.6f}")
print(f"  Gap ratio:  {(all_costs[1]-all_costs[0])/(max(all_costs)-min(all_costs))*100:.2f}%")

plt.figure(figsize=(10, 4))
plt.plot(sorted(all_costs), '.-')
plt.xlabel('Rank')
plt.ylabel('QUBO Cost')
plt.title('Energy Landscape (all 256 bitstrings)')
plt.axhline(y=all_costs[0], color='r', linestyle='--', label=f'Optimal: {all_costs[0]:.4f}')
plt.legend()
plt.tight_layout()
plt.savefig('figures/energy_landscape.png', dpi=150)
plt.show()

# ============================================================
# CELL 8: BLOQADE QAOA CIRCUIT
# ============================================================

# Scale QUBO for meaningful rotation angles
scale = 50
Q_s = Q * scale

# Verify scaling doesn't change the answer
best_cost_scaled = float('inf')
best_bs_scaled = None
for bits in itertools.product([0,1], repeat=n):
    x = np.array(bits)
    cost = x @ Q_s @ x
    if cost < best_cost_scaled:
        best_cost_scaled = cost
        best_bs_scaled = ''.join(map(str, bits))
print(f"Scaled optimal: {best_bs_scaled} (unchanged: {best_bs_scaled == results[0]['bitstring']})")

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

# ============================================================
# CELL 9: QAOA OPTIMIZATION WITH LOSS TRACKING
# ============================================================

cost_history = {}

for p in [1, 2, 3]:
    print(f"\n=== Optimizing p={p} ===")
    history = []

    def make_objective(n_layers):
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
            history.append(avg)
            if len(history) % 10 == 0:
                print(f"  Iter {len(history)}: {avg:.4f}")
            return avg
        return objective

    best_fun = float('inf')
    best_params = None
    best_hist = None

    for trial in range(5):
        history = []
        x0 = np.random.uniform(0, 2*np.pi, 2*p)
        res = minimize(make_objective(p), x0, method='COBYLA',
                       options={'maxiter': 150})
        if res.fun < best_fun:
            best_fun = res.fun
            best_params = res.x
            best_hist = history.copy()
            print(f"  Trial {trial+1}: {res.fun:.4f} (new best)")

    cost_history[p] = best_hist

    # Final distribution with 2000 shots
    kernel = make_qaoa(Q_s, best_params[:p].tolist(), best_params[p:].tolist())
    sim = StackMemorySimulator(min_qubits=n)
    task = sim.task(kernel)
    counts = Counter()
    for _ in range(2000):
        r = task.run()
        bs = ''.join(str(rv.value) for rv in r)
        counts[bs] += 1

    print(f"\n  p={p} Top 5:")
    for bs, count in counts.most_common(5):
        x = np.array([int(c) for c in bs])
        cost = x @ Q @ x
        assets_in = [labels[j] for j in range(n) if bs[j] == '1']
        print(f"    {bs} | {count}/2000 ({count/20:.1f}%) | Cost: {cost:.4f} | {assets_in}")

# ============================================================
# CELL 10: LOSS CURVES
# ============================================================

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for idx, p in enumerate([1, 2, 3]):
    if p in cost_history and cost_history[p]:
        axes[idx].plot(cost_history[p], linewidth=1.5)
        axes[idx].set_title(f'p={p}')
        axes[idx].set_xlabel('Iteration')
        axes[idx].set_ylabel('Expected Cost (scaled)')
        axes[idx].axhline(y=best_cost_scaled, color='r', linestyle='--', alpha=0.5, label='Optimal')
        axes[idx].legend(fontsize=8)
plt.suptitle('QAOA Optimization Convergence', fontsize=14)
plt.tight_layout()
plt.savefig('figures/loss_curves.png', dpi=150)
plt.show()

# ============================================================
# CELL 11: NOISE ANALYSIS
# ============================================================

def make_qaoa_noisy(Q_scaled, gamma, beta, noise_p=0.01):
    n = len(Q_scaled)
    h_list = [-(1/2) * sum(Q_scaled[i,j] for j in range(n)) for i in range(n)]
    edge_u, edge_v, edge_w = [], [], []
    for i in range(n):
        for j in range(i+1, n):
            edge_u.append(i)
            edge_v.append(j)
            edge_w.append(Q_scaled[i,j] / 2)
    num_edges = len(edge_u)
    p_noise = noise_p

    @squin.kernel
    def qaoa_kernel():
        q = squin.qalloc(n)
        for i in range(n):
            squin.h(q[i])
        for layer in range(len(gamma)):
            for e in range(num_edges):
                squin.h(q[edge_v[e]])
                squin.cz(q[edge_u[e]], q[edge_v[e]])
                squin.depolarize2(p_noise, q[edge_u[e]], q[edge_v[e]])
                squin.rx(2 * gamma[layer] * edge_w[e], q[edge_v[e]])
                squin.depolarize(p=p_noise, qubit=q[edge_v[e]])
                squin.cz(q[edge_u[e]], q[edge_v[e]])
                squin.depolarize2(p_noise, q[edge_u[e]], q[edge_v[e]])
                squin.h(q[edge_v[e]])
            for i in range(n):
                squin.rz(2 * gamma[layer] * h_list[i], q[i])
                squin.depolarize(p=p_noise, qubit=q[i])
            for i in range(n):
                squin.rx(2 * beta[layer], q[i])
                squin.depolarize(p=p_noise, qubit=q[i])
        return squin.broadcast.measure(q)
    return qaoa_kernel

# Use best p=2 parameters
best_p2_gamma = best_params[:2].tolist()  # from last run
best_p2_beta = best_params[2:].tolist()

noise_levels = [0.0, 0.005, 0.01, 0.02, 0.05, 0.1]
mean_costs_noise = []

for noise_p in noise_levels:
    if noise_p == 0:
        kernel = make_qaoa(Q_s, best_p2_gamma, best_p2_beta)
    else:
        kernel = make_qaoa_noisy(Q_s, best_p2_gamma, best_p2_beta, noise_p)
    sim = StackMemorySimulator(min_qubits=n)
    task = sim.task(kernel)
    costs = []
    for _ in range(500):
        r = task.run()
        bs = ''.join(str(rv.value) for rv in r)
        x = np.array([int(c) for c in bs])
        costs.append(x @ Q @ x)
    mc = np.mean(costs)
    mean_costs_noise.append(mc)
    print(f"Noise: {noise_p:.3f} | Mean cost: {mc:.4f}")

plt.figure(figsize=(8, 5))
plt.plot(noise_levels, mean_costs_noise, 'o-', linewidth=2)
plt.axhline(y=all_costs[0], color='r', linestyle='--', label='Optimal')
plt.axhline(y=np.mean(all_costs), color='gray', linestyle='--', label='Random baseline')
plt.xlabel('Noise Level (depolarizing probability)')
plt.ylabel('Mean QUBO Cost')
plt.title('QAOA Performance vs Hardware Noise')
plt.legend()
plt.tight_layout()
plt.savefig('figures/noise_analysis.png', dpi=150)
plt.show()
