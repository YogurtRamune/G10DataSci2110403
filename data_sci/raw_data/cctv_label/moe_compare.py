"""Compute and visualize MoE comparison: ideal (n=100/cam) vs real (pool-limited).

Formula: MoE = z * sqrt(p(1-p)/n), z=1.96 for 95% CI
Bernoulli: 1 = target bus (ordinary/ac/euro2), 0 = skip (not_bus)

Usage: python3 moe_compare.py
Outputs: moe_compare.png next to this script.
"""
import csv, math, os
import matplotlib.pyplot as plt
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, 'claude_thaibus_labeled.csv')
OUT = os.path.join(HERE, 'moe_compare.png')

TARGET = {'ordinary', 'ac', 'euro2'}
Z = 1.96

def moe(p, n):
    return Z * math.sqrt(p * (1 - p) / n) if n > 0 else float('nan')

# ---- load ----
rows = list(csv.DictReader(open(CSV, encoding='utf-8')))
per_cam = {}
for r in rows:
    cam = r['file'].split('/')[0]
    per_cam.setdefault(cam, []).append(r['livery'])

# ---- compute per-cam p and MoE ----
real = []    # (cam, n, p, moe)
ideal = []   # (cam, n=100, p, moe)
for cam, livs in per_cam.items():
    n = len(livs)
    k = sum(1 for l in livs if l in TARGET)
    p = k / n
    real.append((cam, n, p, moe(p, n)))
    ideal.append((cam, 100, p, moe(p, 100)))

# ---- pooled across all cams ----
N_real = sum(n for _, n, _, _ in real)
tgt_real = sum(round(p * n) for _, n, p, _ in real)
p_pooled = tgt_real / N_real
pooled_real_moe = moe(p_pooled, N_real)
pooled_ideal_moe = moe(p_pooled, 99 * 100)

print(f'Pooled: p={p_pooled:.4f}')
print(f'  Real N={N_real}  MoE=+-{pooled_real_moe*100:.3f}%')
print(f'  Ideal N=9900     MoE=+-{pooled_ideal_moe*100:.3f}%')

# ---- plot ----
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# (A) per-cam MoE scatter: real vs ideal
real_sorted = sorted(real, key=lambda x: x[1])
cams = [r[0] for r in real_sorted]
real_moe = [r[3] * 100 for r in real_sorted]
ideal_moe = [moe(r[2], 100) * 100 for r in real_sorted]
x = range(len(cams))

ax = axes[0]
ax.plot(x, real_moe, 'o-', color='crimson', label='Real (pool-limited)', markersize=4, alpha=0.8)
ax.plot(x, ideal_moe, 's--', color='steelblue', label='Ideal (n=100/cam)', markersize=4, alpha=0.6)
ax.axhline(pooled_real_moe * 100, color='crimson', ls=':', alpha=0.5,
           label=f'Pooled real +-{pooled_real_moe*100:.2f}%')
ax.axhline(pooled_ideal_moe * 100, color='steelblue', ls=':', alpha=0.5,
           label=f'Pooled ideal +-{pooled_ideal_moe*100:.2f}%')
ax.set_xlabel('Camera (sorted by real n)')
ax.set_ylabel('MoE  (percentage points, 95% CI)')
ax.set_title('Per-camera MoE: real vs ideal')
ax.legend(loc='upper right', fontsize=9)
ax.grid(alpha=0.3)

# (B) MoE vs n curve, with worst case (p=0.5) and realistic (p=0.97)
ns = list(range(10, 10001, 10))
moe_worst = [moe(0.5, n) * 100 for n in ns]
moe_real = [moe(p_pooled, n) * 100 for n in ns]

ax = axes[1]
ax.plot(ns, moe_worst, color='gray', label='Worst case (p=0.5)')
ax.plot(ns, moe_real, color='crimson', label=f'Realistic (p={p_pooled:.3f})')
ax.axvline(N_real, color='crimson', ls=':', alpha=0.6, label=f'Real N={N_real}')
ax.axvline(9900, color='steelblue', ls=':', alpha=0.6, label='Ideal N=9,900')
ax.axhline(pooled_real_moe * 100, color='crimson', ls=':', alpha=0.4)
ax.axhline(pooled_ideal_moe * 100, color='steelblue', ls=':', alpha=0.4)
ax.set_xlabel('Sample size n (log scale)')
ax.set_ylabel('MoE  (percentage points, 95% CI)')
ax.set_title(r'$MoE = 1.96\sqrt{p(1-p)/n}$ (Wald, 95% CI)')
ax.set_xscale('log')
ax.legend(loc='upper right', fontsize=9)
ax.grid(alpha=0.3, which='both')

plt.suptitle(f'Bernoulli(p) analysis: target bus = ordinary/ac/euro2 vs skip\n'
             f'Pooled p={p_pooled*100:.2f}%, real N={N_real}, ideal N=9900',
             fontsize=11)
plt.tight_layout()
plt.savefig(OUT, dpi=120, bbox_inches='tight')
print(f'wrote {OUT}')
