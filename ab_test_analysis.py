"""
A/B Test — Restaurant-list redesign (ETA + ratings) in a food-delivery app
Inspired by Wolt · fictional, synthetic data · not affiliated with Wolt.

Full experiment workflow:
  power analysis -> SRM check -> primary (conversion) -> secondary (AOV)
  -> guardrail (cancellations) -> segmentation w/ multiple-comparison control
  -> decision.

Run:  python ab_test_analysis.py
"""
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import (
    proportions_ztest, confint_proportions_2indep, proportion_effectsize)
from statsmodels.stats.power import NormalIndPower
import matplotlib.pyplot as plt
from pathlib import Path

RNG = np.random.default_rng(42)
ASSETS = Path(__file__).parent / "assets"
ASSETS.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False})
A_COL, B_COL = "#94A3B8", "#3B6FB5"

# ── 1. Design & power analysis ────────────────────────────────────────────
BASELINE_CONV = 0.118        # current session->order conversion
MDE_ABS       = 0.012        # smallest effect worth detecting: +1.2pp
ALPHA, POWER  = 0.05, 0.80

eff = proportion_effectsize(BASELINE_CONV + MDE_ABS, BASELINE_CONV)
n_per_arm = NormalIndPower().solve_power(eff, power=POWER, alpha=ALPHA,
                                         ratio=1, alternative="two-sided")
n_per_arm = int(np.ceil(n_per_arm))
print(f"[power] to detect {MDE_ABS:+.1%} from {BASELINE_CONV:.1%} "
      f"(alpha={ALPHA}, power={POWER}): need ~{n_per_arm:,} users / arm")

# ── 2. Synthetic experiment (known ground truth, then analysed blind) ──────
N = int(n_per_arm * 1.12)                       # ran slightly longer
TRUE = {"A": {"conv": 0.118, "aov": 24.5, "cancel": 0.061},
        "B": {"conv": 0.140, "aov": 24.8, "cancel": 0.059}}   # B truly better
SEG_LIFT = {"new": 0.030, "returning": 0.017}   # effect stronger for new users

def make_arm(group, n):
    seg = RNG.choice(["new", "returning"], size=n, p=[0.4, 0.6])
    base = TRUE[group]["conv"]
    if group == "B":
        p = np.where(seg == "new", TRUE["A"]["conv"] + SEG_LIFT["new"],
                     TRUE["A"]["conv"] + SEG_LIFT["returning"])
    else:
        p = np.full(n, base)
    converted = RNG.random(n) < p
    aov = RNG.lognormal(np.log(TRUE[group]["aov"]) - 0.45**2 / 2, 0.45, n)
    order_value = np.where(converted, aov.round(2), np.nan)
    cancelled = converted & (RNG.random(n) < TRUE[group]["cancel"])
    day = RNG.integers(1, 15, n)                 # 14-day run
    return pd.DataFrame({"group": group, "segment": seg, "converted": converted,
                         "order_value": order_value, "cancelled": cancelled, "day": day})

df = pd.concat([make_arm("A", N), make_arm("B", N)], ignore_index=True)
print(f"[data] {len(df):,} users · A={N:,} B={N:,} · 14-day run\n")

# ── 3. Sample Ratio Mismatch (SRM) sanity check ───────────────────────────
counts = df["group"].value_counts()
chi, p_srm = stats.chisquare([counts["A"], counts["B"]])
print(f"[SRM] A={counts['A']:,} B={counts['B']:,}  chi2 p={p_srm:.3f} "
      f"-> {'OK (balanced)' if p_srm > 0.01 else 'MISMATCH!'}\n")

# ── 4. Primary metric: conversion ─────────────────────────────────────────
def conv(g):
    s = df[df.group == g]["converted"]
    return s.sum(), len(s), s.mean()

cA, nA, pA = conv("A")
cB, nB, pB = conv("B")
z, p_val = proportions_ztest([cB, cA], [nB, nA])
lo, hi = confint_proportions_2indep(cB, nB, cA, nA, method="wald", compare="diff")
rel = (pB - pA) / pA
print("[PRIMARY · conversion]")
print(f"  A = {pA:.3%}   B = {pB:.3%}   abs diff = {pB-pA:+.3%}  ({rel:+.1%} relative)")
print(f"  95% CI on diff = [{lo:+.3%}, {hi:+.3%}]   z={z:.2f}  p={p_val:.4f}")
print(f"  practical: CI lower bound {lo:+.3%} vs MDE {MDE_ABS:+.1%} -> "
      f"{'clears MDE' if lo >= MDE_ABS else 'below MDE (statistically sig but small)'}\n")

# ── 5. Secondary / guardrail: AOV (continuous, right-skewed) ──────────────
av_A = df[(df.group == "A") & df.converted]["order_value"]
av_B = df[(df.group == "B") & df.converted]["order_value"]
t, p_aov = stats.ttest_ind(av_B, av_A, equal_var=False)        # Welch
u, p_mw = stats.mannwhitneyu(av_B, av_A, alternative="two-sided")
boot = [RNG.choice(av_B, len(av_B)).mean() - RNG.choice(av_A, len(av_A)).mean()
        for _ in range(2000)]
blo, bhi = np.percentile(boot, [2.5, 97.5])
print("[SECONDARY · AOV, among orders]")
print(f"  A = EUR{av_A.mean():.2f}   B = EUR{av_B.mean():.2f}   diff = EUR{av_B.mean()-av_A.mean():+.2f}")
print(f"  Welch p={p_aov:.3f}  Mann-Whitney p={p_mw:.3f}  bootstrap 95% CI=[{blo:+.2f},{bhi:+.2f}]\n")

# ── 6. Guardrail: cancellation rate (among orders) ────────────────────────
def cancel(g):
    o = df[(df.group == g) & df.converted]
    return o["cancelled"].sum(), len(o), o["cancelled"].mean()
xA, oA, rA = cancel("A")
xB, oB, rB = cancel("B")
_, p_can = proportions_ztest([xB, xA], [oB, oA])
print("[GUARDRAIL · cancellations]")
print(f"  A = {rA:.2%}   B = {rB:.2%}   p={p_can:.3f} -> "
      f"{'no harm' if p_can > 0.05 else 'WATCH'}\n")

# ── 7. Segmentation w/ multiple-comparison control (Sidak, 2 tests) ───────
m = 2
alpha_sidak = 1 - (1 - ALPHA) ** (1 / m)
print(f"[SEGMENTS] Sidak-corrected alpha = {alpha_sidak:.4f} (for {m} tests)")
seg_rows = []
for seg in ["new", "returning"]:
    d = df[df.segment == seg]
    a = d[d.group == "A"]["converted"]; b = d[d.group == "B"]["converted"]
    _, pp = proportions_ztest([b.sum(), a.sum()], [len(b), len(a)])
    dlo, dhi = confint_proportions_2indep(b.sum(), len(b), a.sum(), len(a),
                                          method="wald", compare="diff")
    sig = "SIG" if pp < alpha_sidak else "ns"
    seg_rows.append((seg, a.mean(), b.mean(), b.mean()-a.mean(), dlo, dhi, pp, sig))
    print(f"  {seg:10s} A={a.mean():.2%} B={b.mean():.2%} diff={b.mean()-a.mean():+.2%} "
          f"CI=[{dlo:+.2%},{dhi:+.2%}] p={pp:.4f} -> {sig}")

# ── 8. Plots ──────────────────────────────────────────────────────────────
# conversion w/ 95% CI
fig, ax = plt.subplots(figsize=(4.2, 3.4))
for i, (g, c, n, col) in enumerate([("A (control)", cA, nA, A_COL), ("B (variant)", cB, nB, B_COL)]):
    p = c / n; se = np.sqrt(p * (1 - p) / n)
    ax.bar(i, p, color=col, width=0.6)
    ax.errorbar(i, p, yerr=1.96 * se, color="#1E293B", capsize=6, lw=1.5)
    ax.text(i, p + 1.96*se + 0.004, f"{p:.1%}", ha="center", fontweight="bold")
ax.set_xticks([0, 1]); ax.set_xticklabels(["A (control)", "B (variant)"])
ax.set_ylabel("Session → order conversion"); ax.set_ylim(0, max(pA, pB)*1.25)
ax.set_title("Primary metric: conversion (95% CI)")
fig.tight_layout(); fig.savefig(ASSETS / "conversion.png"); plt.close(fig)

# AOV distribution by group (guardrail / secondary)
fig, ax = plt.subplots(figsize=(5.2, 3.2))
ax.hist(av_A.clip(upper=80), bins=40, color=A_COL, alpha=0.6, label="A (control)")
ax.hist(av_B.clip(upper=80), bins=40, color=B_COL, alpha=0.6, label="B (variant)")
ax.axvline(av_A.mean(), color="#475569", ls="--", lw=1.5, label=f"means: €{av_A.mean():.1f} / €{av_B.mean():.1f}")
ax.axvline(av_B.mean(), color=B_COL, ls="--", lw=1.5)
ax.set_title("Order value distribution — guardrail (AOV not down)")
ax.set_xlabel("Order value (EUR)"); ax.set_ylabel("Orders"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(ASSETS / "aov.png"); plt.close(fig)

# segment forest plot
fig, ax = plt.subplots(figsize=(5.2, 3.0))
labels = ["Overall"] + [r[0] for r in seg_rows]
diffs = [pB - pA] + [r[3] for r in seg_rows]
los = [lo] + [r[4] for r in seg_rows]; his = [hi] + [r[5] for r in seg_rows]
y = np.arange(len(labels))[::-1]
ax.errorbar(diffs, y, xerr=[np.array(diffs)-np.array(los), np.array(his)-np.array(diffs)],
            fmt="o", color=B_COL, capsize=4, lw=1.5, markersize=7)
ax.axvline(0, color="#CBD5E1", lw=1); ax.axvline(MDE_ABS, color="#E59820", ls="--", lw=1)
ax.set_yticks(y); ax.set_yticklabels(labels)
ax.xaxis.set_major_formatter(lambda x, _: f"{x:+.1%}")
ax.set_xlabel("Absolute conversion lift (95% CI)  ·  dashed = MDE")
ax.set_title("Effect by segment")
fig.tight_layout(); fig.savefig(ASSETS / "segments.png"); plt.close(fig)

# ── 9. Decision ───────────────────────────────────────────────────────────
ship = (p_val < ALPHA) and (lo > 0) and (p_can > 0.05) and (blo > -0.5)
print("\n[DECISION]")
print(f"  Primary significant: {p_val < ALPHA} (p={p_val:.4f})")
print(f"  Effect direction positive & CI excludes 0: {lo > 0}")
print(f"  Guardrails OK (no cancel harm, AOV not down): {p_can > 0.05 and blo > -0.5}")
print(f"  --> {'SHIP variant B' if ship else 'HOLD / iterate'}")
print(f"\nplots saved to {ASSETS}")
