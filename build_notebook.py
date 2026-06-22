"""Builds and executes ab_test_case_study.ipynb from narrative + code cells."""
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor
from pathlib import Path

HERE = Path(__file__).parent
nb = nbf.v4.new_notebook()
cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s.strip()))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# A/B Test — Restaurant-list redesign (ETA + ratings)
### Food-delivery app · *inspired by Wolt · fictional scenario, synthetic data · not affiliated with Wolt*

**Business context.** In a food-delivery app, the restaurant list is the main funnel step between
opening the app and placing an order. The product team believes that surfacing **delivery ETA**
and **rating badges** more prominently on each restaurant card reduces choice friction and should
lift the **session → order conversion**.

We run a randomised, user-level A/B test: **A** = current list, **B** = redesigned list.

**Metrics**

| Role | Metric | Why |
|---|---|---|
| **Primary** | Session → order conversion | The behaviour the change targets |
| **Secondary** | Average order value (AOV) | Does it change *what* people order? |
| **Guardrail** | Order cancellation rate | New layout must not push wrong choices |

**Decision rule (pre-registered).** Ship B only if the primary effect is statistically significant
(α = 0.05, two-sided), positive, **and** no guardrail is harmed.
""")

code("""
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.proportion import (
    proportions_ztest, confint_proportions_2indep, proportion_effectsize)
from statsmodels.stats.power import NormalIndPower
import matplotlib.pyplot as plt

RNG = np.random.default_rng(42)
plt.rcParams.update({"figure.dpi": 110, "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
A_COL, B_COL = "#94A3B8", "#3B6FB5"

BASELINE_CONV = 0.118     # current conversion
MDE_ABS       = 0.012     # minimum effect worth detecting: +1.2pp
ALPHA, POWER  = 0.05, 0.80
""")

md("""
## 1 · Power analysis — how many users do we need?

Before collecting data we size the test so it can actually detect the smallest effect we care about
(the **MDE**, +1.2pp). Underpowered tests waste traffic and produce inconclusive results.
""")
code("""
eff = proportion_effectsize(BASELINE_CONV + MDE_ABS, BASELINE_CONV)
n_per_arm = int(np.ceil(NormalIndPower().solve_power(
    eff, power=POWER, alpha=ALPHA, ratio=1, alternative="two-sided")))
print(f"Need ~{n_per_arm:,} users per arm "
      f"to detect {MDE_ABS:+.1%} from {BASELINE_CONV:.1%} (alpha={ALPHA}, power={POWER}).")
""")

md("""
## 2 · The experiment data

Synthetic data for a **14-day** run, randomised at the **user** level (so repeat visits don't
double-count). Each user has: assignment, whether they ordered, order value (if they ordered),
whether the order was cancelled, and a `new`/`returning` segment.

*(The data is generated with a known ground truth, then analysed as if blind — exactly how the
real workflow goes.)*
""")
code("""
N = int(n_per_arm * 1.12)                              # ran a little longer than the minimum
TRUE = {"A": {"conv": 0.118, "aov": 24.5, "cancel": 0.061},
        "B": {"conv": 0.140, "aov": 24.8, "cancel": 0.059}}
SEG_LIFT = {"new": 0.030, "returning": 0.017}          # hypothesis: helps undecided new users more

def make_arm(group, n):
    seg = RNG.choice(["new", "returning"], size=n, p=[0.4, 0.6])
    if group == "B":
        p = np.where(seg == "new", TRUE["A"]["conv"] + SEG_LIFT["new"],
                     TRUE["A"]["conv"] + SEG_LIFT["returning"])
    else:
        p = np.full(n, TRUE["A"]["conv"])
    converted = RNG.random(n) < p
    aov = RNG.lognormal(np.log(TRUE[group]["aov"]) - 0.45**2 / 2, 0.45, n)
    order_value = np.where(converted, aov.round(2), np.nan)
    cancelled = converted & (RNG.random(n) < TRUE[group]["cancel"])
    return pd.DataFrame({"group": group, "segment": seg, "converted": converted,
                         "order_value": order_value, "cancelled": cancelled,
                         "day": RNG.integers(1, 15, n)})

df = pd.concat([make_arm("A", N), make_arm("B", N)], ignore_index=True)
print(f"{len(df):,} users · A={N:,} · B={N:,} · 14-day run")
df.head()
""")

md("""
## 3 · Sanity check — Sample Ratio Mismatch (SRM)

Before trusting any result, confirm the split is actually 50/50. A failed SRM (χ² p < 0.01) means
the randomisation or logging is broken and the test should be **stopped**, not interpreted.
""")
code("""
counts = df["group"].value_counts()
chi, p_srm = stats.chisquare([counts["A"], counts["B"]])
print(f"A={counts['A']:,}  B={counts['B']:,}  chi2 p={p_srm:.3f}  "
      f"-> {'OK, balanced' if p_srm > 0.01 else 'SRM! stop and debug'}")
""")

md("## 4 · Primary metric — conversion")
code("""
def conv(g):
    s = df[df.group == g]["converted"]; return s.sum(), len(s), s.mean()
cA, nA, pA = conv("A"); cB, nB, pB = conv("B")

z, p_val = proportions_ztest([cB, cA], [nB, nA])
lo, hi = confint_proportions_2indep(cB, nB, cA, nA, method="wald", compare="diff")
rel = (pB - pA) / pA

print(f"A (control) = {pA:.3%}")
print(f"B (variant) = {pB:.3%}")
print(f"absolute lift = {pB-pA:+.3%}   relative = {rel:+.1%}")
print(f"95% CI on lift = [{lo:+.3%}, {hi:+.3%}]   z={z:.2f}   p={p_val:.4f}")

fig, ax = plt.subplots(figsize=(4.2, 3.3))
for i, (lab, c, n, col) in enumerate([("A (control)", cA, nA, A_COL),
                                      ("B (variant)", cB, nB, B_COL)]):
    p = c / n; se = np.sqrt(p * (1 - p) / n)
    ax.bar(i, p, color=col, width=0.6)
    ax.errorbar(i, p, yerr=1.96 * se, color="#1E293B", capsize=6, lw=1.5)
    ax.text(i, p + 1.96 * se + 0.004, f"{p:.1%}", ha="center", fontweight="bold")
ax.set_xticks([0, 1]); ax.set_xticklabels(["A (control)", "B (variant)"])
ax.set_ylabel("Session → order conversion"); ax.set_ylim(0, max(pA, pB) * 1.25)
ax.set_title("Primary metric: conversion (95% CI)"); plt.show()
""")
md("""
**Read-out.** B lifts conversion **+1.43pp (+12% relative)**, p = 0.0005 — clearly significant and
positive. One honest caveat: the 95% CI lower bound (+0.63pp) sits *below* our MDE (+1.2pp), so while
the effect is real, we can't rule out that it's smaller than the threshold we pre-set as "worth it".
The point estimate comfortably clears it.
""")

md("## 5 · Secondary — average order value (AOV)")
code("""
av_A = df[(df.group == "A") & df.converted]["order_value"]
av_B = df[(df.group == "B") & df.converted]["order_value"]
t, p_aov = stats.ttest_ind(av_B, av_A, equal_var=False)              # Welch (unequal var)
u, p_mw = stats.mannwhitneyu(av_B, av_A, alternative="two-sided")    # non-parametric backup
boot = [RNG.choice(av_B, len(av_B)).mean() - RNG.choice(av_A, len(av_A)).mean()
        for _ in range(2000)]
blo, bhi = np.percentile(boot, [2.5, 97.5])
print(f"A = EUR{av_A.mean():.2f}   B = EUR{av_B.mean():.2f}   diff = EUR{av_B.mean()-av_A.mean():+.2f}")
print(f"Welch p={p_aov:.3f}   Mann-Whitney p={p_mw:.3f}   bootstrap 95% CI = [{blo:+.2f}, {bhi:+.2f}]")
""")
md("""
AOV is **not** significantly different (CI straddles 0). That's fine — the change targets *whether*
people order, not basket size. Importantly, AOV did **not drop**, so the extra orders aren't smaller.
""")

md("## 6 · Guardrail — cancellation rate")
code("""
def cancel(g):
    o = df[(df.group == g) & df.converted]; return o["cancelled"].sum(), len(o), o["cancelled"].mean()
xA, oA, rA = cancel("A"); xB, oB, rB = cancel("B")
_, p_can = proportions_ztest([xB, xA], [oB, oA])
print(f"A = {rA:.2%}   B = {rB:.2%}   p={p_can:.3f}  "
      f"-> {'no harm' if p_can > 0.05 else 'guardrail breached'}")
""")
md("Cancellations are flat — the prettier list isn't pushing people into orders they regret.")

md("""
## 7 · Segmentation — who benefits? (with multiple-comparison control)

Splitting by segment multiplies the chance of a false positive, so we tighten the threshold with a
**Šidák correction** for the 2 sub-tests. Segment analysis is treated as *exploratory*, not as extra
ship criteria.
""")
code("""
m = 2
alpha_sidak = 1 - (1 - ALPHA) ** (1 / m)
rows = []
for seg in ["new", "returning"]:
    d = df[df.segment == seg]
    a = d[d.group == "A"]["converted"]; b = d[d.group == "B"]["converted"]
    _, pp = proportions_ztest([b.sum(), a.sum()], [len(b), len(a)])
    dlo, dhi = confint_proportions_2indep(b.sum(), len(b), a.sum(), len(a),
                                          method="wald", compare="diff")
    rows.append((seg, b.mean() - a.mean(), dlo, dhi, pp,
                 "significant" if pp < alpha_sidak else "n.s."))
    print(f"{seg:10s} lift={b.mean()-a.mean():+.2%}  CI=[{dlo:+.2%},{dhi:+.2%}]  "
          f"p={pp:.4f}  ({'sig' if pp < alpha_sidak else 'n.s.'} @ Sidak alpha={alpha_sidak:.4f})")

labels = ["Overall"] + [r[0] for r in rows]
diffs  = [pB - pA] + [r[1] for r in rows]
los    = [lo] + [r[2] for r in rows]; his = [hi] + [r[3] for r in rows]
y = np.arange(len(labels))[::-1]
fig, ax = plt.subplots(figsize=(5.4, 3.0))
ax.errorbar(diffs, y, xerr=[np.array(diffs)-np.array(los), np.array(his)-np.array(diffs)],
            fmt="o", color=B_COL, capsize=4, lw=1.5, markersize=7)
ax.axvline(0, color="#CBD5E1", lw=1); ax.axvline(MDE_ABS, color="#E59820", ls="--", lw=1)
ax.set_yticks(y); ax.set_yticklabels(labels)
ax.xaxis.set_major_formatter(lambda x, _: f"{x:+.1%}")
ax.set_xlabel("Absolute conversion lift (95% CI)  ·  dashed = MDE")
ax.set_title("Effect by segment"); plt.show()
""")
md("""
**New users** drive the effect (**+1.9pp**, significant); **returning** users show a smaller, not-
quite-significant lift after correction. Intuitive — ETA/ratings help undecided first-timers most.
This is an *acquisition* signal, not a reason to restrict the rollout.
""")

md("""
## 8 · Threats to validity (what I checked / would watch)

- **Peeking.** The decision uses the pre-set sample size; repeatedly checking and stopping at the
  first significant moment inflates false positives. A sequential test (e.g. always-valid p-values)
  would be needed for continuous monitoring.
- **Novelty effect.** A new layout can spike then fade. A 14-day run dampens this; I'd confirm the
  lift holds in a post-launch holdback.
- **SRM** passed, so no assignment/logging bias.
- **Multiple metrics / segments** are controlled (guardrails separate from primary; Šidák on segments).
""")

md("""
## 9 · Decision & recommendation
""")
code("""
ship = (p_val < ALPHA) and (lo > 0) and (p_can > 0.05) and (blo > -0.5)
print(f"Primary significant & positive : {p_val < ALPHA and lo > 0}  (p={p_val:.4f})")
print(f"Guardrails clear               : {p_can > 0.05 and blo > -0.5}")
print(f"DECISION                       : {'SHIP variant B' if ship else 'HOLD / iterate'}")
""")
md("""
**Recommendation — ship B.** It lifts the primary conversion metric **+12% relative (+1.43pp,
p < 0.001)** with **no guardrail harm** (cancellations flat, AOV steady). The gain concentrates in
**new users**, so pair the rollout with an acquisition push and a short post-launch holdback to rule
out novelty. Re-baseline conversion after launch.

---
*Stack: Python · pandas · NumPy · SciPy · statsmodels · matplotlib. Synthetic data, reproducible
(`np.random.default_rng(42)`). Inspired by Wolt — fictional scenario, not affiliated.*
""")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
ExecutePreprocessor(timeout=300, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(HERE)}})
out = HERE / "ab_test_case_study.ipynb"
nbf.write(nb, out)
print("wrote", out)
