# A/B Test — Restaurant-list redesign (ETA + ratings)

**Food-delivery app experiment · inspired by Wolt — fictional scenario, synthetic data, not affiliated with Wolt.**

A full, decision-grade A/B test analysis in Python: from **power analysis** through **guardrails**,
**segmentation** and a **ship/hold decision** — not just a p-value.

📓 **[ab_test_case_study.ipynb](ab_test_case_study.ipynb)** — the narrated notebook (run end-to-end).

---

## The question
Does surfacing **delivery ETA + rating badges** more prominently on the restaurant list lift the
**session → order conversion**?

| Role | Metric |
|---|---|
| **Primary** | Session → order conversion |
| **Secondary** | Average order value (AOV) |
| **Guardrail** | Order cancellation rate |

**Pre-registered decision rule:** ship B only if the primary effect is significant (α = 0.05,
two-sided), positive, **and** no guardrail is harmed.

## Result

![Conversion](assets/conversion.png)

- **Primary: +1.43pp, +12% relative, p = 0.0005** — significant and positive.
  (95% CI on the lift `[+0.63pp, +2.23pp]`; honest caveat: the CI lower bound sits just below the
  +1.2pp MDE, so the effect is real but possibly modest.)
- **AOV:** +€0.54, not significant — basket size unchanged, and crucially **did not drop**.
- **Guardrail (cancellations):** flat (p = 0.84) — no harm.

![Segments](assets/segments.png)

- **Heterogeneous effect:** new users **+1.9pp (significant)**, returning users smaller and n.s.
  after a Šidák correction — ETA/ratings help undecided first-timers most.

## Decision
**Ship variant B**, paired with an acquisition push (new users benefit most) and a short post-launch
holdback to rule out a novelty effect.

---

## What the analysis covers (the rigour)
- **Power analysis / sample sizing** before any data (statsmodels `NormalIndPower`).
- **SRM check** (χ²) — confirm the 50/50 split before trusting results.
- **Primary**: two-proportion z-test + 95% CI on the lift + **practical significance** vs the MDE.
- **Secondary/guardrail**: Welch t-test + Mann-Whitney + **bootstrap CI** for AOV; z-test for cancellations.
- **Segmentation** with **multiple-comparison control** (Šidák), treated as exploratory.
- **Threats to validity**: peeking, novelty, SRM, multiple metrics — addressed explicitly.

## Run it
```bash
pip install numpy pandas scipy statsmodels matplotlib
python ab_test_analysis.py        # console version, saves the plots
# or open ab_test_case_study.ipynb for the narrated walk-through
```
Reproducible via `np.random.default_rng(42)`. Data is synthetic (generated with a known ground
truth, then analysed blind).

**Stack:** Python · pandas · NumPy · SciPy · statsmodels · matplotlib.
