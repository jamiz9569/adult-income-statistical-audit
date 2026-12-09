# Final Audit Report: UCI Adult Income Analysis

## Summary

Reviewing the initial analysis in [`audit/ai_generated_analysis.md`](../audit/ai_generated_analysis.md) against `adult.csv` ($N = 32,561$) turned up 10 material errors (5 critical, 4 high, 1 medium). None of the five main claims in the original draft held up once checked in Notebooks [`01`](../notebooks/01_exploratory_analysis.ipynb)–[`04`](../notebooks/04_fairness_analysis.ipynb):

- It missed `2,399` rows (`7.37%`) containing `"?"` missingness sentinels because `df.isna().sum()` returned `0`.
- It ignored `24` exact duplicates, used the CPS sampling weight `fnlwgt` as a personal predictor, and kept the redundant `education` / `education.num` pair.
- It equated $N = 32,537$ $p$-values with large practical effects and claimed a direct `+19.62 pp` causal gender gap, missing a reversal inside `Married-civ-spouse` (`45.50%` Female vs `44.59%` Male) and a drop in adjusted Male odds ratio from `3.581` to `1.168`.
- It scaled features before splitting, relied on accuracy (`84.80%`) against a `75.91%` majority baseline, and claimed dropping `sex` and `race` eliminated bias even though the remaining columns predict `sex` at `0.9362` ROC-AUC and leave a `0.336` Disparate Impact ratio.

---

## Side-by-Side Comparison

| Topic | Original Draft Claim | Audited Result | Severity |
|---|---|---|---|
| Missing values | 0% missing (`isna() == 0`) | `2,399` rows (`7.37%`) have `"?"`; `13.88%` vs `24.89%` `>50K` ($p = 8.74 \times 10^{-34}$) | Critical |
| Duplicates | None checked | `24` exact duplicates; `1,152 / 6,513` (`17.69%`) naive test rows match training profiles | High |
| `fnlwgt` | Financial feature; raw = U.S. pop. | CPS sampling weight ($d = -0.022$); weighting shifts `Asian-Pac-Islander` `+1.06 pp` | High |
| Capital gains | Mean `$1,077.65 ± $7,385.29` | `91.67%` zeros (`median = 0`), `159` values capped at `99,999`, skew `11.95` | Medium |
| Education | Separate signals from both columns | Exact 1-to-1 mapping (`16` pairs); exact linear collinearity | High |
| Hypothesis tests | Student's $t$ / Pearson $r$, no correction | Normality & equal variance fail; `capital.loss` $r_{rb} = 0.070$ despite $p \approx 0$ | Critical |
| Gender & income | Direct `+19.62 pp` causal advantage | `Married-civ-spouse` reversal (`45.50%` F vs `44.59%` M); CMH OR `1.360`; adjusted OR `1.168` | Critical |
| Classification | Global scaling; `84.80%` accuracy | Leak-free HistGBT: `0.9219` ROC-AUC, `0.8206` PR-AUC, `0.0911` Brier (dummy acc `0.7591`) | Critical |
| Fairness | Dropping `sex` & `race` removes bias | `sex` reconstructed at `0.9362` ROC-AUC (`Husband`/`Wife` proxy); Unaware DI = `0.336` | Critical |
| Subgroups | Stable ~85% accuracy across groups | `Female x Asian-Pac-Islander` TPR = `22.22%` vs `Male x Asian-Pac-Islander` `69.23%` | High |

---

## Why These Mistakes Happened

Looking across the 10 errors, four habits caused most of the damage:
1. **Relying on default library checks:** Checking `isna()` without scanning for `"?"`, and feeding `fnlwgt` into models without checking CPS documentation.
2. **Using textbook defaults on skewed data:** Running Student's $t$-tests, Pearson correlations, and `Mean ± SD` on variables that are >90% zero and top-coded, then treating $p < 0.001$ at $N = 32,537$ as proof of a large effect.
3. **Reading observational gaps as causal:** Turning an unadjusted two-way `sex x income` table into a causal claim without checking marital composition (`61.1%` married men vs `15.4%` married women) or household income coding.
4. **Assuming column deletion removes bias:** Dropping `sex` and `race` while leaving `relationship` (`Husband`/`Wife`), `marital.status`, and `hours.per.week` in the model, and checking overall accuracy on an imbalanced target instead of recall and selection rates by subgroup.

---

## Practical Checklist for Future Work

1. Scan string columns for sentinel codes (`"?"`, `"Unknown"`, `""`), zero-inflation, top-coding spikes, exact duplicates, and 1-to-1 categorical/numeric pairs before modeling.
2. Check normality and variance assumptions, report effect sizes and confidence intervals alongside $p$-values, and apply FDR or Bonferroni correction when running multiple tests.
3. Stratify or run multivariable checks before drawing conclusions on demographic gaps.
4. Keep all imputation, scaling, encoding, and feature selection inside `ColumnTransformer` / `Pipeline` within CV folds, and evaluate with PR-AUC, balanced accuracy, and calibration against a dummy baseline.
5. Check proxy reconstruction and `sex x race` / age subgroup error rates explicitly, and pick post-processing thresholds (such as Equal Opportunity $t_F = 0.40$ vs 80%-Rule $t_F = 0.13$) based on the actual policy tradeoff.

## Files in This Audit
- Original flawed draft: [`audit/ai_generated_analysis.md`](../audit/ai_generated_analysis.md)
- Error log: [`audit/identified_errors.md`](../audit/identified_errors.md)
- Corrected numbers: [`audit/corrected_analysis.md`](../audit/corrected_analysis.md)
- Notebooks: [`01`](../notebooks/01_exploratory_analysis.ipynb), [`02`](../notebooks/02_statistical_testing.ipynb), [`03`](../notebooks/03_classification_models.ipynb), [`04`](../notebooks/04_fairness_analysis.ipynb)
