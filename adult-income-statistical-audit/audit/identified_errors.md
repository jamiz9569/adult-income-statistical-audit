# Identified Errors in `ai_generated_analysis.md`

Reviewing [`ai_generated_analysis.md`](./ai_generated_analysis.md) against `adult.csv` and Notebooks `01` through `04` turned up 10 substantive errors across data cleaning, statistical testing, modeling, and fairness checks.

## Overview

| ID | Area | Severity | Claim in Draft | What the Data Shows | Notebook |
|---|---|---|---|---|---|
| E1 | Missing data | Critical | 0 missing values (`isna().sum() == 0`) | `2,399` rows (`7.37%`) use `"?"` sentinels; missingness is non-MCAR ($p = 8.74 \times 10^{-34}$) | `01` |
| E2 | Duplicates | High | Each row treated as unique | `24` exact duplicates; `3,465` feature-target duplicates (ignoring `fnlwgt`); `17.69%` profile overlap across naive split | `01`, `03` |
| E3 | Survey weights | High | `fnlwgt` is a financial index; raw sample = U.S. pop. | `fnlwgt` is a CPS sampling weight; weighting shifts `Asian-Pac-Islander` by `+1.06 pp` | `01` |
| E4 | Distributions | Medium | Mean/SD summarizes `capital.gain` (`$1,077.65`) | `91.67%` zeros (`median = 0, IQR = 0`), `159` values top-coded at `99,999`, skew `11.95` | `01` |
| E5 | Collinearity | High | `education` and `education.num` add separate signal | Exact 1-to-1 mapping (`16` levels $\leftrightarrow$ `1`–`16`); including both is rank-deficient | `01`, `03` |
| E6 | Inference | Critical | Student's $t$ / Pearson $r$ prove large effects | Normality and equal variance fail ($p \le 0.0045$); `capital.loss` has $r_{rb} = 0.0696$ despite $p \approx 0$ | `02` |
| E7 | Confounding | Critical | Gender causes `+19.62 pp` advantage | Reversal inside `Married-civ-spouse`: Female `45.50%` vs Male `44.59%`. Adjusted Male OR drops from `3.581` to `1.168` | `02` |
| E8 | Leakage & metrics | Critical | Pre-split scaling; `84.80%` accuracy proves strong fit | Scaling leaks test stats; majority dummy already gets `75.91%`; omits PR-AUC and calibration | `03` |
| E9 | Fairness | Critical | Dropping `sex` & `race` makes model unbiased | `sex` is reconstructed at `0.9362` ROC-AUC (`Husband`/`Wife` proxy); Unaware DI = `0.336` (`sex`), `0.295` (`race`) | `04` |
| E10 | Subgroups | High | ~84–85% marginal accuracy means fair errors | High Female accuracy (`94.02%`) reflects `11.09%` base rate; `Female x Asian-Pac-Islander` TPR is `22.22%` vs `Male x Asian-Pac-Islander` `69.23%` | `04` |

---

## Detailed Notes

### E1. Missing values hidden behind `"?"` (Critical)
`df.isna().sum()` reports `0` because unknown entries are stored as the literal string `"?"`. Checking object/string columns turns up `1,836` `"?"` in `workclass` (`5.64%`), `1,843` in `occupation` (`5.66%`, which includes all `1,836` missing `workclass` rows plus `7` `Never-worked` rows), and `583` in `native.country` (`1.79%`). Altogether, `2,399` rows (`7.37%`) have at least one `"?"`.

This missingness is not random. Rows with `"?"` earn `>50K` at `13.88%` compared to `24.89%` for complete rows ($\chi^2 = 146.79$, $p = 8.74 \times 10^{-34}$), work fewer hours (`34.23` vs `40.93` per week), and are `41.23%` female vs `32.43%` for complete rows.

### E2. Unchecked duplicates and split overlap (High)
The dataset has `24` exact 15-column duplicates (`32,561` $\rightarrow$ `32,537` unique rows). Once `fnlwgt` is set aside, `3,465` rows share identical features and target, and `604` distinct feature profiles (`2,123` rows) appear with both `<=50K` and `>50K` labels. In the draft's naive 80/20 split (`random_state=42`), `11` of `6,513` test rows are exact copies of training rows and `1,152` (`17.69%`) match a training profile once `fnlwgt` is ignored.

### E3. Treating `fnlwgt` as a personal feature (High)
`fnlwgt` is the Census CPS sampling weight estimating how many U.S. residents each record represents, not a measure of personal wealth. Its bivariate link to `income` is negligible ($d = -0.0222$, $r_{rb} = -0.0146$, Mann-Whitney $p = 0.0515$, Bonferroni $p = 0.3087$). Meanwhile, ignoring `fnlwgt` when reporting population rates shifts overall `>50K` prevalence (`24.08%` unweighted vs `23.86%` weighted) and shifts `Asian-Pac-Islander` by `+1.06 pp` (`26.56%` to `27.62%`).

### E4. Reporting parametric means on zero-inflated, top-coded variables (Medium)
`capital.gain` has a mean of `$1,077.65` (`SD = $7,385.29`), but `91.67%` of values are `0` (`median = 0, IQR = 0`), skewness is `11.95`, and `159` records (`0.49%`) are top-coded at `99,999`. `capital.loss` is `95.33%` zeros (`skew = 4.59`). `hours.per.week` heaps heavily at `40` (`46.73%` of rows) and caps at `99` (`85` rows).

### E5. Double-counting `education` and `education.num` (High)
`education` (16 strings) and `education.num` (integers `1` through `16`) form an exact 1-to-1 mapping across all `32,561` rows (`16` unique pairs). Putting both into Logistic Regression creates exact collinearity and splits tree/linear importance across two encodings of the same column.

### E6. Assumption failures and the $N = 32,537$ $p$-value trap (Critical)
All 6 numeric columns reject normality (D'Agostino-Pearson and Shapiro-Wilk subsample $p < 10^{-4}$) and fail Levene's equal-variance test ($p \le 0.0045$; e.g., `capital.gain` SD is `$963.56` in `<=50K` vs `$14,572.10` in `>50K`). With $N = 32,537$, tiny shifts produce tiny $p$-values: `capital.loss` gives $p < 10^{-160}$ even though its rank-biserial correlation is `0.0696` ($P(>50K > \le 50K) = 53.48\%$). Comparing Cramér's $V$ across categorical predictors shows `relationship` (`0.4535`) and `marital.status` (`0.4473`) carry more than twice the association of `sex` (`0.2159`) or `race` (`0.1009`).

### E7. Simpson's Paradox and causal overclaiming on gender (Critical)
The unadjusted Male vs. Female `>50K` gap (`30.59%` vs `10.96%`, unadjusted `OR = 3.581`) is heavily confounded by marital composition: `61.1%` of men in this extract are `Married-civ-spouse` compared to `15.4%` of women. Inside `Married-civ-spouse` ($N = 14,970$), women actually earn `>50K` at `45.50%` vs `44.59%` for men (`-0.92 pp`).

Stratifying on `marital.status` alone drops the Cochran-Mantel-Haenszel odds ratio to `1.360` (`95% CI [1.257, 1.471]`). Adjusting for `age`, `education.num`, `hours.per.week`, `log1p(capital.gain)`, `log1p(capital.loss)`, `marital.status`, `race`, `workclass`, `occupation`, and `us_native` brings the Male odds ratio down to `1.168` (`95% CI [1.058, 1.289]`), while `Married-civ-spouse` has an adjusted OR of `12.921`. In the 1994 CPS extract, `Husband`/`Wife` records also reflect household-linked reporting rather than a clean individual wage effect.

### E8. Preprocessing leakage and misleading accuracy (Critical)
Fitting `StandardScaler` and `OneHotEncoder` on the entire dataset before splitting leaks test distribution statistics into training. In addition, `75.91%` of records are `<=50K`, so a majority-class dummy already gets `75.91%` accuracy (`0.5000` ROC-AUC, `0.2409` PR-AUC, `0.0000` F1). Reporting `84.80%` accuracy without PR-AUC, balanced accuracy, or calibration overstates the gain over baseline.

### E9. "Fairness through unawareness" fails due to proxies (Critical)
Dropping `sex` and `race` does not prevent demographic discrimination. A `HistGradientBoostingClassifier` trained only on the remaining 10 clean columns predicts `sex` on the test set with `0.9362` ROC-AUC (`85.13%` accuracy), largely because `relationship` (`Husband`: `13,186` Male / `1` Female; `Wife`: `1,566` Female / `2` Male) acts as a near-exact gender indicator. On the test set, the unaware HistGBT still gives a `0.336` Disparate Impact ratio by `sex` (`8.70%` Female vs `25.86%` Male selection rate) and `0.295` by `race` (`6.98%` `Other` / `10.92%` `Black` vs `23.62%` `Asian-Pac-Islander`).

### E10. Marginal accuracy hides subgroup recall gaps (High)
Female accuracy looks high (`94.02%` vs Male `83.34%`) mainly because `88.91%` of test women earn `<=50K`. Breaking results down by `sex x race` on the unaware HistGBT shows `Female x Asian-Pac-Islander` ($n = 66$) has a `22.22%` TPR (`6.06%` predicted `>50K` against a `13.64%` observed rate) compared to `69.23%` TPR (`32.33%` predicted `>50K`) for `Male x Asian-Pac-Islander` and `65.01%` TPR for `Male x White`.
