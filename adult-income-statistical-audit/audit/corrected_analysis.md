# Corrected Analysis: UCI Adult Census Income

All numbers below come directly from running Notebooks `01` through `04` on `adult.csv`.

---

## 1. Data Cleaning & Exploratory Findings
*(Notebook: [`01_exploratory_analysis.ipynb`](../notebooks/01_exploratory_analysis.ipynb))*

- **Sample size:** `32,561` raw rows, reduced to **`32,537`** after dropping `24` exact 15-column duplicates.
- **Missing values (`"?"`):** `1,836` in `workclass` (`5.64%`), `1,843` in `occupation` (`5.66%`), and `583` in `native.country` (`1.79%`), affecting `2,399` rows (`7.37%`) total. Because missingness correlates with lower income (`13.88%` vs `24.89%` `>50K`, $p = 8.74 \times 10^{-34}$), listwise deletion biases prevalence upward (`24.08%` $\rightarrow$ `24.89%`) and mode imputation distorts `Prof-specialty` (`4,140` $\rightarrow$ `5,983` rows, dropping its `>50K` rate from `44.90%` to `34.26%`). Modeling pipelines retain all rows and impute missing categoricals as `"Missing"`.
- **Feature redundancy and top-coding:** `education` and `education.num` have a strict 1-to-1 correspondence (`16` pairs), so `education` is dropped. `capital.gain` is `91.67%` zeros with `159` records (`0.49%`) capped at `99,999`; `capital.loss` is `95.33%` zeros; `hours.per.week` heaps at `40` (`46.73%`) and caps at `99` (`85` rows).

### Numeric Summaries ($N = 32,561$)

| Feature | Mean $\pm$ SD | Median [IQR] | % Zero | Skew | Notes |
|---|---|---|---:|---:|---|
| `age` | $38.58 \pm 13.64$ | $37.0\ [20.0]$ | 0.00% | 0.56 | Mild right skew |
| `fnlwgt` | $189,778.37 \pm 105,549.98$ | $178,356\ [119,224]$ | 0.00% | 1.45 | CPS sampling weight; excluded from models |
| `education.num` | $10.08 \pm 2.57$ | $10.0\ [3.0]$ | 0.00% | -0.31 | Kept instead of `education` |
| `capital.gain` | $1,077.65 \pm 7,385.29$ | $0.0\ [0.0]$ | 91.67% | 11.95 | Zero-inflated, capped at `99,999` |
| `capital.loss` | $87.30 \pm 402.96$ | $0.0\ [0.0]$ | 95.33% | 4.59 | Zero-inflated |
| `hours.per.week` | $40.44 \pm 12.35$ | $40.0\ [5.0]$ | 0.00% | 0.23 | Concentrated at 40 hrs |

### Unweighted vs. `fnlwgt`-Weighted `>50K` Prevalence
- Overall: `24.08%` unweighted vs `23.86%` CPS-weighted.
- `sex`: Male `30.57%` $\rightarrow$ `30.10%` (`-0.48 pp`); Female `10.95%` $\rightarrow$ `10.82%` (`-0.12 pp`).
- `race`: `Asian-Pac-Islander` `26.56%` $\rightarrow$ `27.62%` (`+1.06 pp`); `Amer-Indian-Eskimo` `11.58%` $\rightarrow$ `12.44%` (`+0.86 pp`); `Black` `12.39%` $\rightarrow$ `12.83%` (`+0.44 pp`); `White` `25.59%` $\rightarrow$ `25.48%` (`-0.11 pp`); `Other` `9.23%` $\rightarrow$ `9.07%` (`-0.15 pp`).

---

## 2. Hypothesis Testing & Confounding
*(Notebook: [`02_statistical_testing.ipynb`](../notebooks/02_statistical_testing.ipynb), $N = 32,537$)*

### Numeric Predictors (`>50K` vs. `<=50K`)
Because normality and equal variances fail on every continuous feature, inference uses Welch's $t$-test, Mann-Whitney $U$, Cohen's $d$, rank-biserial correlation ($r_{rb}$), and Benjamini-Hochberg FDR correction:

| Feature | Mean Diff [95% CI] | Welch $t$ ($p$) | Mann-Whitney $p$ (BH-FDR) | Cohen's $d$ | Rank-Biserial $r_{rb}$ |
|---|---:|---:|---:|---:|---:|
| `education.num` | $+2.02\ [1.96, 2.08]$ | $64.88\ (<10^{-4})$ | $<10^{-4}$ | `0.832` | `0.434` |
| `age` | $+7.46\ [7.17, 7.75]$ | $50.24\ (<10^{-4})$ | $<10^{-4}$ | `0.563` | `0.368` |
| `hours.per.week` | $+6.63\ [6.34, 6.92]$ | $45.10\ (<10^{-4})$ | $<10^{-4}$ | `0.552` | `0.344` |
| `capital.gain` | $+\$3,858\ [3,535, 4,181]$ | $23.43\ (<10^{-4})$ | $<10^{-4}$ | `0.536` | `0.180` |
| `capital.loss` | $+\$142\ [128, 156]$ | $20.23\ (<10^{-4})$ | $<10^{-4}$ | `0.356` | `0.070` |
| `fnlwgt` | $-2,345\ [-4,976, +285]$ | $-1.75\ (0.081)$ | $0.0515\ (0.0515)$ | `-0.022` | `-0.015` |

### Categorical Cramér's $V$ (all BH-FDR $p < 10^{-4}$)
`relationship` (`0.4535`), `marital.status` (`0.4473`), `education` (`0.3689`), `occupation` (`0.3519`), `sex` (`0.2159`), `workclass` (`0.1792`), `race` (`0.1009`), `native.country` (`0.0985`).

### Gender Confounding Check
- **Unadjusted:** Male `30.59%` vs Female `10.96%` (`OR = 3.581`).
- **Within `marital.status`:** In `Married-civ-spouse` ($n_F = 1,657$, $n_M = 13,313$), women earn `>50K` at `45.50%` vs `44.59%` for men (`-0.92 pp`).
- **Stratified & adjusted:** CMH odds ratio controlling for `marital.status` is **`1.360`** (`95% CI [1.257, 1.471]`, $p = 6.88 \times 10^{-15}$). In multivariable logistic regression controlling for demographics, work, hours, education, and capital gains/losses, the Male odds ratio drops to **`1.168`** (`95% CI [1.058, 1.289]`, $p = 0.0020$), compared to **`12.921`** (`95% CI [11.502, 14.515]`) for `Married-civ-spouse`.

---

## 3. Feature Selection & Leak-Free Classification
*(Notebook: [`03_classification_models.ipynb`](../notebooks/03_classification_models.ipynb), Train $N = 26,029$, Test $N = 6,508$)*

### Feature Selection (Fit on `X_train` Only)
After removing `fnlwgt` and `education` (`12` features, `90` one-hot columns):
- **Mutual Information (top features):** `marital.status` (`0.1871`), `relationship` (`0.1650`), `capital.gain` (`0.0873`), `occupation` (`0.0807`), `age` (`0.0726`), `education.num` (`0.0660`).
- **Embedded Selection (`SelectFromModel`, 5-fold CV):**
  - `LR + L1 SelectFromModel (C=0.05)` keeps **`29` of `90`** columns with nearly unchanged CV scores (`0.9068` vs `0.9073` ROC-AUC; `0.7658` vs `0.7666` PR-AUC).
  - `RF + SelectFromModel (median)` keeps **`45` of `90`** columns and improves CV scores (`0.9201` vs `0.9186` ROC-AUC; `0.8083` vs `0.8032` PR-AUC; `0.6860` vs `0.6800` F1).

### Held-Out Test Performance (Clean Pipelines)

| Model | 5-Fold CV ROC-AUC | Test ROC-AUC (95% CI) | Test PR-AUC (95% CI) | Balanced Acc | F1 | Accuracy | Brier |
|---|---|---|---|---:|---:|---:|---:|
| Dummy (Majority) | `0.5000 ± 0.0000` | `0.5000` | `0.2409` | 0.5000 | 0.0000 | 0.7591 | 0.2409 |
| Logistic Regression (L2) | `0.9073 ± 0.0040` | `0.9018 [0.8940, 0.9093]` | `0.7640 [0.7445, 0.7820]` | 0.7653 | 0.6601 | 0.8513 | 0.1037 |
| Random Forest | `0.9187 ± 0.0037` | `0.9097 [0.9019, 0.9170]` | `0.7912 [0.7718, 0.8087]` | 0.7632 | 0.6630 | 0.8579 | 0.0998 |
| **HistGradientBoosting** | **`0.9288 ± 0.0019`** | **`0.9219 [0.9148, 0.9293]`** | **`0.8206 [0.8053, 0.8368]`** | **0.7930** | **0.7040** | **0.8691** | **0.0911** |

Top test-set permutation drivers for HistGradientBoosting (PR-AUC drop): `capital.gain` (`0.2324`), `marital.status` (`0.1321`), `age` (`0.0664`), `education.num` (`0.0601`), `capital.loss` (`0.0408`), `occupation` (`0.0302`), `hours.per.week` (`0.0214`).

---

## 4. Demographic Subgroup & Fairness Results
*(Notebook: [`04_fairness_analysis.ipynb`](../notebooks/04_fairness_analysis.ipynb))*

### Proxy Reconstruction & Unaware Disparities
- Dropping `sex` and `race` leaves `sex` predictable from the remaining columns at **`0.9362` ROC-AUC** (`85.13%` accuracy), driven by `relationship` (`Husband`/`Wife`).
- At threshold `0.50`, the Unaware HistGBT gives a Female selection rate of `8.70%` vs Male `25.86%` (**Disparate Impact = `0.336`**; FPR `2.02%` vs `8.58%`; TPR `62.24%` vs `65.03%`). Across `race`, selection rates run from `6.98%` (`Other`) and `10.92%` (`Black`) to `21.25%` (`White`) and `23.62%` (`Asian-Pac-Islander`) (**Disparate Impact = `0.295`**).

### Multi-Model Subgroup Gaps (`sex`, `age_group`, `race`)
- **`sex`:** Random Forest shows the largest recall gap (`Female` TPR `48.55%` vs `Male` `59.76%`, `11.21 pp` gap), vs Logistic Regression (`55.19%` vs `60.81%`) and HistGBT (`60.17%` vs `65.41%`).
- **`age_group`:** For `17-29` (`n = 1,895`, `5.86%` base rate), accuracy is `94.99%` (LR), `95.62%` (RF), and `95.78%` (HistGBT), but TPR is only `41.44%`, `31.53%`, and `40.54%` (vs `66.60%` for `30-49` and `66.12%` for `50+` on HistGBT).
- **`race`:** Recall is lower on `Amer-Indian-Eskimo` (`42.86%` LR / `28.57%` RF, `n = 53`) and `Black` (`54.22%` LR / `50.60%` RF, `n = 632`) than `White` (`60.48%` LR / `58.72%` RF, `n = 5,581`).

### Intersectional `sex x race` (Unaware HistGBT)

| Subgroup | $n$ | Observed `>50K` (%) | Predicted `>50K` (%) | TPR (%) | FPR (%) | PPV (%) | Acc (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Male x Asian-Pac-Islander` | 133 | 29.32 | 32.33 | 69.23 | 17.02 | 62.79 | 78.95 |
| `Male x White` | 3,838 | 31.94 | 26.71 | 65.01 | 8.73 | 77.76 | 82.88 |
| `Male x Amer-Indian-Eskimo` | 24 | 20.83 | 16.67 | 60.00 | 5.26 | 75.00 | 87.50 |
| `Male x Black` | 314 | 17.20 | 14.65 | 62.96 | 4.62 | 73.91 | 89.81 |
| `Male x Other` | 26 | 11.54 | 11.54 | 66.67 | 4.35 | 66.67 | 92.31 |
| `Female x White` | 1,743 | 11.53 | 9.24 | 63.68 | 2.14 | 79.50 | 93.92 |
| `Female x Black` | 318 | 9.12 | 7.23 | 65.52 | 1.38 | 82.61 | 95.60 |
| `Female x Asian-Pac-Islander` | 66 | 13.64 | 6.06 | 22.22 | 3.51 | 50.00 | 86.36 |
| `Female x Amer-Indian-Eskimo` | 29 | 6.90 | 3.45 | 50.00 | 0.00 | 100.00 | 96.55 |
| `Female x Other` | 17 | 0.00 | 0.00 | — | 0.00 | — | 100.00 |

### Threshold Mitigation Tradeoff (OOF-Tuned, Evaluated on Test)

| Strategy | Test Acc (%) | Bal-Acc (%) | Female TPR (%) | Male TPR (%) | TPR Gap (pp) | FPR Gap (pp) | DI Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unmitigated ($t = 0.50$) | 86.91 | 79.30 | 62.24 | 65.03 | 2.79 | 6.56 | 0.34 |
| Equal Opportunity ($t_F = 0.40, t_M = 0.50$) | 86.86 | 79.70 | 70.54 | 65.03 | 5.51 | 5.37 | 0.41 |
| 80%-Rule DP ($t_F = 0.13, t_M = 0.50$) | 84.83 | 79.28 | 87.97 | 65.03 | 22.93 | 3.64 | 0.80 |

With unequal base rates (`11.09%` Female vs `30.61%` Male), demographic parity and equalized odds trade off directly: setting $t_F = 0.40$ raises balanced accuracy slightly (`+0.40 pp`) and narrows the FPR gap, while forcing a `0.80` selection-rate ratio ($t_F = 0.13$) drops overall accuracy by `2.08 pp` and pushes Female TPR `22.93 pp` above Male TPR.
