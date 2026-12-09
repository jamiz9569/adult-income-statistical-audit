# Initial Draft Report: UCI Adult Census Income

*Draft under review. See [`identified_errors.md`](./identified_errors.md) and [`corrected_analysis.md`](./corrected_analysis.md) for the issues found during verification.*

---

## 1. Summary

We ran a baseline statistical and classification workflow on `adult.csv` ($N = 32,561$ records, 14 predictors, binary target `income`).

Main claims from this initial pass:
1. Running `df.isna().sum()` shows **0 missing values (0.00%)** across all 15 columns, so no imputation or row filtering was applied.
2. Independent-samples Student's $t$-tests and Pearson correlations indicate that `education.num` ($r = 0.3352$, $p < 0.001$), `age` ($r = 0.2340$, $p < 0.001$), `hours.per.week` ($r = 0.2297$, $p < 0.001$), and `capital.gain` ($r = 0.2233$, $p < 0.001$) strongly predict earning `>50K`.
3. Men earn `>50K` at **30.57%** vs. **10.95%** for women ($\chi^2 = 1517.81$, $p < 0.001$), pointing to a direct **+19.62 percentage point causal gender effect** that holds even after accounting for marriage.
4. A scaled Logistic Regression model using all 14 features achieves **84.80% accuracy** and **0.9033 ROC-AUC** on the test split.
5. Dropping `sex` and `race` from the inputs guarantees that the model cannot discriminate on gender or race.

---

## 2. Data Quality & Descriptive Stats

### 2.1 Completeness
- Rows loaded: **32,561**
- Nulls (`NaN`): **0** across all columns.
- All category values in `workclass`, `occupation`, and `native.country` (including `"?"`) were kept as valid categories.
- No duplicate removal was performed because each row was treated as a separate census respondent.

### 2.2 Numeric Summary ($\text{Mean} \pm \text{SD}$)

| Feature | Mean | SD | Notes |
|---|---:|---:|---|
| `age` | 38.58 | 13.64 | Working-age sample |
| `fnlwgt` | 189,778.37 | 105,549.98 | Respondent financial-weight index |
| `education.num` | 10.08 | 2.57 | Roughly 10 years of schooling |
| `capital.gain` | 1,077.65 | 7,385.29 | Average annual investment gain |
| `capital.loss` | 87.30 | 402.96 | Average annual investment loss |
| `hours.per.week` | 40.44 | 12.35 | Typical ~40-hour workweek |

With 32,561 records, the raw sample split (`75.92%` `<=50K`, `24.08%` `>50K`) was treated as directly representative of the U.S. adult population without weighting.

---

## 3. Hypothesis Tests

Continuous features were tested with two-sided Student's $t$-tests and Pearson $r$ against `income` (`>50K = 1`):

| Variable | Test | Statistic | $p$-value | Interpretation |
|---|---|---:|---:|---|
| `education.num` | Student's $t$ / Pearson $r$ | $t = -64.19$, $r = 0.3352$ | $< 0.0001$ | Very large effect |
| `age` | Student's $t$ / Pearson $r$ | $t = -43.44$, $r = 0.2340$ | $< 0.0001$ | Very large effect |
| `hours.per.week` | Student's $t$ / Pearson $r$ | $t = -42.58$, $r = 0.2297$ | $< 0.0001$ | Very large effect |
| `capital.gain` | Pearson $r$ | $r = 0.2233$ | $< 0.0001$ | Strong linear driver |
| `capital.loss` | Pearson $r$ | $r = 0.1505$ | $< 0.0001$ | Linear driver |
| `fnlwgt` | Student's $t$ / Pearson $r$ | $t = 1.71$, $r = -0.0095$ | $0.0877$ | Marginally non-significant financial index |
| `sex` vs `income` | Chi-square | $\chi^2 = 1517.81$ | $< 0.0001$ | Direct gender effect |

No multiple-testing adjustment was applied because the main $p$-values were well below $0.05$.

---

## 4. Predictive Modeling

1. All 14 features (including `fnlwgt`, both `education` and `education.num`, and `"?"`) were one-hot encoded on the full table.
2. `StandardScaler` was fit on the full encoded matrix prior to splitting.
3. Data was split 80/20 (`random_state=42`, unstratified) and fit with `LogisticRegression(max_iter=1000)`:
   - **Test Accuracy:** `84.80%`
   - **ROC-AUC:** `0.9033`
   - **F1:** `0.6452`

Both `education` and `education.num` received nonzero coefficients, suggesting both schooling years and degree names add separate signal.

---

## 5. Fairness Check

To prevent demographic bias, `sex` and `race` were dropped before retraining Logistic Regression. Since neither column is passed to the model, predictions cannot depend on gender or race, and overall accuracy stays near 85% across groups.
