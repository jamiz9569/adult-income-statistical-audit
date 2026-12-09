# Adult Income Statistical Audit

This project audits a flawed baseline analysis of the UCI Adult Census Income dataset (`adult.csv`, 32,561 rows) and rebuilds the exploratory, statistical, predictive, and fairness work from scratch.

The original draft report in [`audit/ai_generated_analysis.md`](audit/ai_generated_analysis.md) makes 10 common mistakes: treating `"?"` strings as non-missing, skipping duplicate checks, using CPS survey weights (`fnlwgt`) as an individual feature, summarizing zero-inflated capital gains with raw means, double-counting `education` and `education.num`, leaning on $p$-values without effect sizes, misreading a Simpson's Paradox gender pattern as causal, leaking scaling statistics across the train/test split, dropping `sex` and `race` while leaving deterministic proxies behind, and ignoring intersectional recall drops.

## Folder Layout

```text
adult-income-statistical-audit/
├── data/
│   └── README.md                         # Schema, provenance, and data quirks
├── notebooks/
│   ├── 01_exploratory_analysis.ipynb     # EDA, '?' missingness, duplicates, fnlwgt checks
│   ├── 02_statistical_testing.ipynb      # Assumption checks, effect sizes, FDR, confounding
│   ├── 03_classification_models.ipynb    # Feature selection, leak-free pipelines, evaluation
│   └── 04_fairness_analysis.ipynb        # Proxy leakage, subgroup metrics, threshold tuning
├── audit/
│   ├── ai_generated_analysis.md          # Original flawed report under review
│   ├── identified_errors.md              # Notes on the 10 errors found
│   └── corrected_analysis.md             # Updated figures and conclusions
├── reports/
│   └── final_audit_report.md             # Summary of findings and practical fixes
├── requirements.txt
└── README.md
```

## Main Findings

- **Hidden missingness:** `df.isna().sum()` returns `0`, because missing values are stored as `"?"`. That affects `2,399` rows (`7.37%`), and those rows earn `>50K` at `13.88%` vs. `24.89%` for complete records ($p = 8.74 \times 10^{-34}$).
- **Duplicates and label noise:** There are `24` exact duplicates, plus `3,465` duplicate feature-target rows when ignoring `fnlwgt`. Under a naive split, `17.69%` of test rows match a training profile.
- **Gender confounding:** Men earn `>50K` at `30.59%` vs. `10.96%` for women overall (OR `3.581`), but inside `Married-civ-spouse` women earn `45.50%` vs. `44.59%` for men. After adjusting for marital status, hours, education, age, and occupation, the Male odds ratio drops to `1.168`.
- **Classification models:** In a clean pipeline without `fnlwgt` or redundant `education`, `HistGradientBoostingClassifier` reaches `0.9219` ROC-AUC and `0.8206` PR-AUC (`0.8691` accuracy vs. `0.7591` for a majority-class baseline). Logistic Regression reaches `0.9018` ROC-AUC (`0.7640` PR-AUC) and Random Forest reaches `0.9097` ROC-AUC (`0.7912` PR-AUC).
- **Subgroup and fairness checks:** Removing `sex` and `race` does not make the model gender-blind. A classifier trained on the remaining columns predicts `sex` with `0.9362` ROC-AUC (largely via `Husband`/`Wife` in `relationship`), leaving a `0.336` Disparate Impact ratio for women and a `22.22%` recall for `Female x Asian-Pac-Islander`.

## Running the Notebooks

Put `adult.csv` in `data/` (see [`data/README.md`](data/README.md)), set up a Python 3.12+ environment, and run the notebooks in order:

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

jupyter nbconvert --to notebook --execute --inplace notebooks/01_exploratory_analysis.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_statistical_testing.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_classification_models.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/04_fairness_analysis.ipynb
```
