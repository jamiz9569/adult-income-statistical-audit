# Dataset Notes (`adult.csv`)

## Source
This is the UCI Adult (Census Income) extract from the 1994 U.S. Census Current Population Survey (CPS), originally prepared by Ronny Kohavi and Barry Becker (1996). The local file `adult.csv` has 32,561 rows and 15 columns.

> Becker, B. & Kohavi, R. (1996). *Adult* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20.

## Columns & Known Quirks

| Column | Type | Description | Notes from Inspection |
|---|---|---|---|
| `age` | int | Age in years (17 to 90) | Mild right skew (`0.56`), median 37. |
| `workclass` | str | Employment sector (8 levels + `"?"`) | `1,836` rows (`5.64%`) have `"?"`. Includes `Never-worked` (7) and `Without-pay` (14). |
| `fnlwgt` | int | CPS final sampling weight | Survey weight estimating U.S. population count per record, not a personal attribute. Range `12,285` to `1,484,705` (skew `1.45`). |
| `education` | str | Highest schooling level (16 levels) | Exact 1-to-1 match with `education.num`. |
| `education.num` | int | Numeric education rank (1 to 16) | Exact 1-to-1 match with `education`. |
| `marital.status` | str | Marital status (7 levels) | Strongly imbalanced by sex (`Married-civ-spouse` is 88.9% male in this extract). |
| `occupation` | str | Occupation group (14 levels + `"?"`) | `1,843` rows (`5.66%`) have `"?"` (all 1,836 `workclass == "?"` rows plus all 7 `Never-worked` rows). |
| `relationship` | str | Household role (6 levels) | `Husband` is `13,192` Male / `1` Female; `Wife` is `1,566` Female / `2` Male. |
| `race` | str | Self-reported race (5 levels) | `White` 85.4%, `Black` 9.6%, `Asian-Pac-Islander` 3.2%, `Amer-Indian-Eskimo` 1.0%, `Other` 0.8%. |
| `sex` | str | Sex (`Male`, `Female`) | `21,790` Male (`66.9%`), `10,771` Female (`33.1%`). |
| `capital.gain` | int | Capital gains (USD) | `91.67%` zeros (`29,849` rows); `159` rows top-coded at `99,999`; skew `11.95`. |
| `capital.loss` | int | Capital losses (USD) | `95.33%` zeros (`31,042` rows); max `4,356`; skew `4.59`. |
| `hours.per.week` | int | Usual weekly hours (1 to 99) | Median 40 (`46.73%` equal to 40); `85` rows top-coded at `99`. |
| `native.country` | str | Country/territory of origin (41 + `"?"`) | `583` rows (`1.79%`) have `"?"`; `89.6%` `United-States`. |
| `income` | str | Income bracket (`<=50K`, `>50K`) | `24,720` `<=50K` (`75.92%`), `7,841` `>50K` (`24.08%`). |

## Data Quality Summary
- `isna().sum()` is `0` across all columns because missing values are stored as `"?"`.
- `2,399` rows (`7.37%`) have at least one `"?"`.
- `24` rows are exact 15-column duplicates; `3,465` rows match on all features and target once `fnlwgt` is excluded.
