# Loan Default Risk Modelling: What Affects Bank Loans?

**A regression analysis of 38,576 consumer loans issued in 2021**

| | |
|---|---|
| **Author** | Tobenna Okeke · [LinkedIn](https://linkedin.com/in/tobenna-okeke) · [GitHub](https://github.com/tobezhanabi) |
| **Date** | December 30, 2026 |
| **Tools** | Python (pandas, NumPy, statsmodels, scikit-learn, matplotlib, seaborn), Jupyter |
| **Methods** | Logistic regression, linear regression, cross-validation, multicollinearity (VIF) and residual diagnostics |
| **Data** | 38,576 loans from the bank's 2021 portfolio, 24 fields (loan terms, borrower profile, repayment outcome) |
| **Companion project** | Bank Loan Performance Analysis: SQL Server and Tableau KPI work and the PACE report on the same dataset |

---

## Contents

1. [Executive summary](#1-executive-summary)
2. [Goal and business questions](#2-goal-and-business-questions)
3. [Data](#3-data)
4. [Tools and methods](#4-tools-and-methods)
5. [Data preparation](#5-data-preparation)
6. [Exploratory analysis](#6-exploratory-analysis)
7. [Model 1: what drives loan default?](#7-model-1-what-drives-loan-default)
8. [Follow-up questions on term and verification](#8-follow-up-questions-on-term-and-verification)
9. [Models 2 to 5: term choice, risk grade, interest rate and loan amount](#9-models-2-to-5-term-choice-risk-grade-interest-rate-and-loan-amount)
10. [What affects loans: the consolidated answer](#10-what-affects-loans-the-consolidated-answer)
11. [Recommendations](#11-recommendations)
12. [Limitations](#12-limitations)
13. [Next steps](#13-next-steps)
14. [Appendix](#14-appendix)

---

## 1. Executive summary

**Goal.** Identify which loan and borrower characteristics are associated with loan default (a "charge-off"), how well default can be scored in advance, and what else shapes the terms and size of the loans the bank writes.

**Approach.** Starting from a cleaned dataset of 38,576 loans, I built five regression models in Python: a main logistic regression for charge-off, three follow-up logistic models (60-month term, high-risk grade, and checks on the term and verification effects), and two linear regressions (interest rate and loan amount). Every model was checked for data leakage, multicollinearity and, where relevant, residual patterns.

**Headline results**

| Question | Answer |
|---|---|
| Overall default rate | **14.2%** of finished loans (5,333 of 37,478) were charged off |
| Strongest driver of default | **Credit grade.** Grade F loans have **5.2x** the odds of default of Grade A loans |
| Does loan term matter? | **Yes.** 60-month loans have about **1.84x** the odds of 36-month loans, even after controlling for grade, income and the other factors |
| Does purpose matter? | **Yes.** Small business loans have **2.2x** the odds of debt consolidation loans; credit card refinancing, car and major purchase loans are safer |
| Does income protect? | **Yes.** Doubling income lowers the odds of default by about **32%** |
| Do verified borrowers default more? | **Not once other factors are considered.** The raw gap (16.5% vs 12.4%) vanishes (odds ratio 1.01, p = 0.81) |
| Can default be scored in advance? | **Moderately well.** AUC 0.70; the riskiest tenth of loans default **14x** as often as the safest tenth (32.8% vs 2.3%) |
| What drives the interest rate? | **Grade.** Grade G is 13.6 points above Grade A; the model explains 93% of rate variation |
| What drives the loan amount? | **Income and purpose.** Doubling income goes with about **$3.8k** larger loans; vacation and car loans are far smaller |

**Bottom line.** Default risk is concentrated in a recognisable set of loans: low grades (D to G), 60-month terms and small business purposes. The model separates safe from risky loans usefully, but its overall predictive power is modest (AUC 0.70), because the dataset lacks credit-history data. These findings support risk-based pricing and tighter underwriting in the high-risk segments, while the core debt consolidation and credit card refinancing business performs well.

---

## 2. Goal and business questions

### 2.1 Goal

The goal of this project is to **understand what affects loans and loan default**, using statistical models that are transparent enough to explain to a credit-risk team. It is deliberately an explanatory project first and a predictive one second: a model that says *why* loans default is more useful to a lender than one that is a black box.

### 2.2 Questions and the model used for each

| # | Business question | Model | Outcome variable |
|---|---|---|---|
| 1 | What factors are associated with a loan being charged off? | Logistic regression | Charged off (1) vs fully paid (0) |
| 2 | Does the 60-month term effect remain after controlling for grade? | Logistic regression (nested models) | Charged off |
| 3 | Do verified borrowers really default more? | Logistic regression (nested models) | Charged off |
| 4 | How well can default be scored in advance? | Logistic regression, train/test evaluation | Charged off |
| 5 | What predicts a borrower choosing a 60-month term? | Logistic regression | 60-month (1) vs 36-month (0) |
| 6 | What predicts landing in a high-risk grade (D to G)? | Logistic regression | High-risk grade (1) vs A to C (0) |
| 7 | What drives the interest rate? | Linear regression | Interest rate (percentage points) |
| 8 | What drives the loan amount? | Linear regression | Loan amount ($ thousands) |

### 2.3 A question this data cannot answer

*"What makes someone more likely to take a loan at all?"* cannot be answered here. Every record is a loan that was issued; there are no people who declined to borrow or were rejected. A model needs both outcomes to learn what separates them. The closest valid question is the choice of term (question 5), which every borrower in the data actually made.

---

## 3. Data

The dataset contains **38,576 loans** issued between 1 January and 12 December 2021, one row per loan, with 24 fields.

| Group | Fields used |
|---|---|
| Loan terms | `loan_amount`, `term` (36 or 60 months), `grade`, `purpose`, `int_rate` |
| Borrower profile | `annual_income`, `dti` (debt-to-income ratio), `emp_length`, `home_ownership`, `verification_status`, `total_acc` (total credit accounts) |
| Outcome | `loan_status` (Fully Paid, Current, Charged Off) |
| Excluded from models | `id`, `member_id`, `emp_title`, `application_type` (single value), `installment` (duplicates loan amount), `sub_grade` and `address_state` (too granular for a first model), and the post-issue fields listed in section 5.3 |

**Outcome definitions**

| Status | Meaning | Loans |
|---|---|---:|
| Fully Paid | Borrower repaid in full | 32,145 |
| Current | Still being repaid; the final outcome is not yet known | 1,098 |
| Charged Off | The lender has written the loan off as a loss because the borrower stopped paying (default) | 5,333 |

For the default models, **Current loans are excluded**, because treating an unfinished loan as "did not default" would understate risk. That leaves **37,478 finished loans, of which 14.2% were charged off.**

> **Note on comparability.** Default rates in this report are calculated on finished loans only. The companion PACE report includes Current loans in the denominator, so its rates are slightly lower (for example, 13.8% overall instead of 14.2%).

---

## 4. Tools and methods

### 4.1 Tools

| Tool | Used for |
|---|---|
| **Python 3** with **pandas** and **NumPy** | Loading, cleaning, transforming and summarising the data |
| **statsmodels** | Logistic and linear regression with full statistical output (coefficients, odds ratios, confidence intervals, p-values), VIF and heteroscedasticity tests |
| **scikit-learn** | Train/test splitting, scaling, prediction models, cross-validation and evaluation metrics (AUC, precision, recall) |
| **matplotlib** and **seaborn** | Charts |
| **Jupyter** (VS Code) | Step-by-step, reproducible notebook |
| **Git and GitHub** | Version control and publication |

### 4.2 Methods in plain language

| Method | What it does | How to read the result |
|---|---|---|
| **Logistic regression** | Models a yes/no outcome (such as default) as a function of several factors at once | Reported as **odds ratios**: 1 means no effect, above 1 raises the odds, below 1 lowers them |
| **Odds ratio and 95% confidence interval** | Size of an effect, holding the other factors constant, with a plausible range | If the interval includes 1 (or p > 0.05), the effect is not statistically clear |
| **Linear regression** | Models a numeric outcome (interest rate, loan amount) | Coefficient = change in the outcome per one-unit increase in the factor |
| **R-squared (R2)** | Share of the outcome's variation the model explains (0 to 1) | Higher is better; judged on **test** data |
| **AUC** (area under the ROC curve) | Chance the model ranks a random defaulter above a random non-defaulter | 0.5 = coin flip, 1.0 = perfect; 0.70 is modest but useful |
| **Precision and recall** | Of loans flagged risky, the share that truly default (precision); of all defaults, the share caught (recall) | There is a trade-off controlled by the decision threshold |
| **Train/test split** | Model learns from 80% of loans and is scored on the unseen 20% | Prevents flattering, in-sample results |
| **Cross-validation** | Repeats training and testing on 5 different slices | Stable scores mean the model is not overfitted |
| **VIF** (variance inflation factor) | Measures how much a factor duplicates the others | Above about 10 is a problem; this can make coefficients unstable |
| **Residual diagnostics** | Checks that the errors of a linear model are evenly spread and roughly bell-shaped | Funnel shapes indicate heteroscedasticity |

### 4.3 Why these models

Regression was chosen over more complex machine-learning methods because the project's goal is **explanation**. Each coefficient has a direct business reading ("a 60-month loan has about 1.8 times the odds of default"), and the effect of each factor is estimated while holding the others constant. Credit-risk teams also generally require models they can justify to regulators and customers.

---

## 5. Data preparation

### 5.1 Quality checks

| Check | Result |
|---|---|
| Row count against the SQL table | 38,576 rows; funded ($435,757,075) and received ($473,070,933) totals match the SQL results exactly |
| Missing values | Only `emp_title` (1,438 rows, 3.7%); dropped, so no imputation was needed |
| Duplicate loan IDs | None |
| Impossible values (income, DTI, loan amount, rate, payments) | None |
| Category consistency | `purpose` mixed capitalisation; `term` had stray whitespace on every value; `home_ownership` had two tiny groups (`NONE` = 3, `OTHER` = 98) |

### 5.2 Cleaning and transformation

| Step | Why |
|---|---|
| Stripped whitespace and converted `term` to a number (36 or 60) | Models need numbers, and `" 36 months"` would not match `"36 months"` |
| Standardised `purpose` to lowercase; merged `NONE` into `OTHER` in `home_ownership` | Avoids one category being split in two and a three-row group |
| Converted `emp_length` to years (`< 1 year` = 0, `10+ years` = 10) | Allows a numeric effect per year of employment |
| Converted `int_rate` and `dti` to percentage points | Coefficients read as "per extra point" |
| Took the log of `annual_income` | Income is heavily right-skewed (skewness about 31, maximum $6,000,000); the log brings skewness to about 0.2. All rows were kept |
| Expressed loan amount in thousands of dollars | An odds ratio "per dollar" rounds to 1.000 and is unreadable |
| One-hot encoded grade, purpose, home ownership and verification status, with reference groups of **Grade A, debt consolidation, Rent and Not Verified** | Every effect reads as a comparison with a clear baseline |

### 5.3 Data leakage

A model must only use information that was available **when the loan decision was made**. Four fields were excluded from the default model because they are recorded as the loan unfolds:

| Field | Why it leaks |
|---|---|
| `total_payment` | Defaulted loans stop paying: the average is **$12,804** for fully paid loans against **$6,991** for charged-off loans, so it would "predict" the outcome by revealing it |
| `last_payment_date`, `next_payment_date`, `last_credit_pull_date` | Recorded after issue |

Including these would give an almost perfect but meaningless score. A checkpoint in the notebook asserts that none of them is in the model's feature matrix.

---

## 6. Exploratory analysis

### 6.1 Charge-off rate by grade and term

![Charge-off by grade and term](charts/m_eda_grade_term.png)

**Interpretation.** Risk rises almost without exception as grade falls: A 5.7%, B 11.8%, C 16.6%, D 21.6%, E 26.5%, F 32.5%, G 33.1%. Grade A loans default at 5.7%, well below the 14.2% average, and grades E to G default at more than 26%. (The small step from F to G is within noise, because Grade G has only 313 loans.) Term is the second strong signal: **10.7%** of 36-month loans default against **25.0%** of 60-month loans, a gap of more than two to one.

### 6.2 Charge-off rate by purpose

![Charge-off by purpose](charts/m_eda_purpose.png)

**Interpretation.** Default rates vary widely by purpose. Small business loans are the riskiest at **26.7%**, almost double the average, followed by renewable energy and educational loans (both small groups). Wedding, major purchase and credit card refinancing loans default least. Debt consolidation, the largest category, sits close to the average at 15.0%.

| Purpose | Finished loans | Charge-off rate |
|---|---:|---:|
| small business | 1,703 | 26.7% |
| renewable energy | 93 | 18.3% |
| house | 352 | 16.2% |
| educational | 315 | 15.9% |
| other | 3,704 | 15.8% |
| medical | 655 | 15.3% |
| moving | 552 | 15.2% |
| debt consolidation | 17,647 | 15.0% |
| vacation | 348 | 14.4% |
| home improvement | 2,782 | 11.8% |
| car | 1,448 | 10.7% |
| credit card | 4,897 | 10.4% |
| major purchase | 2,075 | 9.9% |
| wedding | 907 | 9.5% |

### 6.3 Borrower characteristics

| Characteristic | Charge-off rate by group |
|---|---|
| Home ownership | Mortgage 13.5%, Other 17.8%, Own 14.3%, Rent 14.9% |
| Verification status | Not Verified 12.4%, Source Verified 14.6%, Verified 16.5% |
| Employment length | Between 12.7% and 15.6% for every length of service |

**Interpretation.** Home ownership and employment length show little separation: employment length varies within a narrow 12.7% to 15.6% band with no trend, so tenure alone does not distinguish good borrowers from bad. Verification status shows a puzzling pattern (verified borrowers default *more*), which section 8.2 explains.

Comparing the borrowers who defaulted with those who did not:

| Average | Fully paid | Charged off |
|---|---:|---:|
| Interest rate | 11.64% | 13.88% |
| Loan amount | $10,930 | $12,288 |
| DTI | 13.17% | 14.00% |
| Annual income | $70,428 | $63,516 |

Defaulters borrowed more, at higher rates, with higher debt burdens and lower incomes. The interest rate shows the clearest separation.

### 6.4 Correlations and multicollinearity

![Correlation matrix](charts/m_eda_correlation.png)

**Interpretation.** The correlations with default are all modest. The strongest are interest rate (**+0.21**) and term (**+0.18**); income is negative (-0.06), meaning higher income goes with lower risk. Even the strongest correlation is only about 0.2, which is normal for default data and is the reason a multi-factor model is needed instead of any single indicator.

Two multicollinearity findings shaped the models:

- **`loan_amount` and `installment` are almost the same variable** (correlation 0.93; variance inflation factors above 16 when both were included). `installment` was dropped; afterwards every VIF was about 1.5 or lower.
- **Interest rate is largely set by grade**: the average rate climbs from 7.3% for Grade A to 21.4% for Grade G. Including both in one model hides the effect of each (see section 8.3), so the main default model uses grade and leaves the rate out.

---

## 7. Model 1: what drives loan default?

### 7.1 Specification

| Item | Detail |
|---|---|
| Method | Logistic regression (statsmodels for inference; scikit-learn with balanced class weights for prediction) |
| Outcome | Charged off (1) vs fully paid (0) |
| Sample | 37,478 finished loans; 80/20 stratified split into **29,982 training** and **7,496 test** loans (14.2% and 14.2% defaults) |
| Factors | Loan amount, term, DTI, log income, total accounts, employment years, grade, purpose, home ownership, verification status (30 model columns) |
| Excluded | Leakage fields, `installment`, `int_rate`, `sub_grade`, `address_state` |

### 7.2 Overall model quality

| Metric | Result | Meaning |
|---|---:|---|
| AUC (test set) | **0.702** | Modest, useful discrimination |
| AUC (5-fold cross-validation) | **0.699 ± 0.007** | Stable; no sign of overfitting |
| Recall at threshold 0.5 | 68% | The model catches about two thirds of defaults |
| Precision at threshold 0.5 | 23% | About one in four flagged loans really defaults |
| Accuracy at threshold 0.5 | 63% | **Not a good yardstick** (see below) |
| Pseudo R-squared | 0.079 | Typical for credit data without credit-history fields |

**Confusion matrix (test set, threshold 0.5)**

| | Predicted: fully paid | Predicted: charge-off |
|---|---:|---:|
| **Actual: fully paid** | 4,017 | 2,412 |
| **Actual: charged off** | 342 | 725 |

**Why accuracy is not used to judge the model.** A model that simply predicted "fully paid" for every loan would be right 85.8% of the time but would catch no defaults at all. The model was therefore trained with balanced class weights, which deliberately flags more loans to catch more defaults, lowering accuracy to 63% while achieving 68% recall. AUC, recall and precision are the appropriate measures.

![ROC curve](charts/m_roc_curve.png)

**Interpretation.** The ROC curve sits clearly above the diagonal "random guessing" line. An AUC of 0.70 means that if you pick one defaulter and one non-defaulter at random, the model scores the defaulter as riskier about 70% of the time.

### 7.3 What raises or lowers the odds of default

![Odds ratio forest plot](charts/m_odds_ratio_forest.png)

Each point is an odds ratio compared with the reference group, with its 95% confidence interval. Points to the right of the dashed line mean higher odds of default; grey points are not statistically distinguishable from no effect.

| Factor | Odds ratio | 95% interval | p-value | Significant |
|---|---:|---|---:|:---:|
| Grade B (vs A) | 1.94 | 1.73 to 2.19 | <0.001 | Yes |
| Grade C | 2.79 | 2.47 to 3.15 | <0.001 | Yes |
| Grade D | 3.46 | 3.04 to 3.94 | <0.001 | Yes |
| Grade E | 3.89 | 3.35 to 4.53 | <0.001 | Yes |
| Grade F | 5.18 | 4.26 to 6.29 | <0.001 | Yes |
| Grade G | 4.87 | 3.60 to 6.58 | <0.001 | Yes |
| Small business (vs debt consolidation) | 2.19 | 1.91 to 2.51 | <0.001 | Yes |
| Moving | 1.38 | 1.06 to 1.80 | 0.018 | Yes |
| Other purpose | 1.26 | 1.12 to 1.41 | <0.001 | Yes |
| Credit card refinancing | 0.75 | 0.67 to 0.85 | <0.001 | Yes |
| Car | 0.79 | 0.65 to 0.97 | 0.027 | Yes |
| Major purchase | 0.80 | 0.67 to 0.95 | 0.01 | Yes |
| Wedding | 0.73 | 0.56 to 0.94 | 0.013 | Yes |
| Source Verified (vs Not Verified) | 1.02 | 0.94 to 1.11 | 0.64 | No |
| Verified | 1.01 | 0.93 to 1.10 | 0.81 | No |
| Mortgage (vs Rent) | 0.98 | 0.90 to 1.06 | 0.60 | No |
| Own | 0.97 | 0.85 to 1.11 | 0.69 | No |

**Numeric factors** (odds ratios per unit, holding everything else constant):

| Factor | Odds ratio | Reading |
|---|---:|---|
| Term (per month) | 1.026 | 60 vs 36 months (24 extra months): **1.84x** the odds (95% interval 1.70 to 2.00) |
| Log income | 0.57 | Doubling income: **0.68x** the odds, or about **32% lower** (interval 0.64 to 0.72) |
| Employment length (per year) | 1.02 | Slightly *higher* odds per extra year (about +2%); small and counter-intuitive, so not a reliable signal |
| DTI (per point) | 1.007 | About +0.7% odds per point; statistically detectable (p = 0.017) but economically small |
| Total accounts (per account) | 1.004 | Negligible |
| Loan amount (per $1) | 1.000 | Significant (p = 0.006) but tiny per dollar; later models rescale it to $1,000 |

**What the results tell us**

1. **Credit grade is the dominant driver.** Odds rise steadily from Grade B (1.94x) through C (2.79x), D (3.46x) and E (3.89x) to F (5.18x) and G (4.87x), always compared with Grade A. Grade G's interval is wide (3.60 to 6.58) because only 313 loans carry that grade, so F and G should be read as "about five times riskier than A", not as a ranking between them.
2. **Term matters independently.** The 60-month effect (1.84x) is estimated *after* accounting for grade, income, DTI and the rest, so it is not just a reflection of weaker borrowers choosing longer terms.
3. **Purpose matters.** Small business loans carry 2.2x the odds of debt consolidation loans, and moving loans are higher too. Credit card refinancing (0.75x), car (0.79x), major purchase (0.80x) and wedding (0.73x) loans are lower than the baseline.
4. **Higher income protects.** The effect is large and precisely estimated.
5. **Verification status and home ownership do not matter** once the other factors are controlled (all intervals include 1; for "Verified", p = 0.81).

### 7.4 Scoring loans by risk

Loans in the test set were sorted by predicted default probability, cut into ten equal groups (deciles), and the **actual** default rate in each was measured.

![Risk deciles](charts/m_risk_deciles.png)

| Decile (1 = safest) | Loans | Average predicted risk | Actual default rate |
|---:|---:|---:|---:|
| 1 | 750 | 18.8% | 2.3% |
| 2 | 750 | 25.7% | 6.5% |
| 3 | 749 | 31.9% | 7.2% |
| 4 | 750 | 37.8% | 9.3% |
| 5 | 749 | 43.0% | 9.9% |
| 6 | 750 | 48.2% | 14.1% |
| 7 | 749 | 53.4% | 16.6% |
| 8 | 750 | 59.0% | 19.5% |
| 9 | 749 | 65.9% | 24.2% |
| 10 | 750 | 75.6% | 32.8% |

**Interpretation.** The actual default rate climbs almost steadily from **2.3%** in the safest decile to **32.8%** in the riskiest, a **14-fold** spread. This is the clearest evidence that the model is useful: although AUC is modest, it ranks loans in a commercially meaningful order. The predicted and actual rates in the table also line up closely, showing the model is well calibrated.

### 7.5 Choosing a decision threshold

A loan is flagged as high risk when its predicted probability exceeds a **threshold**. There is no single correct value; it depends on the cost of missing a default against the cost of rejecting a good borrower.

![Threshold trade-off](charts/m_threshold_tradeoff.png)

| Threshold | Precision | Recall | Share of loans flagged |
|---:|---:|---:|---:|
| 0.3 | 17.0% | 93.1% | 78% |
| 0.4 | 19.3% | 82.8% | 61% |
| 0.5 | 23.1% | 67.9% | 42% |
| 0.6 | 27.5% | 45.1% | 23% |
| 0.7 | 33.4% | 22.6% | 10% |

**Interpretation.** A lender who wants to catch most defaults (threshold 0.4) flags about 61% of the book and catches 83% of defaults, but most flagged loans are fine. A stricter lender (threshold 0.6) flags only 23% of loans with higher precision (27%), but misses more defaults. In practice the model is best used to **tier** loans (as with the deciles) rather than to make a hard accept/reject call.

---

## 8. Follow-up questions on term and verification

### 8.1 Does the 60-month effect survive controlling for grade?

Three nested models were fitted on all finished loans, adding controls step by step.

![Term effect](charts/m_term_effect.png)

| Model | Odds ratio, 60 vs 36 months | 95% interval | Pseudo R2 |
|---|---:|---|---:|
| Term only | 2.78 | 2.62 to 2.95 | 0.034 |
| + borrower controls | 2.66 | 2.48 to 2.85 | 0.056 |
| + grade | 1.86 | 1.73 to 2.01 | 0.079 |

**Interpretation.** The raw gap is a **2.78x** difference in odds. Adding borrower controls changes little (2.66x), but adding **grade** cuts it to **1.86x**. About a third of the raw term effect therefore reflects riskier borrowers choosing (or being assigned) longer terms. The remaining **1.86x is still large and statistically clear**, so a 60-month term is a genuine risk factor on its own: more time for circumstances to change, and larger exposure.

### 8.2 Are verified borrowers really riskier?

In the raw data, verified borrowers default more (16.5% against 12.4% for not verified). Does this survive controls?

![Verification effect](charts/m_verification_effect.png)

| Model | Group | Odds ratio | 95% interval | p-value |
|---|---|---:|---|---:|
| Verification only | Source Verified | 1.21 | 1.12 to 1.30 | <0.001 |
| Verification only | Verified | 1.39 | 1.30 to 1.49 | <0.001 |
| + grade | Source Verified | 1.07 | 1.00 to 1.16 | 0.064 |
| + grade | Verified | 1.09 | 1.01 to 1.17 | 0.019 |
| + grade, income, controls | Source Verified | 1.01 | 0.93 to 1.09 | 0.83 |
| + grade, income, controls | Verified | 1.01 | 0.93 to 1.09 | 0.87 |

**Interpretation.** The "verified is riskier" odds ratio shrinks from **1.39x** to **1.09x** after adding grade, and to **1.01x (p = 0.87)** after adding income and the other controls. The explanation is the *mix* of borrowers: verified loans are concentrated in riskier grades.

| Verification status | Grade A | Grade B | Grade C | Grade D | Grades E to G |
|---|---:|---:|---:|---:|---:|
| Not Verified | 30.7% | 32.0% | 20.7% | 11.5% | 5.2% |
| Source Verified | 26.1% | 29.6% | 19.9% | 13.6% | 10.8% |
| Verified | 18.7% | 28.5% | 20.5% | 15.3% | 17.0% |

Only 18.7% of verified loans are Grade A (against 30.7% of not-verified loans), while 17.0% of verified loans are in grades E to G (against 5.2%). This is consistent with riskier applications being more likely to be verified. The data cannot confirm *why* the lender chose whom to verify, so the claim is "consistent with", not proven. The practical conclusion is that verification status is **not a risk flag by itself**.

### 8.3 What happens if interest rate is added?

When the interest rate is added to the model alongside grade, the grade effects collapse (Grade B 1.16x, C 1.15x, D 1.10x, E 0.94x, F 0.90x, G 0.71x) and the interest rate takes over (1.15x per percentage point). The two carry nearly the same information, because the rate is set mainly from the grade. This is why interest rate was left out of the main default model: keeping grade gives results that are easier to interpret.

---

## 9. Models 2 to 5: term choice, risk grade, interest rate and loan amount

### 9.1 Model 2: what predicts choosing a 60-month term?

Logistic regression on 38,475 loans (excluding the 101 `Other` home-ownership loans, of which only one is 60-month; including them caused a mathematical "separation" problem). Grade and interest rate are deliberately excluded because the lender assigns them after the application.

![Term choice](charts/m_term_choice.png)

| Factor | Odds ratio | 95% interval | p-value |
|---|---:|---|---:|
| Loan amount (per $1,000) | 1.13 | 1.13 to 1.14 | <0.001 |
| Log income (per unit; doubling = x0.69 odds) | 0.61 | 0.57 to 0.65 | <0.001 |
| DTI (per point) | 1.03 | 1.02 to 1.03 | <0.001 |
| Employment (per year) | 1.04 | 1.03 to 1.05 | <0.001 |
| Car (vs debt consolidation) | 3.33 | 2.92 to 3.81 | <0.001 |
| Renewable energy | 1.82 | 1.06 to 3.13 | 0.029 |
| Mortgage (vs Rent) | 1.35 | 1.26 to 1.44 | <0.001 |
| Credit card refinancing | 0.66 | 0.60 to 0.73 | <0.001 |
| Educational | 0.24 | 0.14 to 0.43 | <0.001 |

**Performance:** test AUC **0.75**, pseudo R2 0.14, a clearly stronger model than the default model.

**Interpretation.** **Loan size is the main driver**: each extra $1,000 raises the odds of a 60-month term by 13%, so a loan $10,000 larger has about **3.5 times** the odds. Purpose matters next: car loans have 3.3x the odds, while educational (0.24x) and credit card refinancing (0.66x) borrowers favour shorter terms. Doubling income lowers the odds by about 29%. This is the closest valid answer to "what goes with taking out a loan", because it models a choice every borrower in the data made.

### 9.2 Model 3: what predicts a high-risk grade (D to G)?

Logistic regression on all 38,576 loans using borrower and loan characteristics.

| Factor | Odds ratio | 95% interval | p-value |
|---|---:|---|---:|
| Small business (vs debt consolidation) | 1.55 | 1.37 to 1.74 | <0.001 |
| Loan amount (per $1,000) | 1.07 | 1.07 to 1.08 | <0.001 |
| Log income (per unit) | 1.14 | 1.07 to 1.22 | <0.001 |
| DTI (per point) | 1.03 | 1.02 to 1.03 | <0.001 |
| Total accounts (each) | 0.98 | 0.98 to 0.98 | <0.001 |
| Mortgage (vs Rent) | 0.78 | 0.74 to 0.84 | <0.001 |
| Own (vs Rent) | 0.87 | 0.78 to 0.97 | 0.011 |
| Credit card refinancing | 0.68 | 0.62 to 0.74 | <0.001 |
| Car | 0.62 | 0.52 to 0.75 | <0.001 |

**Performance:** test AUC **0.66**, pseudo R2 0.06.

**Interpretation.** Small business loans (1.55x), larger loans, higher DTI and renting go with riskier grades; mortgage holders, car and credit card borrowers go with safer ones. **The model is weak**, though (AUC 0.66). That is a useful finding in itself: grades are mostly assigned from credit-history information (credit score, past delinquencies) which is **not in this dataset**, so borrower characteristics explain little of it. Income's positive coefficient (1.14) should not be read as "richer people are riskier"; it is conditional on loan size and DTI, since a large loan relative to the borrower's profile is graded as riskier.

### 9.3 Model 4: what drives the interest rate? (linear regression)

Training set of 30,860 loans; evaluated on the held-out 20%.

![Interest rate by grade](charts/m_rate_by_grade.png)

| Factor | Coefficient (percentage points) | 95% interval | p-value |
|---|---:|---|---:|
| term months | +0.017 | +0.015 to +0.018 | <0.001 |
| dti pct | +0.004 | +0.002 to +0.006 | <0.001 |
| log income | -0.033 | -0.057 to -0.009 | 0.006 |
| loan amount k | +0.015 | +0.013 to +0.017 | <0.001 |
| grade B | +3.559 | +3.527 to +3.591 | <0.001 |
| grade C | +6.057 | +6.022 to +6.092 | <0.001 |
| grade D | +8.157 | +8.116 to +8.197 | <0.001 |
| grade E | +9.981 | +9.928 to +10.033 | <0.001 |
| grade F | +11.957 | +11.879 to +12.035 | <0.001 |
| grade G | +13.587 | +13.455 to +13.720 | <0.001 |

(Grade A is the baseline of 0.)

| Fit | Result |
|---|---|
| R2, training / test | **0.923 / 0.926** |
| Test RMSE | 1.01 percentage points, against a standard deviation of 3.71 |
| R2 without grade | 0.237 |

**Interpretation.** The interest rate is effectively a **lookup from grade**: each step down in grade adds roughly two percentage points, and Grade G pays 13.6 points more than Grade A. Once grade is known, everything else moves the rate by less than half a point: 60 vs 36 months adds about 0.4 points, an extra $10,000 of loan adds 0.15 points, and doubling income changes it by about -0.02 points. Without grade, R2 falls from 0.92 to 0.24, and the term effect rises to 3.2 points, because longer loans are mostly assigned to lower grades. **This describes the lender's risk-based pricing policy rather than a discovered relationship**, and should be presented that way.

### 9.4 Model 5: what drives the loan amount? (linear regression)

![Loan amount by purpose](charts/m_loan_by_purpose.png)

| Factor | Coefficient ($ thousands) | 95% interval | p-value |
|---|---:|---|---:|
| log income | +5.51 | +5.37 to +5.65 | <0.001 |
| home ownership Own | +0.55 | +0.26 to +0.83 | <0.001 |
| home ownership Mortgage | +0.47 | +0.31 to +0.64 | <0.001 |
| emp length yrs | +0.11 | +0.09 to +0.13 | <0.001 |
| home ownership Other | -0.43 | -1.86 to +1.00 | 0.56 |
| purpose educational | -3.85 | -4.66 to -3.05 | <0.001 |
| purpose other | -4.07 | -4.32 to -3.83 | <0.001 |
| purpose renewable energy | -4.23 | -5.66 to -2.80 | <0.001 |
| purpose major purchase | -4.25 | -4.57 to -3.93 | <0.001 |
| purpose medical | -4.41 | -4.98 to -3.85 | <0.001 |
| purpose moving | -5.09 | -5.70 to -4.48 | <0.001 |
| purpose car | -5.60 | -5.98 to -5.22 | <0.001 |
| purpose vacation | -6.59 | -7.33 to -5.84 | <0.001 |

(Other purpose coefficients are shown in the chart; baselines are debt consolidation and Rent.)

| Fit | Result |
|---|---|
| R2, training / test | **0.265 / 0.255** |
| Test RMSE | $6.4k, against a standard deviation of $7.5k |

**Interpretation.** Income is the main driver: doubling income goes with a loan about **$3.8k larger**. Purpose is a strong second: vacation loans average $6.6k less than debt consolidation loans, car loans $5.6k less, moving $5.1k less, medical $4.4k less. Homeowners (mortgage or own) borrow about $0.5k more than renters, and each year of employment adds about $0.1k. The model explains only about a quarter of the variation in loan size, so these are tendencies, not precise predictions.

### 9.5 Assumption checks for the linear models

![Interest rate residuals](charts/m_residuals_rate.png)
![Loan amount residuals](charts/m_residuals_loan.png)

| Model | Residual SD | Residual skew | Breusch-Pagan p | Verdict |
|---|---:|---:|---:|---|
| Interest rate | 1.03 | -0.32 | approx. 0 | Mild departures, acceptable |
| Loan amount | 6.40 | 0.75 | 0 | Spread widens for larger loans; needs adjustment |

**Interpretation.** With more than 30,000 observations, the Breusch-Pagan test flags even small departures, so the plots matter more than the p-values. The interest rate residuals are close to evenly spread and bell-shaped. The loan amount residuals fan out as predicted loan size grows (the funnel shape) and are right-skewed. Two remedies were applied: (1) modelling the **log** of the loan amount, which improves R2 to 0.279 and reduces residual skew from 0.75 to -0.58, and expresses effects in percentages (a 10% higher income goes with about a 5% larger loan; vacation loans are about 57% smaller than debt consolidation loans); and (2) heteroscedasticity-robust (HC3) standard errors, which change the standard errors only slightly (for example, from 0.031 to 0.034 on average in the rate model) and alter no conclusion.

---

## 10. What affects loans: the consolidated answer

| Factor | Effect on loans | Strength of evidence |
|---|---|---|
| **Credit grade** | Strongest driver of default (Grade F: 5.2x the odds of Grade A) and of interest rate (Grade G: +13.6 points) | Very strong |
| **Loan term** | 60-month loans have about 1.8x the odds of default, after controlling for grade; term is also chosen more often for larger loans | Strong |
| **Purpose** | Small business is riskiest (2.2x); credit card, car and major purchase loans are safest; purpose also shapes loan size and term | Strong |
| **Income** | Higher income lowers default odds (doubling: about 32% lower), raises loan size (about +$3.8k per doubling) and lowers the chance of a 60-month term | Strong |
| **Loan amount** | Larger loans go with longer terms and slightly riskier grades; small direct effect on default | Moderate |
| **DTI** | Small positive effect on default, term choice and grade | Weak to moderate |
| **Employment length** | No reliable effect | Weak |
| **Home ownership** | No effect on default; small effects on loan size and grade | Weak |
| **Verification status** | No effect on default once grade is considered; reflects the lender's verification policy | None |

---

## 11. Recommendations

1. **Review pricing and approval rules for 60-month loans.** They carry about 1.8x the odds of default even after controlling for grade. Consider tighter approval criteria, lower exposure caps or higher pricing for long-term loans, particularly in weaker grades.
2. **Tighten underwriting for Grades D to G.** These grades default at 22% to 33% and carry three to five times the odds of Grade A. Test stricter DTI limits and lower exposure caps there.
3. **Re-underwrite small business lending.** With 2.2x the odds of default and a 26.7% default rate, this segment needs stronger documentation, collateral or pricing before it grows further.
4. **Use the model to tier loans, not to accept or reject.** The ten risk deciles span 2.3% to 32.8% default. Use them for pricing tiers, monitoring and collections priority, and choose the threshold based on the cost of a missed default.
5. **Do not use verification status as a risk flag.** Its apparent link to default is explained by grade mix.
6. **Protect and grow the low-risk core.** Credit card refinancing, car and major purchase loans, and 36-month Grade A to C loans perform well.
7. **Add credit-history data.** Credit score, delinquency history and utilisation are the most likely route to a substantially better model than AUC 0.70.

---

## 12. Limitations

- **No non-borrowers.** The data contains only issued loans, so it cannot identify who is more likely to take a loan.
- **Association, not causation.** Odds ratios describe how factors go together once the others are held constant; they do not prove that changing a factor would change the outcome.
- **Modest predictive power.** AUC of 0.70 and pseudo R2 of 0.08; key credit-history information is missing.
- **One year of data** (loans issued 1 January to 12 December 2021) may not represent other economic conditions.
- **Current loans excluded.** 1,098 loans with unknown outcomes were left out; if some default later, true default rates will be somewhat higher.
- **Grade and interest rate overlap.** The lender sets the rate largely from the grade, so the rate model (R2 0.93) reflects pricing policy, not an independent relationship.
- **Small categories.** Grade G (313 loans) and `Other` home ownership (101 loans) have wide intervals; `Other` was excluded from the term-choice model.
- **Threshold dependence.** Precision and recall depend on the chosen cut-off; no single value is correct.

---

## 13. Next steps

- Try gradient boosting (for example, XGBoost) and compare with the logistic model, using SHAP values to keep it explainable.
- Add vintage analysis (default by issue month) to test whether the faster growth in the second half of 2021 changed credit quality.
- Build an expected-loss model (probability of default x exposure) by segment.
- Calibrate and test a scorecard from the logistic model.
- Add credit-history variables if a richer dataset becomes available.
- Publish the findings alongside the Tableau dashboards as a single portfolio case study.

---

## 14. Appendix

### A. Complete odds ratios, Model 1 (charge-off)

| Variable | Odds ratio | 95% interval | p-value |
|---|---:|---|---:|
| grade_F | 5.180 | 4.262 to 6.295 | <0.001 |
| grade_G | 4.870 | 3.605 to 6.579 | <0.001 |
| grade_E | 3.893 | 3.348 to 4.527 | <0.001 |
| grade_D | 3.459 | 3.039 to 3.936 | <0.001 |
| grade_C | 2.791 | 2.472 to 3.152 | <0.001 |
| purpose_small business | 2.189 | 1.911 to 2.507 | <0.001 |
| grade_B | 1.944 | 1.727 to 2.188 | <0.001 |
| home_ownership_Other | 1.735 | 0.983 to 3.062 | 0.057 |
| purpose_renewable energy | 1.578 | 0.837 to 2.974 | 0.16 |
| purpose_moving | 1.378 | 1.056 to 1.799 | 0.018 |
| purpose_vacation | 1.362 | 0.957 to 1.937 | 0.086 |
| purpose_other | 1.258 | 1.121 to 1.412 | <0.001 |
| purpose_house | 1.190 | 0.848 to 1.670 | 0.32 |
| purpose_educational | 1.185 | 0.827 to 1.697 | 0.36 |
| purpose_medical | 1.081 | 0.834 to 1.401 | 0.56 |
| term_months | 1.026 | 1.022 to 1.029 | <0.001 |
| verification_status_Source Verified | 1.021 | 0.936 to 1.114 | 0.64 |
| emp_length_yrs | 1.020 | 1.009 to 1.030 | <0.001 |
| verification_status_Verified | 1.011 | 0.925 to 1.105 | 0.81 |
| dti_pct | 1.007 | 1.001 to 1.012 | 0.017 |
| total_acc | 1.004 | 1.000 to 1.007 | 0.035 |
| loan_amount | 1.000 | 1.000 to 1.000 | 0.006 |
| home_ownership_Mortgage | 0.979 | 0.903 to 1.060 | 0.60 |
| home_ownership_Own | 0.973 | 0.852 to 1.111 | 0.69 |
| purpose_home improvement | 0.966 | 0.834 to 1.118 | 0.64 |
| purpose_major purchase | 0.796 | 0.668 to 0.948 | 0.01 |
| purpose_car | 0.794 | 0.647 to 0.974 | 0.027 |
| purpose_credit card | 0.753 | 0.670 to 0.846 | <0.001 |
| purpose_wedding | 0.726 | 0.562 to 0.936 | 0.013 |
| log_income | 0.571 | 0.526 to 0.618 | <0.001 |

### B. Reproducibility

| Item | Detail |
|---|---|
| Random seed | 42 (splits and cross-validation) |
| Train/test split | 80/20, stratified on the outcome |
| Reference groups | Grade A, debt consolidation, Rent, Not Verified |
| Leakage guard | Notebook assertion that no post-issue field is in the feature matrix |
| Notebook | `notebooks/01_loan_default_regression.ipynb` |
| Charts | `charts/` (ROC, odds-ratio forest, risk deciles, residual plots and others) |
| Libraries | pandas, numpy, matplotlib, seaborn, scipy, statsmodels, scikit-learn, openpyxl, jupyter |

### C. Glossary

| Term | Meaning |
|---|---|
| **Charge-off** | A loan the lender has written off as a loss because the borrower stopped paying (default) |
| **DTI** | Debt-to-income ratio: monthly debt payments as a share of monthly income |
| **Grade** | The lender's risk rating of a loan, from A (lowest risk) to G (highest) |
| **Odds ratio** | How much the odds of an outcome are multiplied by a factor, compared with a baseline; 1 means no effect |
| **AUC** | Probability the model ranks a random defaulter above a random non-defaulter |
| **Recall** | Share of all actual defaults the model catches |
| **Precision** | Share of flagged loans that really default |
| **Data leakage** | Using information that would not be known at decision time |
| **Multicollinearity** | Two or more factors that carry nearly the same information |
| **Reference group** | The baseline category that others are compared against |
