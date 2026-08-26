# Telecom Customer Churn Analysis

Predicting which telecom customers will leave, why, and what to do about it —
with a hand-built model benchmarked against AutoML.

## The question

A telecom provider loses 14.6% of its customers. Which ones, what drives it, and
where should retention budget go?

## Data

[Telecom Churn Dataset](https://www.kaggle.com/datasets/mnassrib/telecom-churn-datasets)
(mnassrib, Kaggle). 3,333 customers across 20 columns: call minutes and volumes
split by day / evening / night / international, two add-on plans, and a customer
service call count.

The data ships pre-split as two files — 2,666 training and 667 test customers.
Because they are never combined, training data cannot leak into the test set.
That is a stronger guarantee than splitting one file yourself.

## Findings

**1. Churn is a cliff at the 4th service call.**

| calls | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| churn rate | 0.142 | 0.105 | 0.102 | 0.106 | **0.481** | 0.592 |

Flat near 10% through three calls, then 4.5x higher at the fourth. That shape
matters: a cliff gives you a trigger, not a risk score. Only 7.9% of customers
ever reach it, so acting on it is cheap.

**2. International plan subscribers churn at 3.9x the base rate** — 43.7% against
11.3%. Read as rates, not counts: there are 2,396 non-subscribers against 270
subscribers, so raw counts would make the plan look harmless.

**3. High day usage is really a high bill.** Day minutes bill at $0.17 against
$0.045 at night. Churners average an estimated $67.46/month; stayers average
$58.52. This reframes "heavy users churn" as "expensive customers churn" — a
pricing problem, not a usage problem.

## Recommendations

| Finding | Action |
|---|---|
| Cliff at 4 service calls | Auto-route any account reaching a 4th call to a retention specialist. The threshold is sharp enough to trigger on directly, and only 7.9% of customers reach it. |
| Intl plan churns at 3.9x | Audit international plan pricing and call quality. A paid add-on that quadruples churn is a product defect, not a customer problem. |
| Bill size drives churn | Flag high day-usage customers for a proactive plan review before the bill becomes the reason to leave. |

Estimated revenue at risk in the test cohort: **$6,409/month — $76,907/year.**

## Modelling

**The baseline that matters:** predicting "stay" for every customer scores 85.8%
accuracy on the test set and identifies zero churners. Every accuracy figure here
is compared against that number, and models are judged on **churn recall**, not
accuracy — a missed churner costs an entire customer relationship, while a false
alarm costs one discount.

| Model                   | Churn recall | Churn precision | ROC-AUC |
|-------------------------|--------------|-----------------|---------|
| Majority-class baseline | 0.00         | —               | 0.500   |
| Logistic Regression     | 0.84         | 0.48            | 0.855   |
| Random Forest           | 0.87         | 1.00            | 0.936   |

Random Forest catches 83 of 95 churners with zero false positives; logistic
regression catches 80 but drags 85 innocent customers along.

**Why the gap is interesting.** Logistic regression fits a straight line, so every
extra service call must shift the odds by a constant amount. The real pattern is
flat and then a cliff — a line cannot be both. A tree splits
`Customer_service_calls >= 4` in one step and represents it exactly. The 0.08 AUC
gap is evidence that the relationship is a **threshold, not a slope**.

## AutoML comparison

`automl.ipynb` runs PyCaret 3.3.2, training 15 algorithms and ranking them by
cross-validated AUC, then tuning the winner for recall.

| Model                               | Accuracy | Recall | Precision | AUC       |
|-------------------------------------|----------|--------|-----------|-----------|
| Random Forest (hand-built)          | 0.980    | 0.870  | 1.000     | **0.936** |
| LightGBM (AutoML winner, tuned)     | 0.979    | 0.874  | 0.977     | 0.930     |
| Dummy classifier                    | 0.855    | 0.000  | 0.000     | 0.500     |

**AutoML did not beat the hand-built model.** Fifteen algorithms and automated
tuning landed in the same place as a Random Forest with `class_weight="balanced"`.
The ceiling here is set by the data, not the algorithm — which is itself the
useful result.

One methodological note carried in the notebook: `plot_model()` called after
`finalize_model()` reported AUC = 1.00 and a flawless confusion matrix. That is an
artifact — `finalize_model()` retrains on 100% of the training data, including the
portion PyCaret held back internally, so the plot evaluates against data the model
has now seen. The 534-row confusion matrix gives it away: that is 20% of the 2,666
training rows, not the 667-row test file. Those plots were discarded, and every
reported metric comes from `predict_model()` on the untouched holdout.

## Repo structure

```
.
├── data/
│   ├── churn-bigml-80.csv          # 2,666 training customers
│   └── churn-bigml-20.csv          # 667 held-out customers
├── notebooks/
│   ├── telecom-churn-eda.ipynb     # EDA, feature engineering, modelling
│   └── automl.ipynb                # PyCaret benchmark
├── requirements.txt                # environment for the EDA notebook
├── requirements-automl.txt         # environment for the AutoML notebook
├── LICENSE
└── README.md
```

## Running it

The two notebooks need **separate environments**. PyCaret 3.3.2 pins older
versions of scikit-learn, pandas, and numpy than the EDA notebook uses, so they
cannot share one install.

EDA and modelling notebook:

Both environments target **Python 3.9**. PyCaret 3.3.2 and its pinned numpy do not install on Python 3.12 or later.


```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/telecom-churn-eda.ipynb
```

AutoML notebook:

```bash
python3 -m venv pycaret-env
source pycaret-env/bin/activate
pip install -r requirements-automl.txt
jupyter notebook notebooks/automl.ipynb
```

Run cells top to bottom. Data paths are relative to `notebooks/`.

## Limitations

- **No timestamps.** This predicts *who* churns, not *when*.
- **`est_monthly_bill` is reconstructed** from per-minute rates recovered from the
  charge columns, not from real billing records.
- **Correlation is not causation.** The international plan result is a hypothesis;
  confirming it needs an experiment.
- **Small test set.** 667 customers contain roughly 95 churners, so churn-class
  metrics move noticeably between runs.
- **The 1.00 precision figure is fragile.** Zero false positives on 95 churners is
  real on this split but rests on a small sample — treat it as "very high here,"
  not as a property of the model.
- **Correlated features distort the importance ranking.**
  `Customer_service_calls` (0.085) and `many_service_calls` (0.075) encode nearly
  the same fact and split the credit; combined they would rank second. Read the
  importances in correlated groups, not row by row.

## License

MIT. The license covers the code in this repository. 
