# AI-Powered Credit Risk Assessment System

## Overview

This project predicts whether a customer is likely to default on a loan using machine learning techniques. The solution uses customer application data, previous credit history, and historical loan information to generate risk scores and classify customers into different risk categories.

---

# Dataset Used

Files:

* application_train.csv
* application_test.csv
* bureau.csv
* previous_application.csv

---

# Installation

```bash
pip install pandas
pip install numpy
pip install scikit-learn
pip install lightgbm
pip install shap
pip install imbalanced-learn
pip install joblib
```

---

# Import Libraries

```python
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    classification_report
)

from imblearn.over_sampling import SMOTE

from lightgbm import LGBMClassifier

import joblib
```

---

# Load Dataset

```python
train = pd.read_csv("application_train.csv")
test = pd.read_csv("application_test.csv")
bureau = pd.read_csv("bureau.csv")
previous = pd.read_csv("previous_application.csv")
```

---

# Feature Engineering

```python
train['AGE'] = abs(train['DAYS_BIRTH']) / 365

train['EMP_YEARS'] = abs(train['DAYS_EMPLOYED']) / 365

train['INCOME_CREDIT_RATIO'] = (
    train['AMT_INCOME_TOTAL'] /
    train['AMT_CREDIT']
)

train['CREDIT_ANNUITY_RATIO'] = (
    train['AMT_CREDIT'] /
    train['AMT_ANNUITY']
)
```

---

# Bureau Data Integration

```python
bureau_features = bureau.groupby(
    'SK_ID_CURR'
).agg({

    'AMT_CREDIT_SUM':'sum',
    'CREDIT_DAY_OVERDUE':'max'

}).reset_index()

train = train.merge(
    bureau_features,
    on='SK_ID_CURR',
    how='left'
)
```

---

# Previous Application Integration

```python
prev_features = previous.groupby(
    'SK_ID_CURR'
).agg({

    'AMT_APPLICATION':'mean',
    'AMT_CREDIT':'mean'

}).reset_index()

train = train.merge(
    prev_features,
    on='SK_ID_CURR',
    how='left'
)
```

---

# Missing Value Handling

```python
for col in train.columns:

    if train[col].dtype != 'object':

        train[col].fillna(
            train[col].median(),
            inplace=True
        )
```

---

# Label Encoding

```python
le = LabelEncoder()

for col in train.columns:

    if train[col].dtype == 'object':

        train[col] = le.fit_transform(
            train[col].astype(str)
        )
```

---

# Train Test Split

```python
X = train.drop(
    'TARGET',
    axis=1
)

y = train['TARGET']

X_train,X_test,y_train,y_test = train_test_split(

    X,
    y,

    test_size=0.2,

    stratify=y,

    random_state=42
)
```

---

# Handle Class Imbalance

```python
smote = SMOTE(
    random_state=42
)

X_train_smote,y_train_smote = smote.fit_resample(
    X_train,
    y_train
)
```

---

# Train LightGBM Model

```python
model = LGBMClassifier(

    n_estimators=300,

    learning_rate=0.05,

    random_state=42
)

model.fit(
    X_train_smote,
    y_train_smote
)
```

---

# Model Evaluation

```python
pred = model.predict(X_test)

prob = model.predict_proba(X_test)[:,1]

print(
    "ROC AUC:",
    roc_auc_score(
        y_test,
        prob
    )
)
```

### Result

```text
ROC AUC = 0.753
```

---

# Risk Scoring Engine

```python
def risk_score(probability):

    return round(
        probability * 100,
        2
    )
```

---

# Risk Category

```python
def risk_category(score):

    if score < 30:
        return "LOW"

    elif score < 70:
        return "MEDIUM"

    else:
        return "HIGH"
```

---

# Sample Prediction

```python
customer = X_test.iloc[[0]]

probability = model.predict_proba(
    customer
)[0][1]

score = risk_score(
    probability
)

category = risk_category(
    score
)

print("Risk Score:", score)

print("Risk Category:", category)
```

---

# Save Model

```python
joblib.dump(
    model,
    "credit_risk_model.pkl"
)
```

---

# Business Impact

The system helps financial institutions:

* Identify high-risk borrowers
* Reduce loan default losses
* Improve credit approval decisions
* Generate explainable risk scores
* Support data-driven lending strategies

---

# Model Performance

| Metric        | Value                    |
| ------------- | ------------------------ |
| ROC-AUC Score | 0.753                    |
| Algorithm     | LightGBM                 |
| Problem Type  | Binary Classification    |
| Dataset       | Home Credit Default Risk |

---

# Author

Avinash Kumar

B.Tech CSE (AI & ML)

Email: [avinashmehus9548@gmail.com](mailto:avinashmehus9548@gmail.com)
