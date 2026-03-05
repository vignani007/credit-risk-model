
# Credit Risk Modelling — PD, LGD, EAD and Expected Loss

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-orange?logo=scikit-learn)
![Framework](https://img.shields.io/badge/Framework-Basel%20II%20IRB-navy)
![License](https://img.shields.io/badge/License-MIT-green)

End-to-end implementation of a **Basel II Internal Ratings-Based (IRB) retail credit risk pipeline**, applied to the **LendingClub 2015 consumer loan dataset** (421,094 loans after preprocessing and sample definition).

The project implements the full **Expected Loss framework** used in credit risk modelling:

- Probability of Default (PD)
- Loss Given Default (LGD)
- Exposure at Default (EAD)
- Expected Loss (EL = PD × LGD × EAD)

The repository also includes **model monitoring via Population Stability Index (PSI)**.

---

# Project Pipeline

Raw LendingClub Data (2015)
        │
        ▼
Data Cleaning & Feature Engineering
        │
        ▼
Weight of Evidence (WoE) Encoding
        │
        ▼
Probability of Default Model (Logistic Regression)
        │
        ▼
LGD Two-Stage Model
   ├─ Recovery Occurrence (Logistic)
   └─ Recovery Rate (Linear)
        │
        ▼
Exposure at Default Model (CCF Regression)
        │
        ▼
Expected Loss Calculation
        │
        ▼
Portfolio Risk Breakdown + PSI Monitoring

---

# Results at a Glance

| Component | Key Result |
|---|---|
| PD — AUROC | **0.8211** |
| PD — Gini Coefficient | **0.6423** |
| Mean LGD | **97.76%** |
| Mean EAD | **$14,137** |
| Total Portfolio EL | **$22.26 million** |
| EL as % of Exposure | **1.87%** |
| Score Distribution PSI | **0.0000 (Stable)** |

---

# Project Structure

credit-risk-model/
│
├── utils/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── plotting.py
│   ├── pd_model.py
│   ├── lgd_ead.py
│   └── monitoring.py
│
├── notebooks/
│   ├── 01_data_cleaning.ipynb
│   ├── 02_PD_model.ipynb
│   ├── 03_LGD_EAD_model.ipynb
│   ├── 04_expected_loss.ipynb
│   └── 04_expected_loss_monitoring.ipynb
│
├── data/                  Dataset location (not tracked in git)
├── models/                Generated model artifacts (not tracked in git)
│
├── Credit_Risk_Modelling_Report.pdf
├── requirements.txt
├── environment.yml
└── README.md

---

# Data

This project uses the **LendingClub 2015 loan dataset**.

Download the dataset from Kaggle:

https://www.kaggle.com/datasets/wendykan/lending-club-loan-data

Place the file below in the `data/` directory:

| File | Description |
|---|---|
| loan_data_2015.csv | Raw LendingClub loan dataset |

The repository does **not include raw datasets** due to file size restrictions.

---

# Modelling Approach

## Probability of Default (PD)

Binary **logistic regression** trained on **Weight of Evidence (WoE)** encoded features derived from coarse-classed variables such as:

- credit grade
- interest rate
- debt-to-income ratio
- income
- employment length
- credit history variables

The PD model is converted into a **credit scorecard** using Siddiqi-style log-odds scaling.

Scorecard parameters:

- PDO (Points to Double Odds) = 20
- Base score = 600 at odds 1:19

Resulting score range on 2015 data:

403 – 660

---

## Loss Given Default (LGD)

Recovery distribution is bimodal (many loans have zero recovery).

A **two-stage model** is used:

Stage 1 — Logistic regression predicting:

P(recovery > 0)

Stage 2 — Linear regression predicting:

E(recovery rate | recovery > 0)

Combined LGD:

LGD = 1 − [P(recovery > 0) × E(recovery | recovery > 0)]

---

## Exposure at Default (EAD)

Exposure is modelled using **Credit Conversion Factor (CCF)**:

CCF = (funded_amnt − total_rec_prncp) / funded_amnt

Predicted exposure:

EAD = clip(CCF̂, 0, 1) × funded_amnt

---

## Expected Loss

Loan-level Expected Loss:

EL = PD × LGD × EAD

Portfolio EL is aggregated and analysed by loan grade and exposure distribution.

---

## Model Monitoring

Population Stability Index (PSI) is used to monitor score distribution drift.

Interpretation thresholds:

| PSI | Interpretation |
|---|---|
| < 0.10 | Stable |
| 0.10 – 0.25 | Moderate shift |
| > 0.25 | Significant population change |

Note: PSI is demonstrated using the **same-year population (train vs test)**. In production environments monitoring would compare against **future portfolios (e.g. 2016)**.

---

# Quick Start

Clone repository

git clone https://github.com/vignani007/credit-risk-model.git

cd credit-risk-model

Create environment

conda env create -f environment.yml

conda activate creditrisk

or

pip install -r requirements.txt

Place dataset

data/loan_data_2015.csv

Run notebooks sequentially

notebooks/01_data_cleaning.ipynb  
notebooks/02_PD_model.ipynb  
notebooks/03_LGD_EAD_model.ipynb  
notebooks/04_expected_loss.ipynb  
notebooks/04_expected_loss_monitoring.ipynb  

---

# Reproducibility

This repository does **not store datasets or trained models**.

Running the notebooks will automatically generate:

- processed datasets
- trained models
- scorecards
- portfolio Expected Loss outputs

---

# Key Skills Demonstrated

- Weight of Evidence (WoE) and Information Value (IV)
- Logistic regression for credit risk modelling
- AUROC and Gini evaluation
- Credit scorecard construction
- Two-stage modelling for LGD
- Credit Conversion Factor modelling for EAD
- Expected Loss portfolio analytics
- Population Stability Index monitoring
- Modular Python package design

---

# References

Basel Committee on Banking Supervision (2006)  
International Convergence of Capital Measurement and Capital Standards.

Siddiqi, N. (2006)  
Credit Risk Scorecards.

Thomas, L., Edelman, D., Crook, J. (2002)  
Credit Scoring and Its Applications.

Anderson, R. (2007)  
The Credit Scoring Toolkit.
