"""
lgd_ead.py
----------
Loss Given Default (LGD) and Exposure at Default (EAD) model helpers.

LGD is modelled as a two-stage model:
  Stage 1 – Logistic regression: P(recovery_rate > 0)
  Stage 2 – Linear regression on recovery_rate for non-zero values
  Combined – LGD = 1 − [P(recovery > 0) × E(recovery | recovery > 0)]

EAD is modelled via linear regression on Credit Conversion Factor (CCF):
  CCF = (funded_amnt − total_rec_prncp) / funded_amnt
  EAD = predicted_CCF × funded_amnt

Key variable definitions
------------------------
funded_amnt      : original loan amount at origination
total_rec_prncp  : total principal repaid over life of loan (pre + post charge-off)
recoveries       : post charge-off recovery amount only
EAD_at_default   : outstanding principal at charge-off
                 = funded_amnt − total_rec_prncp
recovery_rate    : fraction of EAD recovered post charge-off
                 = recoveries / EAD_at_default   (clipped [0, 1])
LGD              : 1 − recovery_rate
CCF              : fraction of original loan still outstanding at charge-off
                 = EAD_at_default / funded_amnt  (clipped [0, 1])

Note: recovery_rate and CCF share the same denominator (EAD_at_default),
keeping LGD and EAD definitions internally consistent.

Key functions:
  prepare_lgd_ead_data    – filter defaults, compute recovery_rate and CCF
  split_lgd_stages        – separate zero-recovery from non-zero-recovery loans
  fit_lgd_stage1          – logistic regression: P(recovery > 0)
  fit_lgd_stage2          – linear regression: E(recovery | recovery > 0)
  lgd_combined_prediction – combine stages → final LGD estimate
  fit_ead_model           – linear regression on CCF
  predict_ead             – CCF × funded_amnt → EAD in currency units
  evaluate_regression     – R² and correlation for any regression model
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import r2_score


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_STATUSES = [
    'Charged Off',
    'Does not meet the credit policy. Status:Charged Off'
]


# ---------------------------------------------------------------------------
# 1. Data Preparation
# ---------------------------------------------------------------------------

def prepare_lgd_ead_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter a preprocessed loan DataFrame to charged-off loans and compute
    the LGD and EAD target variables.

    Definitions
    -----------
    EAD_at_default  = funded_amnt − total_rec_prncp
                      (outstanding principal balance at point of charge-off)

    recovery_rate   = recoveries / EAD_at_default   clipped to [0, 1]
                      (post charge-off recoveries as a fraction of what was owed)
                      Set to 0 when EAD_at_default <= 0 (full principal
                      already recovered before charge-off).

    CCF             = EAD_at_default / funded_amnt   clipped to [0, 1]
                      (credit conversion factor: fraction of original loan
                      still outstanding at charge-off)

    Note: recovery_rate and CCF share EAD_at_default as their reference,
    so LGD and EAD are internally consistent at the loan level.

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed loan data (output of preprocessing pipeline).
        Must contain: loan_status, funded_amnt, total_rec_prncp,
        recoveries, mths_since_last_delinq, mths_since_last_record.

    Returns
    -------
    pd.DataFrame
        Charged-off loans only, with recovery_rate and CCF columns added.
    """
    df_defaults = df[df['loan_status'].isin(DEFAULT_STATUSES)].copy()

    # Fix FutureWarning: avoid inplace on a slice
    df_defaults['mths_since_last_delinq'] = df_defaults['mths_since_last_delinq'].fillna(0)
    df_defaults['mths_since_last_record'] = df_defaults['mths_since_last_record'].fillna(0)

    # --- EAD at default: outstanding principal at charge-off ---
    df_defaults['EAD_at_default'] = (
        df_defaults['funded_amnt'] - df_defaults['total_rec_prncp']
    )
    # Clip to [0, funded_amnt] — cannot be negative or exceed original loan
    df_defaults['EAD_at_default'] = np.clip(
        df_defaults['EAD_at_default'], 0, df_defaults['funded_amnt']
    )

    # --- Recovery rate: post charge-off recovery / EAD at default ---
    # Guard against division by zero: if EAD = 0, full principal was already
    # recovered before charge-off → recovery_rate = 0 (no remaining loss)
    df_defaults['recovery_rate'] = np.where(
        df_defaults['EAD_at_default'] > 0,
        df_defaults['recoveries'] / df_defaults['EAD_at_default'],
        0.0
    )
    df_defaults['recovery_rate'] = np.clip(df_defaults['recovery_rate'], 0, 1)

    # --- CCF: fraction of original loan still outstanding at charge-off ---
    df_defaults['CCF'] = (
        df_defaults['EAD_at_default'] / df_defaults['funded_amnt']
    )
    df_defaults['CCF'] = np.clip(df_defaults['CCF'], 0, 1)

    return df_defaults


# ---------------------------------------------------------------------------
# 2. LGD Staging
# ---------------------------------------------------------------------------

def split_lgd_stages(df_defaults: pd.DataFrame):
    """
    Split defaults into two subsets for the two-stage LGD model.

    Stage 1 target : binary flag — did any recovery occur? (recovery_rate > 0)
    Stage 2 subset : loans where recovery_rate > 0 (for regression on magnitude)

    Parameters
    ----------
    df_defaults : pd.DataFrame
        Output of prepare_lgd_ead_data().

    Returns
    -------
    tuple:
        df_defaults : original DataFrame with 'recovery_rate_0' column added
                      (1 = recovery occurred, 0 = no recovery)
        df_non_zero : subset of df_defaults where recovery_rate > 0
    """
    df_defaults = df_defaults.copy()

    # Stage 1 binary target: 1 if any recovery occurred
    df_defaults['recovery_rate_0'] = np.where(
        df_defaults['recovery_rate'] > 0, 1, 0
    )

    # Stage 2 subset: only loans with positive recovery
    df_non_zero = df_defaults[df_defaults['recovery_rate'] > 0].copy()

    return df_defaults, df_non_zero


# ---------------------------------------------------------------------------
# 3. LGD Model — Stage 1 & 2
# ---------------------------------------------------------------------------

def fit_lgd_stage1(X_train: pd.DataFrame,
                   y_train: pd.Series) -> LogisticRegression:
    """
    Stage 1: Logistic regression — P(any recovery > 0).

    Parameters
    ----------
    X_train : pd.DataFrame – feature matrix (all defaults)
    y_train : pd.Series    – binary target: recovery_rate_0

    Returns
    -------
    Fitted LogisticRegression
    """
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    return model


def fit_lgd_stage2(X_train: pd.DataFrame,
                   y_train: pd.Series) -> LinearRegression:
    """
    Stage 2: Linear regression — E(recovery_rate | recovery_rate > 0).

    Parameters
    ----------
    X_train : pd.DataFrame – feature matrix (non-zero recovery subset only)
    y_train : pd.Series    – continuous target: recovery_rate values

    Returns
    -------
    Fitted LinearRegression
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def lgd_combined_prediction(model_stage1: LogisticRegression,
                             model_stage2: LinearRegression,
                             X: pd.DataFrame) -> pd.Series:
    """
    Combine stage 1 and stage 2 into a final LGD estimate.

    Formula:
        recovery_rate = P(recovery > 0) × E[recovery | recovery > 0]
        LGD           = 1 − recovery_rate

    Both intermediate recovery_rate and final LGD are clipped to [0, 1].

    Parameters
    ----------
    model_stage1 : fitted LogisticRegression (stage 1)
    model_stage2 : fitted LinearRegression   (stage 2)
    X            : pd.DataFrame – feature matrix for new observations

    Returns
    -------
    pd.Series of LGD predictions clipped to [0, 1].
    (Higher value = greater loss; LGD of 1.0 = total loss, 0.0 = full recovery)
    """
    p_non_zero      = model_stage1.predict_proba(X)[:, 1]
    recovery_given  = model_stage2.predict(X)
    recovery_rate   = np.clip(p_non_zero * recovery_given, 0, 1)
    lgd             = 1 - recovery_rate

    return pd.Series(lgd, index=X.index, name='LGD')


# ---------------------------------------------------------------------------
# 4. EAD Model
# ---------------------------------------------------------------------------

def fit_ead_model(X_train: pd.DataFrame,
                  y_train: pd.Series) -> LinearRegression:
    """
    Linear regression on Credit Conversion Factor (CCF) for EAD modelling.

    CCF = EAD_at_default / funded_amnt

    Parameters
    ----------
    X_train : pd.DataFrame – feature matrix
    y_train : pd.Series    – CCF values (target)

    Returns
    -------
    Fitted LinearRegression
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def predict_ead(model: LinearRegression,
                X: pd.DataFrame,
                funded_amnt: pd.Series) -> pd.Series:
    """
    Predict EAD in currency units from CCF model.

    Formula:
        EAD = clip(predicted_CCF, 0, 1) × funded_amnt

    Parameters
    ----------
    model       : fitted LinearRegression (CCF model)
    X           : pd.DataFrame – feature matrix
    funded_amnt : pd.Series    – original funded amounts aligned to X index

    Returns
    -------
    pd.Series of EAD values in the same currency as funded_amnt.
    """
    ccf_pred = np.clip(model.predict(X), 0, 1)
    ead = ccf_pred * funded_amnt.values
    return pd.Series(ead, index=X.index, name='EAD')


# ---------------------------------------------------------------------------
# 5. Regression Evaluation
# ---------------------------------------------------------------------------

def evaluate_regression(model, X_test: pd.DataFrame,
                         y_test: pd.Series) -> dict:
    """
    Evaluate a regression model with R² and Pearson correlation.

    Parameters
    ----------
    model  : fitted regression model with .predict() method
    X_test : pd.DataFrame
    y_test : pd.Series – actual target values

    Returns
    -------
    dict with keys:
        'r2'          : float – coefficient of determination
        'correlation' : float – Pearson correlation between predicted and actual
    """
    y_pred = model.predict(X_test)
    return {
        'r2':          r2_score(y_test, y_pred),
        'correlation': np.corrcoef(y_test, y_pred)[0, 1],
    }