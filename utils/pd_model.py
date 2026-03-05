"""
pd_model.py
-----------
Probability of Default (PD) model: logistic regression training,
scorecard construction, and scorecard application.

Key functions:
  select_features           – select the final feature set from binned data
  train_logistic_regression – fit the model and return results
  build_scorecard           – convert model coefficients to scorecard points
  apply_scorecard           – score new observations from the scorecard
  calculate_cutoff_table    – build a table of precision / recall by cutoff
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, roc_curve,
                             confusion_matrix, classification_report)


# ---------------------------------------------------------------------------
# Feature selection
# ---------------------------------------------------------------------------

# Final feature set as determined by WoE analysis (reference categories excluded)
PD_FEATURE_COLS = [
    'grade:A', 'grade:B', 'grade:C', 'grade:D', 'grade:E', 'grade:F', 'grade:G',
    'home_ownership:RENT_OTHER_NONE_ANY', 'home_ownership:OWN',
    'home_ownership:MORTGAGE',
    'addr_state:ND_NE_IA_NV_FL_HI_AL', 'addr_state:NM_VA', 'addr_state:NY',
    'addr_state:OK_TN_MO_LA_MD_NC', 'addr_state:CA', 'addr_state:UT_KY_AZ_NJ',
    'addr_state:AR_MI_PA_OH_MN', 'addr_state:RI_MA_DE_SD_IN',
    'addr_state:GA_WA_OR', 'addr_state:WI_MT', 'addr_state:TX',
    'addr_state:IL_CT', 'addr_state:KS_SC_CO_VT_AK_MS',
    'addr_state:WV_NH_WY_DC_ME_ID',
    'verification_status:Not Verified', 'verification_status:Source Verified',
    'verification_status:Verified',
    'purpose:educ__sm_b__wedd__ren_en__mov__house', 'purpose:credit_card',
    'purpose:debt_consolidation', 'purpose:oth__med__vacation',
    'purpose:major_purch__car__home_impr',
    'initial_list_status:f', 'initial_list_status:w',
    'term:36', 'term:60',
    'emp_length:0', 'emp_length:1', 'emp_length:2-4', 'emp_length:5-6',
    'emp_length:7-9', 'emp_length:10',
    'mths_since_issue_d:<38', 'mths_since_issue_d:38-39',
    'mths_since_issue_d:40-41', 'mths_since_issue_d:42-48',
    'mths_since_issue_d:49-52', 'mths_since_issue_d:53-64',
    'mths_since_issue_d:65-84', 'mths_since_issue_d:>84',
    'int_rate:<9.548', 'int_rate:9.548-12.025', 'int_rate:12.025-15.74',
    'int_rate:15.74-20.281', 'int_rate:>20.281',
    'mths_since_earliest_cr_line:<140', 'mths_since_earliest_cr_line:141-164',
    'mths_since_earliest_cr_line:165-247', 'mths_since_earliest_cr_line:248-270',
    'mths_since_earliest_cr_line:271-352', 'mths_since_earliest_cr_line:>352',
    'inq_last_6mths:0', 'inq_last_6mths:1-2', 'inq_last_6mths:3-6',
    'inq_last_6mths:>6',
    'acc_now_delinq:0', 'acc_now_delinq:>=1',
    'annual_inc:<20K', 'annual_inc:20K-30K', 'annual_inc:30K-40K',
    'annual_inc:40K-50K', 'annual_inc:50K-60K', 'annual_inc:60K-70K',
    'annual_inc:70K-80K', 'annual_inc:80K-90K', 'annual_inc:90K-100K',
    'annual_inc:100K-120K', 'annual_inc:120K-140K', 'annual_inc:>140K',
    'dti:<=1.4', 'dti:1.4-3.5', 'dti:3.5-7.7', 'dti:7.7-10.5',
    'dti:10.5-16.1', 'dti:16.1-20.3', 'dti:20.3-21.7', 'dti:21.7-22.4',
    'dti:22.4-35', 'dti:>35',
    'mths_since_last_delinq:Missing', 'mths_since_last_delinq:0-3',
    'mths_since_last_delinq:4-30', 'mths_since_last_delinq:31-56',
    'mths_since_last_delinq:>=57',
    'mths_since_last_record:Missing', 'mths_since_last_record:0-2',
    'mths_since_last_record:3-20', 'mths_since_last_record:21-31',
    'mths_since_last_record:32-80', 'mths_since_last_record:81-86',
    'mths_since_last_record:>=86',
]


def select_features(df_inputs: pd.DataFrame,
                    feature_cols: list = None) -> pd.DataFrame:
    """
    Select model input columns from a preprocessed DataFrame.

    Parameters
    ----------
    df_inputs    : pd.DataFrame
    feature_cols : list of str – defaults to PD_FEATURE_COLS

    Returns
    -------
    pd.DataFrame containing only the feature columns present in df_inputs.
    """
    if feature_cols is None:
        feature_cols = PD_FEATURE_COLS
    available = [c for c in feature_cols if c in df_inputs.columns]
    return df_inputs[available]


# ---------------------------------------------------------------------------
# Model training
# ---------------------------------------------------------------------------

def train_logistic_regression(X_train: pd.DataFrame,
                               y_train: pd.Series,
                               max_iter: int = 1000) -> LogisticRegression:
    """
    Fit a logistic regression PD model.

    Parameters
    ----------
    X_train  : pd.DataFrame – feature matrix (already one-hot encoded)
    y_train  : pd.Series    – binary target (1 = good, 0 = bad)
    max_iter : int

    Returns
    -------
    Fitted sklearn LogisticRegression object.
    """
    model = LogisticRegression(max_iter=max_iter)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model: LogisticRegression,
                   X_test: pd.DataFrame,
                   y_test: pd.Series) -> dict:
    """
    Compute evaluation metrics on the test set.
    """
    y_pred_prob = model.predict_proba(X_test)[:, 1]
    y_pred      = model.predict(X_test)
    auc         = roc_auc_score(y_test, y_pred_prob)
    fpr, tpr, _ = roc_curve(y_test, y_pred_prob)

    return {
        'auc':                   auc,
        'fpr':                   fpr,
        'tpr':                   tpr,
        'confusion_matrix':      confusion_matrix(y_test, y_pred),
        'classification_report': classification_report(y_test, y_pred, zero_division=0),
    }

# ---------------------------------------------------------------------------
# Scorecard construction
# ---------------------------------------------------------------------------

def build_scorecard(model: LogisticRegression,
                    feature_names: list,
                    score_card_points: float = 600,
                    score_card_odds:   float = 1 / 19,
                    pdo: float = 20) -> pd.DataFrame:
    """
    Convert logistic regression coefficients into credit scorecard points.

    Standard log-odds scaling formula:
        Factor = PDO / ln(2)
        Offset = Base_score - Factor * ln(Reference_odds)

    Each feature bin contributes:
        Score_i = -coefficient_i * Factor

    The Offset is added ONCE via the Intercept row only. This ensures
    that a borrower at the reference odds scores exactly Base_score (600).

    With PDO=20, Base_score=600, Reference_odds=1/19:
        Factor ≈ 28.85
        Offset ≈ 685
    → Typical scores land in the 500–700 range (FICO-style scale).

    Parameters
    ----------
    model             : fitted LogisticRegression
    feature_names     : list of str – column names matching model coefficients
    score_card_points : float – score at the reference odds (default 600)
    score_card_odds   : float – reference odds P(good)/P(bad) (default 1/19)
    pdo               : float – points-to-double-odds (default 20)

    Returns
    -------
    pd.DataFrame with columns:
        Feature name | Original feature name | Coefficient |
        Score - Calculation | Score - Final
    """
    # --- Scaling parameters ---
    factor = pdo / np.log(2)
    offset = score_card_points - factor * np.log(score_card_odds)

    # --- Build coefficient table ---
    coefs = np.append(model.intercept_[0], model.coef_[0])
    names = ['Intercept'] + feature_names

    df_sc = pd.DataFrame({'Feature name': names, 'Coefficient': coefs})
    df_sc['Original feature name'] = df_sc['Feature name'].str.split(':').str[0]

    # --- Score per row = -coefficient * Factor ---
    # Offset added ONCE to the Intercept row only (not spread across dummies).
    # This is the standard scorecard construction per Siddiqi (2006).
    df_sc['Score - Calculation'] = df_sc['Coefficient'] * (-factor)
    df_sc.loc[df_sc['Feature name'] == 'Intercept', 'Score - Calculation'] += offset

    df_sc['Score - Final'] = df_sc['Score - Calculation'].round(0)

    return df_sc


# ---------------------------------------------------------------------------
# Scorecard application
# ---------------------------------------------------------------------------

def apply_scorecard(df_inputs_ref_cat: pd.DataFrame,
                    df_scorecard: pd.DataFrame) -> pd.Series:
    """
    Apply a built scorecard to a dataset to produce credit scores.

    Parameters
    ----------
    df_inputs_ref_cat : pd.DataFrame – data including reference categories,
                                       with an 'Intercept' column (all 1s)
    df_scorecard      : pd.DataFrame – output of build_scorecard()

    Returns
    -------
    pd.Series of credit scores (integer points per observation).
    """
    df_inputs_ref_cat = df_inputs_ref_cat.copy()

    if 'Intercept' not in df_inputs_ref_cat.columns:
        df_inputs_ref_cat.insert(0, 'Intercept', 1)

    # Keep only scorecard features in the correct order
    feature_order = df_scorecard['Feature name'].values
    df_aligned = df_inputs_ref_cat[feature_order]

    scores_array = df_scorecard['Score - Final'].values.reshape(-1, 1)
    scores = df_aligned.dot(scores_array)
    scores.columns = ['Score']
    return scores['Score']


# ---------------------------------------------------------------------------
# Cutoff / threshold analysis
# ---------------------------------------------------------------------------

def calculate_cutoff_table(y_true: pd.Series,
                            y_pred_prob: pd.Series,
                            cutoff_range=(0.0, 1.0, 0.05)) -> pd.DataFrame:
    """
    Build a table showing accuracy, sensitivity, and specificity at
    different probability cutoffs.

    Parameters
    ----------
    y_true       : pd.Series – actual targets
    y_pred_prob  : pd.Series – predicted probabilities from logistic model
    cutoff_range : tuple     – (start, stop, step) for np.arange

    Returns
    -------
    pd.DataFrame with columns:
        Cutoff | Accuracy | Sensitivity | Specificity |
        FPR | FNR | N_Approved | Pct_Approved
    """
    rows = []
    cutoffs = np.arange(*cutoff_range)

    for cutoff in cutoffs:
        y_pred = np.where(y_pred_prob >= cutoff, 1, 0)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        total = len(y_true)
        rows.append({
            'Cutoff':       round(cutoff, 2),
            'Accuracy':     (tp + tn) / total,
            'Sensitivity':  tp / (tp + fn) if (tp + fn) > 0 else 0,
            'Specificity':  tn / (tn + fp) if (tn + fp) > 0 else 0,
            'FPR':          fp / (fp + tn) if (fp + tn) > 0 else 0,
            'FNR':          fn / (fn + tp) if (fn + tp) > 0 else 0,
            'N_Approved':   int((y_pred == 1).sum()),
            'Pct_Approved': round((y_pred == 1).mean() * 100, 1),
        })

    return pd.DataFrame(rows)