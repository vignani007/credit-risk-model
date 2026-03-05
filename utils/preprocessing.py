"""
preprocessing.py
----------------
Raw data cleaning functions for Lending Club loan data.

Handles:
  - String → numeric conversions  (emp_length, term)
  - Date parsing and month-difference calculations
  - Dummy variable creation for categorical columns
  - Missing value imputation
  - Good / Bad target variable definition
  - Train / test split
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# ---------------------------------------------------------------------------
# 1. String-to-Numeric Conversions
# ---------------------------------------------------------------------------

def clean_emp_length(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert 'emp_length' strings (e.g. '10+ years', '< 1 year', 'n/a')
    to a numeric integer column 'emp_length_int'.

    Parameters
    ----------
    df : pd.DataFrame
        Raw loan DataFrame containing 'emp_length' column.

    Returns
    -------
    pd.DataFrame
        DataFrame with new 'emp_length_int' column added.
    """
    df = df.copy()
    df['emp_length_int'] = (
        df['emp_length']
        .str.replace(r'\+ years', '', regex=True)
        .str.replace('< 1 year', '0', regex=False)
        .str.replace('n/a', '0', regex=False)
        .str.replace(' years', '', regex=False)
        .str.replace(' year', '', regex=False)
        .str.strip()
    )
    df['emp_length_int'] = pd.to_numeric(df['emp_length_int'], errors='coerce')
    return df


def clean_term(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert 'term' strings (e.g. ' 36 months') to numeric 'term_int'.

    Parameters
    ----------
    df : pd.DataFrame
        Loan DataFrame with 'term' column.

    Returns
    -------
    pd.DataFrame
        DataFrame with new 'term_int' column.
    """
    df = df.copy()
    df['term_int'] = pd.to_numeric(
        df['term'].str.replace(' months', '', regex=False),
        errors='coerce'
    )
    return df


# ---------------------------------------------------------------------------
# 2. Date Engineering
# ---------------------------------------------------------------------------

def parse_date_column(df: pd.DataFrame, col: str, fmt: str = '%b-%y') -> pd.DataFrame:
    """
    Parse a string date column into a proper datetime column.

    Parameters
    ----------
    df  : pd.DataFrame
    col : str   – name of the source string column
    fmt : str   – strptime format string (default '%b-%y' for e.g. 'Jan-15')

    Returns
    -------
    pd.DataFrame with new column '{col}_date'.
    """
    df = df.copy()
    df[f'{col}_date'] = pd.to_datetime(df[col], format=fmt)
    return df


def months_since(df: pd.DataFrame,
                 date_col: str,
                 reference_date: str,
                 output_col: str) -> pd.DataFrame:
    """
    Calculate the number of months between a date column and a reference date.
    Negative values (caused by 2-digit year ambiguity, e.g. 'Jan-69' → 2069)
    are replaced with the column maximum.

    Parameters
    ----------
    df             : pd.DataFrame
    date_col       : str  – name of the already-parsed datetime column
    reference_date : str  – ISO date string, e.g. '2018-12-01'
    output_col     : str  – name of the output column

    Returns
    -------
    pd.DataFrame with new 'output_col' column.
    """
    df = df.copy()
    delta_days = (pd.to_datetime(reference_date) - df[date_col]).dt.days
    df[output_col] = (delta_days / 30.4375).round(0)

    # Fix negative values caused by century-rollover in 2-digit years
    neg_mask = df[output_col] < 0
    if neg_mask.any():
        df.loc[neg_mask, output_col] = df[output_col].max()

    return df


def add_date_features(df: pd.DataFrame, reference_date: str = '2018-12-01') -> pd.DataFrame:
    """
    One-shot wrapper: parse 'earliest_cr_line' and 'issue_d' and compute
    months-since columns.

    Parameters
    ----------
    df             : pd.DataFrame
    reference_date : str – ISO date to measure from (default '2018-12-01')

    Returns
    -------
    pd.DataFrame with columns added:
        earliest_cr_line_date, mths_since_earliest_cr_line,
        issue_d_date,          mths_since_issue_d
    """
    df = parse_date_column(df, 'earliest_cr_line', fmt='%b-%y')
    df = months_since(df, 'earliest_cr_line_date', reference_date,
                      'mths_since_earliest_cr_line')

    df = parse_date_column(df, 'issue_d', fmt='%b-%y')
    df = months_since(df, 'issue_d_date', reference_date,
                      'mths_since_issue_d')
    return df


# ---------------------------------------------------------------------------
# 3. Dummy Variables
# ---------------------------------------------------------------------------

CATEGORICAL_COLS = [
    'grade', 'sub_grade', 'home_ownership', 'verification_status',
    'loan_status', 'purpose', 'addr_state', 'initial_list_status'
]


def create_dummies(df: pd.DataFrame,
                   cols: list = None) -> pd.DataFrame:
    """
    Create one-hot encoded dummy variables for categorical columns.
    Column names follow the convention  'original_col:category'.

    Parameters
    ----------
    df   : pd.DataFrame
    cols : list of str – columns to encode; defaults to CATEGORICAL_COLS

    Returns
    -------
    pd.DataFrame with dummy columns concatenated.
    """
    df = df.copy()
    if cols is None:
        cols = [c for c in CATEGORICAL_COLS if c in df.columns]

    dummies = [
        pd.get_dummies(df[c], prefix=c, prefix_sep=':')
        for c in cols
    ]
    df = pd.concat([df] + dummies, axis=1)
    return df


# ---------------------------------------------------------------------------
# 4. Missing Value Imputation
# ---------------------------------------------------------------------------

def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    if 'total_rev_hi_lim' in df.columns and 'funded_amnt' in df.columns:
        df['total_rev_hi_lim'] = df['total_rev_hi_lim'].fillna(df['funded_amnt'])

    if 'annual_inc' in df.columns:
        df['annual_inc'] = df['annual_inc'].fillna(df['annual_inc'].mean())

    zero_fill_cols = [
        'mths_since_earliest_cr_line', 'acc_now_delinq', 'total_acc',
        'pub_rec', 'open_acc', 'inq_last_6mths', 'delinq_2yrs',
        'emp_length_int'
    ]
    for col in zero_fill_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    return df


# ---------------------------------------------------------------------------
# 5. Target Variable
# ---------------------------------------------------------------------------

BAD_LOAN_STATUSES = [
    'Charged Off',
    'Default',
    'Does not meet the credit policy. Status:Charged Off',
    'Late (31-120 days)'
]


def create_good_bad_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create binary target column 'good_bad':
      1 = good borrower (no default)
      0 = bad  borrower (defaulted / charged-off)

    Parameters
    ----------
    df : pd.DataFrame with 'loan_status' column.

    Returns
    -------
    pd.DataFrame with 'good_bad' column added.
    """
    df = df.copy()
    df['good_bad'] = np.where(
        df['loan_status'].isin(BAD_LOAN_STATUSES), 0, 1
    )
    return df


# ---------------------------------------------------------------------------
# 6. Train / Test Split
# ---------------------------------------------------------------------------

def split_data(df: pd.DataFrame,
               test_size: float = 0.2,
               random_state: int = 42):
    """
    Split into train/test input and target DataFrames.

    Parameters
    ----------
    df           : pd.DataFrame – fully preprocessed loan data with 'good_bad'
    test_size    : float        – proportion for test set (default 0.20)
    random_state : int          – for reproducibility

    Returns
    -------
    tuple: (inputs_train, inputs_test, targets_train, targets_test)
    """
    X = df.drop('good_bad', axis=1)
    y = df['good_bad']
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


# ---------------------------------------------------------------------------
# 7. Master Preprocessing Pipeline
# ---------------------------------------------------------------------------

def preprocess_loan_data(df: pd.DataFrame,
                         reference_date: str = '2018-12-01') -> pd.DataFrame:
    """
    Full preprocessing pipeline for raw Lending Club data (2007–2014).

    Steps applied in order:
      1. Clean emp_length and term strings
      2. Parse date columns; compute months-since features
      3. Create one-hot dummies for categoricals
      4. Impute missing values
      5. Create good/bad target

    Parameters
    ----------
    df             : pd.DataFrame – raw CSV as loaded
    reference_date : str          – ISO date string for mths-since calculations

    Returns
    -------
    pd.DataFrame fully cleaned and ready for WoE / fine-classing step.
    """
    df = clean_emp_length(df)
    df = clean_term(df)
    df = add_date_features(df, reference_date=reference_date)
    df = create_dummies(df)
    df = impute_missing(df)
    df = create_good_bad_target(df)
    return df
