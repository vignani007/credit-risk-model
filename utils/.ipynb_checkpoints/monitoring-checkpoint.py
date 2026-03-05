"""
monitoring.py
-------------
Model monitoring functions: Population Stability Index (PSI) and
feature distribution drift detection.

PSI Interpretation:
  PSI < 0.10   → No significant shift; model is stable
  PSI < 0.25   → Minor shift; monitor closely
  PSI ≥ 0.25   → Major shift; model likely requires recalibration
"""

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 1. PSI Calculation
# ---------------------------------------------------------------------------

def calculate_psi(df_expected: pd.DataFrame,
                  df_actual: pd.DataFrame,
                  feature_cols: list = None) -> pd.DataFrame:
    """
    Calculate Population Stability Index (PSI) across scorecard features.

    PSI = Σ (Actual% - Expected%) × ln(Actual% / Expected%)

    Missing proportions (zero bins) are set to 0 contribution to avoid
    log(0) errors.

    Parameters
    ----------
    df_expected  : pd.DataFrame – baseline / training data with dummy features
    df_actual    : pd.DataFrame – new / monitoring data with same dummy features
    feature_cols : list of str  – columns to include (defaults to all shared
                                  binary/dummy columns)

    Returns
    -------
    pd.DataFrame with columns:
        Feature | Proportions_Expected | Proportions_Actual |
        Contribution | PSI
    """
    if feature_cols is None:
        # Use all columns that exist in both DataFrames
        feature_cols = list(
            set(df_expected.columns) & set(df_actual.columns)
        )
        # Keep only dummy (0/1) columns
        feature_cols = [
            c for c in feature_cols
            if df_expected[c].isin([0, 1]).all()
        ]

    prop_expected = df_expected[feature_cols].mean()
    prop_actual   = df_actual[feature_cols].mean()

    psi_df = pd.DataFrame({
        'Feature':              prop_expected.index,
        'Proportions_Expected': prop_expected.values,
        'Proportions_Actual':   prop_actual.values,
    })

    # Contribution: 0 if either proportion is 0
    psi_df['Contribution'] = np.where(
        (psi_df['Proportions_Expected'] == 0) | (psi_df['Proportions_Actual'] == 0),
        0,
        (psi_df['Proportions_Actual'] - psi_df['Proportions_Expected'])
        * np.log(psi_df['Proportions_Actual'] / psi_df['Proportions_Expected'])
    )

    psi_df['Original_Feature'] = psi_df['Feature'].str.split(':').str[0]

    # Aggregate PSI by original feature
    psi_by_feature = (
        psi_df.groupby('Original_Feature')['Contribution']
               .sum()
               .reset_index()
               .rename(columns={'Contribution': 'PSI'})
    )
    psi_by_feature['Stability'] = pd.cut(
        psi_by_feature['PSI'],
        bins=[-np.inf, 0.10, 0.25, np.inf],
        labels=['Stable', 'Monitor', 'Recalibrate']
    )

    return psi_by_feature.sort_values('PSI', ascending=False).reset_index(drop=True)


def calculate_score_psi(scores_expected: pd.Series,
                         scores_actual: pd.Series,
                         score_bins: list = None) -> dict:
    """
    Calculate PSI for the scorecard output distribution (score bands).

    Parameters
    ----------
    scores_expected : pd.Series – scores from training / baseline data
    scores_actual   : pd.Series – scores from new / monitoring data
    score_bins      : list      – bin edges (default: 300–850 in 50-point bands)

    Returns
    -------
    dict with keys:
        'psi_table' – pd.DataFrame with per-band contributions
        'total_psi' – float, total PSI value
    """
    if score_bins is None:
        score_bins = list(range(300, 851, 50))

    labels = [f'{score_bins[i]}-{score_bins[i+1]}'
              for i in range(len(score_bins) - 1)]

    exp_counts = pd.cut(scores_expected, bins=score_bins, labels=labels,
                        include_lowest=True).value_counts().sort_index()
    act_counts = pd.cut(scores_actual,   bins=score_bins, labels=labels,
                        include_lowest=True).value_counts().sort_index()

    prop_exp = exp_counts / exp_counts.sum()
    prop_act = act_counts / act_counts.sum()

    psi_table = pd.DataFrame({
        'Score Band':           labels,
        'Prop_Expected':        prop_exp.values,
        'Prop_Actual':          prop_act.values,
    })

    psi_table['Contribution'] = np.where(
        (psi_table['Prop_Expected'] == 0) | (psi_table['Prop_Actual'] == 0),
        0,
        (psi_table['Prop_Actual'] - psi_table['Prop_Expected'])
        * np.log(psi_table['Prop_Actual'] / psi_table['Prop_Expected'])
    )

    total_psi = psi_table['Contribution'].sum()

    return {'psi_table': psi_table, 'total_psi': total_psi}


def interpret_psi(psi_value: float) -> str:
    """
    Return a plain-language interpretation of a PSI value.

    Parameters
    ----------
    psi_value : float

    Returns
    -------
    str describing stability and recommended action.
    """
    if psi_value < 0.10:
        return f'PSI = {psi_value:.4f}: STABLE — No significant population shift detected.'
    elif psi_value < 0.25:
        return (f'PSI = {psi_value:.4f}: MINOR SHIFT — Monitor model performance closely; '
                'recalibration may be needed.')
    else:
        return (f'PSI = {psi_value:.4f}: MAJOR SHIFT — Significant population change detected; '
                'model recalibration or redevelopment recommended.')
