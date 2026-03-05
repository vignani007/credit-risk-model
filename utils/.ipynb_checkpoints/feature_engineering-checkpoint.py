"""
feature_engineering.py
-----------------------
Weight of Evidence (WoE) calculation, fine / coarse classing, and the
dummy-variable binning that converts continuous features into scorecard inputs.

Key functions:
  woe_discrete           – WoE table for unordered categorical variables
  woe_ordered_continuous – WoE table for ordered / continuous variables
  apply_fine_classing    – cut a continuous column into equal-frequency bins
  bin_features           – apply all coarse-class binning decisions in one call
"""

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 1. WoE Calculation
# ---------------------------------------------------------------------------

def woe_discrete(df: pd.DataFrame,
                 var_name: str,
                 good_bad_col: pd.Series) -> pd.DataFrame:
    df_woe = pd.concat([df[var_name], good_bad_col], axis=1)
    df_woe = pd.concat([
        df_woe.groupby(df_woe.columns[0], as_index=False)[df_woe.columns[1]].count(),
        df_woe.groupby(df_woe.columns[0], as_index=False)[df_woe.columns[1]].mean()
    ], axis=1)
    df_woe = df_woe.iloc[:, [0, 1, 3]]
    df_woe.columns = [df_woe.columns[0], 'n_obs', 'prop_good']
    df_woe['prop_n_obs']  = df_woe['n_obs'] / df_woe['n_obs'].sum()
    df_woe['n_good']      = df_woe['prop_good'] * df_woe['n_obs']
    df_woe['n_bad']       = (1 - df_woe['prop_good']) * df_woe['n_obs']
    df_woe['prop_n_good'] = df_woe['n_good'] / df_woe['n_good'].sum()
    df_woe['prop_n_bad']  = df_woe['n_bad']  / df_woe['n_bad'].sum()
    df_woe['WoE']         = np.log(df_woe['prop_n_good'] / df_woe['prop_n_bad'])
    df_woe = df_woe.sort_values('WoE').reset_index(drop=True)
    df_woe['diff_prop_good'] = df_woe['prop_good'].diff().abs()
    df_woe['diff_WoE']       = df_woe['WoE'].diff().abs()
    df_woe['IV']             = (df_woe['prop_n_good'] - df_woe['prop_n_bad']) * df_woe['WoE']
    df_woe['IV']             = df_woe['IV'].sum()
    return df_woe


def woe_ordered_continuous(df: pd.DataFrame,
                           var_name: str,
                           good_bad_col: pd.Series) -> pd.DataFrame:
    df_woe = pd.concat([df[var_name], good_bad_col], axis=1)
    df_woe = pd.concat([
        df_woe.groupby(df_woe.columns[0], as_index=False)[df_woe.columns[1]].count(),
        df_woe.groupby(df_woe.columns[0], as_index=False)[df_woe.columns[1]].mean()
    ], axis=1)
    df_woe = df_woe.iloc[:, [0, 1, 3]]
    df_woe.columns = [df_woe.columns[0], 'n_obs', 'prop_good']
    df_woe['prop_n_obs']  = df_woe['n_obs'] / df_woe['n_obs'].sum()
    df_woe['n_good']      = df_woe['prop_good'] * df_woe['n_obs']
    df_woe['n_bad']       = (1 - df_woe['prop_good']) * df_woe['n_obs']
    df_woe['prop_n_good'] = df_woe['n_good'] / df_woe['n_good'].sum()
    df_woe['prop_n_bad']  = df_woe['n_bad']  / df_woe['n_bad'].sum()
    df_woe['WoE']         = np.log(df_woe['prop_n_good'] / df_woe['prop_n_bad'])
    df_woe['diff_prop_good'] = df_woe['prop_good'].diff().abs()
    df_woe['diff_WoE']       = df_woe['WoE'].diff().abs()
    df_woe['IV']             = (df_woe['prop_n_good'] - df_woe['prop_n_bad']) * df_woe['WoE']
    df_woe['IV']             = df_woe['IV'].sum()
    return df_woe


def apply_fine_classing(df: pd.DataFrame,
                        col: str,
                        n_bins: int = 50) -> pd.DataFrame:
    df = df.copy()
    df[f'{col}_factor'] = pd.cut(df[col], n_bins)
    return df


# ---------------------------------------------------------------------------
# 2. Coarse-Class Binning – all variables
# ---------------------------------------------------------------------------

def bin_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all coarse-classing binning decisions derived from WoE analysis.
    All new columns are collected into a dict and concatenated once at the
    end to avoid DataFrame fragmentation warnings.
    """
    df = df.copy()
    nc = {}   # new columns dict — all additions go here

    # ── term ──────────────────────────────────────────────────────────────
    nc['term:36'] = np.where(df['term_int'] == 36, 1, 0)
    nc['term:60'] = np.where(df['term_int'] == 60, 1, 0)

    # ── emp_length ────────────────────────────────────────────────────────
    nc['emp_length:0']   = np.where(df['emp_length_int'].isin([0]), 1, 0)
    nc['emp_length:1']   = np.where(df['emp_length_int'].isin([1]), 1, 0)
    nc['emp_length:2-4'] = np.where(df['emp_length_int'].isin(range(2, 5)), 1, 0)
    nc['emp_length:5-6'] = np.where(df['emp_length_int'].isin(range(5, 7)), 1, 0)
    nc['emp_length:7-9'] = np.where(df['emp_length_int'].isin(range(7, 10)), 1, 0)
    nc['emp_length:10']  = np.where(df['emp_length_int'].isin([10]), 1, 0)

    # ── mths_since_issue_d ────────────────────────────────────────────────
    nc['mths_since_issue_d:<38']   = np.where(df['mths_since_issue_d'].isin(range(38)), 1, 0)
    nc['mths_since_issue_d:38-39'] = np.where(df['mths_since_issue_d'].isin(range(38, 40)), 1, 0)
    nc['mths_since_issue_d:40-41'] = np.where(df['mths_since_issue_d'].isin(range(40, 42)), 1, 0)
    nc['mths_since_issue_d:42-48'] = np.where(df['mths_since_issue_d'].isin(range(42, 49)), 1, 0)
    nc['mths_since_issue_d:49-52'] = np.where(df['mths_since_issue_d'].isin(range(49, 53)), 1, 0)
    nc['mths_since_issue_d:53-64'] = np.where(df['mths_since_issue_d'].isin(range(53, 65)), 1, 0)
    nc['mths_since_issue_d:65-84'] = np.where(df['mths_since_issue_d'].isin(range(65, 85)), 1, 0)
    nc['mths_since_issue_d:>84']   = np.where(df['mths_since_issue_d'].isin(range(85, int(df['mths_since_issue_d'].max()) + 1)), 1, 0)

    # ── int_rate ──────────────────────────────────────────────────────────
    nc['int_rate:<9.548']       = np.where(df['int_rate'] <= 9.548, 1, 0)
    nc['int_rate:9.548-12.025'] = np.where((df['int_rate'] > 9.548)  & (df['int_rate'] <= 12.025), 1, 0)
    nc['int_rate:12.025-15.74'] = np.where((df['int_rate'] > 12.025) & (df['int_rate'] <= 15.74),  1, 0)
    nc['int_rate:15.74-20.281'] = np.where((df['int_rate'] > 15.74)  & (df['int_rate'] <= 20.281), 1, 0)
    nc['int_rate:>20.281']      = np.where(df['int_rate'] > 20.281, 1, 0)

    # ── mths_since_earliest_cr_line ───────────────────────────────────────
    nc['mths_since_earliest_cr_line:<140']   = np.where(df['mths_since_earliest_cr_line'].isin(range(140)), 1, 0)
    nc['mths_since_earliest_cr_line:141-164']= np.where(df['mths_since_earliest_cr_line'].isin(range(140, 165)), 1, 0)
    nc['mths_since_earliest_cr_line:165-247']= np.where(df['mths_since_earliest_cr_line'].isin(range(165, 248)), 1, 0)
    nc['mths_since_earliest_cr_line:248-270']= np.where(df['mths_since_earliest_cr_line'].isin(range(248, 271)), 1, 0)
    nc['mths_since_earliest_cr_line:271-352']= np.where(df['mths_since_earliest_cr_line'].isin(range(271, 353)), 1, 0)
    nc['mths_since_earliest_cr_line:>352']   = np.where(df['mths_since_earliest_cr_line'].isin(range(353, int(df['mths_since_earliest_cr_line'].max()) + 1)), 1, 0)

    # ── inq_last_6mths ────────────────────────────────────────────────────
    nc['inq_last_6mths:0']   = np.where(df['inq_last_6mths'] == 0, 1, 0)
    nc['inq_last_6mths:1-2'] = np.where((df['inq_last_6mths'] >= 1) & (df['inq_last_6mths'] <= 2), 1, 0)
    nc['inq_last_6mths:3-6'] = np.where((df['inq_last_6mths'] >= 3) & (df['inq_last_6mths'] <= 6), 1, 0)
    nc['inq_last_6mths:>6']  = np.where(df['inq_last_6mths'] > 6, 1, 0)

    # ── acc_now_delinq ────────────────────────────────────────────────────
    nc['acc_now_delinq:0']   = np.where(df['acc_now_delinq'] == 0, 1, 0)
    nc['acc_now_delinq:>=1'] = np.where(df['acc_now_delinq'] >= 1, 1, 0)

    # ── open_acc ──────────────────────────────────────────────────────────
    nc['open_acc:0']     = np.where(df['open_acc'] == 0, 1, 0)
    nc['open_acc:1-3']   = np.where((df['open_acc'] >= 1)  & (df['open_acc'] <= 3),  1, 0)
    nc['open_acc:4-12']  = np.where((df['open_acc'] >= 4)  & (df['open_acc'] <= 12), 1, 0)
    nc['open_acc:13-17'] = np.where((df['open_acc'] >= 13) & (df['open_acc'] <= 17), 1, 0)
    nc['open_acc:18-22'] = np.where((df['open_acc'] >= 18) & (df['open_acc'] <= 22), 1, 0)
    nc['open_acc:23-25'] = np.where((df['open_acc'] >= 23) & (df['open_acc'] <= 25), 1, 0)
    nc['open_acc:26-30'] = np.where((df['open_acc'] >= 26) & (df['open_acc'] <= 30), 1, 0)
    nc['open_acc:>=31']  = np.where(df['open_acc'] >= 31, 1, 0)

    # ── pub_rec ───────────────────────────────────────────────────────────
    nc['pub_rec:0-2'] = np.where((df['pub_rec'] >= 0) & (df['pub_rec'] <= 2), 1, 0)
    nc['pub_rec:3-4'] = np.where((df['pub_rec'] >= 3) & (df['pub_rec'] <= 4), 1, 0)
    nc['pub_rec:>=5'] = np.where(df['pub_rec'] >= 5, 1, 0)

    # ── total_acc ─────────────────────────────────────────────────────────
    nc['total_acc:<=27'] = np.where(df['total_acc'] <= 27, 1, 0)
    nc['total_acc:28-51']= np.where((df['total_acc'] >= 28) & (df['total_acc'] <= 51), 1, 0)
    nc['total_acc:>=52'] = np.where(df['total_acc'] >= 52, 1, 0)

    # ── total_rev_hi_lim ──────────────────────────────────────────────────
    nc['total_rev_hi_lim:<=5K']    = np.where(df['total_rev_hi_lim'] <= 5000, 1, 0)
    nc['total_rev_hi_lim:5K-10K']  = np.where((df['total_rev_hi_lim'] > 5000)  & (df['total_rev_hi_lim'] <= 10000), 1, 0)
    nc['total_rev_hi_lim:10K-20K'] = np.where((df['total_rev_hi_lim'] > 10000) & (df['total_rev_hi_lim'] <= 20000), 1, 0)
    nc['total_rev_hi_lim:20K-30K'] = np.where((df['total_rev_hi_lim'] > 20000) & (df['total_rev_hi_lim'] <= 30000), 1, 0)
    nc['total_rev_hi_lim:30K-40K'] = np.where((df['total_rev_hi_lim'] > 30000) & (df['total_rev_hi_lim'] <= 40000), 1, 0)
    nc['total_rev_hi_lim:40K-55K'] = np.where((df['total_rev_hi_lim'] > 40000) & (df['total_rev_hi_lim'] <= 55000), 1, 0)
    nc['total_rev_hi_lim:55K-95K'] = np.where((df['total_rev_hi_lim'] > 55000) & (df['total_rev_hi_lim'] <= 95000), 1, 0)
    nc['total_rev_hi_lim:>95K']    = np.where(df['total_rev_hi_lim'] > 95000, 1, 0)

    # ── annual_inc ────────────────────────────────────────────────────────
    nc['annual_inc:<20K']     = np.where(df['annual_inc'] <= 20000, 1, 0)
    nc['annual_inc:20K-30K']  = np.where((df['annual_inc'] > 20000)  & (df['annual_inc'] <= 30000),  1, 0)
    nc['annual_inc:30K-40K']  = np.where((df['annual_inc'] > 30000)  & (df['annual_inc'] <= 40000),  1, 0)
    nc['annual_inc:40K-50K']  = np.where((df['annual_inc'] > 40000)  & (df['annual_inc'] <= 50000),  1, 0)
    nc['annual_inc:50K-60K']  = np.where((df['annual_inc'] > 50000)  & (df['annual_inc'] <= 60000),  1, 0)
    nc['annual_inc:60K-70K']  = np.where((df['annual_inc'] > 60000)  & (df['annual_inc'] <= 70000),  1, 0)
    nc['annual_inc:70K-80K']  = np.where((df['annual_inc'] > 70000)  & (df['annual_inc'] <= 80000),  1, 0)
    nc['annual_inc:80K-90K']  = np.where((df['annual_inc'] > 80000)  & (df['annual_inc'] <= 90000),  1, 0)
    nc['annual_inc:90K-100K'] = np.where((df['annual_inc'] > 90000)  & (df['annual_inc'] <= 100000), 1, 0)
    nc['annual_inc:100K-120K']= np.where((df['annual_inc'] > 100000) & (df['annual_inc'] <= 120000), 1, 0)
    nc['annual_inc:120K-140K']= np.where((df['annual_inc'] > 120000) & (df['annual_inc'] <= 140000), 1, 0)
    nc['annual_inc:>140K']    = np.where(df['annual_inc'] > 140000, 1, 0)

    # ── dti ───────────────────────────────────────────────────────────────
    nc['dti:<=1.4']     = np.where(df['dti'] <= 1.4, 1, 0)
    nc['dti:1.4-3.5']   = np.where((df['dti'] > 1.4)  & (df['dti'] <= 3.5),  1, 0)
    nc['dti:3.5-7.7']   = np.where((df['dti'] > 3.5)  & (df['dti'] <= 7.7),  1, 0)
    nc['dti:7.7-10.5']  = np.where((df['dti'] > 7.7)  & (df['dti'] <= 10.5), 1, 0)
    nc['dti:10.5-16.1'] = np.where((df['dti'] > 10.5) & (df['dti'] <= 16.1), 1, 0)
    nc['dti:16.1-20.3'] = np.where((df['dti'] > 16.1) & (df['dti'] <= 20.3), 1, 0)
    nc['dti:20.3-21.7'] = np.where((df['dti'] > 20.3) & (df['dti'] <= 21.7), 1, 0)
    nc['dti:21.7-22.4'] = np.where((df['dti'] > 21.7) & (df['dti'] <= 22.4), 1, 0)
    nc['dti:22.4-35']   = np.where((df['dti'] > 22.4) & (df['dti'] <= 35),   1, 0)
    nc['dti:>35']       = np.where(df['dti'] > 35, 1, 0)

    # ── delinq_2yrs ───────────────────────────────────────────────────────
    nc['delinq_2yrs:0']   = np.where(df['delinq_2yrs'] == 0, 1, 0)
    nc['delinq_2yrs:1-3'] = np.where((df['delinq_2yrs'] >= 1) & (df['delinq_2yrs'] <= 3), 1, 0)
    nc['delinq_2yrs:>=4'] = np.where(df['delinq_2yrs'] >= 4, 1, 0)

    # ── mths_since_last_delinq ────────────────────────────────────────────
    nc['mths_since_last_delinq:Missing'] = np.where(df['mths_since_last_delinq'].isnull(), 1, 0)
    nc['mths_since_last_delinq:0-3']     = np.where((df['mths_since_last_delinq'] >= 0)  & (df['mths_since_last_delinq'] <= 3),  1, 0)
    nc['mths_since_last_delinq:4-30']    = np.where((df['mths_since_last_delinq'] >= 4)  & (df['mths_since_last_delinq'] <= 30), 1, 0)
    nc['mths_since_last_delinq:31-56']   = np.where((df['mths_since_last_delinq'] >= 31) & (df['mths_since_last_delinq'] <= 56), 1, 0)
    nc['mths_since_last_delinq:>=57']    = np.where(df['mths_since_last_delinq'] >= 57, 1, 0)

    # ── mths_since_last_record ────────────────────────────────────────────
    nc['mths_since_last_record:Missing'] = np.where(df['mths_since_last_record'].isnull(), 1, 0)
    nc['mths_since_last_record:0-2']     = np.where((df['mths_since_last_record'] >= 0)  & (df['mths_since_last_record'] <= 2),  1, 0)
    nc['mths_since_last_record:3-20']    = np.where((df['mths_since_last_record'] >= 3)  & (df['mths_since_last_record'] <= 20), 1, 0)
    nc['mths_since_last_record:21-31']   = np.where((df['mths_since_last_record'] >= 21) & (df['mths_since_last_record'] <= 31), 1, 0)
    nc['mths_since_last_record:32-80']   = np.where((df['mths_since_last_record'] >= 32) & (df['mths_since_last_record'] <= 80), 1, 0)
    nc['mths_since_last_record:81-86']   = np.where((df['mths_since_last_record'] >= 81) & (df['mths_since_last_record'] <= 86), 1, 0)
    nc['mths_since_last_record:>=86']    = np.where(df['mths_since_last_record'] >= 86, 1, 0)

    # ── home_ownership (combined) ─────────────────────────────────────────
    if all(c in df.columns for c in ['home_ownership:RENT', 'home_ownership:OTHER',
                                      'home_ownership:NONE', 'home_ownership:ANY']):
        nc['home_ownership:RENT_OTHER_NONE_ANY'] = (
            df['home_ownership:RENT'] + df['home_ownership:OTHER'] +
            df['home_ownership:NONE'] + df['home_ownership:ANY']
        )

    # ── addr_state (combined regional groups) ─────────────────────────────
    _addr = 'addr_state'
    _state_groups = {
        'ND_NE_IA_NV_FL_HI_AL': ['ND', 'NE', 'IA', 'NV', 'FL', 'HI', 'AL'],
        'NM_VA':                 ['NM', 'VA'],
        'OK_TN_MO_LA_MD_NC':     ['OK', 'TN', 'MO', 'LA', 'MD', 'NC'],
        'UT_KY_AZ_NJ':           ['UT', 'KY', 'AZ', 'NJ'],
        'AR_MI_PA_OH_MN':        ['AR', 'MI', 'PA', 'OH', 'MN'],
        'RI_MA_DE_SD_IN':        ['RI', 'MA', 'DE', 'SD', 'IN'],
        'GA_WA_OR':              ['GA', 'WA', 'OR'],
        'WI_MT':                 ['WI', 'MT'],
        'IL_CT':                 ['IL', 'CT'],
        'KS_SC_CO_VT_AK_MS':     ['KS', 'SC', 'CO', 'VT', 'AK', 'MS'],
        'WV_NH_WY_DC_ME_ID':     ['WV', 'NH', 'WY', 'DC', 'ME', 'ID'],
    }
    for group_name, states in _state_groups.items():
        cols_to_sum = [f'{_addr}:{s}' for s in states if f'{_addr}:{s}' in df.columns]
        if cols_to_sum:
            nc[f'{_addr}:{group_name}'] = sum(df[c] for c in cols_to_sum)

    # NY, CA, TX stay as individual categories
    for state in ['NY', 'CA', 'TX']:
        col = f'{_addr}:{state}'
        if col not in df.columns:
            nc[col] = 0

    # ── purpose (combined) ────────────────────────────────────────────────
    _p_cols = {
        'educ__sm_b__wedd__ren_en__mov__house': [
            'purpose:educational', 'purpose:small_business', 'purpose:wedding',
            'purpose:renewable_energy', 'purpose:moving', 'purpose:house'
        ],
        'oth__med__vacation': [
            'purpose:other', 'purpose:medical', 'purpose:vacation'
        ],
        'major_purch__car__home_impr': [
            'purpose:major_purchase', 'purpose:car', 'purpose:home_improvement'
        ],
    }
    for new_col, src_cols in _p_cols.items():
        avail = [c for c in src_cols if c in df.columns]
        if avail:
            nc[f'purpose:{new_col}'] = sum(df[c] for c in avail)

    # Concatenate all new columns at once — no fragmentation
    df = pd.concat([df, pd.DataFrame(nc, index=df.index)], axis=1)
    return df