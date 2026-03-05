"""
plotting.py
-----------
Visualisation helpers for WoE analysis and model output.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set()


def plot_by_woe(df_woe, rotation_of_x_axis_labels: int = 0, figsize=(18, 6)):
    """
    Plot Weight of Evidence values for each category/bin of a variable.

    Parameters
    ----------
    df_woe                    : pd.DataFrame – output of woe_discrete or
                                               woe_ordered_continuous
    rotation_of_x_axis_labels : int          – degrees to rotate x-axis labels
                                               (use 90 for long category names)
    figsize                   : tuple        – matplotlib figure size

    Returns
    -------
    None  (displays plot inline)
    """
    x = np.array(df_woe.iloc[:, 0].apply(str))
    y = df_woe['WoE']

    plt.figure(figsize=figsize)
    plt.plot(x, y, marker='o', linestyle='--', color='k')
    plt.xlabel(df_woe.columns[0])
    plt.ylabel('Weight of Evidence')
    plt.title(f'Weight of Evidence by {df_woe.columns[0]}')
    plt.xticks(rotation=rotation_of_x_axis_labels)
    plt.tight_layout()
    plt.show()


def plot_roc_curve(fpr, tpr, auc_score: float, title: str = 'ROC Curve'):
    """
    Plot a Receiver Operating Characteristic curve.

    Parameters
    ----------
    fpr       : array-like – false positive rates
    tpr       : array-like – true positive rates
    auc_score : float      – area under curve
    title     : str
    """
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='steelblue', lw=2,
             label=f'ROC (AUC = {auc_score:.4f})')
    plt.plot([0, 1], [0, 1], color='grey', linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.show()


def plot_score_distribution(scores, title: str = 'Credit Score Distribution',
                            bins: int = 50):
    """
    Histogram of credit scorecard scores.

    Parameters
    ----------
    scores : array-like – predicted scores for a population
    title  : str
    bins   : int
    """
    plt.figure(figsize=(10, 5))
    plt.hist(scores, bins=bins, color='steelblue', edgecolor='white')
    plt.xlabel('Score')
    plt.ylabel('Frequency')
    plt.title(title)
    plt.tight_layout()
    plt.show()


def plot_lgd_distributions(recovery_rate_series):
    """
    Plot the distribution of recovery rates for LGD analysis.

    Parameters
    ----------
    recovery_rate_series : pd.Series – recovery_rate column from defaults df
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(recovery_rate_series, bins=50,
                 color='darkorange', edgecolor='white')
    axes[0].set_xlabel('Recovery Rate')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Distribution of Recovery Rates (all values)')

    non_zero = recovery_rate_series[recovery_rate_series > 0]
    axes[1].hist(non_zero, bins=50, color='steelblue', edgecolor='white')
    axes[1].set_xlabel('Recovery Rate')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Distribution of Recovery Rates (non-zero only)')

    plt.tight_layout()
    plt.show()
