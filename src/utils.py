"""Shared constants and helper functions for the padel performance analysis.

Every notebook imports this module so that paths, thresholds, variable groups
and statistical procedures are defined in a single place.
"""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "Padel_Matches_Database.xlsx"
CLEAN_PATH = ROOT / "data" / "processed" / "sessions_clean.csv"
FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results"

# --------------------------------------------------------------------------
# Analysis decisions (see README for the justification of each one)
# --------------------------------------------------------------------------
SEED = 42
GOOD_THRESHOLD = 7.5   # Self_performance >= 7.5 -> "Good" session
BAD_THRESHOLD = 6.0    # Self_performance <= 6.0 -> "Bad" session
MIN_GROUP_SIZE = 5     # groups smaller than this are only described, never tested

# Indoor courts: weather was not measured, typical indoor values are assumed.
INDOOR_DEFAULTS = {"Temperature": 20.0, "Wind": 0.0, "Humidity": 50.0}

# Padel-based categories for the continuous variables. Thresholds come from
# how each variable is felt on court, not from the data distribution.
# Each entry: (edges, labels); intervals are [a, b): left-closed, right-open.
DOMAIN_BINS = {
    "Wind": ([-np.inf, 10, 20, np.inf], ["Low (<10 km/h)", "Mid (10-20 km/h)", "High (>=20 km/h)"]),
    "Sleep_duration": ([-np.inf, 6, 8.001, np.inf], ["Low (<6 h)", "Mid (6-8 h)", "High (>8 h)"]),
    "Temperature": ([-np.inf, 13, 18.001, np.inf], ["Low (<13 C)", "Mid (13-18 C)", "High (>18 C)"]),
    "Humidity": ([-np.inf, 60, 85.001, np.inf], ["Low (<60%)", "Mid (60-85%)", "High (>85%)"]),
    "Days_without_playing": ([-np.inf, 3, 5, np.inf], ["Low (0-2 d)", "Mid (3-4 d)", "High (5+ d)"]),
    # 0-10 ratings, each with its own meaning on court.
    # Sleep quality: 8 is my usual night; below it, a worse night than usual.
    "Sleep_quality": ([-np.inf, 8, 9, np.inf], ["Low (<=7)", "Mid (8)", "High (9-10)"]),
    # Physical/mental: <=6 arriving tired or unfocused, 9-10 completely fresh.
    "Physical_status": ([-np.inf, 7, 9, np.inf], ["Low (<=6)", "Mid (7-8)", "High (9-10)"]),
    "Mental_status": ([-np.inf, 7, 9, np.inf], ["Low (<=6)", "Mid (7-8)", "High (9-10)"]),
    # Grip: <=5 worn (slips), 6-7 acceptable, 8-10 new or nearly new.
    "Grip_status": ([-np.inf, 6, 8, np.inf], ["Low (<=5)", "Mid (6-7)", "High (8-10)"]),
    # Other players' performance: same cut-offs as my own Bad (<=6) / Good (>=7.5).
    "Diagonal_opponent_performance": ([-np.inf, 6.5, 7.5, np.inf], ["Low (<=6)", "Mid (6.5-7)", "High (>=7.5)"]),
    "Colleague_performance": ([-np.inf, 6.5, 7.5, np.inf], ["Low (<=6)", "Mid (6.5-7)", "High (>=7.5)"]),
}
RATINGS = ["Sleep_quality", "Physical_status", "Mental_status", "Grip_status",
           "Diagonal_opponent_performance", "Colleague_performance"]

# Variable groups.
# - PRE_MATCH: known before the session and (mostly) under my control.
# - ENVIRONMENT: known before the session, not under my control.
# - IN_GAME: only known during/after the session; used as context/controls,
#   never as actionable causes.
PRE_MATCH = [
    "Sleep_duration", "Sleep_quality", "Physical_status", "Mental_status",
    "Start_hour", "Days_without_playing", "Grip_status",
]
ENVIRONMENT = ["Temperature", "Wind", "Humidity"]
IN_GAME = [
    "Diagonal_opponent_performance", "Parallel_opponent_performance",
    "Colleague_performance", "Duration",
]
# Hypotheses stated in the concept note, before analysing the data.
PRIMARY_HYPOTHESES = ["Sleep_quality", "Start_hour"]
TARGET = "Self_performance"

# --------------------------------------------------------------------------
# Report figures
# --------------------------------------------------------------------------
# Report figures are saved at their printed size in the two-column ACM/IEEE
# template, so the fonts are readable without rescaling (7-8 pt).
COLUMN_WIDTH = 3.4   # inches: one column
TEXT_WIDTH = 7.0     # inches: both columns
PAPER_RC = {
    "font.size": 7, "axes.titlesize": 8, "axes.labelsize": 7.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.linewidth": 0.6, "grid.linewidth": 0.5, "lines.linewidth": 1.2,
    "xtick.major.pad": 2, "ytick.major.pad": 2, "savefig.dpi": 300,
}
CLASS_COLORS = {"Good": "#2a9d8f", "Medium": "#8d99ae", "Bad": "#e76f51"}


def tie_offsets(values, step):
    """Horizontal offsets that place identical values side by side.

    Used in dot plots so that sessions with the same value do not hide each
    other. Deterministic (no random jitter), so figures are reproducible.
    """
    values = pd.Series(values).reset_index(drop=True)
    offsets = np.zeros(len(values))
    for idx in values.groupby(values).groups.values():
        k = len(idx)
        offsets[list(idx)] = (np.arange(k) - (k - 1) / 2) * step
    return offsets


def load_clean():
    """Load the processed dataset produced by notebook 01."""
    return pd.read_csv(CLEAN_PATH, parse_dates=["Date"])


# --------------------------------------------------------------------------
# Correlation with uncertainty
# --------------------------------------------------------------------------
def _rowwise_corr(a, b):
    """Pearson correlation between matching rows of two 2-D arrays."""
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    num = (a * b).sum(axis=1)
    den = np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def spearman_test(x, y, n_boot=5000, n_perm=10000, seed=SEED):
    """Spearman correlation with a permutation p-value and a bootstrap 95% CI.

    Spearman's rho is the Pearson correlation of the ranks, so both the
    permutation test (shuffle the ranks of y) and the bootstrap (resample
    sessions, re-rank, correlate) are computed in vectorised form.
    Sessions with a missing value in x or y are dropped (pairwise deletion).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = ~np.isnan(x) & ~np.isnan(y)
    x, y = x[mask], y[mask]
    n = len(x)
    rho = stats.spearmanr(x, y).statistic
    rng = np.random.default_rng(seed)

    # Permutation test: under H0 the pairing between x and y is arbitrary.
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    perm_ry = rng.permuted(np.tile(ry, (n_perm, 1)), axis=1)
    perm_rho = _rowwise_corr(np.broadcast_to(rx, perm_ry.shape), perm_ry)
    p_perm = (np.sum(np.abs(perm_rho) >= abs(rho) - 1e-12) + 1) / (n_perm + 1)

    # Bootstrap: resample sessions with replacement.
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = _rowwise_corr(stats.rankdata(x[idx], axis=1),
                         stats.rankdata(y[idx], axis=1))
    ci_low, ci_high = np.nanpercentile(boot, [2.5, 97.5])
    return {"n": n, "rho": rho, "ci_low": ci_low, "ci_high": ci_high,
            "p_perm": p_perm}


def partial_spearman(df, x, y, controls):
    """Spearman correlation between x and y after removing the effect of controls.

    All variables are converted to ranks; x and y are regressed (OLS) on the
    controls and the residuals are correlated. The p-value uses a t-test with
    n - 2 - k degrees of freedom (k = number of controls).
    """
    data = df[[x, y] + controls].dropna()
    ranks = data.rank()
    design = np.column_stack([np.ones(len(ranks)), ranks[controls].to_numpy()])

    def residuals(col):
        beta, *_ = np.linalg.lstsq(design, ranks[col].to_numpy(), rcond=None)
        return ranks[col].to_numpy() - design @ beta

    r = np.corrcoef(residuals(x), residuals(y))[0, 1]
    n, k = len(data), len(controls)
    dof = n - 2 - k
    t = r * np.sqrt(dof / (1 - r ** 2))
    p = 2 * stats.t.sf(abs(t), dof)
    return {"n": n, "partial_rho": r, "p": p}


def jackknife_spearman(x, y, ids):
    """Leave-one-session-out Spearman: how much does each session drive rho?"""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ids = np.asarray(ids)
    mask = ~np.isnan(x) & ~np.isnan(y)
    x, y, ids = x[mask], y[mask], ids[mask]
    out = []
    for i in range(len(x)):
        keep = np.arange(len(x)) != i
        out.append((ids[i], stats.spearmanr(x[keep], y[keep]).statistic))
    return pd.DataFrame(out, columns=["removed_session", "rho_without"])


# --------------------------------------------------------------------------
# Discretisation and association rules
# --------------------------------------------------------------------------
def domain_category(series):
    """Discretise a continuous variable with its padel-based thresholds."""
    edges, labels = DOMAIN_BINS[series.name]
    return pd.cut(series, bins=edges, labels=labels, right=False)


def performance_class(score):
    """Good / Medium / Bad label of a session according to the agreed thresholds."""
    if score >= GOOD_THRESHOLD:
        return "Good"
    if score <= BAD_THRESHOLD:
        return "Bad"
    return "Medium"


def rules_with_target(transactions, targets, min_support, min_confidence,
                      min_lift, max_antecedent=2):
    """Brute-force rules X -> target with |X| <= max_antecedent.

    Used to (1) double-check the rules found with apyori and (2) run the
    permutation test quickly. Support, confidence and lift follow TT12:
      support(X->Y) = P(X and Y), confidence = P(Y | X), lift = conf / P(Y).
    """
    n = len(transactions)
    items = sorted({i for t in transactions for i in t if i not in targets})
    rows = []
    for size in range(1, max_antecedent + 1):
        for antecedent in combinations(items, size):
            a = set(antecedent)
            n_a = sum(a <= t for t in transactions)
            if n_a == 0:
                continue
            for target in targets:
                n_ay = sum(a <= t and target in t for t in transactions)
                n_y = sum(target in t for t in transactions)
                support = n_ay / n
                confidence = n_ay / n_a
                lift = confidence / (n_y / n)
                if (support >= min_support and confidence >= min_confidence
                        and lift >= min_lift):
                    rows.append({"antecedent": " & ".join(antecedent),
                                 "consequent": target, "n_sessions": n_ay,
                                 "support": support, "confidence": confidence,
                                 "lift": lift})
    return pd.DataFrame(rows, columns=["antecedent", "consequent", "n_sessions",
                                       "support", "confidence", "lift"])
