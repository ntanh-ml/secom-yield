"""Shared pieces for the SECOM project: load, split by time, clean, and the formulas. No printing, no files written.

Data: McCann & Johnston (2008), SECOM, UCI Machine Learning Repository, CC BY 4.0.
Sensors are anonymous, so a sensor is only called by its column number (0 to 589, as in the raw file).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = Path(__file__).parent
RAW = HERE / "du_lieu" / "goc"
SPLIT = (0.6, 0.8)          # first 60 % of the products = train, next 20 % = validation, last 20 % = test
MAX_MISSING = 0.5           # drop a sensor when more than half of its TRAIN values are missing
CLIP = 5.0                  # standardized values are cut at +/- 5, so one extreme reading cannot decide the score
INSPECT = 0.10              # extra inspection capacity: 10 % of the products


# ---------- data ----------
def read_labels():
    labels = pd.read_csv(RAW / "secom_labels.data", sep=" ", header=None, names=["label", "time"])
    return labels["label"], pd.to_datetime(labels["time"], format="%d/%m/%Y %H:%M:%S")      # day first, then month


def load():
    """Sensors (DataFrame), labels (1 = fail, 0 = pass) and time stamps, sorted by time."""
    sensors = pd.read_csv(RAW / "secom.data", sep=r"\s+", header=None)
    label, time = read_labels()
    order = np.argsort(time.to_numpy(), kind="stable")                      # stable: ties keep the file order
    fail = (label == 1).astype(int).to_numpy()
    return sensors.iloc[order].reset_index(drop=True), fail[order], time.iloc[order].reset_index(drop=True)


def split_index(n):
    """Row ranges of train, validation and test. The rows must already be in time order."""
    a, b = int(n * SPLIT[0]), int(n * SPLIT[1])
    return {"train": slice(0, a), "validation": slice(a, b), "test": slice(b, n)}


def load_part(*names):
    """Only the requested parts, so a script cannot look at the test rows by accident."""
    sensors, fail, time = load()
    index = split_index(len(fail))
    return {name: (sensors.iloc[index[name]], fail[index[name]], time.iloc[index[name]]) for name in names}


class Cleaner:
    """Drop empty and constant sensors, fill gaps with the median, standardize, clip. Learns from train only."""

    def __init__(self, max_missing=MAX_MISSING):
        self.max_missing = max_missing

    def fit(self, train):
        missing = train.isna().mean()
        constant = train.nunique() <= 1                     # NaN is not counted as a value
        self.too_empty = missing.index[missing > self.max_missing].tolist()
        self.constant = missing.index[constant & (missing <= self.max_missing)].tolist()
        self.columns = missing.index[~constant & (missing <= self.max_missing)].tolist()
        kept = train[self.columns]
        self.median = kept.median()
        filled = kept.fillna(self.median)
        self.mean, self.std = filled.mean(), filled.std(ddof=0)
        return self

    def transform(self, rows):
        z = (rows[self.columns].fillna(self.median) - self.mean) / self.std
        return z.clip(-CLIP, CLIP).to_numpy()


def week_number(time, start):
    """0, 1, 2 ... counted from the first day of the data."""
    return ((time - start.normalize()).dt.days // 7).to_numpy()


# ---------- question 1: one sensor at a time ----------
def rank_test(values, fail, week=None):
    """Rank-sum test of every sensor: do failed products have higher or lower values than passed ones?

    With `week`, ranks are taken inside each week and added up (van Elteren test), so a sensor is not
    rewarded only because both the sensor and the failure rate changed over the weeks.
    Returns z (positive: failed products are higher) and the two-sided p-value of each column.
    """
    values, fail = pd.DataFrame(np.asarray(values, float)), np.asarray(fail)
    week = np.zeros(len(fail), int) if week is None else np.asarray(week)
    ranks = values.groupby(week).rank().to_numpy()          # ties get the average rank, missing stays NaN
    total, variance = np.zeros(values.shape[1]), np.zeros(values.shape[1])
    for w in np.unique(week):
        rank, y = ranks[week == w], fail[week == w][:, None]
        seen = ~np.isnan(rank)
        n, n1 = seen.sum(axis=0), (seen & (y == 1)).sum(axis=0)
        ok = (n1 > 0) & (n1 < n)                            # a week without failures says nothing
        n = np.maximum(n, 2)
        middle = (n + 1) / 2                                # average rank when the sensor has no effect
        spread = (np.where(seen, rank - middle, 0) ** 2).sum(axis=0) / (n - 1)      # smaller when there are ties
        weight = ok / (n + 1)
        total += weight * (np.where(seen & (y == 1), rank, 0).sum(axis=0) - n1 * middle)
        variance += weight ** 2 * n1 * (n - n1) / n * spread
    z = np.divide(total, np.sqrt(variance), out=np.zeros(len(total)), where=variance > 0)
    return z, 2 * norm.sf(np.abs(z))


def benjamini_hochberg(p):
    """Adjusted p-values (q). Listing every q <= 0.05 keeps the expected share of false findings near 5 %."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    q = p[order] * len(p) / np.arange(1, len(p) + 1)
    out = np.empty(len(p))
    out[order] = np.minimum(np.minimum.accumulate(q[::-1])[::-1], 1)
    return out


# ---------- question 3: individuals and moving range chart ----------
D2 = 1.128          # n = 2 (two neighbours). The spc-sql project uses n = 5, so its constants do not apply here.
D4 = 3.267


def moving_range(x):
    """Distance from the previous available reading. NaN for the first reading and for missing ones."""
    x = pd.Series(np.asarray(x, float))
    return (x - x.ffill().shift()).abs().to_numpy()


def imr_limits(x):
    """I-MR limits from readings in time order. Missing readings are skipped."""
    mr = float(np.nanmean(moving_range(x)))
    center, sigma = float(np.nanmean(x)), mr / D2
    return {"center": center, "sigma": sigma, "mr_bar": mr,
            "lcl": center - 3 * sigma, "ucl": center + 3 * sigma, "mr_ucl": D4 * mr}


def distance(x, limits):
    """How many sigma from the center line. A missing reading gives 0 (the chart cannot signal)."""
    return np.nan_to_num(np.abs(np.asarray(x, float) - limits["center"]) / limits["sigma"], nan=0.0)


# ---------- question 2: ranking ----------
def top_k(score, k):
    """Positions of the k highest scores; ties go to the earlier product."""
    return np.argsort(-np.asarray(score, float), kind="stable")[:k]


def caught(score, fail, share=INSPECT):
    """Failures found when only the top `share` of the products is inspected."""
    return int(np.asarray(fail)[top_k(score, int(len(fail) * share))].sum())


def pr_auc(score, fail):
    """Average precision: mean of the precision at each failure, from the highest score down."""
    hit = np.asarray(fail)[np.argsort(-np.asarray(score, float), kind="stable")]
    return float((np.cumsum(hit) / np.arange(1, len(hit) + 1))[hit == 1].mean())
