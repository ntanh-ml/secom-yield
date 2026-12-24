"""The two models and the comparison with random choice. Used by chon_mo_hinh.py and cham_test.py."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

import secom

SEED = 2026
SETTINGS = {"logistic": [0.001, 0.01, 0.1],         # C: smaller = stronger penalty
            "forest": [5, 10, 20]}                  # fewest products allowed in a leaf


def fit_and_score(kind, setting, train_x, train_y, new_x, seed=SEED):
    """Clean on train, fit on train, return the risk score of the new products."""
    clean = secom.Cleaner().fit(train_x)
    if kind == "logistic":
        model = LogisticRegression(C=setting, class_weight="balanced", max_iter=5000)
    else:
        model = RandomForestClassifier(1000, min_samples_leaf=setting, class_weight="balanced", random_state=seed, n_jobs=-1)
    model.fit(clean.transform(train_x), train_y)
    return model.predict_proba(clean.transform(new_x))[:, 1]


def random_orders(fail, repeats=10_000, seed=SEED):
    """PR-AUC and failures caught when the products are put in random order."""
    rng = np.random.default_rng(seed)
    pairs = [(secom.pr_auc(s, fail), secom.caught(s, fail)) for s in rng.random((repeats, len(fail)))]
    return np.array(pairs)


def p_value(observed, by_chance):
    """Share of random orders at least as good (the observed order counts as one of them)."""
    return float((np.sum(by_chance >= observed - 1e-12) + 1) / (len(by_chance) + 1))
