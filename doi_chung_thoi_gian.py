"""Step 2b: the same cross-validation on TRAIN with two ways of making folds: random, or consecutive in time.

Random folds put neighbours in time on both sides, which never happens when predicting future products.
Run:  python doi_chung_thoi_gian.py        (about 3 minutes; needs validation.json)
"""
import json

import numpy as np

import mo_hinh
import secom

FOLDS = 5


def random_folds(n, seed):
    return np.random.default_rng(seed).permutation(np.arange(n) % FOLDS)


def time_folds(n):
    return np.arange(n) * FOLDS // n


def cross_validate(kind, setting, x, y, fold):
    """Every product gets a score from a model that did not see its fold; then rank all of them together."""
    score = np.zeros(len(y))
    for f in range(FOLDS):
        score[fold == f] = mo_hinh.fit_and_score(kind, setting, x[fold != f], y[fold != f], x[fold == f])
    return secom.pr_auc(score, y), secom.caught(score, y)


def main():
    x, y, _ = secom.load_part("train")["train"]
    chosen = json.loads((secom.HERE / "ket_qua" / "validation.json").read_text(encoding="utf-8"))["chosen"]
    chance = mo_hinh.random_orders(y, 2000)
    out = {"products": len(y), "fails": int(y.sum()), "inspected": int(len(y) * secom.INSPECT),
           "random_order": {"pr_auc_mean": round(float(chance[:, 0].mean()), 4), "caught_mean": round(float(chance[:, 1].mean()), 1)}}
    for kind in mo_hinh.SETTINGS:
        setting = chosen[kind]["setting"]
        mixed = np.array([cross_validate(kind, setting, x, y, random_folds(len(y), s)) for s in range(10)])
        blocks = cross_validate(kind, setting, x, y, time_folds(len(y)))
        out[kind] = {"random_folds": {"pr_auc_mean": round(float(mixed[:, 0].mean()), 4), "pr_auc_min": round(float(mixed[:, 0].min()), 4),
                                      "pr_auc_max": round(float(mixed[:, 0].max()), 4), "caught_mean": round(float(mixed[:, 1].mean()), 1)},
                     "time_blocks": {"pr_auc": round(blocks[0], 4), "caught": blocks[1],
                                     "p_pr_auc": round(mo_hinh.p_value(blocks[0], chance[:, 0]), 4)}}
    (secom.HERE / "ket_qua" / "doi_chung_thoi_gian.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
