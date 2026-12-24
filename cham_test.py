"""Step 3: score the TEST rows, once. The result file is never overwritten.

Run:  python cham_test.py              first time: writes ket_qua/test.json
      python cham_test.py --so_lai     recompute and compare with the saved file, write nothing
      python cham_test.py --thu        dry run: the same code on VALIDATION, writes chay_thu_validation.json
                                       (about 1 minute each)
"""
import json
import sys

import numpy as np
from scipy.stats import norm

import mo_hinh
import secom

RESULT = secom.HERE / "ket_qua" / "test.json"
RESAMPLES = 10_000


def interval(values):
    return [round(float(v), 4) for v in np.percentile(values, [2.5, 97.5])]


def verdict(p_ap, p_caught):
    passed = (p_ap <= 0.05) + (p_caught <= 0.05)
    return ["cannot be told apart from random", "a sign, not enough evidence", "better than random in this test period"][passed]


def score_test(part="test"):
    parts = secom.load_part("train", part)
    (train_x, train_y, train_t), (test_x, test_y, test_t) = parts["train"], parts[part]
    plan = json.loads((secom.HERE / "ket_qua" / "validation.json").read_text(encoding="utf-8"))
    explored = json.loads((secom.HERE / "ket_qua" / "kham_pha.json").read_text(encoding="utf-8"))
    main_model, sensor = plan["main_model"], explored["top10"][0]["sensor"]
    n, k = len(test_y), int(len(test_y) * secom.INSPECT)

    # Risk scores: two models and one control chart
    limits = secom.imr_limits(train_x[sensor])
    scores = {kind: mo_hinh.fit_and_score(kind, plan["chosen"][kind]["setting"], train_x, train_y, test_x) for kind in mo_hinh.SETTINGS}
    scores["chart"] = secom.distance(test_x[sensor], limits)

    # Compare each ranking with random order
    chance = mo_hinh.random_orders(test_y)
    rng = np.random.default_rng(mo_hinh.SEED)
    picks = [p for p in rng.integers(0, n, (RESAMPLES, n)) if test_y[p].any()]
    ap_resampled = {name: np.array([secom.pr_auc(s[p], test_y[p]) for p in picks]) for name, s in scores.items()}
    out = {"products": n, "fails": int(test_y.sum()), "inspected": k, "main_model": main_model, "chart_sensor": sensor,
           "random": {"pr_auc_mean": round(float(chance[:, 0].mean()), 4), "pr_auc_95th_percentile": round(float(np.percentile(chance[:, 0], 95)), 4),
                      "caught_mean": round(float(chance[:, 1].mean()), 2)}, "rankings": {}}
    for name, s in scores.items():
        ap, hits = secom.pr_auc(s, test_y), secom.caught(s, test_y)
        p_ap, p_hits = mo_hinh.p_value(ap, chance[:, 0]), mo_hinh.p_value(hits, chance[:, 1])
        out["rankings"][name] = {"pr_auc": round(ap, 4), "pr_auc_95": interval(ap_resampled[name]), "p_pr_auc": round(p_ap, 4),
                                 "caught": hits, "caught_95": interval([secom.caught(s[p], test_y[p]) for p in picks]),
                                 "p_caught": round(p_hits, 4), "verdict": verdict(p_ap, p_hits)}
    difference = interval(ap_resampled[main_model] - ap_resampled["chart"])
    out["main_minus_chart_pr_auc_95"] = difference
    out["main_against_chart"] = "cannot tell which is better" if difference[0] <= 0 <= difference[1] else "different"

    again = [mo_hinh.fit_and_score("forest", plan["chosen"]["forest"]["setting"], train_x, train_y, test_x, seed) for seed in range(20)]
    ap, hits = [secom.pr_auc(s, test_y) for s in again], [secom.caught(s, test_y) for s in again]
    out["forest_20_seeds"] = {"pr_auc": [round(min(ap), 4), round(max(ap), 4)], "caught": [min(hits), max(hits)]}

    # The chart used as an alarm (I chart or MR chart outside its limits)
    out["chart"] = {"limits": {key: round(v, 4) for key, v in limits.items()}}
    for name, x, y in (("train", train_x[sensor], train_y), (part, test_x[sensor], test_y)):
        x = x.to_numpy()
        outside = secom.distance(x, limits) > 3
        jump = np.nan_to_num(secom.moving_range(x), nan=0.0) > limits["mr_ucl"]
        alarm = outside | jump
        out["chart"][name] = {"products": len(y), "I_alarms": int(outside.sum()), "MR_alarms": int(jump.sum()), "alarms": int(alarm.sum()),
                              "fails_in_alarms": int(y[alarm].sum()), "fails": int(y.sum()), "expected_by_chance": round(float(alarm.sum() * y.mean()), 2)}

    # Do the sensors on the train list show the same difference in test?
    listed = [r for r in explored["top10"] if r["q"] <= 0.05]
    week = secom.week_number(test_t, train_t.iloc[0])
    z, _ = secom.rank_test(test_x[[r["sensor"] for r in listed]], test_y, week)
    p = norm.sf(z * np.sign([r["z"] for r in listed]))                      # one-sided, in the train direction
    q = secom.benjamini_hochberg(p)
    out["sensors"] = [{"sensor": r["sensor"], "z_train": r["z"], "z_later": round(float(a), 2), "p_later": round(float(b), 4),
                       "q_later": round(float(c), 4), "seen_again": bool(c <= 0.05)} for r, a, b, c in zip(listed, z, p, q)]
    return out


def main():
    if "--thu" in sys.argv:
        out = score_test("validation")
        RESULT.with_name("chay_thu_validation.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(json.dumps(out, indent=1))
        return 0
    if "--so_lai" in sys.argv:
        same = score_test() == json.loads(RESULT.read_text(encoding="utf-8"))
        print("same numbers" if same else "DIFFERENT numbers (check the package versions in requirements.txt)")
        return 0 if same else 1
    if RESULT.exists():
        print("STOP: ket_qua/test.json already exists. The test set is scored once; use --so_lai to compare.")
        return 1
    out = score_test()
    with open(RESULT, "x", encoding="utf-8") as f:          # "x" also refuses to overwrite
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
