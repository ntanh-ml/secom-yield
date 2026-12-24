"""Step 2: choose the settings on VALIDATION, and check that shuffled labels give random results. Test is not read.

Run:  python chon_mo_hinh.py        (about 1 minute)
"""
import json

import numpy as np

import mo_hinh
import secom


def main():
    parts = secom.load_part("train", "validation")
    (train_x, train_y, _), (val_x, val_y, _) = parts["train"], parts["validation"]
    chance = mo_hinh.random_orders(val_y)
    out = {"random": {"pr_auc_mean": round(float(chance[:, 0].mean()), 4), "caught_mean": round(float(chance[:, 1].mean()), 2)},
           "inspected": int(len(val_y) * secom.INSPECT), "fails": int(val_y.sum()), "tried": [], "chosen": {}}

    for kind, settings in mo_hinh.SETTINGS.items():
        for setting in settings:
            score = mo_hinh.fit_and_score(kind, setting, train_x, train_y, val_x)
            out["tried"].append({"model": kind, "setting": setting, "pr_auc": round(secom.pr_auc(score, val_y), 4),
                                 "caught": secom.caught(score, val_y)})
            print(out["tried"][-1])
        best = max((r for r in out["tried"] if r["model"] == kind), key=lambda r: r["pr_auc"])
        out["chosen"][kind] = {"setting": best["setting"], "val_pr_auc": best["pr_auc"]}
    out["main_model"] = max(out["chosen"], key=lambda k: out["chosen"][k]["val_pr_auc"])

    # Control: with shuffled train labels there is nothing to learn, so the average must be close to random.
    rng = np.random.default_rng(mo_hinh.SEED)
    shuffled = [rng.permutation(train_y) for _ in range(20)]
    out["shuffled_labels"] = {}
    for kind in mo_hinh.SETTINGS:
        scores = [mo_hinh.fit_and_score(kind, out["chosen"][kind]["setting"], train_x, y, val_x) for y in shuffled]
        ap = [secom.pr_auc(s, val_y) for s in scores]
        out["shuffled_labels"][kind] = {"repeats": len(ap), "pr_auc_mean": round(float(np.mean(ap)), 4),
                                        "standard_error": round(float(np.std(ap, ddof=1) / len(ap) ** 0.5), 4),
                                        "caught_mean": round(float(np.mean([secom.caught(s, val_y) for s in scores])), 2)}
    path = secom.HERE / "ket_qua" / "validation.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "tried"}, indent=1))


if __name__ == "__main__":
    main()
