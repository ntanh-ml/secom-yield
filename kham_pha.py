"""Step 1: look at the TRAIN rows only. Which sensors differ between failed and passed products?

From validation and test, only the number of products and failures is read (is there enough to score?).
Run:  python kham_pha.py        (about 30 seconds)
"""
import json

import numpy as np

import secom

REPEATS = 500
SEED = 2026


def top_columns(z, columns, k=10):
    return [columns[i] for i in np.argsort(-np.abs(z), kind="stable")[:k]]


def main():
    sensors, fail, time = secom.load()
    parts = {}
    for name, rows in secom.split_index(len(fail)).items():
        parts[name] = {"products": len(fail[rows]), "fails": int(fail[rows].sum()),
                       "fail_pct": round(100 * float(fail[rows].mean()), 2),
                       "from": str(time[rows].iloc[0]), "to": str(time[rows].iloc[-1])}
    out = {"file": {"rows": sensors.shape[0], "sensor_columns": sensors.shape[1], "fails": int(fail.sum()),
                    "stored_in_time_order": bool(secom.read_labels()[1].is_monotonic_increasing)}, "parts": parts}

    x, y, t = secom.load_part("train")["train"]             # from here on: train only
    week = secom.week_number(t, time.iloc[0])
    clean = secom.Cleaner().fit(x)
    cols = clean.columns
    out["cleaning"] = {"kept": len(cols), "constant": len(clean.constant), "more_than_half_missing": len(clean.too_empty),
                       "missing_cells_pct": round(100 * float(x.isna().mean().mean()), 2)}
    out["fails_per_week"] = [{"week": int(w), "products": int((week == w).sum()), "fails": int(y[week == w].sum())}
                             for w in np.unique(week)]

    z_all, p_all = secom.rank_test(x[cols], y)              # ignores time
    z, p = secom.rank_test(x[cols], y, week)                # compares inside each week
    q_all, q = secom.benjamini_hochberg(p_all), secom.benjamini_hochberg(p)
    out["tests"] = {"sensors": len(cols),
                    "ignoring_time": {"p<=0.05": int((p_all <= 0.05).sum()), "q<=0.05": int((q_all <= 0.05).sum())},
                    "inside_weeks": {"p<=0.05": int((p <= 0.05).sum()), "q<=0.05": int((q <= 0.05).sum())}}

    # Stability: draw the products again with replacement and rank the sensors again.
    rng = np.random.default_rng(SEED)
    values, times_in_top = x[cols].to_numpy(), dict.fromkeys(cols, 0)
    for _ in range(REPEATS):
        pick = rng.integers(0, len(y), len(y))
        for c in top_columns(secom.rank_test(values[pick], y[pick], week[pick])[0], cols):
            times_in_top[c] += 1

    related = x[cols].corr(method="spearman").abs()
    out["repeats"] = REPEATS
    out["top10"] = []
    for c in top_columns(z, cols):
        i = cols.index(c)
        out["top10"].append({
            "sensor": c, "z": round(float(z[i]), 2), "p": float(p[i]), "q": float(q[i]), "q_ignoring_time": float(q_all[i]),
            "failed_products_are": "higher" if z[i] > 0 else "lower",
            "in_top10_pct": round(100 * times_in_top[c] / REPEATS, 1),
            "lag1_autocorrelation": round(float(x[c].dropna().autocorr(1)), 2),
            "close_relatives": [int(k) for k in related.index[(related[c] >= 0.8) & (related.index != c)]]})
    ignoring = top_columns(z_all, cols)
    out["top10_ignoring_time"] = [{"sensor": c, "q": float(q_all[cols.index(c)]), "q_inside_weeks": float(q[cols.index(c)])}
                                  for c in ignoring]
    path = secom.HERE / "ket_qua" / "kham_pha.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("file", "parts", "cleaning", "tests")}, indent=1))
    for r in out["top10"]:
        print(r)


if __name__ == "__main__":
    main()
