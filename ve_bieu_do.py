"""Step 4: draw the three PNG charts from the saved results. Nothing is fitted or scored here.

Needs a font with Traditional Chinese (Microsoft JhengHei on Windows, Noto Sans CJK TC on Linux).
Run:  python ve_bieu_do.py        (after cham_test.py)
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from scipy.stats import hypergeom

import secom

OUT = secom.HERE / "ket_qua"
INK, SOFT, GRID, SHADE = "#191919", "#666666", "#e7e7e7", "#f1f1f1"
BLUE, ORANGE, VIOLET, RED, GRAY = "#257de0", "#f47230", "#6a4ce2", "#dc3c3d", "#b9bec6"

installed = {f.name for f in font_manager.fontManager.ttflist}
chinese = [f for f in ("Microsoft JhengHei", "Noto Sans CJK TC", "Noto Sans TC") if f in installed][:1]
plt.rcParams.update({
    "font.family": chinese + ["DejaVu Sans"],
    "font.size": 12, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT,
    "axes.edgecolor": "#c2c2c2", "axes.spines.top": False, "axes.spines.right": False,
    "axes.unicode_minus": False, "figure.facecolor": "white",
})


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def finish(fig, title, subtitle, name):
    fig.text(0.02, 0.965, title, fontsize=18, fontweight="bold", va="top")
    fig.text(0.02, 0.895, subtitle, fontsize=12, color=SOFT, va="top", linespacing=1.5)
    fig.text(0.98, 0.012, "資料：McCann & Johnston (2008), SECOM, UCI, CC BY 4.0", fontsize=10, color=SOFT, ha="right")
    fig.savefig(OUT / name, dpi=130)
    plt.close(fig)
    print("saved", name)


def caught_chart(test):
    """How many failures would 31 random picks catch? The three rankings are marked on that distribution."""
    k = np.arange(0, 9)
    chance = 100 * hypergeom.pmf(k, test["products"], test["fails"], test["inspected"])
    fig, ax = plt.subplots(figsize=(13, 6.4))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.76, bottom=0.14)
    ax.bar(k, chance, width=0.62, color=GRAY)
    for x, y in zip(k, chance):
        ax.text(x, y + 0.6, f"{y:.0f}%" if y >= 1 else "<1%", ha="center", color=SOFT)
    names = {"logistic": ("邏輯斯迴歸", VIOLET), "chart": ("第 59 欄的管制圖", ORANGE), "forest": ("隨機森林（主要模型）", BLUE)}
    for key, (label, color) in names.items():
        x = test["rankings"][key]["caught"]
        ax.plot([x, x], [chance[x] + 4, 49], color=color, lw=2)
        ax.scatter([x], [49], s=90, color=color, zorder=3)
        ax.text(x, 51, f"{label}\n抓到 {x} 個", ha="center", va="bottom", color=INK)
    low, high = test["forest_20_seeds"]["caught"]
    ax.plot([low, high], [37, 37], color="#a9ccf6", lw=8, solid_capstyle="round", zorder=4)
    ax.text((low + high) / 2, 39, f"隨機森林換 20 個亂數種子：{low}～{high} 個", va="bottom", ha="center", color=INK,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 2}, zorder=4)
    ax.set_ylim(0, 61)
    ax.set_xticks(k)
    ax.set_yticks([0, 10, 20, 30])
    ax.set_xlabel(f"多檢查 {test['inspected']} 個產品時抓到的不良數（測試集共有 {test['fails']} 個不良）")
    ax.set_ylabel("隨機抽查的機率（%）")
    finish(fig, "主要模型抓到 5 個，但是換種子就只剩 2 到 4 個",
           f"灰色：隨機抽 {test['inspected']} 個時，抓到幾個不良的機率（平均 {test['random']['caught_mean']} 個）。彩色：用三種方法排序後，檢查分數最高的 {test['inspected']} 個。", "bat_duoc.png")


def sensor_chart(explored, validation, test):
    """The listed sensors: difference between failed and passed products in train, validation and test."""
    fig, ax = plt.subplots(figsize=(13, 6.6))
    fig.subplots_adjust(left=0.10, right=0.97, top=0.76, bottom=0.14)
    rows = test["sensors"]
    y = np.arange(len(rows))[::-1]
    ax.axvspan(-1.96, 1.96, color=SHADE, lw=0)
    ax.axvline(0, color=SOFT, lw=1)
    series = [("訓練集（用來挑選）", [r["z_train"] for r in rows], INK, "o"),
              ("驗證集", [r["z_later"] for r in validation["sensors"]], ORANGE, "s"),
              ("測試集", [r["z_later"] for r in rows], BLUE, "D")]
    for label, z, color, marker in series:
        ax.scatter(z, y, s=85, color=color, marker=marker, label=label, zorder=3, edgecolor="white", linewidth=0.8)
    ax.set_yticks(y, [f"第 {r['sensor']} 欄" for r in rows], color=INK)
    ax.set_xlim(-2.5, 5.4)
    ax.set_xlabel("同一週內，不良品和良品的差異（檢定的 z 值；正值 = 不良品偏高）")
    ax.text(-1.9, len(rows) - 0.42, "灰底：單一檢定 |z| < 1.96", ha="left", color=SOFT, fontsize=11)
    ax.set_ylim(-0.6, len(rows) - 0.1)
    fig.legend(loc="upper left", bbox_to_anchor=(0.012, 0.85), ncols=3, frameon=False, handletextpad=0.2)
    finish(fig, "訓練集挑出的 8 個感測器，後來的資料都看不到同樣的差異",
           f"從 {explored['tests']['sensors']} 個感測器中挑出 q ≤ 0.05 的 8 個。挑選時用過的資料通常會比較好看，所以要用後來的產品再檢查一次。", "cam_bien.png")


def control_chart(test):
    """Individuals chart of the rank 1 sensor over all products, limits from train."""
    sensor, limits = test["chart_sensor"], test["chart"]["limits"]
    x, fail, _ = secom.load()
    x, index, ends = x[sensor].to_numpy(), np.arange(len(fail)), secom.split_index(len(fail))
    fig, ax = plt.subplots(figsize=(13, 6.4))
    fig.subplots_adjust(left=0.07, right=0.87, top=0.76, bottom=0.12)
    top = 80
    shown = np.minimum(x, top)
    ax.scatter(index[fail == 0], shown[fail == 0], s=9, color=GRAY, label="良品", zorder=2)
    ax.scatter(index[fail == 1], shown[fail == 1], s=34, color=RED, marker="D", edgecolor="white", linewidth=0.6, label="不良品", zorder=3)
    for value, label in ((limits["ucl"], "管制上限"), (limits["center"], "中心線"), (limits["lcl"], "管制下限")):
        ax.axhline(value, color=SOFT, lw=1.3, ls=(0, (6, 4)), zorder=1)
        ax.text(len(x) + 12, value, f"{label} {value:.1f}", va="center", fontsize=11)
    for name, label in (("train", "訓練集：建立界限"), ("validation", "驗證集"), ("test", "測試集")):
        rows = ends[name]
        ax.axvline(rows.stop, color=SOFT, lw=1)
        ax.text((rows.start + rows.stop) / 2, 92, label, ha="center", va="top")
    ax.set_xlim(-8, len(x))
    ax.set_ylim(np.nanmin(x) - 6, 93)
    ax.set_xlabel("產品順序（按時間）")
    ax.set_ylabel(f"第 {sensor} 欄的讀值（單位未公開）")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.9), frameon=False, ncols=2, handletextpad=0.2)
    a, b = test["chart"]["train"], test["chart"]["test"]
    above = int(np.nansum(x > top))
    finish(fig, f"第 {sensor} 欄的管制圖：警報和不良品對不上",
           f"第 {sensor} 欄的個別值（I）管制圖。I 圖和 MR 圖合計：訓練集 {a['alarms']} 個警報裡有 {a['fails_in_alarms']} 個不良（隨機約 {a['expected_by_chance']:.1f} 個）；"
           f"測試集 {b['alarms']} 個警報，{b['fails_in_alarms']} 個不良。\n前段讀值散得很開，後來變窄，所以用訓練集算的界限對後段太寬。有 {above} 個點超過 {top}，畫在 {top} 的位置。", "quan_che_59.png")


if __name__ == "__main__":
    test_result = read("test.json")
    caught_chart(test_result)
    sensor_chart(read("kham_pha.json"), read("chay_thu_validation.json"), test_result)
    control_chart(test_result)
