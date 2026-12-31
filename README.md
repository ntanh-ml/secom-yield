# SECOM 良率分析：多檢查 10%，模型比隨機抽查好嗎？

[![tests](https://github.com/ntanh-ml/secom-yield/actions/workflows/tests.yml/badge.svg)](https://github.com/ntanh-ml/secom-yield/actions/workflows/tests.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**繁體中文** · [English](#english)

> **真實的公開資料，不是作者的工廠經驗。** 資料是 UCI 公開的半導體製程資料集 SECOM；感測器沒有名稱，也沒有單位。這是一個練習專案。

![多檢查 31 個產品時抓到幾個不良](ket_qua/bat_duoc.png)

1,567 個產品、590 個感測器欄位、104 個不良。問三個問題，先寫好評分方法，測試集只評分一次：

| 問題 | 結果 |
|---|---|
| 1. 哪些感測器值得先看？ | 訓練集挑出 8 個（444 個裡面），但是**後來的產品都看不到同樣的差異**（後面的不良很少，不能證明沒有差異） |
| 2. 只能多檢查 10%，用模型排序比隨機好嗎？ | **證據不夠。** 主要模型抓到 5 個，隨機平均 1.68 個；換 20 個亂數種子只抓到 2～4 個，PR-AUC 也沒有明顯比隨機高 |
| 3. 一張管制圖做得到嗎？ | 看不出比隨機好；和模型相比，分不出高下 |

測試集只有 17 個不良，所以只有很強的效果才看得出來（[限制](#限制)）。程式與文件大部分由 AI 程式助理撰寫。

## 怎麼跑

需要 Python 3.12。資料已經放在 `du_lieu/goc/`。

```bash
pip install -r requirements.txt
python kham_pha.py               # 1. 只看訓練集：每個感測器的檢定、排名穩不穩（約 1 分鐘）
python chon_mo_hinh.py           # 2. 用驗證集選設定；打亂標籤的對照（約 2 分鐘）
python doi_chung_thoi_gian.py    # 2b. 訓練集裡的交叉驗證，兩種分法（約 3 分鐘）
python cham_test.py --thu        # 用驗證集試跑（約 1 分鐘）
python cham_test.py --so_lai     # 3. 重新計算測試集，和存好的結果比對，不寫檔（約 1 分鐘）
python ve_bieu_do.py             # 4. 畫圖
python -m unittest discover -s tests -v
```

`cham_test.py` 不加參數才會寫入測試結果；`ket_qua/test.json` 已經存在時，它會停止，不會覆蓋。

| 檔案 | 做什麼 |
|---|---|
| `THIET_KE.md` | 分析設計：評分前先寫好；後來補充的部分分開寫 |
| `secom.py` | 讀資料、按時間切割、前處理、公式 |
| `mo_hinh.py` | 兩種模型，以及和隨機排序的比較 |
| `tests/test_secom.py` | 21 個單元測試 |
| `ket_qua/` | JSON 結果和圖 |

檔名是越南文：kham_pha = 探索，chon_mo_hinh = 選模型，doi_chung_thoi_gian = 時間對照，cham_test = 測試集評分，ve_bieu_do = 畫圖，ket_qua = 結果。

## 資料

- 來源頁寫 591 個特徵，檔案裡實際數到 **590 個感測器欄位**；標籤和時間在另一個檔案。這裡用檔案的欄位編號（從 0 開始）稱呼感測器。
- 日期是「日/月/年」。檔案原本就按時間排好。
- 按時間切成 60 / 20 / 20，因為實際使用時只能用過去的產品預測後來的產品：

| | 期間（2008 年） | 產品 | 不良 | 不良率 |
|---|---|---|---|---|
| 訓練集 | 7/19 – 9/20 | 940 | 76 | 8.09% |
| 驗證集 | 9/20 – 10/2 | 313 | 11 | 3.51% |
| 測試集 | 10/2 – 10/17 | 314 | 17 | 5.41% |

不良率會變，而且驗證集和測試集的不良很少，所以下面的區間都很寬。

**前處理**（全部只從訓練集學）：刪掉缺值超過一半的 24 欄和只有一個值的 122 欄，剩 444 欄；缺值補中位數；標準化後截到 ±5。

## 結果

### 問題 1：哪些感測器值得先看

每個感測器比較不良品和良品的數值（秩和檢定），再做多重檢定校正（Benjamini–Hochberg）。444 個感測器就算全部沒有用，平均也會有大約 22 個 p ≤ 0.05，所以不能只看 p 值。

**時間會騙人。** 不良率一週一週在變，有些感測器也在變。不分週比較，有 13 個通過校正（q ≤ 0.05）；只和**同一週**的產品比較，有 8 個通過，其中只有 5 個和前面的 13 個相同。例如第 103 欄，q 從 0.013 變成 0.90。

| 感測器 | 訓練集 z | q | 重抽 500 次，進前 10 名 | 驗證集 z | 測試集 z |
|---|---|---|---|---|---|
| 第 59 欄 | 4.63 | 0.002 | 86% | −0.14 | 0.48 |
| 第 477 欄 | 3.79 | 0.015 | 58% | 0.21 | 0.84 |
| 第 197 欄 | 3.77 | 0.015 | 58% | −0.46 | −0.76 |
| 第 469 欄 | 3.74 | 0.015 | 57% | −0.44 | −0.49 |
| 第 333 欄 | 3.72 | 0.015 | 57% | −0.21 | −0.72 |
| 第 205 欄 | 3.71 | 0.015 | 53% | 0.16 | 0.72 |
| 第 341 欄 | 3.41 | 0.040 | 40% | 0.29 | 0.36 |
| 第 21 欄 | 3.38 | 0.040 | 45% | 0.69 | 0.81 |

- 8 個其實只有 4 組訊號：477、205、341 彼此高度相關，197、469、333 也是（|Spearman| ≥ 0.8）。
- 只有第 59 欄達到事先訂的「排名穩定」（80% 以上）。
- **驗證集和測試集都沒有一個感測器再出現明顯的差異。** 可能是製程變了，可能是訓練集裡的巧合，也可能是後面的不良太少、看不出來。這份資料分不出是哪一種。
- 這些只是關聯，不是原因。如果在現場，這份名單只能用來決定先問哪一站，不能直接拿去調機。

![8 個感測器在三段資料的差異](ket_qua/cam_bien.png)

### 問題 2：用模型排序，比隨機抽查好嗎

驗證集選出隨機森林（每片葉子至少 20 個產品）當主要模型。測試集檢查分數最高的 31 個（10%）。PR-AUC 看的是排序：不良品排得越前面，數值越高。

| 排序方法 | PR-AUC（95% 區間） | 單尾 p | 抓到的不良（95% 區間） | 單尾 p |
|---|---|---|---|---|
| 隨機（平均） | 0.070 | | 1.68 / 17 | |
| **隨機森林（主要）** | 0.092（0.045–0.168） | 0.15 | **5 / 17**（1–9） | 0.017 |
| 邏輯斯迴歸 | 0.075（0.041–0.125） | 0.30 | 1 / 17（0–5） | 0.84 |
| 第 59 欄的管制圖 | 0.070（0.035–0.140） | 0.37 | 3 / 17（0–7） | 0.23 |

- 事先訂的規則：兩個指標都要 p ≤ 0.05 才能說「比隨機好」。主要模型只有一個達到，結論是**有跡象，證據不夠**。
- 「抓到 5 個」有運氣的成分。同一個模型換 20 個亂數種子，只抓到 **2～4 個**，PR-AUC 是 0.080～0.096。如果只報告 5 個，會看起來比實際好。
- 驗證集也一樣：隨機森林的 PR-AUC 是 0.060，隨機平均 0.051。

**是程式有錯嗎？** 做了三個檢查：
1. 把訓練標籤打亂 20 次再訓練，驗證集的 PR-AUC 平均是 0.059 ± 0.008（邏輯斯迴歸）和 0.055 ± 0.006（隨機森林），回到隨機的程度（0.051）。這個對照不能抓到每一種資料洩漏，所以另外用單元測試檢查前處理只從訓練集學。
2. 單元測試放進一個假的訊號，兩種模型都找得到。
3. 只在訓練集裡做 5 折交叉驗證，隨機森林的 PR-AUC 是 0.193（隨機分折，10 個種子的平均）和 0.178（按時間分 5 段），隨機排序是 0.087。

所以訓練期間裡面有訊號（有一部分可能只是各週的不良率不同），換到後來的產品就看不清楚。原因還沒查清楚：可能是製程變了，也可能是不良太少。「按時間分段」的訓練資料也包含比較晚的產品，所以不算預測未來。

### 問題 3：一張管制圖做得到嗎

資料一次只有一個產品，沒有子組，所以不能用 X̄–R，改用 **I-MR 管制圖**（個別值與移動全距）：界限 = 平均 ± 3 × MR̄ / 1.128 [1]，MR 上限 = 3.267 × MR̄ [2]。監控訓練集排第一的第 59 欄。

![第 59 欄的管制圖](ket_qua/quan_che_59.png)

- 當警報用：訓練集 79 個警報裡有 8 個不良，隨機抽 79 個大約也有 6.4 個。測試集只有 2 個警報，沒有一個是不良。
- 當排序用：抓到 3 個，看不出比隨機好。和主要模型的 PR-AUC 差距，95% 區間是 −0.052 到 0.094，包含 0，分不出高下。
- 第 59 欄前段散得很開，後來變窄，所以用整個訓練集算的界限對後段太寬。實際工作應該先查前段為什麼不穩，再重建界限。這裡照事先寫好的設計，沒有改，所以這個結果不能推論到「管制圖沒有用」。
- 管制圖回答的是「製程有沒有變」，不是「這個產品會不會不良」。

## 限制

- 測試集只有 17 個不良。隨機抽 31 個，抓到 4 個以上的機會也有 7.4%，所以只有很強的效果才看得出來。「看不出來」不等於「沒有用」。
- 只有一個製程、三個月的資料，而且只切了一次時間。
- 時間是測試的時間，不是每一站加工的時間。
- 「前 10%」是整段測試期間一起排序；現場每天都要決定，做法會不一樣。
- 重抽區間把產品當成互相獨立；同一批的產品可能很像，真正的不確定性可能更大。
- 模型只用訓練集，沒有加入驗證集重新訓練，也沒有試更複雜的模型。
- 「先寫好評分方法」和「只評分一次」是這個專案自己的紀錄，沒有第三方的時間證明。

## 資料來源與授權

McCann, M. & Johnston, A. (2008). *SECOM* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C54305

資料採用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 授權，`du_lieu/goc/` 是原始檔案，沒有修改（`secom.zip` 的 SHA-256：`eea568baf3c2229096d7d294cf0b096b5502bd96d92c0b80a65b84714059be8e`）。切割、前處理和分析是這個專案做的，和原作者無關。

程式採用 MIT License。

## 參考資料

1. NIST/SEMATECH e-Handbook, [Individuals control charts](https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc322.htm)
2. University of York, [Factors useful in the Construction of Control Charts](https://www.york.ac.uk/depts/maths/histstat/tables/controlfactors.pdf)（n = 2；單元測試用公式重新計算）
3. 同週比較用 van Elteren 檢定，多重檢定用 Benjamini–Hochberg。沒有直接查閱原論文；程式用 SciPy、模擬和手算例子核對。

管制圖的基本公式和規則，見同系列的 [SPC + SQL 專案](https://github.com/ntanh-ml/spc-sql)（模擬資料）。

## AI 協助

程式與文件大部分由 AI 程式助理撰寫；每個腳本都實際執行過，文中的數字來自執行結果。

---

## English

**SECOM yield data: if you can inspect 10% more products, does a model beat random picks?**

> **Real public data, not the author's factory experience.** SECOM is a public semiconductor process dataset from UCI. The sensors have no names and no units. This is a practice project.

1,567 products, 590 sensor columns, 104 fails. Three questions, a scoring plan written first ([`THIET_KE.md`](THIET_KE.md)), and a test set scored once.

| Question | Result |
|---|---|
| 1. Which sensors deserve a first look? | 8 of 444 stand out in the training data, but **none shows the same difference in later products** (few later fails, so this does not prove there is none) |
| 2. With 10% extra inspection, does ranking by a model beat random picks? | **Not enough evidence.** The main model caught 5 fails against 1.68 on average at random, but 20 other random seeds caught only 2 to 4, and PR-AUC was not clearly above random |
| 3. Can one control chart do the job? | Cannot be told apart from random; against the model, no winner can be named |

The test set has only 17 fails, so only a strong effect would show. Most of the code and documentation was written by AI coding assistants.

**Run it:** the commands are in [怎麼跑](#怎麼跑) above (Python 3.12). File names are Vietnamese: *kham_pha* = explore, *chon_mo_hinh* = choose the model, *doi_chung_thoi_gian* = time control, *cham_test* = score the test, *ve_bieu_do* = draw charts, *ket_qua* = results. `cham_test.py` refuses to overwrite the saved test result; `--so_lai` recomputes and compares.

**Data.** The source page says 591 features; the file has 590 sensor columns (labels and time stamps are in a second file). Dates are day first. The split follows time, 60 / 20 / 20, because in use only past products can predict later ones: train 940 products with 76 fails (8.09%), validation 313 with 11 (3.51%), test 314 with 17 (5.41%). Cleaning is learned from train only: 24 columns with more than half missing and 122 constant columns are dropped, 444 remain; gaps get the median; values are standardized and clipped at ±5.

**1. Sensors**

- One rank-sum test per sensor, corrected with Benjamini–Hochberg. Even if no sensor mattered, about 22 of 444 would reach p ≤ 0.05.
- Time misleads: the failure rate and some sensors both changed over the weeks. Ignoring time, 13 sensors pass (q ≤ 0.05); comparing only products of the same week, 8 pass, and only 5 are on both lists. Column 103 goes from q = 0.013 to 0.90.
- The 8 are really 4 signals: 477, 205 and 341 are strongly correlated, and so are 197, 469 and 333. Only column 59 was stable, in the top 10 in 86% of 500 resamples.
- None of the 8 differs clearly in validation or test. The process may have changed, the training result may be partly chance, or the later fails may be too few. These data cannot tell which.
- These are associations, not causes.

**2. Ranking** (test set, top 31 products inspected; PR-AUC is higher when failed products are ranked nearer the top)

| Ranking | PR-AUC (95% interval) | one-sided p | Fails caught (95% interval) | one-sided p |
|---|---|---|---|---|
| Random (average) | 0.070 | | 1.68 / 17 | |
| **Random forest (main)** | 0.092 (0.045–0.168) | 0.15 | **5 / 17** (1–9) | 0.017 |
| Logistic regression | 0.075 (0.041–0.125) | 0.30 | 1 / 17 (0–5) | 0.84 |
| Control chart, column 59 | 0.070 (0.035–0.140) | 0.37 | 3 / 17 (0–7) | 0.23 |

- The rule fixed beforehand asked for p ≤ 0.05 on both measures. The main model passes one, so the wording is "a sign, not enough evidence".
- Part of the 5 is luck: the same forest with 20 other seeds caught 2 to 4, with PR-AUC 0.080 to 0.096.
- Validation looked the same: PR-AUC 0.060 for the forest, 0.051 on average at random.
- Is the code broken? With shuffled training labels, validation PR-AUC falls back to random (0.059 ± 0.008 logistic, 0.055 ± 0.006 forest, random 0.051). That control cannot catch every kind of leak, so unit tests also check that cleaning learns from train only. A planted signal is found in the unit tests. Inside the training period, 5-fold cross-validation of the forest gives 0.193 with random folds and 0.178 with time blocks, against 0.087 at random.
- So there is signal inside the training period (part of it may only reflect different failure rates between weeks) that does not show clearly in later products. The reason has not been established. The time blocks also train on later products, so they are not a forecast.

**3. Control chart**

- One product at a time means no subgroups, so an I-MR chart is used, not X̄–R. Limits: mean ± 3 × MR̄ / 1.128, and 3.267 × MR̄ for the moving range.
- As an alarm on column 59: 79 alarms in train held 8 fails, where 79 random products would hold about 6.4. In test there were 2 alarms and no fails among them.
- As a ranking it caught 3. The 95% interval of the PR-AUC gap to the main model runs from −0.052 to 0.094, so no winner can be named.
- Column 59 was much more spread out early on, so limits from the whole training period are too wide later. In real work the early instability would be investigated and the limits rebuilt. The plan was kept as written; this does not show that control charts are useless.
- A control chart answers "has the process changed?", not "will this product fail?".

**Limits.** Only 17 test fails: random picks catch 4 or more 7.4% of the time, so only a strong effect would show, and "not shown" is not "no effect". One process, three months, one time split. Time stamps are test times, not process times. The top 10% is taken over the whole test period, not day by day. The intervals treat products as independent, so the real uncertainty may be larger. The model was not refitted with validation data, and no complex models were tried. "Written first" and "scored once" are this project's own record, with no outside time stamp.

**Tests.** 21 unit tests: cleaning learns from train only, time order and day-first dates, I-MR limits and top-K worked by hand, the sensor test against SciPy, a time trend that must not count as a finding, shuffled labels, and the refusal to overwrite the test result.

**Data source and licenses.** McCann, M. & Johnston, A. (2008). *SECOM* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C54305, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The raw files in `du_lieu/goc/` are unchanged; the split, cleaning and analysis are this project's and are not endorsed by the authors. Code: MIT.

**AI assistance.** Most of the code and documentation was written by AI coding assistants; every script was run, and the numbers above come from those runs. References are listed in [參考資料](#參考資料).
