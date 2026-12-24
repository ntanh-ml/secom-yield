# 分析設計 Analysis plan

> 這份設計寫在**看過訓練資料之後、對驗證集和測試集評分之前**。看到測試結果後沒有修改；之後如果有補充，會另外寫在最後一節。
> Written **after exploring the training rows and before scoring validation or test**. Not changed after seeing the test result; anything added later goes in the last section.

## 寫這份設計時已經知道的事 What was already known

- 檔案裡有 1,567 個產品、590 個感測器欄位（來源頁寫 591）、104 個不良；原始順序就是時間順序。
  1,567 products, 590 sensor columns in the file (the source page says 591), 104 fails; the file is already in time order.
- 按時間切成 60 / 20 / 20，先看過每段的不良數量，確認夠不夠評分（另外看過一次整份資料每個月的不良數：7 到 10 月是 14、51、17、22）。Split by time; only the counts of each part were read (and, once, the failures per calendar month of the whole file: 14, 51, 17, 22 for July to October):

| | 產品 products | 不良 fails | 不良率 |
|---|---|---|---|
| 訓練 train | 940 | 76 | 8.09% |
| 驗證 validation | 313 | 11 | 3.51% |
| 測試 test | 314 | 17 | 5.41% |

- 不良率會隨時間變，驗證集和測試集的不良都很少，所以估計一定很粗。The failure rate moves over time and there are few failures to score, so every estimate will be rough.
- 訓練資料裡（`kham_pha.py`）：不分週比較，13 個感測器通過校正；同一週內比較，只剩 8 個。所以下面以「同一週內比較」為準。
  In train, 13 sensors pass the corrected test when time is ignored, 8 when products are compared inside the same week. The within-week test is the one that counts.

## 前處理 Cleaning（只從訓練資料學 learned from train only）

1. 刪掉缺值超過 50% 的欄位，再刪掉只有一個值的欄位。Drop sensors with more than 50% missing, then constant sensors.
2. 缺值補訓練集的中位數。Fill gaps with the train median.
3. 用訓練集的平均值和標準差標準化，再截到 ±5。Standardize with train mean and SD, then clip to ±5.

## 問題 1：先看哪些感測器 Which sensors to look at first

- 每個感測器做一次秩和檢定（同一週內比較，van Elteren），再用 Benjamini–Hochberg 校正。q ≤ 0.05 才列入名單。
  One rank-sum test per sensor inside weeks (van Elteren), Benjamini–Hochberg correction; the list is q ≤ 0.05.
- 穩定度：重抽訓練產品 500 次，算每個感測器進前 10 名的比例。80% 以上才說「排名穩定」。
  Stability: 500 bootstrap samples; "stable" only when a sensor is in the top 10 in at least 80% of them.
- 測試集檢查：名單上的感測器在測試集用同一個檢定（單尾，方向照訓練集），名單內再做一次 Benjamini–Hochberg。q ≤ 0.05 才說「在後來的資料裡也看得到」。
  On test: the same test for the listed sensors, one-sided in the train direction, corrected within the list; "seen again later" only when q ≤ 0.05.
- 這些只是**關聯**，不是原因。These are associations, not causes.

## 問題 2：排序有沒有比隨機好 Does ranking beat random choice?

- 模型 Models（只用訓練集訓練，不加入驗證集重新訓練 fitted on train only, no refit with validation）
  - 邏輯斯迴歸 logistic regression，L2，類別加權 balanced；C = 0.001、0.01、0.1
  - 隨機森林 random forest，1,000 棵樹，類別加權；每片葉子最少 5、10、20 個產品
- 每種模型用驗證集的 PR-AUC 選一個設定；兩個裡面驗證集 PR-AUC 較高的是**主要模型**，只有它用來回答問題 2，另一個只列出來參考。
  Validation PR-AUC picks one setting per model; the better of the two is the **main model** and the only one that answers question 2.
- 指標 Measures：PR-AUC（average precision），以及多檢查分數最高的 10%（測試集 31 個）時抓到幾個不良。
  PR-AUC, and failures caught when the top 10% (31 products in test) get extra inspection.
- 對照 Random baseline：把排序隨機打亂 10,000 次，得到平均值和單尾 p 值。隨機抽 31 個，平均抓到 31 × 17 / 314 = 1.68 個；抓到 4 個的機會還有 7.4%，要抓到 5 個以上才會低於 5%（1.8%）。
  10,000 random orders give the average and a one-sided p-value. Random choice catches 1.68 on average; 4 or more happens 7.4% of the time, 5 or more 1.8%.
- 信賴區間：重抽測試產品 10,000 次，取 2.5% 到 97.5%。95% bootstrap interval, 10,000 resamples of the test products.
- 隨機森林的運氣：另外換 20 個種子，列出最低和最高。The forest is refitted with 20 other seeds; lowest and highest are reported.

| 結果 | 可以寫的結論 |
|---|---|
| PR-AUC 和「前 10%」的 p 都 ≤ 0.05 | 在這段測試期間比隨機好 better than random in this test period |
| 只有一個 ≤ 0.05 | 有跡象，證據不夠 a sign, not enough evidence |
| 兩個都 > 0.05 | 看不出比隨機好（不等於證明沒有用）cannot be told apart from random (not proof of no value) |

## 問題 3：一張管制圖做得到嗎 Can one control chart do it?

- 資料一次只有一個產品，沒有子組，所以用 **I-MR**（個別值與移動全距），不能用 X̄–R。One product at a time, no subgroups, so an individuals and moving range chart, not X̄–R.
- 感測器：訓練集同週檢定第一名，也就是第 59 欄。界限用訓練集全部產品計算，不剔除任何點，之後固定。Sensor: rank 1 on train (column 59). Limits from all train products, no points removed, then fixed.
- 當排序用：離中心線越遠（單位 σ，不分上下）越先檢查；缺值算 0。和問題 2 用同一套指標與結論規則。As a ranking: distance from the center line in σ, either side; missing = 0. Same measures and wording rules as question 2.
- 當警報用：I 圖或 MR 圖超出界限就是警報，數一數警報裡有幾個不良。As an alarm: a point outside the I or MR limits; count the failures among the alarms.
- 主要模型和管制圖比較：同一批重抽產品算 PR-AUC 的差。95% 區間包含 0，就寫「分不出高下」。Main model against chart: paired bootstrap of the PR-AUC difference; if the 95% interval contains 0, "cannot tell which is better".

## 對照實驗 Control

把訓練標籤隨機打亂 20 次再訓練兩種模型，在**驗證集**評分，平均應該回到隨機的程度。如果沒有，表示程式有資料洩漏，要先修好。
Shuffle the train labels 20 times, refit, score on **validation**. The average must fall back to random; if not, there is a leak to fix before the test is scored.

## 測試集只評分一次 The test is scored once

`cham_test.py` 把結果寫進 `ket_qua/test.json`；檔案已經存在就停止，不會覆蓋。`--so_lai` 只重新計算並比對，不寫檔。
`cham_test.py` writes `ket_qua/test.json` and stops if the file exists. `--so_lai` recomputes and compares without writing.

## 後來補充 Added later

### 看過驗證集之後、測試集評分之前 After validation, before test

- 原因 Why：驗證集上兩種模型都沒有明顯比隨機好（`ket_qua/validation.json`）。要先分清楚是程式有錯，還是「用過去預測後來」本來就難。
  Neither model was clearly better than random on validation. Is the code broken, or is predicting later products from earlier ones hard here?
- 做法 How（`doi_chung_thoi_gian.py`，只用訓練集 train only）：用選好的設定做 5 折交叉驗證，同一批 940 個產品、同一種指標，只換分法：(a) 隨機分折，10 個種子；(b) 按時間切成連續 5 段。
  5-fold cross-validation on the same 940 products with the chosen settings; only the way of making folds changes: (a) random folds, 10 seeds; (b) 5 consecutive time blocks.
- 這個結果不會改變模型、設定、指標或結論規則。It changes no model, setting, measure or wording rule.
- 結果 Result（`ket_qua/doi_chung_thoi_gian.json`）：兩種分法都比隨機好（隨機 PR-AUC 平均 0.087；隨機森林是隨機分折 0.193、時間分段 0.178），所以程式學得到東西。注意「時間分段」的訓練資料也包含比較晚的產品，不等於預測未來。
  Both ways beat random order on train (random 0.087; forest 0.193 with random folds, 0.178 with time blocks), so the code does learn something. The time blocks still train on later products too; this is not a forecast.
- 確認過這個腳本只讀訓練集：940 個產品、76 個不良，和訓練集相同；沒有用到驗證集或測試集的標籤。Checked: it reads train only (940 products, 76 fails, the same as the train part); no validation or test label is used.

### 測試集評分之前的檢查 Checks before the test was scored（2026-12-24 13 時）

- 打亂標籤的對照通過：驗證集 PR-AUC 平均 0.059 ± 0.008（邏輯斯迴歸）、0.055 ± 0.006（隨機森林），隨機是 0.051。The shuffled-label control passes: both means are within one standard error of random.
- `cham_test.py --thu` 用**驗證集**試跑一次，確認程式不會中途出錯（`ket_qua/chay_thu_validation.json`）。因此在測試前已經看過：管制圖在驗證集沒有任何警報，名單上的 8 個感測器在驗證集都沒有再出現差異。設計沒有因此改變。
  A dry run on **validation** made sure the script works. So this was seen before the test: the chart gave no alarm on validation, and none of the 8 listed sensors showed its difference again there. The plan was not changed because of it.
- 移動全距改成和「前一個有值的產品」相比，讓界限和警報用同一個定義（第 59 欄缺值很少）。The moving range now uses the previous available reading everywhere, so limits and alarms share one definition.

### 文字更正 Wording corrections（測試集評分之後 after the test；設計、程式和數字都沒有改 no change to plan, code or numbers）

- 「13 個…只剩 8 個」不準確：兩份名單只有 5 個相同（21、59、205、341、477），197、333、469 是同週比較才出現的。"13, then 8": only 5 sensors are on both lists; 197, 333 and 469 appear only in the within-week test.
- 「抓到 4 個的機會還有 7.4%」應該是「4 個**以上**」。The 7.4% is for 4 or more (the English line was right).
