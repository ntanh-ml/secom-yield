"""Run from the project folder:  python -m unittest discover -s tests -v        (about 30 seconds)"""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cham_test
import mo_hinh
import secom


class Data(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sensors, cls.fail, cls.time = secom.load()
        cls.parts = secom.load_part("train", "validation", "test")

    def test_file_has_the_size_written_in_the_readme(self):
        self.assertEqual(self.sensors.shape, (1567, 590))
        self.assertEqual(int(self.fail.sum()), 104)

    def test_dates_are_day_first(self):
        # Raw text of the first row is "19/07/2008 11:55:00"; the file covers July to October.
        self.assertEqual(str(self.time.iloc[0]), "2008-07-19 11:55:00")
        self.assertEqual(sorted(self.time.dt.month.unique()), [7, 8, 9, 10])

    def test_time_order_without_overlap(self):
        self.assertTrue(self.time.is_monotonic_increasing)
        times = [self.parts[name][2] for name in ("train", "validation", "test")]
        self.assertLess(times[0].max(), times[1].min())
        self.assertLess(times[1].max(), times[2].min())
        self.assertEqual([len(t) for t in times], [940, 313, 314])

    def test_unsorted_rows_are_sorted_with_their_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "secom.data").write_text("3 NaN\n1 7\n2 8\n")
            (Path(folder) / "secom_labels.data").write_text(
                '1 "02/08/2008 10:00:00"\n-1 "31/07/2008 09:00:00"\n-1 "01/08/2008 09:00:00"\n')
            with mock.patch.object(secom, "RAW", Path(folder)):
                x, y, _ = secom.load()
        self.assertEqual(x[0].tolist(), [1, 2, 3])
        self.assertEqual(y.tolist(), [0, 0, 1])


class NoLeak(unittest.TestCase):
    def test_cleaner_by_hand(self):
        train = pd.DataFrame({0: [1.0, 3.0, np.nan, 5.0], 1: [7.0] * 4, 2: [np.nan, np.nan, np.nan, 1.0]})
        c = secom.Cleaner().fit(train)
        self.assertEqual((c.columns, c.constant, c.too_empty), ([0], [1], [2]))
        # median 3, filled column 1 3 3 5: mean 3, SD sqrt(2)
        got = c.transform(pd.DataFrame({0: [np.nan, 5.0, 1000.0], 1: [0.0] * 3, 2: [0.0] * 3}))[:, 0]
        np.testing.assert_allclose(got, [0, 2 / math.sqrt(2), 5])

    def test_new_rows_do_not_change_what_was_learned(self):
        x = secom.load_part("train")["train"][0]
        new = secom.load_part("validation")["validation"][0]
        c = secom.Cleaner().fit(x)
        before = (c.columns[:], c.median.copy(), c.mean.copy(), c.std.copy())
        alone = c.transform(new.iloc[:5])
        together = c.transform(pd.concat([new.iloc[:5], new.iloc[5:] * 1000]))[:5]
        np.testing.assert_array_equal(alone, together)      # the other new rows have no influence
        self.assertEqual(before[0], c.columns)
        for old, now in zip(before[1:], (c.median, c.mean, c.std)):
            pd.testing.assert_series_equal(old, now)

    def test_score_of_a_product_does_not_depend_on_the_other_new_products(self):
        rng = np.random.default_rng(3)
        x, y = pd.DataFrame(rng.normal(size=(200, 4))), np.tile([0, 0, 0, 1], 50)
        new = pd.DataFrame(rng.normal(size=(30, 4)))
        for kind, setting in (("logistic", 0.01), ("forest", 20)):
            whole = mo_hinh.fit_and_score(kind, setting, x, y, new)
            first = mo_hinh.fit_and_score(kind, setting, x, y, new.iloc[:3])
            np.testing.assert_allclose(whole[:3], first)


class IndividualsChart(unittest.TestCase):
    def test_worked_by_hand(self):
        # 10 12 11 15 -> moving ranges 2 1 4, average 7/3; mean 12
        lim = secom.imr_limits([10, 12, 11, 15])
        self.assertAlmostEqual(lim["center"], 12)
        self.assertAlmostEqual(lim["mr_bar"], 7 / 3)
        self.assertAlmostEqual(lim["ucl"], 12 + 3 * (7 / 3) / 1.128)        # 18.206
        self.assertAlmostEqual(lim["lcl"], 12 - 3 * (7 / 3) / 1.128)
        self.assertAlmostEqual(lim["mr_ucl"], 3.267 * 7 / 3)
        np.testing.assert_allclose(secom.distance([12, 12 + lim["sigma"], 12 - 2 * lim["sigma"], np.nan], lim), [0, 1, 2, 0], atol=1e-12)

    def test_missing_reading_is_skipped(self):
        np.testing.assert_allclose(secom.moving_range([10, np.nan, 12, 11]), [np.nan, np.nan, 2, 1])
        self.assertEqual(secom.imr_limits([10, np.nan, 12, 11, 15]), secom.imr_limits([10, 12, 11, 15]))

    def test_constants(self):
        # Two normal readings: |a - b| has mean 2/sqrt(pi) and SD sqrt(2 - 4/pi) in units of sigma
        d2, d3 = 2 / math.sqrt(math.pi), math.sqrt(2 - 4 / math.pi)
        self.assertAlmostEqual(secom.D2, d2, delta=0.0005)
        self.assertAlmostEqual(secom.D4, 1 + 3 * d3 / d2, delta=0.001)


class Ranking(unittest.TestCase):
    def test_top_k_by_hand(self):
        score = [0.1, 0.9, 0.5, 0.9, 0.2]
        self.assertEqual(secom.top_k(score, 3).tolist(), [1, 3, 2])         # equal scores keep the time order
        self.assertEqual(secom.caught(score, [1, 0, 1, 1, 0], share=0.4), 1)    # inspect 2 products: 1 and 3
        self.assertEqual(secom.caught(score, [1, 0, 1, 1, 0], share=0.6), 2)

    def test_pr_auc_by_hand_and_against_sklearn(self):
        # order: fail, pass, fail -> precision 1/1 and 2/3
        self.assertAlmostEqual(secom.pr_auc([0.9, 0.5, 0.4], [1, 0, 1]), (1 + 2 / 3) / 2)
        rng = np.random.default_rng(1)
        score, fail = rng.random(300), rng.random(300) < 0.1
        self.assertAlmostEqual(secom.pr_auc(score, fail), average_precision_score(fail, score))

    def test_random_orders_catch_the_expected_number(self):
        fail = np.r_[np.ones(17), np.zeros(297)]
        chance = mo_hinh.random_orders(fail)
        self.assertAlmostEqual(chance[:, 1].mean(), 31 * 17 / 314, delta=0.04)
        self.assertAlmostEqual(np.mean(chance[:, 1] >= 4), 0.074, delta=0.01)   # hypergeometric distribution
        self.assertAlmostEqual(mo_hinh.p_value(5, chance[:, 1]), 0.018, delta=0.005)


class SensorTests(unittest.TestCase):
    def test_against_scipy(self):
        rng = np.random.default_rng(2)
        x, y = np.round(rng.normal(size=(120, 3)), 1), np.arange(120) % 6 == 0      # rounding makes ties
        x[::7, 1] = np.nan
        z, p = secom.rank_test(x, y)
        for i in range(3):
            seen = ~np.isnan(x[:, i])
            want = mannwhitneyu(x[seen & y, i], x[seen & ~y, i], use_continuity=False, method="asymptotic").pvalue
            self.assertAlmostEqual(p[i], want)

    def test_two_weeks_by_hand(self):
        # Week 0: values 1 2 3, the fail is 3. Rank 3 - middle 2 = 1, weight 1/4.   Variance 1/16 * 1*2/3 * 1.
        # Week 1: values 1 to 5, the fail is 2. Rank 2 - middle 3 = -1, weight 1/6. Variance 1/36 * 1*4/5 * 2.5.
        x, week = np.array([1, 2, 3, 1, 2, 3, 4, 5])[:, None], np.array([0, 0, 0, 1, 1, 1, 1, 1])
        z, _ = secom.rank_test(x, np.array([0, 0, 1, 0, 1, 0, 0, 0]), week)
        self.assertAlmostEqual(z[0], (1 / 4 - 1 / 6) / math.sqrt(1 / 24 + 1 / 18))

    def test_saved_one_sided_p_follows_the_train_direction(self):
        saved = json.loads((ROOT / "ket_qua" / "test.json").read_text(encoding="utf-8"))
        for row in saved["sensors"]:
            z = row["z_later"] * math.copysign(1, row["z_train"])        # positive: same direction as in train
            self.assertAlmostEqual(row["p_later"], math.erfc(z / math.sqrt(2)) / 2, delta=0.003)

    def test_time_trend_alone_is_not_a_finding_inside_weeks(self):
        # Both the sensor and the failure rate fall over 10 weeks, but inside a week they are unrelated.
        rng = np.random.default_rng(4)
        week = np.repeat(np.arange(10), 100)
        fail = rng.random(1000) < 0.25 - 0.024 * week
        x = (10 - week)[:, None] + rng.normal(size=(1000, 40))
        self.assertGreater(np.mean(secom.rank_test(x, fail)[1] < 0.001), 0.9)
        self.assertLess(np.mean(secom.rank_test(x, fail, week)[1] < 0.05), 0.2)

    def test_p_values_are_fair_when_nothing_is_there(self):
        rng = np.random.default_rng(5)
        week = np.repeat(np.arange(5), 60)
        _, p = secom.rank_test(rng.normal(size=(300, 3000)), rng.random(300) < 0.1, week)
        self.assertAlmostEqual(np.mean(p < 0.05), 0.05, delta=0.02)

    def test_benjamini_hochberg_by_hand(self):
        # 0.01*4/1, 0.02*4/2, 0.03*4/3, 0.9 -> 0.04 0.04 0.04 0.9
        np.testing.assert_allclose(secom.benjamini_hochberg([0.03, 0.9, 0.01, 0.02]), [0.04, 0.9, 0.04, 0.04])


class Control(unittest.TestCase):
    def test_planted_signal_is_found_and_shuffled_labels_are_not(self):
        rng = np.random.default_rng(6)
        fail = (np.arange(1200) % 12 == 0).astype(int)
        x = pd.DataFrame(rng.normal(size=(1200, 20)))
        x[0] += 2.0 * fail
        train, new = slice(0, 800), slice(800, 1200)
        chance = mo_hinh.random_orders(fail[new], 2000)[:, 0]
        for kind, setting in (("logistic", 0.01), ("forest", 20)):
            real = secom.pr_auc(mo_hinh.fit_and_score(kind, setting, x[train], fail[train], x[new]), fail[new])
            self.assertLess(mo_hinh.p_value(real, chance), 0.01)
            shuffled = [secom.pr_auc(mo_hinh.fit_and_score(kind, setting, x[train], rng.permutation(fail[train]), x[new]), fail[new])
                        for _ in range(10)]
            self.assertLess(np.mean(shuffled), np.percentile(chance, 90))


class ScoredOnce(unittest.TestCase):
    def test_existing_result_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            saved = Path(folder) / "test.json"
            saved.write_text(json.dumps({"kept": True}))
            with mock.patch.object(cham_test, "RESULT", saved), mock.patch.object(sys, "argv", ["cham_test.py"]), \
                    mock.patch.object(cham_test, "score_test", side_effect=AssertionError("must not score")), mock.patch("builtins.print"):
                self.assertEqual(cham_test.main(), 1)
            self.assertEqual(json.loads(saved.read_text()), {"kept": True})


if __name__ == "__main__":
    unittest.main()
