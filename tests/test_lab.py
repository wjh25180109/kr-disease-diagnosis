"""单元测试：用独立的暴力枚举做 oracle，校验变量消元、ID3 与数据解码。

运行：python -m unittest discover -s tests -v
"""

import itertools
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python-lab"))

from bayes import estimate_network, infer, evidence_contributions, log_posterior  # noqa: E402
from data import load_dataset, load_extra                            # noqa: E402
from run import evaluate                                             # noqa: E402
from tree import (build_tree, entropy, gini, predict, rules,         # noqa: E402
                  split_stats, tree_size)

TRAIN, TEST, FEATURES, LABELS = load_dataset()


def brute_force_posterior(network, evidence):
    """不看消元代码的 oracle：直接展开联合分布再求和。"""
    query = "Disease"
    names = list(network)
    hidden = [key for key in names if key != query and key not in evidence]
    totals = Counter()
    for d in network[query]["domain"]:
        score = network[query]["cpt"][(d,)]
        for feature in network:
            if feature == query or feature in evidence:
                continue
            # 对隐藏变量求和：把两种取值的似然加起来。
            low = network[feature]["cpt"][(d, 0)]
            high = network[feature]["cpt"][(d, 1)]
            score *= low + high
        for feature, value in evidence.items():
            if feature != query:
                score *= network[feature]["cpt"][(d, value)]
        totals[d] += score
    z = sum(totals.values())
    return {d: totals[d] / z for d in totals}, len(hidden)


class TestData(unittest.TestCase):
    def test_shapes(self):
        self.assertEqual((len(TRAIN), len(TEST), len(FEATURES), len(LABELS)), (4000, 1000, 16, 5))

    def test_decoded_row(self):
        row = TRAIN[0]
        self.assertEqual(row["id"], "train-0")
        self.assertEqual(row["label"], "urti")
        self.assertEqual(row["x"]["E_201"], 1)
        self.assertIn(row["x"]["age"], {"未成年", "18–39", "40–64", "65+"})

    def test_mask_matches_raw(self):
        # 第一行原始掩码 20495 = 0b101000000001111，低位三个症状为 1。
        keys = list(FEATURES)
        mask = sum(TRAIN[0]["x"][key] << i for i, key in enumerate(keys))
        self.assertEqual(mask, 20495)

    def test_extra_cohort(self):
        train, test, features, labels = load_extra()
        self.assertEqual((len(train), len(test), len(features), len(labels)), (2000, 500, 25, 5))
        self.assertEqual(set(labels.values()), {"肺结核", "支气管扩张症", "HIV 初次感染", "恰加斯病", "鲭鱼中毒"})
        self.assertEqual(len({row["label"] for row in train}), 5)


class TestBayes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.network = estimate_network(TRAIN, FEATURES, LABELS)

    def test_structure(self):
        self.assertEqual(len(self.network), 17)
        for feature in FEATURES:
            cpt = self.network[feature]["cpt"]
            for label in LABELS:
                self.assertAlmostEqual(cpt[label, 0] + cpt[label, 1], 1.0, places=12)

    def test_prior_sums_to_one(self):
        total = sum(self.network["Disease"]["cpt"][(d,)] for d in LABELS)
        self.assertAlmostEqual(total, 1.0, places=12)

    def test_elimination_matches_enumeration(self):
        cases = [
            {"E_201": 1, "E_123": 0},
            {"E_201": 1, "E_97": 1, "E_66": 0, "E_94": 1},
            {"E_181": 0, "E_77": 1, "E_144": 1, "E_161": 0, "E_88": 1, "E_79": 1},
        ]
        for evidence in cases:
            posterior, _, trace = infer(self.network, "Disease", evidence)
            oracle, hidden = brute_force_posterior(self.network, evidence)
            self.assertEqual(len(trace), hidden)
            for label, probability in posterior:
                self.assertAlmostEqual(probability, oracle[label], places=9)

    def test_order_does_not_change_answer(self):
        evidence = {"E_201": 1, "E_123": 0, "E_88": 1}
        base, _, _ = infer(self.network, "Disease", evidence)
        shuffled, _, _ = infer(self.network, "Disease", evidence, order=list(reversed(
            [k for k in self.network if k not in evidence and k != "Disease"])))
        for (label_a, pa), (label_b, pb) in zip(base, shuffled):
            self.assertEqual(label_a, label_b)
            self.assertAlmostEqual(pa, pb, places=9)

    def test_illegal_input(self):
        with self.assertRaises(ValueError):
            infer(self.network, "Disease", {"E_201": 2})
        with self.assertRaises(ValueError):
            infer(self.network, "Disease", {"E_201": 1}, order=["Disease"])

    def test_contributions_telescope(self):
        evidence = {"E_201": 1, "E_97": 1, "E_123": 0}
        posterior, _, _ = infer(self.network, "Disease", evidence)
        rows, totals = evidence_contributions(self.network, "Disease", evidence)
        winner = posterior[0][0]
        self.assertEqual(len(rows), len(evidence))
        # 逐条 Δ 间隔相加 = 最终间隔 − 先验间隔（望远镜求和），最后一行就是最终间隔。
        logs = log_posterior(self.network, "Disease", evidence)
        others = max(value for key, value in logs.items() if key != winner)
        final_margin = (logs[winner] - others) / __import__("math").log(2)
        prior = log_posterior(self.network, "Disease", {})
        prior_margin = (prior[winner] - max(v for k, v in prior.items() if k != winner))
        prior_margin /= __import__("math").log(2)
        self.assertAlmostEqual(sum(row["delta"] for row in rows), final_margin - prior_margin, places=9)
        self.assertAlmostEqual(rows[-1]["margin"], final_margin, places=9)
        # 总抬升仍是参考类别的对数后验相对先验的变化。
        self.assertAlmostEqual(
            totals[winner], __import__("math").log2(posterior[0][1] / (1 / 5)), places=9)


class TestTree(unittest.TestCase):
    def test_entropy_and_gini(self):
        rows = [{"label": "a"}] * 2 + [{"label": "b"}] * 2
        self.assertAlmostEqual(entropy(rows), 1.0, places=12)
        self.assertAlmostEqual(gini(rows), 0.5, places=12)
        self.assertEqual(entropy(rows[:2]), 0.0)

    def test_information_gain_hand_calc(self):
        # 教程的手算表：A/B 各 20/80，按“咳嗽”分成 24 与 76 两组。
        rows = ([{"label": "a", "x": {"咳嗽": 1}}] * 16
                + [{"label": "b", "x": {"咳嗽": 1}}] * 8
                + [{"label": "a", "x": {"咳嗽": 0}}] * 4
                + [{"label": "b", "x": {"咳嗽": 0}}] * 72)
        self.assertAlmostEqual(entropy(rows), 0.7219, places=3)
        gain, groups = split_stats(rows, "咳嗽")["gain"], split_stats(rows, "咳嗽")["groups"]
        self.assertAlmostEqual(gain, 0.275, places=3)
        self.assertEqual((len(groups[1]), len(groups[0])), (24, 76))

    def test_root_split_and_size(self):
        tree = build_tree(TRAIN, [*FEATURES, "age", "sex"], max_depth=4, min_leaf=8)
        self.assertEqual(tree["feature"], "E_123")
        self.assertEqual(tree_size(tree), {"nodes": 17, "leaves": 9, "depth": 4})

    def test_rules_cover_training_set(self):
        tree = build_tree(TRAIN, [*FEATURES, "age", "sex"], max_depth=4, min_leaf=8)
        self.assertEqual(sum(rule["n"] for rule in rules(tree)), len(TRAIN))
        for rule in rules(tree):
            self.assertTrue(0 < rule["confidence"] <= 1)

    def test_min_leaf_respected(self):
        tree = build_tree(TRAIN, [*FEATURES, "age", "sex"], max_depth=6, min_leaf=30)
        for rule in rules(tree):
            self.assertGreaterEqual(rule["n"], 30)

    def test_fallback_on_unknown_value(self):
        tree = build_tree(TRAIN, [*FEATURES, "age", "sex"], max_depth=4, min_leaf=8)
        result = predict(tree, {})
        self.assertTrue(result["fallback"])
        self.assertEqual(result["path"][-1]["value"], None)

    def test_gain_ratio_differs_from_gain(self):
        id3 = build_tree(TRAIN, [*FEATURES, "age", "sex"], 4, 8, "id3")
        c45 = build_tree(TRAIN, [*FEATURES, "age", "sex"], 4, 8, "c45")
        self.assertNotEqual(tree_size(id3), tree_size(c45))


class TestEvaluation(unittest.TestCase):
    def test_matrix_consistency(self):
        network = estimate_network(TRAIN, FEATURES, LABELS)

        def classify(x):
            return infer(network, "Disease", {k: x[k] for k in FEATURES})[0][0][0]

        metrics = evaluate(TEST, LABELS, classify)
        self.assertEqual(sum(sum(row) for row in metrics["matrix"]), len(TEST))
        self.assertGreater(metrics["accuracy"], 0.95)
        self.assertLessEqual(metrics["accuracy"], 1.0)
        self.assertAlmostEqual(
            sum(metrics["matrix"][i][i] for i in range(5)) / len(TEST),
            metrics["accuracy"], places=12,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
