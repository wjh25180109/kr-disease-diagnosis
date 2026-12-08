"""教程各小节的检查点。每段与教程中的 assert 对应，全部通过才算实现正确。

在项目根目录运行：python -B python-lab/check_steps.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bayes import estimate_network, infer                      # noqa: E402
from data import load_dataset                                   # noqa: E402
from tree import build_tree, entropy, predict, rules, tree_size  # noqa: E402


def step(title):
    print(f"\n=== {title} ===")


def main():
    step("读取病例")
    train, test, features, labels = load_dataset()
    assert (len(train), len(test), len(features), len(labels)) == (4000, 1000, 16, 5)
    print("训练 4000 / 测试 1000 / 证据 16 / 疾病 5")
    print("test-156:", test[156]["label"], test[156]["x"]["E_123"])

    step("建立贝叶斯网络")
    bn = estimate_network(train, features, labels)
    table = bn["E_123"]["cpt"]
    assert len(bn) == 17
    assert abs(table["pneu", 0] + table["pneu", 1] - 1) < 1e-12
    print("17 个节点，同一父值下 CPT 求和为 1")

    step("变量消元")
    posterior, z, trace = infer(bn, "Disease", {"E_201": 1, "E_123": 0})
    assert abs(sum(p for _, p in posterior) - 1) < 1e-12
    assert len(trace) == 14
    print("后验:", [(k, round(p, 4)) for k, p in posterior], "Z =", round(z, 6))

    step("训练 ID3")
    assert entropy([train[0]]) == 0
    tree = build_tree(train, [*features, "age", "sex"], max_depth=4, min_leaf=8)
    print("根节点:", tree["feature"], "信息增益 %.3f" % tree["gain"])
    assert tree["feature"] == "E_123"
    assert abs(tree["gain"] - 0.577) < 0.01

    step("预测与规则")
    assert sum(rule["n"] for rule in rules(tree)) == len(train)
    assert predict(tree, {})["fallback"]
    size = tree_size(tree)
    print("规模:", size)
    assert size == {"nodes": 17, "leaves": 9, "depth": 4}
    print("test-156 预测:", predict(tree, test[156]["x"])["label"])

    print("\n全部检查通过。")


if __name__ == "__main__":
    main()
