"""参数与准则的实验：先用训练集内部划出的验证集调参，再在留出测试集上报告。

产出 results/experiments.json 与一张 Markdown 表，用于实验报告的参数敏感性一节。

运行：python python-lab/experiments.py
"""

import json
import random
from pathlib import Path

from bayes import estimate_network, infer
from data import load_dataset
from run import evaluate
from tree import build_tree, predict, tree_size

OUT = Path(__file__).resolve().parents[1] / "results" / "experiments.json"
DEPTHS = [2, 3, 4, 5, 6, None]
MIN_LEAVES = [1, 4, 8, 16, 30]
CRITERIA = ["id3", "c45", "cart"]


def split_train(rows, size=800, seed=7):
    """从训练集里再划一份验证集，调参只看它，测试集留到最后。"""
    shuffled = rows[:]
    random.Random(seed).shuffle(shuffled)
    return shuffled[size:], shuffled[:size]


def main():
    train, test, binary, labels = load_dataset()
    features = dict(binary, age="年龄段", sex="性别")
    fit, valid = split_train(train)

    network = estimate_network(fit, binary, labels)
    bayes_valid = evaluate(
        valid, labels,
        lambda x: infer(network, "Disease", {k: x[k] for k in binary})[0][0][0],
    )
    network_full = estimate_network(train, binary, labels)
    bayes_test = evaluate(
        test, labels,
        lambda x: infer(network_full, "Disease", {k: x[k] for k in binary})[0][0][0],
    )

    grid = []
    for depth in DEPTHS:
        for min_leaf in MIN_LEAVES:
            tree = build_tree(fit, features, max_depth=depth, min_leaf=min_leaf)
            grid.append({
                "depth": depth,
                "min_leaf": min_leaf,
                "valid": evaluate(valid, labels, lambda x: predict(tree, x)["label"])["accuracy"],
                "size": tree_size(tree),
            })

    # 只看验证集准确率最高的几组，再拿它们的参数去测试集上复核。
    best = sorted(grid, key=lambda row: -row["valid"])[:5]
    for row in best:
        tree = build_tree(train, features, max_depth=row["depth"], min_leaf=row["min_leaf"])
        metrics = evaluate(test, labels, lambda x: predict(tree, x)["label"])
        row["test"] = metrics["accuracy"]
        row["test_size"] = tree_size(tree)

    criteria = []
    for criterion in CRITERIA:
        tree = build_tree(train, features, max_depth=4, min_leaf=8, criterion=criterion)
        metrics = evaluate(test, labels, lambda x: predict(tree, x)["label"])
        criteria.append({
            "criterion": criterion,
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "size": tree_size(tree),
            "root": features.get(tree.get("feature"), tree.get("feature")),
            "root_score": tree.get("score"),
        })

    result = {
        "validation": {"bayes": bayes_valid["accuracy"]},
        "test": {"bayes": bayes_test["accuracy"]},
        "grid": grid,
        "best": best,
        "criteria": criteria,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print("验证集上贝叶斯准确率：%.2f%%，测试集：%.2f%%" % (
        bayes_valid["accuracy"] * 100, bayes_test["accuracy"] * 100))
    print("\n深度 / 最小叶样本数 → 验证集准确率")
    head = "| 深度 | " + " | ".join(f"叶≥{m}" for m in MIN_LEAVES) + " |"
    print(head)
    print("|" + "---|" * (len(MIN_LEAVES) + 1))
    for depth in DEPTHS:
        cells = [row for row in grid if row["depth"] == depth]
        print(f"| {depth if depth is not None else '不限'} | "
              + " | ".join(f"{row['valid']:.2%}" for row in cells) + " |")

    print("\n验证集前 5 组配置在测试集上的表现")
    print("| 深度 | 最小叶 | 验证集 | 测试集 | 节点/叶 |")
    print("|---|---|---|---|---|")
    for row in best:
        size = row["test_size"]
        print(f"| {row['depth'] if row['depth'] is not None else '不限'} | {row['min_leaf']} "
              f"| {row['valid']:.2%} | {row['test']:.2%} | {size['nodes']}/{size['leaves']} |")

    print("\n三种分裂准则（深度 4，叶≥8）")
    print("| 准则 | 根节点 | 根节点得分 | 节点/叶 | 测试准确率 | 宏平均 F1 |")
    print("|---|---|---|---|---|---|")
    for row in criteria:
        size = row["size"]
        print(f"| {row['criterion'].upper()} | {row['root']} | {row['root_score']:.4f} "
              f"| {size['nodes']}/{size['leaves']} | {row['accuracy']:.2%} | {row['macro_f1']:.2%} |")

    print(f"\n结果已写入 {OUT}")


if __name__ == "__main__":
    main()
