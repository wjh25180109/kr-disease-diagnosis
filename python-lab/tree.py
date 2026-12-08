"""决策树：ID3（信息增益）为主模型，附带 C4.5 增益率与 CART 基尼准则对照。

树按离散取值多路分裂；加入最大深度与最小叶样本数的预剪枝。预测遇到未知
或未出现过的取值时停在当前节点，回退到该节点的多数类别并记录。
"""

from collections import Counter, defaultdict
from math import log2


# ---------------------------------------------------------------- 不纯度
def entropy(rows):
    """信息熵 H = −Σ p·log₂p，衡量节点内标签的混杂程度。"""
    counts = Counter(row["label"] for row in rows)
    # 只遍历出现过的类别，避免 log₂0。
    return -sum(
        (count / len(rows)) * log2(count / len(rows)) for count in counts.values()
    )


def gini(rows):
    """基尼不纯度 G = 1 − Σ p²，纯节点为 0。"""
    counts = Counter(row["label"] for row in rows)
    return 1 - sum((count / len(rows)) ** 2 for count in counts.values())


def split_stats(rows, feature):
    """统计按某个特征分裂的全部指标，供三种准则共用。

    返回字典：信息增益 gain、分支固有信息 iv、增益率 gain_ratio、
    基尼下降 gini_gain，以及分裂后的分组 groups。
    """
    groups = defaultdict(list)
    for row in rows:
        groups[row["x"][feature]].append(row)
    groups = dict(groups)
    total = len(rows)

    weighted_entropy = sum(len(group) / total * entropy(group) for group in groups.values())
    gain = entropy(rows) - weighted_entropy

    # 增益率 = 信息增益 / 分支分布熵，用于抑制“按高基数特征把数据切碎”。
    iv = -sum((len(g) / total) * log2(len(g) / total) for g in groups.values() if g)
    gain_ratio = gain / iv if iv > 0 else 0.0

    weighted_gini = sum(len(group) / total * gini(group) for group in groups.values())
    gini_gain = gini(rows) - weighted_gini

    return {
        "gain": gain, "iv": iv, "gain_ratio": gain_ratio,
        "gini_gain": gini_gain, "groups": groups,
    }


def score_split(rows, feature):
    """教程接口：返回 (信息增益, 分组)。"""
    stats = split_stats(rows, feature)
    return stats["gain"], stats["groups"]


# ---------------------------------------------------------------- 建树
def build_tree(rows, features, max_depth=4, min_leaf=8, criterion="id3"):
    """递归建树。

    根节点深度为 0，max_depth=None 表示不设上限，min_leaf 是每个候选子集
    都必须满足的训练样本数门槛（预剪枝）。criterion 可取 "id3"（信息增益）、
    "c45"（增益率）或 "cart"（基尼下降，仍按多路分裂以便与主模型对比）。
    """
    if not rows or min_leaf < 1 or (max_depth is not None and max_depth < 0):
        raise ValueError("检查训练集、深度和最小叶样本数")
    if criterion not in {"id3", "c45", "cart"}:
        raise ValueError("criterion 只支持 id3 / c45 / cart")

    key = {"id3": "gain", "c45": "gain_ratio", "cart": "gini_gain"}[criterion]

    def grow(subset, available, depth):
        counts = Counter(row["label"] for row in subset)
        # 内部节点也保存多数类：遇到未知取值就回退到这里。同票时按疾病代码排序。
        label = min(counts, key=lambda name: (-counts[name], name))
        node = {"label": label, "counts": dict(counts), "n": len(subset)}

        if len(counts) == 1 or (max_depth is not None and depth >= max_depth):
            return node

        # 先算出所有候选的统计量，再按准则挑选。
        candidates = {feature: split_stats(subset, feature) for feature in available}
        if criterion == "c45":
            # C4.5 的做法：先用信息增益过滤掉低于平均增益的候选，再比增益率。
            average = sum(s["gain"] for s in candidates.values()) / len(candidates)
            eligible = {f: s for f, s in candidates.items() if s["gain"] >= average}
        else:
            eligible = candidates

        best_score, best = 1e-9, None
        for feature, stats in eligible.items():
            groups = stats["groups"]
            # 只接受真正划出两个以上子集、且每个子集都达到 min_leaf 的分裂。
            if len(groups) > 1 and min(map(len, groups.values())) >= min_leaf:
                if stats[key] > best_score:
                    best_score, best = stats[key], (feature, stats)
        if best is None:
            return node

        feature, stats = best
        remaining = [name for name in available if name != feature]
        node.update(
            feature=feature,
            gain=stats["gain"],
            gain_ratio=stats["gain_ratio"],
            gini_gain=stats["gini_gain"],
            score=best_score,
            criterion=criterion,
            children={
                value: grow(group, remaining, depth + 1)
                for value, group in stats["groups"].items()
            },
        )
        return node

    return grow(rows, list(features), 0)


# ---------------------------------------------------------------- 预测与规则
def predict(node, evidence):
    """从根走到叶，返回预测类别、走过的路径和节点类别分布。"""
    path = []
    while "children" in node:
        feature = node["feature"]
        value = evidence.get(feature)
        child = node["children"].get(value)
        # 缺失特征时 value 为 None，训练中没见过的取值也没有对应分支。
        path.append({"feature": feature, "value": value, "fallback": child is None})
        if child is None:
            break
        node = child
    return {
        "label": node["label"],
        "path": path,
        "counts": node["counts"],
        "n": node["n"],
        "confidence": node["counts"][node["label"]] / node["n"],
        "fallback": bool(path and path[-1]["fallback"]),
    }


def rules(node, conditions=()):
    """遍历全部叶节点，输出 IF–THEN 规则、覆盖样本数与叶内置信度。"""
    if "children" not in node:
        return [{
            "conditions": conditions,
            "label": node["label"],
            "n": node["n"],
            "confidence": node["counts"][node["label"]] / node["n"],
        }]
    return [
        rule
        for value, child in node["children"].items()
        for rule in rules(child, conditions + ((node["feature"], value),))
    ]


def tree_size(node):
    """统计节点数、叶数和深度（根到叶的边数）。"""
    if "children" not in node:
        return {"nodes": 1, "leaves": 1, "depth": 0}
    children = [tree_size(child) for child in node["children"].values()]
    return {
        "nodes": 1 + sum(child["nodes"] for child in children),
        "leaves": sum(child["leaves"] for child in children),
        "depth": 1 + max(child["depth"] for child in children),
    }


def split_ranking(rows, features, limit=16):
    """在给定节点上比较三种准则对候选特征的打分，用于报告中的准则对照。"""
    ranking = []
    for feature in features:
        stats = split_stats(rows, feature)
        if len(stats["groups"]) < 2:
            continue
        ranking.append({
            "feature": feature,
            "gain": stats["gain"],
            "gain_ratio": stats["gain_ratio"],
            "gini_gain": stats["gini_gain"],
            "branches": len(stats["groups"]),
        })
    ranking.sort(key=lambda item: -item["gain"])
    return ranking[:limit]
