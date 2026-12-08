"""贝叶斯网络：从训练计数估计条件概率表，再用变量消元算后验。

模型结构（与教程一致）：一个五值疾病类别节点 Disease 指向 16 个二值观测，
给定疾病后各观测条件独立，因此它是一棵朴素贝叶斯结构。图上的箭头表示
概率分解方向，不表示医学因果。
"""

from collections import Counter, defaultdict
from functools import reduce
from math import exp, log, log2


# ---------------------------------------------------------------- 参数估计
def estimate_network(rows, features, labels, alpha=1.0):
    """只用训练集估计每个节点的条件概率表（CPT）。

    采用拉普拉斯平滑：P(证据=1 | 疾病) = (阳性数 + α) / (该类样本数 + 2α)。
    平滑保证训练中一次都没出现的症状不会让整条联合概率归零。
    """
    if not rows or not alpha > 0:
        raise ValueError("需要非空训练集和正的平滑系数")

    totals = Counter(row["label"] for row in rows)
    positive = Counter(
        (row["label"], feature)
        for row in rows
        for feature in features
        if row["x"][feature] == 1
    )

    # Disease 没有父节点，CPT 的键只包含疾病本身。
    prior = {
        (label,): (totals[label] + alpha) / (len(rows) + alpha * len(labels))
        for label in labels
    }
    network = {"Disease": {"parents": (), "domain": tuple(labels), "cpt": prior}}

    for feature in features:
        cpt = {}
        for label in labels:
            p = (positive[label, feature] + alpha) / (totals[label] + 2 * alpha)
            # 键的顺序等于变量顺序：先父节点赋值，再当前节点赋值。
            cpt[label, 1] = p
            cpt[label, 0] = 1 - p
        network[feature] = {"parents": ("Disease",), "domain": (0, 1), "cpt": cpt}
    return network


# ---------------------------------------------------------------- 因子运算
# 一个因子写成 (scope, table)：scope 是列名顺序，table 的键是按同一顺序
# 排列的取值元组，值是权重（未归一化的概率）。
def restrict(scope, table, evidence):
    """固定证据列，只保留与证据一致的行。"""
    fixed = [(i, evidence[key]) for i, key in enumerate(scope) if key in evidence]
    remaining = [i for i, key in enumerate(scope) if key not in evidence]
    return tuple(scope[i] for i in remaining), {
        tuple(values[i] for i in remaining): p
        for values, p in table.items()
        if all(values[i] == value for i, value in fixed)
    }


def multiply(left, right):
    """把共享变量取值相同的行连起来，权重相乘。"""
    scope_a, table_a = left
    scope_b, table_b = right
    common = [(i, scope_b.index(key)) for i, key in enumerate(scope_a) if key in scope_b]
    extra = [i for i, key in enumerate(scope_b) if key not in scope_a]
    scope = scope_a + tuple(scope_b[i] for i in extra)
    table = {}
    for a, pa in table_a.items():
        for b, pb in table_b.items():
            if all(a[i] == b[j] for i, j in common):
                table[a + tuple(b[i] for i in extra)] = pa * pb
    return scope, table


def sum_out(factor, variable):
    """对该变量求和：把去掉这一列后取值相同的行权重相加。"""
    scope, table = factor
    index = scope.index(variable)
    result = defaultdict(float)
    for values, p in table.items():
        result[values[:index] + values[index + 1:]] += p
    return scope[:index] + scope[index + 1:], dict(result)


# ---------------------------------------------------------------- 后验推理
def infer(network, query, evidence, order=None):
    """变量消元求 P(query | evidence)。

    evidence 只放已经观测到的变量，想表达“不知道”就把键省略。
    返回 (按概率降序的后验列表, 归一化分母 Z, 消元记录)。
    """
    if query not in network or query in evidence:
        raise ValueError("查询变量必须存在且未被观测")
    for key, value in evidence.items():
        if key not in network or value not in network[key]["domain"]:
            raise ValueError(f"非法证据：{key}={value}")

    hidden = [key for key in network if key != query and key not in evidence]
    order = hidden if order is None else list(order)
    if len(order) != len(hidden) or set(order) != set(hidden):
        raise ValueError("消元顺序须恰好包含全部隐藏变量")

    factors = [
        restrict(node["parents"] + (key,), node["cpt"], evidence)
        for key, node in network.items()
    ]

    trace = []
    for variable in order:
        # 只合并包含当前变量的因子，其余因子留到后面，避免先展开整张联合表。
        bucket = [factor for factor in factors if variable in factor[0]]
        product = reduce(multiply, bucket)
        scope, table = sum_out(product, variable)
        trace.append({
            "variable": variable,
            "input_scopes": [factor[0] for factor in bucket],
            "product_rows": len(product[1]),
            "result_scope": scope,
            "result": [{"values": values, "weight": p} for values, p in table.items()],
        })
        factors = [factor for factor in factors if variable not in factor[0]]
        factors.append((scope, table))

    _, final = reduce(multiply, factors)
    normalizer = sum(final.values())
    if normalizer <= 0:
        raise ValueError("证据联合概率为零，后验无定义")
    posterior = [
        (value, final.get((value,), 0.0) / normalizer) for value in network[query]["domain"]
    ]
    return sorted(posterior, key=lambda item: -item[1]), normalizer, trace


# ------------------------------------------------------- 知识推导：证据贡献
def logsumexp(values):
    """log(Σ eˣ)，先减去最大值再取指数，避免上溢/下溢。"""
    values = list(values)
    peak = max(values)
    return peak + log(sum(exp(value - peak) for value in values))


def log_posterior(network, query, evidence):
    """对数域的后验。

    证据多时 P(d|e) 会接近 1，直接在概率域相减会因浮点饱和变成 0。
    这里返回 log P(d|e)，接下来的差值才有意义。
    """
    domain = network[query]["domain"]
    logs = {}
    for d in domain:
        total = log(network[query]["cpt"][(d,)])
        for key, value in evidence.items():
            p = network[key]["cpt"][(d, value)]
            total += log(p) if p > 0 else float("-inf")
        logs[d] = total
    normalizer = logsumexp(logs.values())
    return {d: logs[d] - normalizer for d in domain}


def evidence_contributions(network, query, evidence):
    """把判断拆给每一条证据：逐条加入时，参考类别相对第二名的对数间隔变化。

    直接看 log₂ P(d*|e) 会失真：证据一多，后验在浮点里就饱和成 1，之后的
    差异全是 0。改用“第一名领先第二名多少”的对数间隔

        margin(e) = log₂ P(d*|e) − log₂ P(d₂|e)

    它不会饱和，第 i 条证据的贡献定义为

        Δᵢ = margin(e₁…eᵢ) − margin(e₁…eᵢ₋₁)

    Σ Δᵢ 就是全部证据把判据拉开的总比特数。返回 (逐条记录, 各类别的总抬升)。
    """
    domain = network[query]["domain"]
    prior = log_posterior(network, query, {})
    final = log_posterior(network, query, evidence)
    reference = max(final, key=final.get)

    # 先按单条证据能把间隔拉开多大排序，效果强的排在前面，报告里读起来更顺。
    # 排序判据与累计时用的是同一个量（间隔），网页版 app.js 照此实现，两边数字能对上。
    base = _margin(prior, reference) / log(2)
    ranked = []
    for key, value in evidence.items():
        single = log_posterior(network, query, {key: value})
        ranked.append((abs(_margin(single, reference) / log(2) - base), key, value))
    ranked.sort(key=lambda item: -item[0])

    rows = []
    accumulated = {}
    previous = base
    for _, key, value in ranked:
        accumulated[key] = value
        current = log_posterior(network, query, dict(accumulated))
        marginal = sum(network[query]["cpt"][(d,)] * network[key]["cpt"][(d, value)] for d in domain)
        gap = _margin(current, reference) / log(2)
        rows.append({
            "feature": key,
            "value": value,
            "likelihood": network[key]["cpt"][(reference, value)],
            "marginal": marginal,
            # 概率本身很快饱和到 100%，用“第一名相对第二名的对数间隔”才有区分度：
            # delta 是这条证据把间隔推开了多少比特，margin 是推完之后的累计间隔。
            "delta": gap - previous,
            "margin": gap,
            "log_posterior": current[reference],
            "posterior": exp(current[reference]),
        })
        previous = gap

    totals = {d: (final[d] - prior[d]) / log(2) for d in domain}
    return rows, totals


def _margin(logs, reference):
    """参考类别领先第二名多少（对数域），用于衡量判据有多“硬”。"""
    others = [value for key, value in logs.items() if key != reference]
    if not others:
        return 0.0
    return logs[reference] - max(others)


def log_likelihood_table(network, query, evidence, label, limit=None):
    """列出某个类别下每条证据的条件概率，供报告里展示推理链条。"""
    table = []
    for key, value in evidence.items():
        p = network[key]["cpt"][(label, value)]
        table.append({"feature": key, "value": value, "p": p, "weight": log2(p) if p else None})
    table.sort(key=lambda item: item["p"])
    return table[:limit] if limit else table
