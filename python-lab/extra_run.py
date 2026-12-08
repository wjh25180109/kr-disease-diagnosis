"""高分扩展：在「与教程不同」的病例队列上重新做一遍知识推导。

队列来自完整 DDXPlus（官方 train.csv / test.csv），5 种疾病：肺结核、
支气管扩张症、HIV 初次感染、恰加斯病、鲭鱼中毒。它同时做三件事：

1. 同一套 bayes.py / tree.py 不改一行，直接迁移到新领域；
2. 对一条新病例给出贝叶斯后验 + 决策树路径，并逐步加入证据，展示后验
   如何被一条条证据推动（知识推导的可解释链条）；
3. 在留出集上对比两种模型，并找出两者判断不一致的病例做错误分析。

运行：

    python python-lab/extra_run.py --html results/extra_report.html
    python python-lab/extra_run.py --case 320 --hide E_187 --html results/extra_missing.html
"""

import argparse
import json
from pathlib import Path

from math import exp, log

from bayes import estimate_network, evidence_contributions, infer, log_posterior
from data import load_extra
from run import FACE, NOTICE, PAGE, bar_rows, evaluation_block, label_value, matrix_table, evaluate
from tree import build_tree, predict, rules, split_ranking, split_stats, tree_size

LABEL_BY_SIZE = 8


def progressive_accuracy(train, test, features, labels, network, tree, ks):
    """只问前 k 个最有信息量的证据时，两个模型的准确率。

    特征按训练集根节点的信息增益排序。这一步模拟真实问诊：问题越多，
    可用证据越多，看两种模型分别以多快的速度逼近自己的上限。
    """
    order = sorted(features, key=lambda name: -split_stats(train, name)["gain"])
    rows = []
    for k in ks:
        chosen = order[:k]
        bayes = evaluate(test, labels, lambda x: infer(
            network, "Disease", {name: x[name] for name in chosen})[0][0][0])
        decision = evaluate(test, labels, lambda x: predict(
            tree, {name: x[name] for name in chosen})["label"])
        rows.append({
            "k": k,
            "features": chosen,
            "bayes": bayes["accuracy"],
            "tree": decision["accuracy"],
        })
    return rows


def curve_svg(rows, width=760, height=280):
    """把准确率随问题数的变化画成一条内联 SVG 折线，不依赖任何绘图库。"""
    pad_l, pad_r, pad_t, pad_b = 52, 96, 18, 34
    plot_w, plot_h = width - pad_l - pad_r, height - pad_t - pad_b
    k_max = max(row["k"] for row in rows)
    y_min = min(min(row["bayes"], row["tree"]) for row in rows)
    y_min = max(0.0, min(y_min, 0.9) - 0.02)

    def px(k, v):
        x = pad_l + (k - 1) / max(k_max - 1, 1) * plot_w
        y = pad_t + (1 - (v - y_min) / (1 - y_min)) * plot_h
        return x, y

    grid = []
    for frac in (0, 0.25, 0.5, 0.75, 1.0):
        value = y_min + frac * (1 - y_min)
        y = pad_t + (1 - frac) * plot_h
        grid.append(
            f"<line x1='{pad_l}' y1='{y:.1f}' x2='{pad_l + plot_w}' y2='{y:.1f}' stroke='#e6ebf5'/>"
            f"<text x='{pad_l - 8}' y='{y + 4:.1f}' text-anchor='end' font-size='11' fill='#5d6b80'>"
            f"{value:.0%}</text>"
        )
    ticks = "".join(
        f"<text x='{px(row['k'], 0)[0]:.1f}' y='{height - 12}' text-anchor='middle' "
        f"font-size='11' fill='#5d6b80'>{row['k']}</text>"
        for row in rows
    )

    def line(key, color):
        points = " ".join(f"{px(row['k'], row[key])[0]:.1f},{px(row['k'], row[key])[1]:.1f}" for row in rows)
        dots = "".join(
            f"<circle cx='{px(row['k'], row[key])[0]:.1f}' cy='{px(row['k'], row[key])[1]:.1f}' r='3' fill='{color}'/>"
            for row in rows
        )
        return f"<polyline points='{points}' fill='none' stroke='{color}' stroke-width='2.4'/>{dots}"

    last_bayes = px(rows[-1]["k"], rows[-1]["bayes"])
    last_tree = px(rows[-1]["k"], rows[-1]["tree"])
    # 两条线在最后一帧可能几乎重合，标签要错开，否则文字会叠在一起。
    bayes_y, tree_y = last_bayes[1], last_tree[1]
    if abs(bayes_y - tree_y) < 15:
        bayes_y, tree_y = bayes_y - 8, tree_y + 8
    return f"""<svg viewBox="0 0 {width} {height}" width="100%" role="img">
<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>
{''.join(grid)}{ticks}
<text x="{pad_l + plot_w / 2:.0f}" y="{height - 1}" text-anchor="middle" font-size="11" fill="#5d6b80">已知证据条数 k</text>
{line('bayes', '#2f5bd7')}{line('tree', '#0e9f8a')}
<text x="{last_bayes[0] + 8:.0f}" y="{bayes_y + 4:.0f}" font-size="11" fill="#2f5bd7">贝叶斯 {rows[-1]['bayes']:.1%}</text>
<text x="{last_tree[0] + 8:.0f}" y="{tree_y + 4:.0f}" font-size="11" fill="#0e9f8a">决策树 {rows[-1]['tree']:.1%}</text>
</svg>"""


def incremental_derivation(network, evidence, features):
    """逐条加入证据，记录每一步的后验，用来看“知识”是怎样被症状推动的。

    顺序按“单独加入时对第一名的抬升”排列：先加入最能区分疾病的证据，
    再逐步加入信息量小的，可以清楚看到后验从均匀先验收敛到单一类别的过程。
    """
    binary = {k: v for k, v in evidence.items() if k in features}
    rows, totals = evidence_contributions(network, "Disease", binary)

    steps = []
    accumulated = {}
    for row in rows:
        accumulated[row["feature"]] = row["value"]
        logs = log_posterior(network, "Disease", dict(accumulated))
        ranked = sorted(logs, key=lambda d: -logs[d])
        top, second, last = ranked[0], ranked[1], ranked[-1]
        steps.append({
            "feature": row["feature"],
            "value": row["value"],
            "added": dict(accumulated),
            "top": top,
            "top_p": exp(logs[top]),
            # 两位候选之间的对数差距，比概率更适合看“领先程度”。
            "margin": (logs[top] - logs[second]) / log(2),
            "second_p": exp(logs[second]),
            "last_p": exp(logs[last]),
        })
    return steps, rows, totals


def tone(delta):
    """把 Δ 间隔翻译成颜色：拉开判据为“支持”，收窄为“反对”，几乎不动为“无关”。"""
    return "ok" if delta > 0.05 else ("warn" if delta < -0.05 else "mute")


def word(delta):
    return {"ok": "支持", "warn": "反对", "mute": "无关"}[tone(delta)]

def pct(p):
    """概率很小或很接近 1 时用不等式表示，避免表格里全是 0.00% / 100.00%。"""
    if p > 0.99995:
        return ">99.99%"
    if p < 0.00005:
        return "<0.01%"
    return f"{p:.2%}"


def render(result, features, labels):
    def name(key):
        return features.get(key, key)

    winner, totals = max(result["contribution_totals"].items(), key=lambda item: item[1])
    contribute_rows = "".join(
        f"<tr><td>{name(row['feature'])}</td><td>{label_value(row['value'])}</td>"
        f"<td class='num'>{row['likelihood']:.3f}</td>"
        f"<td class='num'>{row['marginal']:.3f}</td>"
        f"<td class='num'>{row['delta']:+.2f}</td>"
        f"<td class='num'>{row['margin']:.2f}</td>"
        f"<td><span class='tag {tone(row['delta'])}'>{word(row['delta'])}</span></td></tr>"
        for row in result["contributions"]
    )

    step_rows = "".join(
        f"<tr><td class='num'>{i + 1}</td>"
        f"<td>{name(step['feature'])} = {label_value(step['value'])}</td>"
        f"<td>{labels[step['top']]}</td><td class='num'>{pct(step['top_p'])}</td>"
        f"<td class='num'>{step['margin']:.2f} bit</td>"
        f"<td class='num'>{pct(step['second_p'])}</td>"
        f"<td class='num'>{pct(step['last_p'])}</td></tr>"
        for i, step in enumerate(result["steps"])
    )

    path = "".join(
        f"<li>{name(step['feature'])} = {label_value(step['value'])}"
        + ("<span class='fallback'>（无对应分支，回退当前节点多数类）</span>" if step["fallback"] else "")
        + "</li>"
        for step in result["prediction"]["path"]
    ) or "<li>根节点直接给出分类</li>"

    rule_list = "".join(
        f"<li>{' AND '.join(f'{name(k)} = {label_value(v)}' for k, v in rule['conditions']) or 'TRUE'}"
        f" → <b>{labels[rule['label']]}</b>"
        f"<span class='note'>（覆盖 {rule['n']} 条，置信度 {rule['confidence']:.1%}）</span></li>"
        for rule in result["rules"]
    )
    evidence = "、".join(f"{name(k)} = {label_value(v)}" for k, v in result["evidence"].items())
    trace = json.dumps({k: round(v, 6) for k, v in result["log_posterior"].items()},
                       ensure_ascii=False, indent=1)

    conflict = ""
    if result.get("conflict"):
        conflict = (
            "<section class='card'><h2>两模型不一致的地方</h2>"
            f"<p>贝叶斯网络给出 <b>{labels[result['posterior'][0][0]]}</b>"
            f"（{result['posterior'][0][1]:.1%}），决策树给出 "
            f"<b>{labels[result['prediction']['label']]}</b>。</p>"
            "<p class='note'>决策树只沿着一条路径判断，遇到训练中样本很少的分支时，"
            "叶内多数类很容易被少数病例主导；贝叶斯网络则把 25 条证据的似然都乘进来，"
            "证据越多越稳。这也解释了为什么同一份数据上树更依赖剪枝强度。</p></section>"
        )

    body = f"""
<h1>扩展队列 · 疾病诊断与知识推导</h1>
<p class="sub">{NOTICE}</p>
<section class="card">
  <h2>换一组疾病，同一套代码</h2>
  <p>教程用 5 种上呼吸道疾病。这里从完整 DDXPlus 的官方划分中另取 5 种临床差别更大的疾病，
  并重新挑选 25 个二元证据，验证 bayes.py / tree.py 不需要任何改动就能迁移。</p>
  <div class="meta">
    <span class="tag">病例 {result['case']}</span>
    <span class="tag ok">真实诊断 {labels[result['gold']]}</span>
    <span class="tag">观测证据 {len(result['evidence'])} 项</span>
    <span class="tag">队列 2000 训练 / 500 测试</span>
  </div>
  <p class="note">证据 · {evidence or '无（全部未知）'}</p>
</section>
<section class="card">
  <h2>贝叶斯后验</h2>
  {bar_rows(result['posterior'], labels)}
  <p class="note">Z = P(证据) = {result['normalizer']:.4g}。</p>
  <h3>证据贡献分解（以「{labels[winner]}」为目标）</h3>
  <p class="note">概率很快饱和到 100%，所以用「第一名相对第二名的对数间隔」衡量判据有多硬：
  第 i 行的 Δ 间隔是这条证据把间隔拉开（正）或收窄（负）了多少比特。</p>
  <table><thead><tr><th>证据</th><th>取值</th><th class="num">P(v | 类别)</th>
  <th class="num">边际 P(v)</th><th class="num">Δ 间隔</th>
  <th class="num">累计间隔</th><th>方向</th></tr></thead><tbody>{contribute_rows}</tbody></table>
</section>
<section class="card">
  <h2>逐条加入证据：后验是怎么被推着走的</h2>
  <p class="note">从“什么都不知道”（五类各 20%）开始，按贡献从大到小逐条加入证据，
  观察第一名概率与领先优势的变化。这就是贝叶斯网络把先验变成后验的过程。</p>
  <table><thead><tr><th class="num">步</th><th>新加入的证据</th><th>当前第一名</th>
  <th class="num">第一名概率</th><th class="num">领先第二名</th><th class="num">第二名</th><th class="num">最后一名</th>
  </tr></thead><tbody>{step_rows}</tbody></table>
</section>
<section class="card">
  <h2>决策树判定路径</h2>
  <ol class="path">{path}</ol>
  <p>预测 · <b>{labels[result['prediction']['label']]}</b>，
  叶内置信度 {result['prediction']['confidence']:.1%}，
  节点样本 {result['prediction']['n']} 条。</p>
  <details><summary>展开 IF–THEN 规则</summary><ul>{rule_list}</ul></details>
</section>
{conflict}
<section class="card"><h2>留出集评估（500 例）</h2>
{evaluation_block(result['evaluation'], labels, result.get('ranking'))}</section>
<section class="card"><h2>问得越多，判断越准</h2>
<p class="note">按训练集信息增益从大到小依次只给前 k 个证据，两个模型在 500 例测试集上的准确率。</p>
{curve_svg(result['curve'])}
</section>
<section class="card"><h2>推理记录</h2>
<p class="note">本报告的后验与逐条贡献都在对数域直接计算（log-sum-exp），不经过因子消元，
因此这里记录的是最终的对数后验，方便复现。</p>
<pre>{trace}</pre></section>
"""
    return PAGE.format(title="扩展队列 · 疾病诊断与知识推导", face=FACE, body=body, notice=NOTICE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, help="测试集行号；省略时自动挑一个两模型不一致的病例")
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--min-leaf", type=int, default=8)
    parser.add_argument("--criterion", default="id3", choices=["id3", "c45", "cart"])
    parser.add_argument("--hide", nargs="+", default=[], metavar="FEATURE")
    parser.add_argument("--html", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    train, test, binary, labels = load_extra()
    all_features = dict(binary, age="年龄段", sex="性别")

    network = estimate_network(train, binary, labels)
    tree = build_tree(train, all_features, args.depth, args.min_leaf, args.criterion)
    baseline = build_tree(train, all_features, max_depth=None, min_leaf=1)

    def bayes_predict(x):
        return infer(network, "Disease", {k: x[k] for k in binary if k in x})

    # 没有指定行号时，找一个“贝叶斯对、决策树错”的病例，便于做错误分析。
    index = args.case
    conflict = False
    if index is None:
        for i, row in enumerate(test):
            if bayes_predict(row["x"])[0][0][0] != predict(tree, row["x"])["label"]:
                index = i
                conflict = True
                break
        index = 0 if index is None else index

    case = test[index]
    evidence = {k: v for k, v in case["x"].items() if k not in args.hide}
    posterior, normalizer, trace = bayes_predict(evidence)
    steps, contributions, totals = incremental_derivation(network, evidence, binary)

    result = {
        "case": case["id"],
        "gold": case["label"],
        "evidence": evidence,
        "posterior": posterior,
        "normalizer": normalizer,
        "log_posterior": log_posterior(network, "Disease", {k: v for k, v in evidence.items() if k in network}),
        "elimination": trace,
        "steps": steps,
        "contributions": contributions,
        "contribution_totals": totals,
        "prediction": predict(tree, evidence),
        "rules": rules(tree),
        "conflict": conflict or (
            posterior[0][0] != predict(tree, evidence)["label"]
        ),
        "evaluation": {
            "贝叶斯网络（变量消元）": evaluate(test, labels, lambda x: bayes_predict(x)[0][0][0]),
            f"决策树（{args.criterion.upper()}，预剪枝）": dict(
                evaluate(test, labels, lambda x: predict(tree, x)["label"]),
                size_info=tree_size(tree),
            ),
            "决策树（无预剪枝对照）": dict(
                evaluate(test, labels, lambda x: predict(baseline, x)["label"]),
                size_info=tree_size(baseline),
            ),
        },
    }
    ranking = [
        dict(item, name=all_features[item["feature"]])
        for item in split_ranking(train, all_features, limit=10)
    ]
    ranking[0]["note"] = "同一节点上三种准则的尺度不同，只能在同一列内比较；增益率会惩罚分支过多的特征。"
    result["ranking"] = ranking
    result["curve"] = progressive_accuracy(
        train, test, binary, labels, network, tree,
        [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 25],
    )

    if args.html:
        args.html.parent.mkdir(parents=True, exist_ok=True)
        args.html.write_text(render(result, all_features, labels), encoding="utf-8")
    if args.json:
        args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "病例": case["id"],
        "真实诊断": labels[case["label"]],
        "贝叶斯 Top-1": f"{labels[posterior[0][0]]} ({posterior[0][1]:.2%})",
        "决策树": labels[result["prediction"]["label"]],
        "树规模": tree_size(tree),
        "测试集准确率": {k: f"{v['accuracy']:.2%}" for k, v in result["evaluation"].items()},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
