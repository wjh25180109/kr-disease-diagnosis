"""课程案例：训练贝叶斯网络与决策树，对一条病例做推理，并可生成 HTML 报告。

用法示例（在项目根目录运行）：

    python python-lab/run.py --case 156 --html results/report.html
    python python-lab/run.py --case 156 --hide E_123 --html results/missing.html
    python python-lab/run.py --evaluate --html results/evaluation.html
"""

import argparse
import json
from collections import Counter
from html import escape
from pathlib import Path

from bayes import estimate_network, evidence_contributions, infer
from data import load_dataset
from tree import build_tree, predict, rules, split_ranking, tree_size

NOTICE = "仅用于教学，不构成医疗建议或临床决策依据。"
FACE = "system-ui, -apple-system, 'Segoe UI', 'Microsoft YaHei', sans-serif"


# ---------------------------------------------------------------- 评估
def evaluate(rows, labels, classifier):
    """统计混淆矩阵、准确率与各类别的精确率 / 召回率 / F1。

    分类器只收到 x，真实标签留在评估函数内用于统计 (真实类, 预测类)。
    """
    pairs = Counter((row["label"], classifier(row["x"])) for row in rows)
    matrix = [[pairs[actual, predicted] for predicted in labels] for actual in labels]
    correct = sum(matrix[i][i] for i in range(len(labels)))

    per_class = {}
    for i, key in enumerate(labels):
        true_positive = matrix[i][i]
        predicted_total = sum(matrix[r][i] for r in range(len(labels)))
        actual_total = sum(matrix[i])
        precision = true_positive / predicted_total if predicted_total else 0.0
        recall = true_positive / actual_total if actual_total else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[key] = {
            "precision": precision, "recall": recall, "f1": f1,
            "support": actual_total, "predicted": predicted_total,
        }
    macro_f1 = sum(item["f1"] for item in per_class.values()) / len(labels)
    return {
        "accuracy": correct / len(rows),
        "matrix": matrix,
        "per_class": per_class,
        "macro_f1": macro_f1,
        "size": len(rows),
    }


# ---------------------------------------------------------------- HTML 片段
def label_value(value):
    return {1: "是", 0: "否", None: "不知道"}.get(value, str(value))


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>
:root{{--ink:#16202e;--muted:#5d6b80;--line:#dde3ee;--bg:#f4f6fb;--card:#ffffff;
--accent:#2f5bd7;--accent2:#0e9f8a;--warn:#b4451f;}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.75 {face}}}
.wrap{{max-width:1000px;margin:0 auto;padding:34px 20px 64px}}
h1{{font-size:26px;margin:0 0 6px;letter-spacing:.2px}}
h2{{font-size:18px;margin:0 0 14px;padding-bottom:8px;border-bottom:1px solid var(--line)}}
h3{{font-size:15px;margin:18px 0 8px}}
.sub{{color:var(--muted);margin:0 0 22px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:20px 22px;margin:16px 0;
box-shadow:0 1px 2px rgba(22,32,46,.04)}}
.meta{{display:flex;flex-wrap:wrap;gap:10px;margin:0 0 4px}}
.tag{{background:#eef2fd;color:#27408f;border-radius:999px;padding:3px 12px;font-size:13px}}
.tag.ok{{background:#e8f7f3;color:#0b6b5c}}
.tag.warn{{background:#fdeee8;color:#9a3a17}}
.tag.mute{{background:#eef0f4;color:#5d6b80}}
.note{{color:var(--muted);font-size:13px}}
.bar{{display:grid;grid-template-columns:130px 1fr 62px;align-items:center;gap:10px;margin:7px 0}}
.bar .track{{display:block;background:#eef1f8;border-radius:7px;height:22px;overflow:hidden}}
.bar .fill{{display:block;height:100%;border-radius:7px;background:linear-gradient(90deg,#4a74e0,#2f5bd7)}}
.bar.top .fill{{background:linear-gradient(90deg,#12b39b,#0b8e7c)}}
.bar .val{{text-align:right;font-variant-numeric:tabular-nums;color:var(--muted)}}
.bar .name{{font-size:14px}}
table{{border-collapse:collapse;width:100%;font-size:13.5px}}
th,td{{border:1px solid var(--line);padding:6px 9px;text-align:left}}
th{{background:#f7f9fe;font-weight:600}}
td.num,th.num{{text-align:right;font-variant-numeric:tabular-nums}}
.matrix td{{text-align:center;font-variant-numeric:tabular-nums}}
ol.path{{margin:6px 0 0;padding-left:22px}}
ol.path li{{margin:3px 0}}
details{{margin-top:12px}}
summary{{cursor:pointer;color:var(--accent);font-size:13.5px}}
pre{{background:#0f1724;color:#dbe4f3;border-radius:10px;padding:14px;overflow:auto;max-height:22rem;font-size:12.5px}}
.grid{{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(210px,1fr))}}
.metric{{border:1px solid var(--line);border-radius:12px;padding:12px 14px}}
.metric b{{display:block;font-size:22px;font-variant-numeric:tabular-nums}}
.fallback{{color:var(--warn)}}
footer{{color:var(--muted);font-size:12.5px;margin-top:26px;border-top:1px solid var(--line);padding-top:14px}}
</style>
<div class="wrap">{body}
<footer>{notice} · 数据来源 DDXPlus（Tchango et al., NeurIPS 2022 D&amp;B）。</footer>
</div></html>"""


def pct(p):
    """概率极小时用不等式，避免整列都是 0.00% / 100.00%。"""
    if p > 0.99995:
        return ">99.99%"
    if p < 0.00005:
        return "<0.01%"
    return f"{p:.2%}"


def bar_rows(posterior, labels):
    top = posterior[0][0]
    out = []
    for key, probability in posterior:
        cls = "bar top" if key == top else "bar"
        out.append(
            f'<div class="{cls}"><span class="name">{escape(labels[key])}</span>'
            f'<span class="track"><span class="fill" style="width:{max(probability * 100, 0.6):.2f}%"></span></span>'
            f'<span class="val">{pct(probability)}</span></div>'
        )
    return "".join(out)


def contribution_table(rows, totals, labels, feature_name):
    """证据贡献表：按加入顺序展示每条证据把“判据间隔”拉开了多少比特。"""
    winner = max(totals, key=totals.get)
    head = (
        "<tr><th>证据</th><th class='num'>P(v | 类别)</th><th class='num'>边际 P(v)</th>"
        f"<th class='num'>Δ 间隔</th><th class='num'>累计间隔</th><th>方向</th></tr>"
    )
    body = []
    for row in rows:
        tone = "ok" if row["delta"] > 0.05 else ("warn" if row["delta"] < -0.05 else "mute")
        word = {"ok": "支持", "warn": "反对", "mute": "无关"}[tone]
        body.append(
            f"<tr><td>{feature_name(row['feature'])} = {escape(label_value(row['value']))}</td>"
            f"<td class='num'>{row['likelihood']:.4f}</td>"
            f"<td class='num'>{row['marginal']:.4f}</td>"
            f"<td class='num'>{row['delta']:+.2f}</td>"
            f"<td class='num'>{row['margin']:.2f}</td>"
            f"<td><span class='tag {tone}'>{word}</span></td></tr>"
        )
    return winner, f"<table><thead>{head}</thead><tbody>{''.join(body)}</tbody></table>"


def matrix_table(matrix, labels):
    head = "".join(f"<th class='num'>{escape(name)}</th>" for name in labels.values())
    body = "".join(
        f"<tr><th>{escape(labels[key])}</th>"
        + "".join(
            f"<td style='background:rgba(47,91,215,{0.06 + 0.7 * value / max(max(row), 1):.2f})'>{value}</td>"
            for value in row
        )
        + "</tr>"
        for key, row in zip(labels, matrix)
    )
    return (
        f"<table class='matrix'><thead><tr><th>真实 \\ 预测</th>{head}</tr></thead>"
        f"<tbody>{body}</tbody></table>"
    )


def evaluation_block(evaluation, labels, ranking=None):
    cards = []
    for name, metrics in evaluation.items():
        size = metrics.get("size_info")
        detail = (
            f"{size['nodes']} 节点 / {size['leaves']} 叶 / 深度 {size['depth']}"
            if size else "17 节点星形结构"
        )
        cards.append(
            f"<div class='metric'><span class='note'>{escape(name)}</span>"
            f"<b>{metrics['accuracy']:.2%}</b>"
            f"<span class='note'>宏平均 F1 {metrics['macro_f1']:.2%}<br>{detail}</span></div>"
        )
    blocks = [f"<div class='grid'>{''.join(cards)}</div>"]

    for name, metrics in evaluation.items():
        rows = "".join(
            f"<tr><th>{escape(labels[key])}</th>"
            f"<td class='num'>{item['precision']:.2%}</td>"
            f"<td class='num'>{item['recall']:.2%}</td>"
            f"<td class='num'>{item['f1']:.2%}</td>"
            f"<td class='num'>{item['support']}</td></tr>"
            for key, item in metrics["per_class"].items()
        )
        blocks.append(
            f"<h3>{escape(name)} · 混淆矩阵（{metrics['size']} 例）</h3>"
            f"{matrix_table(metrics['matrix'], labels)}"
            f"<h3>{escape(name)} · 分类别指标</h3>"
            f"<table><thead><tr><th>类别</th><th class='num'>精确率</th>"
            f"<th class='num'>召回率</th><th class='num'>F1</th><th class='num'>样本数</th>"
            f"</tr></thead><tbody>{rows}</tbody></table>"
        )

    if ranking:
        body = "".join(
            f"<tr><td>{escape(item['name'])}</td><td class='num'>{item['gain']:.3f}</td>"
            f"<td class='num'>{item['gain_ratio']:.3f}</td>"
            f"<td class='num'>{item['gini_gain']:.3f}</td>"
            f"<td class='num'>{item['branches']}</td></tr>"
            for item in ranking
        )
        blocks.append(
            "<h3>三种分裂准则在根节点的打分</h3>"
            f"<p class='note'>{escape(ranking[0]['note'])}</p>"
            "<table><thead><tr><th>候选特征</th><th class='num'>信息增益 (bit)</th>"
            "<th class='num'>增益率</th><th class='num'>基尼下降</th>"
            f"<th class='num'>分支数</th></tr></thead><tbody>{body}</tbody></table>"
        )
    return "".join(blocks)


# ---------------------------------------------------------------- 报告主函数
def render_report(result, features, labels):
    def feature_name(key):
        return escape(features.get(key, key))

    winner, contributions = contribution_table(
        result["contributions"], result["contribution_totals"], labels, feature_name
    )

    path = "".join(
        f"<li>{feature_name(step['feature'])} = {escape(label_value(step['value']))}"
        + (
            "<span class='fallback'>（无对应分支，回退到当前节点多数类别）</span>"
            if step["fallback"] else ""
        )
        + "</li>"
        for step in result["prediction"]["path"]
    ) or "<li>根节点直接给出分类</li>"

    prediction = result["prediction"]
    distribution = "、".join(
        f"{escape(labels[key])} {count} 条" for key, count in prediction["counts"].items()
    )
    rule_list = "".join(
        f"<li>{' AND '.join(feature_name(k) + ' = ' + escape(label_value(v)) for k, v in rule['conditions']) or 'TRUE'}"
        f" → <b>{escape(labels[rule['label']])}</b>"
        f"<span class='note'>（覆盖 {rule['n']} 条，叶内置信度 {rule['confidence']:.1%}）</span></li>"
        for rule in result["rules"]
    )
    evidence = "、".join(
        f"{feature_name(key)} = {escape(label_value(value))}" for key, value in result["evidence"].items()
    )
    trace = escape(json.dumps(result["elimination"], ensure_ascii=False, indent=1))
    evaluation = (
        f"<section class='card'><h2>留出集评估</h2>{evaluation_block(result['evaluation'], labels, result.get('ranking'))}</section>"
        if "evaluation" in result else
        "<section class='card'><h2>留出集评估</h2>"
        "<p class='note'>运行时加上 --evaluate，即可生成 1000 例测试集的准确率与混淆矩阵。</p></section>"
    )

    body = f"""
<h1>知识表达与推理 · 疾病诊断报告</h1>
<p class="sub">{NOTICE}</p>
<section class="card">
  <h2>病例输入</h2>
  <div class="meta">
    <span class="tag">病例 {escape(result['case'])}</span>
    <span class="tag ok">真实标签 {escape(labels[result['gold']])}</span>
    <span class="tag">观测到 {len(result['evidence'])} 项证据</span>
    <span class="tag">树 {result['settings']['depth']} 层 / 叶 ≥ {result['settings']['min_leaf']} / {escape(result['settings']['criterion'])}</span>
  </div>
  <p class="note">证据 · {evidence or '无（全部未知）'}</p>
</section>
<section class="card">
  <h2>贝叶斯网络后验分布</h2>
  {bar_rows(result['posterior'], labels)}
  <p class="note">归一化分母 Z = P(证据) = {result['normalizer']:.6g}；后验由变量消元精确计算。
  观测到的证据越多，后验越集中于单一类别——这是条件独立假设带来的过度自信，
  应把结果当成排序而不是精确概率。</p>
  <h3>证据逐条贡献（知识推导）</h3>
  <p class="note">后验概率很快饱和到 100%，单看概率看不出哪条证据真正起了作用。这里改用
  「第一名领先第二名多少」的对数间隔：第 i 行的 Δ 间隔是加入这条证据后间隔被拉开（正）
  还是收窄（负）了多少比特，累计列是当时的总间隔。间隔越硬，模型越“敢”下这个结论。</p>
  {contributions}
  <details><summary>展开变量消元的每一步（输入范围、相乘行数、求和结果）</summary><pre>{trace}</pre></details>
</section>
<section class="card">
  <h2>决策树判定路径</h2>
  <ol class="path">{path}</ol>
  <p>预测 · <b>{escape(labels[prediction['label']])}</b>；停在节点 {prediction['n']} 条样本，
  类别分布 {distribution}，叶内置信度 {prediction['confidence']:.1%}。</p>
  <details><summary>展开全部 IF–THEN 规则</summary><ul>{rule_list}</ul></details>
</section>
{evaluation}
"""
    return PAGE.format(title="知识表达与推理 · 疾病诊断报告", face=FACE, body=body, notice=NOTICE)


# ---------------------------------------------------------------- 入口
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, default=156, help="测试集本地行号")
    parser.add_argument("--depth", type=int, default=4, help="树的最大深度")
    parser.add_argument("--min-leaf", type=int, default=8, help="最小叶样本数")
    parser.add_argument("--criterion", default="id3", choices=["id3", "c45", "cart"],
                        help="分裂准则")
    parser.add_argument("--hide", nargs="+", default=[], metavar="FEATURE",
                        help="把指定特征设为未观测，例如 E_123")
    parser.add_argument("--evaluate", action="store_true", help="在 1000 例留出集上评估")
    parser.add_argument("--html", type=Path, help="输出可离线打开的 HTML 报告")
    parser.add_argument("--json", type=Path, help="把完整结果写成 JSON")
    args = parser.parse_args()

    train, test, binary_features, labels = load_dataset()
    all_features = dict(binary_features, age="年龄段", sex="性别")
    if not 0 <= args.case < len(test):
        parser.error(f"病例行号须为 0–{len(test) - 1}")
    unknown = set(args.hide) - all_features.keys()
    if unknown:
        parser.error("未知特征：" + "、".join(sorted(unknown)))

    # 只用 train 估计 CPT 与建树；age、sex 只进入决策树。
    network = estimate_network(train, binary_features, labels)
    tree = build_tree(train, all_features, args.depth, args.min_leaf, args.criterion)

    case = test[args.case]
    evidence = {key: value for key, value in case["x"].items() if key not in args.hide}

    def bayes_predict(x):
        binary_evidence = {key: x[key] for key in binary_features if key in x}
        return infer(network, "Disease", binary_evidence)

    posterior, normalizer, trace = bayes_predict(evidence)
    contributions, totals = evidence_contributions(
        network, "Disease", {k: v for k, v in evidence.items() if k in binary_features}
    )

    result = {
        "notice": NOTICE,
        "case": case["id"],
        "gold": case["label"],
        "evidence": evidence,
        "settings": {"depth": args.depth, "min_leaf": args.min_leaf, "criterion": args.criterion},
        "posterior": posterior,
        "normalizer": normalizer,
        "elimination": trace,
        "contributions": contributions,
        "contribution_totals": totals,
        "prediction": predict(tree, evidence),
        "tree_size": tree_size(tree),
        "rules": rules(tree),
    }

    if args.evaluate:
        baseline = build_tree(train, all_features, max_depth=None, min_leaf=1)
        result["evaluation"] = {
            "贝叶斯网络（变量消元）": evaluate(test, labels, lambda x: bayes_predict(x)[0][0][0]),
            f"决策树（{args.criterion.upper()}，预剪枝）": dict(
                evaluate(test, labels, lambda x: predict(tree, x)["label"]),
                size_info=tree_size(tree),
            ),
            "决策树（无预剪枝对照）": dict(
                evaluate(test, labels, lambda x: predict(baseline, x)["label"]),
                size_info=tree_size(baseline),
            ),
        }
        ranking = [
            dict(item, name=all_features[item["feature"]])
            for item in split_ranking(train, all_features, limit=10)
        ]
        ranking[0]["note"] = ("同一节点上三种准则的打分尺度不同，只能在同一列内比较大小；"
                              "信息增益偏好取值多的特征，增益率对其做了惩罚。")
        result["ranking"] = ranking

    if args.html:
        args.html.parent.mkdir(parents=True, exist_ok=True)
        args.html.write_text(render_report(result, all_features, labels), encoding="utf-8")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "病例": case["id"],
        "真实标签": labels[case["label"]],
        "贝叶斯 Top-1": f"{labels[posterior[0][0]]} ({posterior[0][1]:.2%})",
        "决策树预测": labels[result["prediction"]["label"]],
        "树规模": result["tree_size"],
        "Z": round(normalizer, 6),
    }
    if args.evaluate:
        summary["测试集准确率"] = {
            name: f"{metrics['accuracy']:.2%}" for name, metrics in result["evaluation"].items()
        }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
