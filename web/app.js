/* 疾病诊断系统：贝叶斯网络（变量消元 / 条件独立分解） + ID3 决策树。
   全部在浏览器端运行：加载 data/*.js 里的两个子集，现场估计 CPT、建树、评估。 */

(function () {
  "use strict";

  // ------------------------------------------------------------ 数据加载
  function ageGroup(age) {
    if (age < 18) return "未成年";
    if (age < 40) return "18–39";
    if (age < 65) return "40–64";
    return "65+";
  }

  function decode(raw) {
    const features = raw.features.map((f) => f.k);
    const names = {};
    raw.features.forEach((f) => { names[f.k] = f.n; });
    const types = {};
    raw.features.forEach((f) => { types[f.k] = f.type || "symptom"; });
    const labels = raw.diseases.map((d) => d.k);
    const labelNames = {};
    raw.diseases.forEach((d) => { labelNames[d.k] = d.n; });

    const rows = (split) => raw[split].map(([age, sex, index, mask], i) => {
      const x = {};
      features.forEach((k, bit) => { x[k] = (mask >> bit) & 1; });
      x.age = ageGroup(age);
      x.sex = sex ? "男" : "女";
      return { id: split + "-" + i, x: x, label: labels[index] };
    });

    return { features, names, types, labels, labelNames, train: rows("train"), test: rows("test") };
  }

  // ------------------------------------------------------------ 贝叶斯网络
  // 结构与教程一致：Disease -> 16/25 个二值观测，给定疾病后条件独立。
  function estimateNetwork(train, features, labels, alpha) {
    alpha = alpha === undefined ? 1.0 : alpha;
    const totals = {}, positive = {};
    labels.forEach((d) => { totals[d] = 0; });
    train.forEach((row) => {
      totals[row.label] += 1;
      features.forEach((k) => {
        if (row.x[k] === 1) {
          const key = row.label + "|" + k;
          positive[key] = (positive[key] || 0) + 1;
        }
      });
    });

    const prior = {};
    labels.forEach((d) => {
      prior[d] = (totals[d] + alpha) / (train.length + alpha * labels.length);
    });
    const cpt = {};
    features.forEach((k) => {
      cpt[k] = {};
      labels.forEach((d) => {
        const p = ((positive[d + "|" + k] || 0) + alpha) / (totals[d] + 2 * alpha);
        cpt[k][d + "|1"] = p;
        cpt[k][d + "|0"] = 1 - p;
      });
    });
    return { prior, cpt, features, labels };
  }

  // 后验 = 先验 × 各证据似然，再归一化。这一步等价于对隐藏症状变量做变量消元：
  // 每个未观测症状的两种取值被求和后都等于 1，因此直接从式子里消失。
  function infer(network, evidence) {
    const scores = {};
    let total = 0;
    network.labels.forEach((d) => {
      let score = network.prior[d];
      network.features.forEach((k) => {
        if (evidence[k] === 0 || evidence[k] === 1) score *= network.cpt[k][d + "|" + evidence[k]];
      });
      scores[d] = score;
      total += score;
    });
    return network.labels
      .map((d) => [d, total > 0 ? scores[d] / total : 0])
      .sort((a, b) => b[1] - a[1]);
  }

  // 概率接近 0 或 1 时用不等式，避免整列都是 0.00% / 100.00%。
  function pctText(p) {
    if (p > 0.99995) return ">99.99%";
    if (p < 0.00005) return "<0.01%";
    return (p * 100).toFixed(2) + "%";
  }

  // 单条证据的似然权重：log2[P(v|类别) / P(v)]。
  // 正数说明这个症状在该病里比平均更常见，负数相反。这是朴素贝叶斯里最朴素、
  // 也最好解释的一种“知识”，与 python-lab 报告里的 P(v|类别) / 边际 P(v) 两列一致。
  function contributions(network, evidence, label) {
    const out = [];
    network.features.forEach((k) => {
      const v = evidence[k];
      if (v !== 0 && v !== 1) return;
      let marginal = 0;
      network.labels.forEach((d) => { marginal += network.prior[d] * network.cpt[k][d + "|" + v]; });
      const p = network.cpt[k][label + "|" + v];
      out.push({ feature: k, value: v, weight: Math.log2(p / marginal), marginal, p });
    });
    return out.sort((a, b) => b.weight - a.weight);
  }

  // ------------------------------------------------------------ 决策树 ID3
  function entropy(rows) {
    const counts = {};
    rows.forEach((row) => { counts[row.label] = (counts[row.label] || 0) + 1; });
    return Object.values(counts).reduce((sum, c) => {
      const p = c / rows.length;
      return sum - p * Math.log2(p);
    }, 0);
  }

  function splitStats(rows, feature) {
    const groups = {};
    rows.forEach((row) => {
      const v = row.x[feature];
      (groups[v] = groups[v] || []).push(row);
    });
    const keys = Object.keys(groups);
    const base = entropy(rows);
    let weighted = 0;
    keys.forEach((v) => { weighted += (groups[v].length / rows.length) * entropy(groups[v]); });
    return { gain: base - weighted, groups, keys };
  }

  function buildTree(rows, features, maxDepth, minLeaf) {
    function grow(subset, available, depth) {
      const counts = {};
      subset.forEach((row) => { counts[row.label] = (counts[row.label] || 0) + 1; });
      const label = Object.keys(counts).sort((a, b) => (counts[b] - counts[a]) || a.localeCompare(b))[0];
      const node = { label, counts, n: subset.length };
      if (Object.keys(counts).length === 1 || depth >= maxDepth) return node;

      let bestGain = 1e-9, best = null;
      available.forEach((feature) => {
        const stats = splitStats(subset, feature);
        if (stats.keys.length < 2) return;
        const minSize = Math.min.apply(null, stats.keys.map((v) => stats.groups[v].length));
        if (minSize < minLeaf) return;
        if (stats.gain > bestGain) { bestGain = stats.gain; best = { feature, stats }; }
      });
      if (!best) return node;

      const remaining = available.filter((f) => f !== best.feature);
      node.feature = best.feature;
      node.gain = bestGain;
      node.children = {};
      best.stats.keys.forEach((v) => {
        node.children[v] = grow(best.stats.groups[v], remaining, depth + 1);
      });
      return node;
    }
    return grow(rows, features.slice(), 0);
  }

  function predict(node, evidence) {
    const path = [];
    while (node.children) {
      const feature = node.feature;
      const value = evidence[feature];
      const child = node.children[value];
      path.push({ feature, value: value === undefined ? null : value, fallback: !child });
      if (!child) break;
      node = child;
    }
    return {
      label: node.label, path, n: node.n,
      confidence: node.counts[node.label] / node.n,
      fallback: path.length > 0 && path[path.length - 1].fallback,
    };
  }

  function rules(node, conditions) {
    conditions = conditions || [];
    if (!node.children) {
      return [{ conditions, label: node.label, n: node.n, confidence: node.counts[node.label] / node.n }];
    }
    let out = [];
    Object.keys(node.children).forEach((v) => {
      const value = v === "undefined" ? null : (isNaN(Number(v)) ? v : Number(v));
      out = out.concat(rules(node.children[v], conditions.concat([[node.feature, value]])));
    });
    return out;
  }

  function evaluate(rows, labels, classify) {
    const matrix = labels.map(() => labels.map(() => 0));
    rows.forEach((row) => {
      const predicted = classify(row.x);
      matrix[labels.indexOf(row.label)][labels.indexOf(predicted)] += 1;
    });
    let correct = 0;
    labels.forEach((_, i) => { correct += matrix[i][i]; });
    return { accuracy: correct / rows.length, matrix };
  }

  // ------------------------------------------------------------ 状态与渲染
  const cohorts = [];
  if (window.DDXPLUS) {
    cohorts.push({ key: "course", name: "课程子集 · 上呼吸道 5 病", raw: window.DDXPLUS, depth: 4, minLeaf: 8 });
  }
  if (window.DDXPLUS_EXTRA) {
    cohorts.push({ key: "extra", name: "扩展队列 · 5 病（完整 DDXPlus）", raw: window.DDXPLUS_EXTRA, depth: 4, minLeaf: 8 });
  }

  const state = { cohort: null, data: null, network: null, tree: null, evidence: {}, age: "", sex: "", gold: null, acc: null };

  const $ = (id) => document.getElementById(id);
  const el = (tag, cls, text) => {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const valueText = (v) => (v === 1 ? "是" : v === 0 ? "否" : "不知道");

  function loadCohort(key) {
    const cohort = cohorts.find((c) => c.key === key) || cohorts[0];
    state.cohort = cohort;
    state.data = decode(cohort.raw);
    state.network = estimateNetwork(state.data.train, state.data.features, state.data.labels);
    state.tree = buildTree(state.data.train, state.data.features.concat(["age", "sex"]), cohort.depth, cohort.minLeaf);

    const binary = (x) => {
      const out = {};
      state.data.features.forEach((k) => { if (k in x) out[k] = x[k]; });
      return out;
    };
    state.acc = {
      bayes: evaluate(state.data.test, state.data.labels, (x) => infer(state.network, binary(x))[0][0]),
      tree: evaluate(state.data.test, state.data.labels, (x) => predict(state.tree, x).label),
    };
    $("cohort-hint").textContent =
      state.data.train.length + " 训练 / " + state.data.test.length + " 测试 · " + state.data.labels.length + " 类";
    buildEvidenceList();
    clearEvidence();
    renderAccuracy();
    renderRules();
    document.querySelectorAll(".tab").forEach((tab) => {
      tab.classList.toggle("active", tab.dataset.key === key);
    });
  }

  function buildEvidenceList() {
    const host = $("evidence");
    host.innerHTML = "";
    const groups = { symptom: "症状与体征", risk: "风险因素" };
    Object.keys(groups).forEach((type) => {
      const keys = state.data.features.filter((k) => state.data.types[k] === type);
      if (!keys.length) return;
      const box = el("div", "evidence-group");
      box.appendChild(el("h3", null, groups[type]));
      keys.forEach((k) => {
        const row = el("div", "evidence-row");
        const name = el("span", "name", state.data.names[k]);
        name.appendChild(el("small", null, k));
        row.appendChild(name);

        const seg = el("div", "seg");
        [[1, "是"], [0, "否"], [null, "不知道"]].forEach(([v, text]) => {
          const btn = el("button", null, text);
          btn.dataset.v = String(v);
          btn.setAttribute("aria-pressed", "false");
          btn.addEventListener("click", () => {
            if (v === null) delete state.evidence[k];
            else state.evidence[k] = v;
            seg.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", "false"));
            btn.setAttribute("aria-pressed", "true");
            render();
          });
          seg.appendChild(btn);
        });
        row.appendChild(seg);
        box.appendChild(row);
      });
      host.appendChild(box);
    });
  }

  function syncEvidenceButtons() {
    document.querySelectorAll("#evidence .evidence-row").forEach((row) => {
      const key = row.querySelector("small").textContent;
      const value = key in state.evidence ? state.evidence[key] : null;
      row.querySelectorAll("button").forEach((btn) => {
        btn.setAttribute("aria-pressed", String(btn.dataset.v === String(value)));
      });
    });
  }

  function clearEvidence() {
    state.evidence = {};
    state.age = "";
    state.sex = "";
    state.gold = null;
    $("sel-age").value = "";
    $("sel-sex").value = "";
    $("gold").textContent = "";
    $("gold").className = "chip";
    syncEvidenceButtons();
    render();
  }

  function loadCase(index) {
    const row = state.data.test[index];
    if (!row) return;
    state.evidence = {};
    state.data.features.forEach((k) => { state.evidence[k] = row.x[k]; });
    state.age = row.x.age;
    state.sex = row.x.sex;
    state.gold = row.label;
    $("sel-age").value = row.x.age;
    $("sel-sex").value = row.x.sex;
    $("gold").textContent = "数据集标注：" + state.data.labelNames[row.label];
    $("gold").className = "chip ok";
    syncEvidenceButtons();
    render();
  }

  function evidenceForModel() {
    const evidence = {};
    Object.keys(state.evidence).forEach((k) => { evidence[k] = state.evidence[k]; });
    if (state.age) evidence.age = state.age;
    if (state.sex) evidence.sex = state.sex;
    return evidence;
  }

  function render() {
    const evidence = evidenceForModel();
    const posterior = infer(state.network, evidence);
    const prediction = predict(state.tree, evidence);

    // 两个结果卡片
    $("bayes-label").textContent = state.data.labelNames[posterior[0][0]];
    $("bayes-sub").textContent = "置信度 " + pctText(posterior[0][1]) + " · 第二名 "
      + state.data.labelNames[posterior[1][0]] + " " + pctText(posterior[1][1]);
    $("tree-label").textContent = state.data.labelNames[prediction.label];
    $("tree-sub").textContent = "叶节点 " + prediction.n + " 条样本 · 叶内置信度 "
      + (prediction.confidence * 100).toFixed(1) + "%" + (prediction.fallback ? " · 发生回退" : "");

    // 后验条形
    const bars = $("bars");
    bars.innerHTML = "";
    posterior.forEach(([label, p]) => {
      const row = el("div", "bar" + (label === posterior[0][0] ? " top" : ""));
      row.appendChild(el("span", "name", state.data.labelNames[label]));
      const track = el("span", "track");
      const fill = el("span", "fill");
      fill.style.width = Math.max(p * 100, p > 0 ? 0.8 : 0) + "%";
      track.appendChild(fill);
      row.appendChild(track);
      row.appendChild(el("span", "val", pctText(p)));
      bars.appendChild(row);
    });

    // 贡献芯片：对第一名影响最大的四条证据
    const contrib = $("contrib");
    contrib.innerHTML = "";
    contributions(state.network, evidence, posterior[0][0]).slice(0, 4).forEach((item) => {
      const text = state.data.names[item.feature] + "=" + valueText(item.value)
        + " " + (item.weight >= 0 ? "+" : "") + item.weight.toFixed(2) + " bit";
      const chip = el("span", "chip " + (item.weight >= 0 ? "ok" : "warn"), text);
      chip.title = "P(症状|疾病) " + (item.p * 100).toFixed(1) + "% / 平均 "
        + (item.marginal * 100).toFixed(1) + "%";
      contrib.appendChild(chip);
    });

    // 判定路径
    const path = $("path");
    path.innerHTML = "";
    if (!prediction.path.length) {
      path.appendChild(el("li", null, "根节点直接给出分类"));
    }
    prediction.path.forEach((step) => {
      const li = el("li", null, (state.data.names[step.feature] || step.feature) + " = " + valueText(step.value));
      if (step.fallback) li.appendChild(el("span", "fallback", "（无对应分支，回退到当前节点多数类）"));
      path.appendChild(li);
    });
  }

  function renderRules() {
    const list = $("rules");
    list.innerHTML = "";
    rules(state.tree).forEach((rule) => {
      const text = rule.conditions
        .map(([k, v]) => (state.data.names[k] || k) + " = " + valueText(v))
        .join(" AND ") || "TRUE";
      list.appendChild(el("li", null, text + " → " + state.data.labelNames[rule.label]
        + "（覆盖 " + rule.n + " 条，" + (rule.confidence * 100).toFixed(0) + "%）"));
    });
  }

  function renderAccuracy() {
    const acc = $("acc");
    acc.innerHTML = "";
    [["贝叶斯网络", state.acc.bayes.accuracy], ["决策树（深度 4，叶≥8）", state.acc.tree.accuracy]].forEach(([name, value]) => {
      const box = el("div");
      box.appendChild(el("span", null, name + " "));
      const strong = el("b", null, (value * 100).toFixed(2) + "%");
      box.appendChild(strong);
      acc.appendChild(box);
    });

    const host = $("matrix");
    host.innerHTML = "";
    const table = el("table");
    const head = el("tr");
    head.appendChild(el("th", null, "真实 \\ 预测"));
    state.data.labels.forEach((l) => head.appendChild(el("th", "num", state.data.labelNames[l])));
    table.appendChild(head);
    state.data.labels.forEach((actual, i) => {
      const tr = el("tr");
      tr.appendChild(el("th", null, state.data.labelNames[actual]));
      state.data.labels.forEach((_, j) => {
        tr.appendChild(el("td", "num" + (i === j ? " hit" : ""), String(state.acc.bayes.matrix[i][j])));
      });
      table.appendChild(tr);
    });
    host.appendChild(table);
  }

  // ------------------------------------------------------------ 交互绑定
  const tabs = $("tabs");
  cohorts.forEach((cohort) => {
    const tab = el("button", "tab", cohort.name);
    tab.dataset.key = cohort.key;
    tab.addEventListener("click", () => loadCohort(cohort.key));
    tabs.appendChild(tab);
  });

  $("btn-random").addEventListener("click", () => {
    const index = Math.floor(Math.random() * state.data.test.length);
    $("case-index").value = index;
    loadCase(index);
  });
  $("btn-load").addEventListener("click", () => {
    const index = Number($("case-index").value || 0);
    loadCase(index);
  });
  $("btn-clear").addEventListener("click", clearEvidence);
  $("sel-age").addEventListener("change", (e) => { state.age = e.target.value; render(); });
  $("sel-sex").addEventListener("change", (e) => { state.sex = e.target.value; render(); });

  // 支持用 ?cohort=extra&case=147 直接打开某个病例，方便截图与复现。
  const params = new URLSearchParams(location.search);
  const startKey = params.get("cohort") || (cohorts.length ? cohorts[0].key : null);
  loadCohort(startKey);
  if (params.has("case")) {
    const index = Math.max(0, Math.min(Number(params.get("case")), state.data.test.length - 1));
    $("case-index").value = index;
    loadCase(index);
  }
  // ?only=E_201=1,E_66=0 只保留这几条证据，其余设为不知道，用来演示“问诊进行到一半”。
  if (params.has("only")) {
    const kept = params.get("only").split(",").filter(Boolean);
    state.evidence = {};
    kept.forEach((pair) => {
      const [key, value] = pair.split("=");
      state.evidence[key] = value === "0" ? 0 : 1;
    });
    state.gold = null;
    $("gold").textContent = "";
    $("gold").className = "chip";
    syncEvidenceButtons();
    render();
  }
})();
