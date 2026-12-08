# 知识表达与推理 · 疾病诊断系统

> 25180109 王景灏 · 人工智能导论 第 4 章 知识表达与推理 · 2026 年 12 月

人工智能导论 第 4 章（知识表达与推理）课程实验。跟着教程从零实现一个**贝叶斯网络 + 决策树**的疾病诊断系统，
在 DDXPlus 数据集上做知识推导，并额外迁移到 5 种与教程完全不同的疾病，验证同一套代码的通用性。

- 纯 Python 标准库实现，无第三方依赖；网页端是纯静态页面，双击即可打开。
- 贝叶斯网络用**变量消元**精确算后验，决策树完整实现 ID3 / C4.5 增益率 / CART 基尼三种准则。
- 所有结论都可复现：命令行一条命令生成 HTML 报告，网页端把模型搬到浏览器里实时重算。

## 一、项目结构

```
.
├── data/
│   ├── ddxplus.js             # 课程子集：5 种上呼吸道疾病，4000 训练 / 1000 测试
│   ├── ddxplus_extra.js       # 扩展队列：5 种全身性疾病，2000 训练 / 500 测试
│   └── raw_extra.json         # 扩展队列的原始抽取结果（含证据代码，便于复查）
├── python-lab/
│   ├── data.py                # 读 ddxplus.js，解析成特征表；扩展队列用同一套接口
│   ├── bayes.py               # 参数估计（拉普拉斯平滑）、因子运算、变量消元、证据贡献
│   ├── tree.py                # 熵/增益/增益率/基尼、递归建树、预剪枝、规则导出、路径追踪
│   ├── run.py                 # 课程案例：一条病例的推理 + 留出集评估 → HTML/JSON 报告
│   ├── extra_data.py          # 从完整 DDXPlus 的 train.csv / test.csv 抽取扩展队列
│   ├── extra_run.py           # 扩展案例：另一组疾病的知识推导、逐条证据、两模型对比
│   ├── experiments.py         # 参数网格（深度/最小叶样本）与三种分裂准则的对比
│   └── check_steps.py         # 教程各小节的检查点，全部通过才算实现正确
├── web/                       # 交互式诊断界面（纯静态，无后端）
│   ├── index.html
│   ├── style.css
│   └── app.js                 # 浏览器里重算 CPT、后验、决策树路径
├── results/                   # 运行产物：HTML 报告、JSON、配图
├── tests/test_lab.py          # 18 个单元测试
├── course-report.docx         # 实验报告（23 页，含截图、评估表与跨疾病扩展）
└── README.md
```

## 二、快速开始

环境：Python 3.8+，只需标准库。

```bash
# 1) 教程检查点：各小节的数字应与教程一致
python python-lab/check_steps.py

# 2) 课程案例（测试集第 156 例，真实标签：上呼吸道感染）
python python-lab/run.py --case 156 --evaluate --html results/report.html

# 3) 缺一项证据会怎样：把「接触史」设为未观测
python python-lab/run.py --case 156 --hide E_123 --html results/missing.html

# 4) 只做留出集评估
python python-lab/run.py --evaluate --html results/evaluation.html

# 5) 扩展队列（另一组疾病，与教程不同）
python python-lab/extra_run.py --html results/extra_report.html

# 6) 参数与准则实验
python python-lab/experiments.py

# 7) 单元测试
python -m unittest discover -s tests -v
```

Windows 下也可以直接双击 `run.bat`，macOS / Linux 用 `bash run.sh`。

网页端：直接双击 `web/index.html`（或右键用浏览器打开），不需要起服务器。
支持 `?cohort=extra&case=147` 这样的参数直接定位到某个队列与病例，方便复现截图。

## 三、模型与推理

**贝叶斯网络**。结构是朴素贝叶斯：疾病类别 `Disease`（5 个取值）指向 16 个二值观测，
`P(d, e₁…e₁₆) = P(d) · Π P(eᵢ|d)`。CPT 用训练集计数 + 拉普拉斯平滑估计，
后验用变量消元精确计算（不是近似的朴素贝叶斯点积），未观测的症状被求和消去。

**决策树**。同一批数据上建一棵 ID3 树，支持三种分裂准则、最大深度与最小叶样本数两种预剪枝，
并能把任意病例的判定路径与全部 IF–THEN 规则打印出来。

**知识推导**。后验概率很快饱和到 100%，单看概率看不出哪条证据真正起了作用，因此报告里用
「第一名相对第二名的对数间隔」做分解：`margin(e) = log₂P(d*|e) − log₂P(d₂|e)`，
每条证据的贡献是加入它之后间隔被拉开多少比特，全部相加就是这套证据把判据拉开的总比特数。

## 四、主要结果

| 模型 | 准确率 | 宏平均 F1 | 模型规模 |
| --- | --- | --- | --- |
| 贝叶斯网络（变量消元） | **97.80%** | 97.80% | 5 类 × 16 证据的 CPT |
| 决策树（ID3，深度 4 / 叶 ≥ 8） | 85.80% | 85.75% | 17 节点 / 9 叶 / 深 4 |
| 决策树（无预剪枝对照） | 96.50% | 96.49% | 334 节点 / 180 叶 / 深 18 |

同一套代码迁移到 5 种全身性疾病（肺结核、支气管扩张症、HIV 初次感染、恰加斯病、鲭鱼中毒）后：
贝叶斯网络 100.00%，决策树 99.20%，且出现了「贝叶斯对、决策树错」的病例可用于错误分析。

## 五、数据来源

DDXPlus（Tchango et al., *DDXPlus: A new dataset for automated medical diagnosis*, NeurIPS 2022 Datasets & Benchmarks）。
`data/ddxplus.js` 是课程提供的呼吸道子集；`data/ddxplus_extra.js` 由 `python-lab/extra_data.py`
从官方 `train.csv` / `test.csv` 中按疾病分层抽样生成。

> 本项目仅用于课程学习，不构成任何医疗建议或临床决策依据。
