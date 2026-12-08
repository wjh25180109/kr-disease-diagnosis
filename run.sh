#!/usr/bin/env bash
# 一键跑完课程案例、缺证据实验、留出集评估、扩展队列与测试。
set -e
cd "$(dirname "$0")"
echo "== 1/5 教程检查点 =="
python python-lab/check_steps.py
echo "== 2/5 课程案例 =="
python python-lab/run.py --case 156 --evaluate --html results/report.html
echo "== 3/5 缺一项证据 =="
python python-lab/run.py --case 156 --hide E_123 --html results/missing.html
echo "== 4/5 扩展队列 =="
python python-lab/extra_run.py --html results/extra_report.html
echo "== 5/5 单元测试 =="
python -m unittest discover -s tests
echo "全部完成，报告在 results/ 下。"
