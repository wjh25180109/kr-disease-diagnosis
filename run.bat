@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo == 1/5 教程检查点 ==
python -B python-lab\check_steps.py || goto :err
echo == 2/5 课程案例 ==
python -B python-lab\run.py --case 156 --evaluate --html results\report.html || goto :err
echo == 3/5 缺一项证据 ==
python -B python-lab\run.py --case 156 --hide E_123 --html results\missing.html || goto :err
echo == 4/5 扩展队列 ==
python -B python-lab\extra_run.py --html results\extra_report.html || goto :err
echo == 5/5 单元测试 ==
python -B -m unittest discover -s tests || goto :err
echo.
echo 全部完成，报告在 results\ 下。
pause
exit /b 0
:err
echo.
echo 运行出错，请检查 Python 是否已安装。
pause
exit /b 1
