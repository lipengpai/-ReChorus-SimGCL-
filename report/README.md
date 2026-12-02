# 编译课程实验报告

- `论文.pdf` 是提交版报告。
- `main.tex` 和 `figures/` 是报告源码、三张矢量图和配对统计表。上传 Overleaf 时保留目录结构，并选择 XeLaTeX。
- `generate_report_figures.py` 根据完整对比 CSV、验证曲线、权重对照 CSV 和完整 MovieLens-1M 的独立复算日志重新生成插图与统计表。

在仓库根目录安装 `requirements-experiment.txt` 后执行：

```powershell
python report/generate_report_figures.py
Set-Location report
xelatex main.tex
xelatex main.tex
```

完整结果见报告第 4 节，权重改进实验见第 5 节。数据准备与实验命令参见 [项目 README](../README.md)。
