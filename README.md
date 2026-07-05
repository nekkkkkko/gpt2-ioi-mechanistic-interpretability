# GPT-2-small IOI Mechanistic Interpretability Reproduction

本项目用于课程项目方向 5：大模型机制可解释性。

目标是复现并扩展 GPT-2-small 在 IOI（Indirect Object Identification）任务上的机制可解释性实验：

- Locate：用 activation patching 定位关键 layer、token position 和 attention head。
- Steer & Improve：用 ablation / patching 干预模型输出，验证关键模块的因果作用。
- 论文复现：以 2024 年论文 *Adaptive Circuit Behavior and Generalization in Mechanistic Interpretability* 为主线，结合经典 IOI circuit 论文做基础复现。

## 1. 环境安装

建议使用 Python 3.10 或 3.11。

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

如果你已经有 PyTorch GPU 环境，也可以直接在现有环境里安装 `requirements.txt`。

## 2. 第一次运行

先跑 baseline，确认 GPT-2-small 能在 IOI prompt 上输出正确名字：

```bash
python scripts/01_baseline.py
```

输出会保存到：

```text
results/baseline_results.csv
figures/baseline_logit_diff.png
```

## 3. Locate：Residual Stream Patching

```bash
python scripts/02_residual_patching.py
```

输出：

```text
results/residual_patching.csv
figures/residual_patching_heatmap.png
```

这张热力图用于回答：模型在哪些层、哪些 token 位置形成正确答案。

## 4. Locate：Attention Head Patching

```bash
python scripts/03_head_patching.py
```

输出：

```text
results/head_patching.csv
figures/head_patching_heatmap.png
```

这张热力图用于找关键 attention heads。

## 5. Steer & Improve：Head Ablation

```bash
python scripts/04_head_ablation.py
```

输出：

```text
results/head_ablation.csv
figures/head_ablation.png
```

这一步验证：去掉关键 heads 后，模型是否更难预测正确答案。

## 6. 2024 论文扩展：Prompt Template Generalization

```bash
python scripts/05_template_generalization.py
```

输出：

```text
results/template_generalization.csv
figures/template_generalization.png
```

这一步用于复现“IOI circuit 是否能跨 prompt 模板泛化”的核心问题。

## 7. 工程效率优化

本项目对 activation patching 做了缓存优化：每个样例只构建一次 clean/corrupted activation cache，后续 residual patching 与 head patching 复用该 cache，避免为每个 layer/head 重复运行 clean/corrupted 前向传播。

```bash
python scripts/06_efficiency_summary.py
```

输出：

```text
results/efficiency_summary.csv
```

该优化属于工程维度改进：在不改变实验定义的前提下，减少重复前向传播和缓存构建开销。

## 8. 报告材料

报告提纲在：

```text
report/report_outline.md
```

建议最终提交：

- 代码仓库
- README.md
- 实验报告 PDF
- PPT
- 不超过 10 分钟的演示视频

## 参考论文

- Adaptive Circuit Behavior and Generalization in Mechanistic Interpretability, arXiv:2411.16105.
- Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small, arXiv:2211.00593.
