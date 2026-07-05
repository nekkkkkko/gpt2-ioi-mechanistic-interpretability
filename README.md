# GPT-2-small IOI 机制可解释性复现与改进

本项目用于课程大项目方向 5：大模型机制可解释性。项目围绕 GPT-2-small 在 IOI（Indirect Object Identification）任务上的内部机制，使用 TransformerLens 复现并扩展 activation patching、attention head patching、head ablation、prompt template generalization 等实验。

## 1. 对评分规则的对应

| 评分规则 | 本项目对应内容 |
| --- | --- |
| 按指定代码架构复现，避免拿来主义 | 未直接复制论文仓库代码，基于 TransformerLens 自行实现数据构造、cache、hook、patching、ablation、可视化流程 |
| 算法开源 | 报告中提供 GitHub 地址，提交包包含完整代码、结果、图表、PPT 和演示视频 |
| 工程维度有改进可加分 | 实现 `PatchingContext`，复用 clean/corrupted activation cache，将主要 patching 实验重复 cache 构建减少约 99% |
| 结果接近或超过论文可加分 | 复现 IOI circuit 的核心现象：中后层 heads 对正确名字预测具有因果作用；新增多模板泛化与对照实验 |
| 复现基础上有改进且具备论文潜力 | 新增多样本 head patching、正向 steering patch、attention pattern probe，将“定位-干预-解释”串成更完整闭环 |

## 2. 环境安装

建议使用 Python 3.10 或 3.11。

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

如果已有 PyTorch GPU 环境，也可以直接在现有环境中安装依赖。

## 3. 基础复现实验

先运行 baseline，确认 GPT-2-small 在 IOI prompt 上能偏向正确名字：

```bash
python scripts/01_baseline.py
```

输出：

```text
results/baseline_results.csv
figures/baseline_logit_diff.png
```

运行 residual stream patching：

```bash
python scripts/02_residual_patching.py
```

输出：

```text
results/residual_patching.csv
figures/residual_patching_heatmap.png
```

运行 attention head patching：

```bash
python scripts/03_head_patching.py
```

输出：

```text
results/head_patching.csv
figures/head_patching_heatmap.png
```

运行 head ablation：

```bash
python scripts/04_head_ablation.py
```

输出：

```text
results/head_ablation.csv
figures/head_ablation.png
```

运行 prompt template generalization：

```bash
python scripts/05_template_generalization.py
```

输出：

```text
results/template_generalization.csv
figures/template_generalization.png
```

运行工程效率统计：

```bash
python scripts/06_efficiency_summary.py
```

输出：

```text
results/efficiency_summary.csv
```

## 4. 改进版新增实验

为更好满足“Locate、Steer & Improve、论文复现与改进”的满分要求，新增以下脚本。

### 4.1 多样本 Head Patching

原始版本主要在单个 `store` 样例上定位 heads。改进版在所有 IOI 样例上重复 head patching，并统计平均 recovery、标准差、最大值和最小值。

```bash
python scripts/07_multisample_head_patching.py
```

输出：

```text
results/multisample_head_patching.csv
results/multisample_head_patching_summary.csv
figures/multisample_head_patching_heatmap.png
```

### 4.2 正向 Steering Patch

为了让 Steer & Improve 不只停留在“删除关键 heads 使模型变差”，新增 clean-to-corrupted head patching：在 corrupted prompt 推理时，把关键 heads 的激活替换成 clean run 中的激活，观察 logit difference 是否恢复。

```bash
python scripts/08_steering_patch_improvement.py
```

输出：

```text
results/steering_patch_improvement.csv
figures/steering_patch_improvement.png
```

### 4.3 Attention Pattern Probe

为了解释关键 heads 为什么重要，新增 attention pattern 分析：观察关键 heads 在最终预测位置是否更关注正确名字 token。

```bash
python scripts/09_attention_pattern_probe.py
```

输出：

```text
results/attention_pattern_probe.csv
results/attention_pattern_probe_summary.csv
figures/attention_pattern_probe.png
```

## 5. 推荐运行顺序

```bash
python scripts/01_baseline.py
python scripts/02_residual_patching.py
python scripts/03_head_patching.py
python scripts/04_head_ablation.py
python scripts/05_template_generalization.py
python scripts/06_efficiency_summary.py
python scripts/07_multisample_head_patching.py
python scripts/08_steering_patch_improvement.py
python scripts/09_attention_pattern_probe.py
```

基于已有实验结果生成补充统计图：

```bash
python scripts/10_offline_result_summaries.py
```

输出：

```text
results/head_ablation_summary.csv
results/cross_template_key_head_patch_summary.csv
results/cross_template_key_head_patch_by_template.csv
results/paper_reproduction_scorecard.csv
figures/ablation_summary_key_vs_random.png
figures/cross_template_key_head_patch_recovery.png
```

## 6. 主要结论

1. GPT-2-small 在多个 IOI clean prompt 上均表现出正确答案偏好。
2. Residual stream patching 表明关键名字位置和最终预测附近位置具有强因果作用。
3. Attention head patching 定位出 L8H10、L9H9、L8H6、L7H9、L7H3 等关键 heads。
4. Ablation 表明删除这些 heads 会显著降低 correct-vs-incorrect logit difference，而随机 heads 对照影响较小。
5. Steering patch 将关键 heads 的 clean 激活注入 corrupted run，可用于验证正向行为恢复。
6. Template generalization 与 attention pattern probe 支持这些 heads 不是只记住固定模板，而是在多个 IOI 句式中持续参与正确名字预测。

## 7. 参考论文

- Jatin Nainani, Sankaran Vaidyanathan, AJ Yeung, Kartik Gupta, David Jensen. *Adaptive Circuit Behavior and Generalization in Mechanistic Interpretability*. arXiv:2411.16105, 2024.
- Kevin Wang, Alexandre Variengien, Arthur Conmy, Buck Shlegeris, Jacob Steinhardt. *Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small*. arXiv:2211.00593, 2022.
- TransformerLens documentation and source code.
