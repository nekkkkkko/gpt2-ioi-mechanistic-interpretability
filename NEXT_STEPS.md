# 下一步执行清单

按顺序做，不要跳。

## A. 本地环境

1. 进入项目目录：

   ```bash
   cd outputs/mechanistic-ioi-project
   ```

2. 创建并进入虚拟环境：

   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```

3. 安装依赖：

   ```bash
   pip install -r requirements.txt
   ```

## B. 跑实验

1. Baseline：

   ```bash
   python scripts/01_baseline.py
   ```

2. Residual patching：

   ```bash
   python scripts/02_residual_patching.py
   ```

3. Head patching：

   ```bash
   python scripts/03_head_patching.py
   ```

4. Head ablation：

   ```bash
   python scripts/04_head_ablation.py
   ```

5. Template generalization：

   ```bash
   python scripts/05_template_generalization.py
   ```

## C. 写报告

1. 打开 `report/report_outline.md`。
2. 把每个实验生成的图放进对应章节。
3. 根据 CSV 结果写定量分析。
4. 对照 2024 论文说明你的复现结果是否一致。

## D. 做 PPT 和视频

PPT 建议 8 页：

1. 题目和任务
2. 论文背景
3. IOI 数据和指标
4. Baseline
5. Residual patching
6. Head patching
7. Ablation 和泛化
8. 总结与局限
