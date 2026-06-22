
 不能因为 为了变化分位数点使业务参数绝对大小变化 导致不同比例下无法比较 限制cp+ch=1  cp​=τ,ch​=1−τ 
 保证了评估可比较性
 同时评估中的报童损失必须用hard
 

---

# 🌟 DeepSets-Newsvendor (JEO) 实验工程说明

本项目实现了医院血液申请数据的 **DeepSets + Newsvendor（报童模型）** 的端到端 JEO（Joint Estimation–Optimization）预测框架，旨在直接学习最符合业务目标（缺货成本 + 错配成本）的最优调配量。

整个工程包含：

* **数据预处理 → DeepSets JEO → 网格搜索 → 最终训练 → 最终测试（业务损失评估）**
* 兼容 GPU / CPU，支持多 τ（quantile）组合
* 完整工程结构，可复现实验、可扩展到其他医院/业务场景

---

# 📂 目录结构（工程级）

```
DeepNews/
│
├── configs/
│   └── grid.yaml                # 网格搜索超参
│
├── data/
│   ├── processed/               # 处理后的 train/val/test
│   └── raw/                     # 原始申请明细
│
├── experiments/
│   ├── grid_search.py           # 网格搜索（每个 τ 独立搜索）
│   └── grid_results/            # τ 对应的 grid CSV & summary
│
├── models/
│   ├── deepsets.py              # DeepSets 主模型（phi + pooling + rho）
│   └── losses.py                # 报童损失（hard, smooth, huber）
│
├── scripts/
│   ├── trainer.py               # 通用训练器（支持早停）
│   └── evaluator.py             # 通用 evaluator（业务硬损失）
│
├── utils/
│   └── dataset.py               # DailySetDataset + padding + mask
│
├── training.py                  # 使用最优超参训练最终模型
├── testing.py                   # 最优模型在 test 上的评估
└── README.md                    # 当前文件
```

---

# 🧠 项目核心思想

医院每日有大量申请单，每张申请包含多维特征。
当天的真实需求是所有申请量的 **加和**，但申请条数不固定，必须使用 **DeepSets** 来处理不定长集合。

同时医院存在 **缺货成本（c_p）** 与 **过量成本（c_h）**，且：

> 最优订购量 Qₜ = F⁻¹(τ)，其中 τ = c_p / (c_p + c_h)

因此我们采用 **τ-parameterization**：

* 直接将 τ 作为目标 quantile
* **训练损失使用 τ 的 Newsvendor Loss**
* **最终评估 loss 使用硬报童损失（业务真实损失）**

---

# 🏗️ 模型结构（DeepSets）

模型为典型 DeepSets 框架：

### **1. φ-network（元素级编码）**

将申请单 ( x_{ij} \in \mathbb{R}^{d} ) 映射到隐空间：

[
h_{ij} = \phi(x_{ij})
]

### **2. Permutation-invariant Pooling（求和/均值/sum-sqrt-n）**

处理每天不定条数：

[
h_i = \sum_j h_{ij}
\quad\text{或}\quad
h_i = \frac{\sum_j h_{ij}}{\sqrt{n_i}}
]

### **3. ρ-network（集合级解码）**

最终输出当天最优订购量预测：

[
\hat{y}_i = \rho(h_i)
]

整个结构满足集合置换不变性。

---

# 📉 报童损失（Newsvendor Loss）

项目支持三种版本：

### **1. 硬损失（业务真实损失）**

[
L = c_p(y-\hat{y})*+ + c_h(\hat{y}-y)*+
]

### **2. Smooth 版本（softplus）**

可平滑优化但评估仍用 hard loss。

### **3. Huber 版**

兼具鲁棒性与梯度稳定性。

---

# 🔍 Grid Search（调参设计）

每个 τ 独立搜索。
原因：τ 不同，loss landscape 不同，模型 capacity 需求也不同。

### 搜索空间来自 grid.yaml：

* φ 隐层结构
* 池化方式（sum, sum/√n）
* ρ 隐层结构
* loss 类型（hard/smooth/huber）
* 学习率
* batch size
* hidden_dim

### grid_search 用法

```
python -m experiments.grid_search
```

结果保存在：

```
experiments/grid_results/grid_results_tau_xxx.csv
experiments/grid_results/final_tau_summary.csv
```

最终 summary 汇总每个 τ 的最佳配置。

---

# 🟢 最终训练（training.py）

使用 grid search 找到的最佳超参：

* 合并 train + val → full_train
* 对每个 τ 重训一个最终模型
* 保存到：

```
outputs/models/tau_0.75.pth
```

训练使用 scripts/trainer.py（含早停与日志记录）。

---

# 🔵 最终测试（testing.py）

* 加载 outputs/models 下的 τ 模型
* 在 test_data.csv 上用 evaluator.py 计算业务真实损失
* 结果输出：

```
outputs/test_results/final_test_results.csv
```

包含：

* test_loss
* under_cost
* over_cost
* 对应模型路径

---

# 📌 技术亮点（论文可用）

✔ **DeepSets 处理不定长申请集合**
✔ **τ-parameterization 明确分位点 → 业务成本统一基准**
✔ **训练损失可改，但最终评估始终 Hard Loss**
✔ **Grid Search 按 τ 独立搜索，确保公平性与可比性**
✔ **padding + mask 提升 GPU 加速效率**
✔ **train/val/test 完全时间分段，不泄漏未来信息**
✔ **严格工程化，完全可复现**

---

# 🚀 如何复现

```bash
cd DeepNews
python -m experiments.grid_search     # 步骤1：调参

python training.py                    # 步骤2：重训最终模型

python testing.py                     # 步骤3：生成最终测试结果
```

