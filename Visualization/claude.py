"""
三阶段误差放大机制验证
======================

验证因果链：
Stage 1: ε_j > 0 (概率高估)
    ↓
Stage 2: Δμ > 0 (日级均值右移)  
    ↓
Stage 3: Bias_τ = q̂_τ - D_t 随 τ 增大

最终解释四张图：
- Underage ≈ 0 (因为 q̂ > D)
- Overage 爆炸 (因为 q̂ > D)
- Cost: RF > SAA
- P(τ): RF 随 τ 暴跌
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import norm

# ==============================================================
# 路径设置
# ==============================================================
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 概率文件路径
PROB_FILES = {
    "rf":  os.path.join(ROOT, "SEO", "random_forests", "rf_probs.csv"),
    "mlp": os.path.join(ROOT, "SEO", "mlp", "mlp_probs.csv"),
    "knn": os.path.join(ROOT, "SEO", "knn", "knn_probs.csv"),
}

# 概率字段名
PROB_COLS = {
    "rf":  "rf_prob",
    "mlp": "mlp_prob", 
    "knn": "knn_prob",
}

# 日级结果路径
DAILY_DIRS = {
    "rf":  os.path.join(ROOT, "SEO", "random_forests", "results"),
    "mlp": os.path.join(ROOT, "SEO", "mlp", "results"),
    "knn": os.path.join(ROOT, "SEO", "knn", "results"),
}

# 日级文件名模式
DAILY_PATTERNS = {
    "rf":  "seo_daily_cost_tau_{:.2f}.csv",
    "mlp": "mlp_seo_daily_cost_tau_{:.2f}.csv",
    "knn": "knn_seo_daily_cost_tau_{:.2f}.csv",
}

# 输出目录
SAVE_DIR = os.path.join(ROOT, "Visualization", "three_stage_validation")
os.makedirs(SAVE_DIR, exist_ok=True)

# τ 列表
TAU_LIST = [0.50, 0.70, 0.75, 0.80, 0.85, 0.90]


# ==============================================================
# 数据加载函数
# ==============================================================
def load_prob_file(model):
    """加载概率预测文件"""
    path = PROB_FILES[model]
    df = pd.read_csv(path)
    prob_col = PROB_COLS[model]
    
    # 统一列名
    df = df.rename(columns={prob_col: "prob"})
    return df


def load_daily_file(model, tau):
    """加载日级结果文件"""
    dir_path = DAILY_DIRS[model]
    file_name = DAILY_PATTERNS[model].format(tau)
    path = os.path.join(dir_path, file_name)
    return pd.read_csv(path)


def load_all_daily(model, tau_list):
    """加载所有 τ 的日级数据"""
    dfs = {}
    for tau in tau_list:
        dfs[tau] = load_daily_file(model, tau)
    return dfs


# ==============================================================
# Stage 2 验证：日级均值偏移
# ==============================================================
def compute_predicted_mean(prob_df):
    """
    计算日级预测均值：μ̂_t = Σ_j w_j * p̂_j
    """
    daily_mean = prob_df.groupby("decision_day").apply(
        lambda g: (g["prob"] * g["weight"]).sum()
    ).reset_index()
    daily_mean.columns = ["decision_day", "predicted_mean"]
    return daily_mean


def validate_stage2(models, tau_list):
    """
    Stage 2 验证：均值偏移 Δμ = μ̂ - D
    
    使用 τ=0.5 的数据，因为此时分位数 ≈ 均值
    """
    print("=" * 60)
    print("Stage 2 验证：日级均值偏移 Δμ = E[D̂] - D")
    print("=" * 60)
    
    results = {}
    
    for model in models:
        # 方法1：从概率文件计算预测均值
        prob_df = load_prob_file(model)
        pred_mean_df = compute_predicted_mean(prob_df)
        
        # 方法2：用 τ=0.5 的 q̂ 作为均值近似
        daily_df = load_daily_file(model, 0.50)
        
        # 合并
        merged = pred_mean_df.merge(
            daily_df[["decision_day", "q_hat", "real_demand"]], 
            on="decision_day"
        )
        
        # 计算偏移
        merged["delta_mu_exact"] = merged["predicted_mean"] - merged["real_demand"]
        merged["delta_mu_approx"] = merged["q_hat"] - merged["real_demand"]
        
        results[model] = merged
        
        # 统计
        print(f"\n【{model.upper()}】")
        print(f"  精确均值偏移 E[Δμ] = {merged['delta_mu_exact'].mean():.2f}")
        print(f"  τ=0.5近似偏移     = {merged['delta_mu_approx'].mean():.2f}")
        print(f"  标准差 std(Δμ)    = {merged['delta_mu_exact'].std():.2f}")
        print(f"  正偏移天数占比    = {(merged['delta_mu_exact'] > 0).mean()*100:.1f}%")
    
    return results


def plot_stage2_distribution(results, save=True):
    """画 Stage 2 均值偏移的分布直方图"""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    
    for ax, (model, df) in zip(axes, results.items()):
        delta_mu = df["delta_mu_exact"]
        
        ax.hist(delta_mu, bins=30, edgecolor="black", alpha=0.7)
        ax.axvline(x=0, color="red", linestyle="--", linewidth=2, label="Zero")
        ax.axvline(x=delta_mu.mean(), color="blue", linestyle="-", linewidth=2, 
                   label=f"Mean={delta_mu.mean():.1f}")
        ax.set_xlabel(r"$\Delta\mu = \hat{\mu} - D$", fontsize=11)
        ax.set_ylabel("Frequency")
        ax.set_title(f"{model.upper()}: Distribution of Mean Shift")
        ax.legend()
        ax.grid(alpha=0.3)
    
    plt.tight_layout()
    if save:
        plt.savefig(os.path.join(SAVE_DIR, "stage2_delta_mu_distribution.png"), dpi=300)
    plt.show()


def plot_stage2_scatter(results, save=True):
    """画预测均值 vs 真实需求的散点图"""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    
    for ax, (model, df) in zip(axes, results.items()):
        x = df["real_demand"]
        y = df["predicted_mean"]
        
        ax.scatter(x, y, alpha=0.4, s=20)
        
        # 对角线
        lims = [min(x.min(), y.min()), max(x.max(), y.max())]
        ax.plot(lims, lims, "r--", linewidth=2, label="y = x")
        
        # 回归线
        slope, intercept, r, p, se = stats.linregress(x, y)
        ax.plot(x, intercept + slope * x, "b-", linewidth=1.5,
                label=f"Fit: y={slope:.2f}x+{intercept:.1f}")
        
        ax.set_xlabel("Real Demand $D_t$")
        ax.set_ylabel(r"Predicted Mean $\hat{\mu}_t$")
        ax.set_title(f"{model.upper()}: Predicted Mean vs Real Demand")
        ax.legend()
        ax.grid(alpha=0.3)
    
    plt.tight_layout()
    if save:
        plt.savefig(os.path.join(SAVE_DIR, "stage2_pred_vs_real_scatter.png"), dpi=300)
    plt.show()


# ==============================================================
# Stage 3 验证：分位数偏差随 τ 增大
# ==============================================================
def compute_bias_by_tau(model, tau_list):
    """计算各 τ 下的 Bias = q̂ - D"""
    bias_stats = {"tau": [], "mean_bias": [], "std_bias": [], "positive_ratio": []}
    daily_bias = {}
    
    for tau in tau_list:
        df = load_daily_file(model, tau)
        bias = df["q_hat"] - df["real_demand"]
        
        bias_stats["tau"].append(tau)
        bias_stats["mean_bias"].append(bias.mean())
        bias_stats["std_bias"].append(bias.std())
        bias_stats["positive_ratio"].append((bias > 0).mean())
        
        daily_bias[tau] = bias.values
    
    return pd.DataFrame(bias_stats), daily_bias


def validate_stage3(models, tau_list):
    """
    Stage 3 验证：分位数偏差 Bias_τ = q̂_τ - D 随 τ 增大
    """
    print("\n" + "=" * 60)
    print("Stage 3 验证：分位数偏差 Bias_τ = q̂_τ - D_t")
    print("=" * 60)
    
    all_bias_stats = {}
    all_daily_bias = {}
    
    for model in models:
        bias_stats, daily_bias = compute_bias_by_tau(model, tau_list)
        all_bias_stats[model] = bias_stats
        all_daily_bias[model] = daily_bias
        
        print(f"\n【{model.upper()}】Bias vs τ:")
        print(bias_stats.to_string(index=False))
    
    return all_bias_stats, all_daily_bias


def plot_stage3_bias_vs_tau(all_bias_stats, save=True):
    """核心图：Bias vs τ 曲线"""
    plt.figure(figsize=(9, 6))
    
    for model, stats_df in all_bias_stats.items():
        plt.plot(stats_df["tau"], stats_df["mean_bias"], 
                 marker="o", linewidth=2, markersize=8, label=model.upper())
    
    plt.axhline(y=0, color="gray", linestyle="--", linewidth=1)
    plt.xlabel(r"$\tau$", fontsize=12)
    plt.ylabel(r"Mean Bias: $\overline{\hat{q}_\tau - D}$", fontsize=12)
    plt.title("Stage 3 Verification: Quantile Bias vs $\\tau$", fontsize=13)
    plt.legend(fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    if save:
        plt.savefig(os.path.join(SAVE_DIR, "stage3_bias_vs_tau.png"), dpi=300)
    plt.show()


def plot_stage3_q_vs_D_scatter(models, tau_list, save=True):
    """q̂ vs D 散点图（分 τ）"""
    n_tau = len(tau_list)
    
    for model in models:
        fig, axes = plt.subplots(2, 3, figsize=(14, 9))
        axes = axes.flatten()
        
        for i, tau in enumerate(tau_list):
            ax = axes[i]
            df = load_daily_file(model, tau)
            
            x = df["real_demand"]
            y = df["q_hat"]
            
            ax.scatter(x, y, alpha=0.4, s=15)
            
            # 对角线
            lims = [min(x.min(), y.min()), max(x.max(), y.max())]
            ax.plot(lims, lims, "r--", linewidth=2)
            
            # 统计
            bias = (y - x).mean()
            ax.set_xlabel("$D_t$")
            ax.set_ylabel(r"$\hat{q}_{\tau}$")
            ax.set_title(f"$\\tau$={tau}, Mean Bias={bias:.1f}")
            ax.grid(alpha=0.3)
        
        plt.suptitle(f"{model.upper()}: $\\hat{{q}}_\\tau$ vs $D_t$ by $\\tau$", fontsize=14)
        plt.tight_layout()
        
        if save:
            plt.savefig(os.path.join(SAVE_DIR, f"stage3_q_vs_D_{model}.png"), dpi=300)
        plt.show()


# ==============================================================
# 偏差分解验证：Bias_τ ≈ Δμ + z_τ · Δσ
# ==============================================================
def validate_bias_decomposition(all_bias_stats, stage2_results, tau_list):
    """
    验证 Proposition 3：Bias_τ ≈ Δμ + z_τ · Δσ
    
    通过回归 Bias_τ ~ z_τ 来估计 Δσ
    """
    print("\n" + "=" * 60)
    print("偏差分解验证：Bias_τ ≈ Δμ + z_τ · Δσ")
    print("=" * 60)
    
    z_tau = [norm.ppf(tau) for tau in tau_list]
    
    results = {}
    
    for model in all_bias_stats.keys():
        bias_vals = all_bias_stats[model]["mean_bias"].values
        delta_mu = stage2_results[model]["delta_mu_exact"].mean()
        
        # 回归：Bias_τ = α + β · z_τ
        # 其中 α ≈ Δμ, β ≈ Δσ
        slope, intercept, r_value, p_value, std_err = stats.linregress(z_tau, bias_vals)
        
        results[model] = {
            "delta_mu_empirical": delta_mu,
            "intercept (≈Δμ)": intercept,
            "slope (≈Δσ)": slope,
            "R²": r_value ** 2,
            "p_value": p_value
        }
        
        print(f"\n【{model.upper()}】")
        print(f"  经验均值偏移 Δμ    = {delta_mu:.2f}")
        print(f"  回归截距 (≈Δμ)     = {intercept:.2f}")
        print(f"  回归斜率 (≈Δσ)     = {slope:.2f}")
        print(f"  R²                 = {r_value**2:.4f}")
        print(f"  p-value            = {p_value:.4e}")
    
    return results, z_tau


def plot_bias_vs_z_tau(all_bias_stats, z_tau, decomp_results, save=True):
    """画 Bias vs z_τ 的线性关系图"""
    plt.figure(figsize=(9, 6))
    
    colors = {"rf": "C0", "mlp": "C1", "knn": "C2"}
    
    for model, stats_df in all_bias_stats.items():
        bias_vals = stats_df["mean_bias"].values
        
        # 散点
        plt.scatter(z_tau, bias_vals, s=80, color=colors[model], 
                    label=f"{model.upper()}", zorder=3)
        
        # 拟合线
        slope = decomp_results[model]["slope (≈Δσ)"]
        intercept = decomp_results[model]["intercept (≈Δμ)"]
        x_fit = np.linspace(min(z_tau) - 0.2, max(z_tau) + 0.2, 100)
        plt.plot(x_fit, intercept + slope * x_fit, "--", color=colors[model], 
                 linewidth=1.5, alpha=0.7)
    
    plt.axhline(y=0, color="gray", linestyle=":", linewidth=1)
    plt.xlabel(r"$z_\tau = \Phi^{-1}(\tau)$", fontsize=12)
    plt.ylabel(r"Mean Bias: $\overline{\hat{q}_\tau - D}$", fontsize=12)
    plt.title(r"Bias Decomposition: $\mathrm{Bias}_\tau \approx \Delta\mu + z_\tau \cdot \Delta\sigma$", 
              fontsize=13)
    plt.legend(fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    if save:
        plt.savefig(os.path.join(SAVE_DIR, "bias_decomposition_z_tau.png"), dpi=300)
    plt.show()


# ==============================================================
# 综合分析：链接到四张图
# ==============================================================
def link_to_four_figures(all_bias_stats, tau_list):
    """
    建立三阶段验证与四张图现象的联系
    """
    print("\n" + "=" * 60)
    print("三阶段放大 → 四张图现象的因果链")
    print("=" * 60)
    
    print("""
    ┌─────────────────────────────────────────────────────────────┐
    │              三阶段放大 → 四张图解释                          │
    ├─────────────────────────────────────────────────────────────┤
    │                                                             │
    │  Stage 1: ε_j > 0 (概率高估)                                │
    │      ↓                                                      │
    │  Stage 2: Δμ > 0 (均值右移)                                 │
    │      ↓                                                      │
    │  Stage 3: Bias_τ = q̂_τ - D_t > 0, 且随 τ 增大              │
    │      ↓                                                      │
    │  ┌─────────────────────────────────────────────────────┐    │
    │  │ 图1 Underage: (D-q̂)⁺ ≈ 0       ← 因为 q̂ > D        │    │
    │  │ 图2 Overage:  (q̂-D)⁺ 很大     ← 因为 q̂ > D        │    │
    │  │ 图3 Cost:     RF > SAA        ← Overage 主导       │    │
    │  │ 图4 P(τ):     RF 随 τ 暴跌    ← Bias 随 τ 放大     │    │
    │  └─────────────────────────────────────────────────────┘    │
    │                                                             │
    └─────────────────────────────────────────────────────────────┘
    """)
    
    # 定量验证
    print("\n【定量验证】")
    for model in all_bias_stats.keys():
        stats_df = all_bias_stats[model]
        bias_05 = stats_df[stats_df["tau"] == 0.50]["mean_bias"].values[0]
        bias_09 = stats_df[stats_df["tau"] == 0.90]["mean_bias"].values[0]
        
        print(f"\n{model.upper()}:")
        print(f"  τ=0.5 时 Bias = {bias_05:.2f}")
        print(f"  τ=0.9 时 Bias = {bias_09:.2f}")
        print(f"  放大倍数 = {bias_09 / bias_05:.2f}x" if bias_05 != 0 else "  N/A")


# ==============================================================
# 汇总表格输出
# ==============================================================
def generate_summary_table(stage2_results, all_bias_stats, decomp_results):
    """生成三阶段验证的汇总表格"""
    
    print("\n" + "=" * 60)
    print("三阶段验证汇总表")
    print("=" * 60)
    
    rows = []
    for model in ["rf", "mlp", "knn"]:
        row = {
            "Model": model.upper(),
            "Δμ (Stage 2)": f"{stage2_results[model]['delta_mu_exact'].mean():.2f}",
            "Bias_0.5": f"{all_bias_stats[model][all_bias_stats[model]['tau']==0.5]['mean_bias'].values[0]:.2f}",
            "Bias_0.9": f"{all_bias_stats[model][all_bias_stats[model]['tau']==0.9]['mean_bias'].values[0]:.2f}",
            "Δσ (slope)": f"{decomp_results[model]['slope (≈Δσ)']:.2f}",
            "R²": f"{decomp_results[model]['R²']:.4f}",
        }
        rows.append(row)
    
    summary_df = pd.DataFrame(rows)
    print(summary_df.to_string(index=False))
    
    # 保存
    summary_df.to_csv(os.path.join(SAVE_DIR, "three_stage_summary.csv"), index=False)
    print(f"\n汇总表已保存至 {SAVE_DIR}/three_stage_summary.csv")
    
    return summary_df


# ==============================================================
# 主程序
# ==============================================================
def main():
    models = ["rf", "mlp", "knn"]
    
    print("\n" + "=" * 60)
    print("三阶段误差放大机制验证")
    print("=" * 60)
    
    # -----------------------------------------
    # Stage 2 验证
    # -----------------------------------------
    stage2_results = validate_stage2(models, TAU_LIST)
    plot_stage2_distribution(stage2_results)
    plot_stage2_scatter(stage2_results)
    
    # -----------------------------------------
    # Stage 3 验证
    # -----------------------------------------
    all_bias_stats, all_daily_bias = validate_stage3(models, TAU_LIST)
    plot_stage3_bias_vs_tau(all_bias_stats)
    plot_stage3_q_vs_D_scatter(models, TAU_LIST)
    
    # -----------------------------------------
    # 偏差分解验证
    # -----------------------------------------
    decomp_results, z_tau = validate_bias_decomposition(all_bias_stats, stage2_results, TAU_LIST)
    plot_bias_vs_z_tau(all_bias_stats, z_tau, decomp_results)
    
    # -----------------------------------------
    # 链接到四张图
    # -----------------------------------------
    link_to_four_figures(all_bias_stats, TAU_LIST)
    
    # -----------------------------------------
    # 生成汇总表
    # -----------------------------------------
    summary_df = generate_summary_table(stage2_results, all_bias_stats, decomp_results)
    
    print("\n" + "=" * 60)
    print("验证完成！所有图表已保存至:", SAVE_DIR)
    print("=" * 60)


if __name__ == "__main__":
    main()