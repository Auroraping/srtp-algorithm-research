"""
三阶段误差放大机制 - 完整验证
==============================

验证因果链：
    Stage 1: ε_j > 0 (概率高估) 
        ↓ 间接验证：日级发血率对比
    Stage 2: Δμ > 0 (日级均值右移)
        ↓ 直接验证：预测均值 vs 真实需求
    Stage 3: Bias_τ 随 τ 单调增大
        ↓ 直接验证：分位数偏差曲线
    
    → 解释四张图的现象
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import norm
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体（如果需要）
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# ==============================================================
# 路径配置
# ==============================================================
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PROB_FILES = {
    "rf":  os.path.join(ROOT, "SEO", "random_forests", "rf_probs.csv"),
    "mlp": os.path.join(ROOT, "SEO", "mlp", "mlp_probs.csv"),
    "knn": os.path.join(ROOT, "SEO", "knn", "knn_probs.csv"),
}

PROB_COLS = {
    "rf":  "rf_prob",
    "mlp": "mlp_prob",
    "knn": "knn_prob",
}

DAILY_DIRS = {
    "rf":  os.path.join(ROOT, "SEO", "random_forests", "results"),
    "mlp": os.path.join(ROOT, "SEO", "mlp", "results"),
    "knn": os.path.join(ROOT, "SEO", "knn", "results"),
}

DAILY_PATTERNS = {
    "rf":  "seo_daily_cost_tau_{:.2f}.csv",
    "mlp": "mlp_seo_daily_cost_tau_{:.2f}.csv",
    "knn": "knn_seo_daily_cost_tau_{:.2f}.csv",
}

SAVE_DIR = os.path.join(ROOT, "Visualization", "three_stage_validation2")
os.makedirs(SAVE_DIR, exist_ok=True)

TAU_LIST = [0.50, 0.70, 0.75, 0.80, 0.85, 0.90]
MODELS = ["rf", "mlp", "knn"]
COLORS = {"rf": "#1f77b4", "mlp": "#ff7f0e", "knn": "#2ca02c"}


# ==============================================================
# 数据加载
# ==============================================================
def load_prob_file(model):
    """加载概率文件"""
    df = pd.read_csv(PROB_FILES[model])
    df = df.rename(columns={PROB_COLS[model]: "prob"})
    return df


def load_daily_file(model, tau):
    """加载日级结果"""
    path = os.path.join(DAILY_DIRS[model], DAILY_PATTERNS[model].format(tau))
    return pd.read_csv(path)


def get_daily_real_demand(model):
    """从任意一个 τ 的日级文件获取真实需求（所有 τ 的 real_demand 相同）"""
    df = load_daily_file(model, 0.50)
    return df[["decision_day", "real_demand"]]


# ==============================================================
# Stage 1: 概率高估验证
# ==============================================================
def validate_stage1(models):
    """
    Stage 1 验证：概率层面的系统性高估
    
    方法：
    1. 概率分布直方图
    2. 日级发血率对比：预测发血率 vs 真实发血率
    """
    print("\n" + "=" * 70)
    print("Stage 1 验证：概率高估")
    print("=" * 70)
    
    results = {}
    
    for model in models:
        # 加载概率文件
        prob_df = load_prob_file(model)
        
        # 加载真实需求
        demand_df = get_daily_real_demand(model)
        
        # ----- 日级聚合 -----
        # 预测均值：μ̂_t = Σ w_j * p̂_j
        # 总权重：W_t = Σ w_j
        daily_agg = prob_df.groupby("decision_day").agg(
            predicted_sum=("prob", lambda x: (x * prob_df.loc[x.index, "weight"]).sum()),
            total_weight=("weight", "sum"),
            mean_prob=("prob", "mean"),
            n_requests=("prob", "count")
        ).reset_index()
        
        # 重新计算 predicted_sum（groupby 内 lambda 有时不稳定）
        temp = prob_df.copy()
        temp["wp"] = temp["prob"] * temp["weight"]
        daily_agg2 = temp.groupby("decision_day").agg(
            predicted_sum=("wp", "sum"),
            total_weight=("weight", "sum")
        ).reset_index()
        
        # 合并真实需求
        merged = daily_agg2.merge(demand_df, on="decision_day")
        
        # 计算发血率
        merged["pred_rate"] = merged["predicted_sum"] / merged["total_weight"]
        merged["true_rate"] = merged["real_demand"] / merged["total_weight"]
        merged["rate_bias"] = merged["pred_rate"] - merged["true_rate"]
        
        results[model] = {
            "prob_df": prob_df,
            "daily_df": merged,
            "mean_prob": prob_df["prob"].mean(),
            "mean_rate_bias": merged["rate_bias"].mean(),
            "positive_rate_ratio": (merged["rate_bias"] > 0).mean()
        }
        
        print(f"\n【{model.upper()}】")
        print(f"  申请级平均概率      = {prob_df['prob'].mean():.4f}")
        print(f"  日级发血率偏差均值  = {merged['rate_bias'].mean()*100:.2f}%")
        print(f"  正偏差天数占比      = {(merged['rate_bias'] > 0).mean()*100:.1f}%")
    
    return results


def plot_stage1_prob_distribution(results, save=True):
    """图1: 概率分布直方图"""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    
    for ax, model in zip(axes, MODELS):
        probs = results[model]["prob_df"]["prob"]
        
        ax.hist(probs, bins=50, edgecolor="black", alpha=0.7, color=COLORS[model])
        ax.axvline(x=probs.mean(), color="red", linestyle="--", linewidth=2,
                   label=f"Mean={probs.mean():.3f}")
        ax.set_xlabel(r"$\hat{p}_j$", fontsize=11)
        ax.set_ylabel("Frequency")
        ax.set_title(f"{model.upper()}: Predicted Probability Distribution")
        ax.legend()
        ax.grid(alpha=0.3)
    
    plt.tight_layout()
    if save:
        plt.savefig(os.path.join(SAVE_DIR, "stage1_prob_distribution.png"), dpi=300)
    plt.show()


def plot_stage1_rate_bias(results, save=True):
    """图2: 日级发血率偏差分布"""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    
    for ax, model in zip(axes, MODELS):
        rate_bias = results[model]["daily_df"]["rate_bias"] * 100  # 转为百分比
        
        ax.hist(rate_bias, bins=30, edgecolor="black", alpha=0.7, color=COLORS[model])
        ax.axvline(x=0, color="gray", linestyle="--", linewidth=1.5)
        ax.axvline(x=rate_bias.mean(), color="red", linestyle="-", linewidth=2,
                   label=f"Mean={rate_bias.mean():.1f}%")
        ax.set_xlabel("Rate Bias (%): Predicted - True", fontsize=10)
        ax.set_ylabel("Frequency")
        ax.set_title(f"{model.upper()}: Daily Firing Rate Bias")
        ax.legend()
        ax.grid(alpha=0.3)
    
    plt.tight_layout()
    if save:
        plt.savefig(os.path.join(SAVE_DIR, "stage1_rate_bias_distribution.png"), dpi=300)
    plt.show()


def plot_stage1_rate_scatter(results, save=True):
    """图3: 预测发血率 vs 真实发血率散点图"""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    
    for ax, model in zip(axes, MODELS):
        df = results[model]["daily_df"]
        x = df["true_rate"] * 100
        y = df["pred_rate"] * 100
        
        ax.scatter(x, y, alpha=0.4, s=20, color=COLORS[model])
        
        # 对角线
        lims = [0, max(x.max(), y.max()) * 1.05]
        ax.plot(lims, lims, "r--", linewidth=2, label="y = x")
        
        ax.set_xlabel("True Firing Rate (%)")
        ax.set_ylabel("Predicted Firing Rate (%)")
        ax.set_title(f"{model.upper()}: Pred vs True Rate")
        ax.legend()
        ax.grid(alpha=0.3)
        ax.set_xlim(lims)
        ax.set_ylim(lims)
    
    plt.tight_layout()
    if save:
        plt.savefig(os.path.join(SAVE_DIR, "stage1_rate_scatter.png"), dpi=300)
    plt.show()


# ==============================================================
# Stage 2: 均值偏移验证
# ==============================================================
def validate_stage2(models):
    """
    Stage 2 验证：日级均值偏移 Δμ = μ̂ - D
    """
    print("\n" + "=" * 70)
    print("Stage 2 验证：日级均值偏移 Δμ = μ̂ - D")
    print("=" * 70)
    
    results = {}
    
    for model in models:
        # 加载概率文件计算预测均值
        prob_df = load_prob_file(model)
        temp = prob_df.copy()
        temp["wp"] = temp["prob"] * temp["weight"]
        
        daily_pred = temp.groupby("decision_day").agg(
            predicted_mean=("wp", "sum")
        ).reset_index()
        
        # 加载真实需求
        demand_df = get_daily_real_demand(model)
        
        # 合并
        merged = daily_pred.merge(demand_df, on="decision_day")
        merged["delta_mu"] = merged["predicted_mean"] - merged["real_demand"]
        
        results[model] = merged
        
        print(f"\n【{model.upper()}】")
        print(f"  均值偏移 E[Δμ]     = {merged['delta_mu'].mean():.2f}")
        print(f"  标准差 std(Δμ)     = {merged['delta_mu'].std():.2f}")
        print(f"  正偏移天数占比     = {(merged['delta_mu'] > 0).mean()*100:.1f}%")
        print(f"  最大偏移           = {merged['delta_mu'].max():.2f}")
        print(f"  最小偏移           = {merged['delta_mu'].min():.2f}")
    
    return results


def plot_stage2_delta_mu_distribution(results, save=True):
    """图4: Δμ 分布直方图"""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    
    for ax, model in zip(axes, MODELS):
        delta_mu = results[model]["delta_mu"]
        
        ax.hist(delta_mu, bins=30, edgecolor="black", alpha=0.7, color=COLORS[model])
        ax.axvline(x=0, color="gray", linestyle="--", linewidth=1.5)
        ax.axvline(x=delta_mu.mean(), color="red", linestyle="-", linewidth=2,
                   label=f"Mean={delta_mu.mean():.1f}")
        ax.set_xlabel(r"$\Delta\mu = \hat{\mu} - D$", fontsize=11)
        ax.set_ylabel("Frequency")
        ax.set_title(f"{model.upper()}: Mean Shift Distribution")
        ax.legend()
        ax.grid(alpha=0.3)
    
    plt.tight_layout()
    if save:
        plt.savefig(os.path.join(SAVE_DIR, "stage2_delta_mu_distribution.png"), dpi=300)
    plt.show()


def plot_stage2_pred_vs_real(results, save=True):
    """图5: 预测均值 vs 真实需求散点图"""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    
    for ax, model in zip(axes, MODELS):
        df = results[model]
        x = df["real_demand"]
        y = df["predicted_mean"]
        
        ax.scatter(x, y, alpha=0.4, s=20, color=COLORS[model])
        
        # 对角线
        lims = [min(x.min(), y.min()) * 0.9, max(x.max(), y.max()) * 1.05]
        ax.plot(lims, lims, "r--", linewidth=2, label="y = x")
        
        # 回归线
        slope, intercept, r, p, se = stats.linregress(x, y)
        ax.plot(x, intercept + slope * x, "b-", linewidth=1.5, alpha=0.7,
                label=f"Fit: y={slope:.2f}x+{intercept:.1f}")
        
        ax.set_xlabel(r"Real Demand $D_t$")
        ax.set_ylabel(r"Predicted Mean $\hat{\mu}_t$")
        ax.set_title(f"{model.upper()}: Pred Mean vs Real Demand")
        ax.legend()
        ax.grid(alpha=0.3)
    
    plt.tight_layout()
    if save:
        plt.savefig(os.path.join(SAVE_DIR, "stage2_pred_vs_real_scatter.png"), dpi=300)
    plt.show()


# ==============================================================
# Stage 3: 分位数偏差验证
# ==============================================================
def validate_stage3(models, tau_list):
    """
    Stage 3 验证：分位数偏差 Bias_τ = q̂_τ - D 随 τ 增大
    """
    print("\n" + "=" * 70)
    print("Stage 3 验证：分位数偏差 Bias_τ = q̂_τ - D_t")
    print("=" * 70)
    
    all_bias_stats = {}
    all_daily_bias = {}
    
    for model in models:
        bias_list = []
        daily_bias = {}
        
        for tau in tau_list:
            df = load_daily_file(model, tau)
            bias = df["q_hat"] - df["real_demand"]
            
            bias_list.append({
                "tau": tau,
                "mean_bias": bias.mean(),
                "std_bias": bias.std(),
                "positive_ratio": (bias > 0).mean()
            })
            daily_bias[tau] = bias.values
        
        stats_df = pd.DataFrame(bias_list)
        all_bias_stats[model] = stats_df
        all_daily_bias[model] = daily_bias
        
        print(f"\n【{model.upper()}】Bias vs τ:")
        print(stats_df.to_string(index=False))
    
    return all_bias_stats, all_daily_bias


def plot_stage3_bias_vs_tau(all_bias_stats, save=True):
    """🔥 核心图: Bias vs τ 曲线"""
    plt.figure(figsize=(10, 6))
    
    for model in MODELS:
        stats_df = all_bias_stats[model]
        plt.plot(stats_df["tau"], stats_df["mean_bias"],
                 marker="o", linewidth=2.5, markersize=10,
                 color=COLORS[model], label=model.upper())
    
    plt.axhline(y=0, color="gray", linestyle="--", linewidth=1)
    plt.xlabel(r"$\tau$", fontsize=13)
    plt.ylabel(r"Mean Bias: $\overline{\hat{q}_\tau - D}$", fontsize=13)
    plt.title("Stage 3: Quantile Bias Increases with $\\tau$", fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    if save:
        plt.savefig(os.path.join(SAVE_DIR, "stage3_bias_vs_tau.png"), dpi=300)
    plt.show()


def plot_stage3_q_vs_D_facet(models, tau_list, save=True):
    """图7: q̂ vs D 散点图（分 τ 分面）"""
    for model in models:
        fig, axes = plt.subplots(2, 3, figsize=(14, 9))
        axes = axes.flatten()
        
        for i, tau in enumerate(tau_list):
            ax = axes[i]
            df = load_daily_file(model, tau)
            
            x = df["real_demand"]
            y = df["q_hat"]
            bias = (y - x).mean()
            
            ax.scatter(x, y, alpha=0.4, s=15, color=COLORS[model])
            
            # 对角线
            lims = [min(x.min(), y.min()) * 0.9, max(x.max(), y.max()) * 1.05]
            ax.plot(lims, lims, "r--", linewidth=2)
            
            ax.set_xlabel(r"$D_t$")
            ax.set_ylabel(r"$\hat{q}_\tau$")
            ax.set_title(f"$\\tau$={tau:.2f}, Bias={bias:.1f}")
            ax.grid(alpha=0.3)
        
        plt.suptitle(f"{model.upper()}: $\\hat{{q}}_\\tau$ vs $D_t$ by $\\tau$", fontsize=14, y=1.02)
        plt.tight_layout()
        
        if save:
            plt.savefig(os.path.join(SAVE_DIR, f"stage3_q_vs_D_{model}.png"), dpi=300)
        plt.show()


# ==============================================================
# 偏差分解：验证 Bias_τ ≈ Δμ + z_τ · Δσ
# ==============================================================
def validate_bias_decomposition(all_bias_stats, stage2_results, tau_list):
    """
    验证理论公式：Bias_τ ≈ Δμ + z_τ · Δσ
    """
    print("\n" + "=" * 70)
    print("偏差分解验证：Bias_τ ≈ Δμ + z_τ · Δσ")
    print("=" * 70)
    
    z_tau = [norm.ppf(tau) for tau in tau_list]
    decomp_results = {}
    
    for model in MODELS:
        bias_vals = all_bias_stats[model]["mean_bias"].values
        delta_mu = stage2_results[model]["delta_mu"].mean()
        
        # 回归：Bias_τ = α + β · z_τ
        slope, intercept, r_value, p_value, std_err = stats.linregress(z_tau, bias_vals)
        
        decomp_results[model] = {
            "delta_mu_empirical": delta_mu,
            "intercept": intercept,
            "slope": slope,
            "R2": r_value ** 2,
            "p_value": p_value
        }
        
        print(f"\n【{model.upper()}】")
        print(f"  经验均值偏移 Δμ = {delta_mu:.2f}")
        print(f"  回归截距 (≈Δμ)  = {intercept:.2f}")
        print(f"  回归斜率 (≈Δσ)  = {slope:.2f}")
        print(f"  R²              = {r_value**2:.4f}")
        print(f"  p-value         = {p_value:.2e}")
    
    return decomp_results, z_tau


def plot_bias_vs_z_tau(all_bias_stats, z_tau, decomp_results, tau_list, save=True):
    """图8: Bias vs z_τ 线性回归图"""
    plt.figure(figsize=(10, 6))
    
    for model in MODELS:
        bias_vals = all_bias_stats[model]["mean_bias"].values
        
        # 散点
        plt.scatter(z_tau, bias_vals, s=100, color=COLORS[model],
                    label=f"{model.upper()}", zorder=3, edgecolors='white', linewidth=1)
        
        # 拟合线
        slope = decomp_results[model]["slope"]
        intercept = decomp_results[model]["intercept"]
        R2 = decomp_results[model]["R2"]
        
        x_fit = np.linspace(min(z_tau) - 0.3, max(z_tau) + 0.3, 100)
        plt.plot(x_fit, intercept + slope * x_fit, "--", color=COLORS[model],
                 linewidth=2, alpha=0.7)
    
    # 添加 τ 标签
    for i, tau in enumerate(tau_list):
        plt.annotate(f"τ={tau}", (z_tau[i], -5), fontsize=8, ha='center', alpha=0.6)
    
    plt.axhline(y=0, color="gray", linestyle=":", linewidth=1)
    plt.xlabel(r"$z_\tau = \Phi^{-1}(\tau)$", fontsize=13)
    plt.ylabel(r"Mean Bias: $\overline{\hat{q}_\tau - D}$", fontsize=13)
    plt.title(r"Bias Decomposition: $\mathrm{Bias}_\tau \approx \Delta\mu + z_\tau \cdot \Delta\sigma$", fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    if save:
        plt.savefig(os.path.join(SAVE_DIR, "bias_decomposition_z_tau.png"), dpi=300)
    plt.show()


# ==============================================================
# 汇总表格
# ==============================================================
def generate_summary_table(stage1_results, stage2_results, all_bias_stats, decomp_results):
    """生成三阶段验证汇总表"""
    print("\n" + "=" * 70)
    print("三阶段验证汇总表")
    print("=" * 70)
    
    rows = []
    for model in MODELS:
        row = {
            "Model": model.upper(),
            "ε̄ (Stage1)": f"{stage1_results[model]['mean_rate_bias']*100:.1f}%",
            "Δμ (Stage2)": f"{stage2_results[model]['delta_mu'].mean():.1f}",
            "Bias(τ=0.5)": f"{all_bias_stats[model][all_bias_stats[model]['tau']==0.5]['mean_bias'].values[0]:.1f}",
            "Bias(τ=0.9)": f"{all_bias_stats[model][all_bias_stats[model]['tau']==0.9]['mean_bias'].values[0]:.1f}",
            "Δσ (slope)": f"{decomp_results[model]['slope']:.1f}",
            "R²": f"{decomp_results[model]['R2']:.3f}",
        }
        rows.append(row)
    
    summary_df = pd.DataFrame(rows)
    print("\n" + summary_df.to_string(index=False))
    
    # 保存
    summary_df.to_csv(os.path.join(SAVE_DIR, "three_stage_summary.csv"), index=False)
    print(f"\n表格已保存至: {SAVE_DIR}/three_stage_summary.csv")
    
    return summary_df


def print_causal_chain_explanation():
    """打印因果链解释"""
    print("\n" + "=" * 70)
    print("因果链总结：三阶段放大 → 四张图现象")
    print("=" * 70)
    print("""
    ┌────────────────────────────────────────────────────────────────┐
    │                    三阶段误差放大机制                           │
    ├────────────────────────────────────────────────────────────────┤
    │                                                                │
    │  Stage 1: 概率高估                                             │
    │  ─────────────────                                             │
    │  RF 的叶节点频率机制 → 真实 p≈0 被估成 0.1-0.3                  │
    │  验证指标: 日级发血率偏差 ε̄ > 0                                │
    │                    ↓                                           │
    │  Stage 2: 均值右移                                             │
    │  ─────────────────                                             │
    │  Δμ = Σ w_j · ε_j  → 权重放大偏差                              │
    │  验证指标: Δμ = μ̂ - D > 0                                      │
    │                    ↓                                           │
    │  Stage 3: 分位数偏差放大                                       │
    │  ─────────────────────                                         │
    │  Bias_τ ≈ Δμ + z_τ · Δσ                                        │
    │  z_τ 随 τ 增大 → 高 τ 偏差爆炸                                  │
    │                    ↓                                           │
    │  ┌──────────────────────────────────────────────────────────┐  │
    │  │ 四张图现象解释：                                          │  │
    │  │                                                          │  │
    │  │ • Underage ≈ 0    ← q̂ > D, 所以 (D-q̂)⁺ = 0              │  │
    │  │ • Overage 爆炸    ← q̂ > D, 所以 (q̂-D)⁺ 很大             │  │
    │  │ • Cost: RF > SAA  ← Overage 成本主导                     │  │
    │  │ • P(τ) 随 τ 暴跌  ← 高 τ 时 Bias 被 z_τ 放大              │  │
    │  └──────────────────────────────────────────────────────────┘  │
    │                                                                │
    └────────────────────────────────────────────────────────────────┘
    """)


# ==============================================================
# 主程序
# ==============================================================
def main():
    print("\n" + "=" * 70)
    print("三阶段误差放大机制 - 完整验证")
    print("=" * 70)
    
    # ==================== Stage 1 ====================
    stage1_results = validate_stage1(MODELS)
    plot_stage1_prob_distribution(stage1_results)
    plot_stage1_rate_bias(stage1_results)
    plot_stage1_rate_scatter(stage1_results)
    
    # ==================== Stage 2 ====================
    stage2_results = validate_stage2(MODELS)
    plot_stage2_delta_mu_distribution(stage2_results)
    plot_stage2_pred_vs_real(stage2_results)
    
    # ==================== Stage 3 ====================
    all_bias_stats, all_daily_bias = validate_stage3(MODELS, TAU_LIST)
    plot_stage3_bias_vs_tau(all_bias_stats)
    plot_stage3_q_vs_D_facet(MODELS, TAU_LIST)
    
    # ==================== 偏差分解 ====================
    decomp_results, z_tau = validate_bias_decomposition(all_bias_stats, stage2_results, TAU_LIST)
    plot_bias_vs_z_tau(all_bias_stats, z_tau, decomp_results, TAU_LIST)
    
    # ==================== 汇总 ====================
    summary_df = generate_summary_table(stage1_results, stage2_results, all_bias_stats, decomp_results)
    print_causal_chain_explanation()
    
    print("\n" + "=" * 70)
    print(f"验证完成！所有图表已保存至: {SAVE_DIR}")
    print("=" * 70)
    
    return {
        "stage1": stage1_results,
        "stage2": stage2_results,
        "stage3_stats": all_bias_stats,
        "decomp": decomp_results,
        "summary": summary_df
    }


if __name__ == "__main__":
    results = main()