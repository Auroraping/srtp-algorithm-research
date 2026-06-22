"""
===============================================================
  模型比较可视化 — 含 Set Transformer
  统一读取各模型日级成本 → 计算指标 → 出图
  适配机器学习顶会投稿风格 (NeurIPS/ICML/ICLR)
  深度优化：视觉层次/配色/布局/细节打磨
===============================================================
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib import rcParams

# ==============================================================
# 全局路径设置（更稳健的路径处理）
# ==============================================================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(CURRENT_DIR)

DIR_MAP = {
    "saa":      os.path.join(ROOT, "SAA", "results"),
    "rf":       os.path.join(ROOT, "SEO", "random_forests", "results"),
    "logistic": os.path.join(ROOT, "SEO", "logistic", "results"),
    "knn":      os.path.join(ROOT, "SEO", "knn", "results"),
    "mlp":      os.path.join(ROOT, "SEO", "mlp", "results"),
    "jeo":      os.path.join(ROOT, "JEO", "DeepSets", "outputs", "test_results"),
    "st":       os.path.join(ROOT, "JEO", "Set_Transformer", "outputs", "test_results"),
}

SAVE_DIR = os.path.join(ROOT, "Visualization", "model_comparison_plots")
os.makedirs(SAVE_DIR, exist_ok=True)

# ==============================================================
# 文件名模式
# ==============================================================
FILENAME_MAP = {
    "saa":      "saa_daily_cost_tau_{:.2f}.csv",
    "rf":       "seo_daily_cost_tau_{:.2f}.csv",
    "logistic": "logistic_seo_daily_cost_tau_{:.2f}.csv",
    "knn":      "knn_seo_daily_cost_tau_{:.2f}.csv",
    "mlp":      "mlp_seo_daily_cost_tau_{:.2f}.csv",
    "jeo":      "jeo_daily_cost_tau_{:.2f}.csv",
    "st":       "st_daily_cost_tau_{:.2f}.csv",
}

# ==============================================================
# 顶会级样式配置（深度优化）
# 1. 核心模型（ST/DeepSets）加粗+醒目颜色，突出贡献
# 2. 基线模型淡化，形成视觉层次
# 3. 色盲友好配色，黑白打印清晰
# ==============================================================
STYLE_MAP = {
    "saa":      {"color": "#636363", "marker": "s", "ls": "--",  "lw": 1.2, "label": "SAA", "ms": 4},
    "rf":       {"color": "#3182bd", "marker": "^", "ls": "-",   "lw": 1.4, "label": "RF", "ms": 4},
    "logistic": {"color": "#9ecae1", "marker": "v", "ls": "-",   "lw": 1.4, "label": "Logistic", "ms": 4},
    "knn":      {"color": "#de2d26", "marker": "D", "ls": "-",   "lw": 1.4, "label": "KNN", "ms": 4},
    "mlp":      {"color": "#fc9272", "marker": "p", "ls": "-",   "lw": 1.4, "label": "MLP", "ms": 4},
    "jeo":      {"color": "#238b45", "marker": "o", "ls": "-",   "lw": 1.8, "label": "DeepSets", "ms": 5},
    "st":       {"color": "#6a51a3", "marker": "*", "ls": "-",   "lw": 2.0, "label": "Set Transformer", "ms": 6},
}

# ==============================================================
# 改进的加载函数（增加文件检查和容错）
# ==============================================================
def load_daily_stats(method, tau):
    dir_path = DIR_MAP[method]
    file_name = FILENAME_MAP[method].format(tau)
    file_path = os.path.join(dir_path, file_name)

    if not os.path.exists(file_path):
        print(f"[WARNING] 文件不存在：{file_path}")
        if os.path.exists(dir_path):
            existing_files = [f for f in os.listdir(dir_path) if f.endswith('.csv')]
            if existing_files:
                print(f"[INFO] 目录下存在的CSV文件：{existing_files[:5]}")
        raise FileNotFoundError(f"[ERROR] 文件不存在：{file_path}\n请检查文件路径或FILENAME_MAP配置")

    df = pd.read_csv(file_path)
    required_cols = ["cost", "shortage_cost", "holding_cost"]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"[ERROR] 文件 {file_path} 缺少列：{missing_cols}")

    return (
        df["cost"].mean(),
        df["shortage_cost"].mean(),
        df["holding_cost"].mean()
    )

# ==============================================================
# Prescriptive Power
# ==============================================================
def compute_P(saa_list, model_list):
    return [(s - m) / s if s != 0 else 0
            for s, m in zip(saa_list, model_list)]

# ==============================================================
# 顶会级全局样式初始化（适配Windows，可一键开启LaTeX）
# ==============================================================
def setup_style():
    # 如需启用LaTeX（需系统安装），将text.usetex改为True
    use_latex = False  # Windows环境建议保持False
    
    rcParams.update({
        "text.usetex": use_latex,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "SimSun"],
        "font.size": 8,               # 顶会图表标准字号
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.dpi": 300,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        
        # 视觉优化
        "axes.grid": True,
        "grid.alpha": 0.15,          # 淡化网格，突出数据
        "grid.linewidth": 0.3,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,     # 无框图例，更简洁
        "legend.handlelength": 1.5,
        "legend.columnspacing": 0.8,
        "legend.handletextpad": 0.4,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
    })

# ==============================================================
# 顶会级通用绘图函数（深度优化版）
# ==============================================================
def plot_metric_vs_tau(
    tau_list,
    metric_dict,
    ylabel,
    save_name,
    hline=None,
    hline_label=None,
):
    # 顶会标准尺寸（一页两列）
    fig, ax = plt.subplots(figsize=(6, 3.5))

    # 绘图核心逻辑
    for model_name, values in metric_dict.items():
        s = STYLE_MAP[model_name]
        ax.plot(
            tau_list, values,
            color=s["color"],
            marker=s["marker"],
            linestyle=s["ls"],
            linewidth=s["lw"],
            markersize=s["ms"],
            markeredgecolor="white",    # 白色描边提升标记辨识度
            markeredgewidth=0.4,
            markerfacecolor=s["color"],
            label=s["label"],
            zorder=3,                   # 数据层置顶
        )

    # 基线标注
    if hline is not None:
        ax.axhline(y=hline, color="#969696", ls=":", lw=1.0, alpha=0.9,
                   label=hline_label, zorder=1)

    # 坐标轴优化
    tau_label = r"$\tau$" if rcParams["text.usetex"] else "τ"
    ax.set_xlabel(f"Critical Ratio {tau_label}", labelpad=6)
    ax.set_ylabel(ylabel, labelpad=6)
    
    # 精简刻度，避免拥挤
    ax.set_xticks(tau_list[::2])
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.tick_params(axis='both', length=3, pad=3)

    # 智能图例位置
    legend_loc = "upper right" if "Cost" in ylabel else "lower right"
    ncol = 2 if len(metric_dict) > 5 else 1
    ax.legend(
        loc=legend_loc,
        ncol=ncol,
        bbox_to_anchor=(1.0, 1.0),
        framealpha=0.95
    )

    # 紧凑布局
    fig.tight_layout(pad=0.6)
    # 保存高分辨率图片
    fig.savefig(os.path.join(SAVE_DIR, save_name), dpi=600)
    
    plt.close(fig)
    print(f"  ✔  Saved → {save_name}")

# ==============================================================
# 顶会级2×2汇总图（深度优化版）
# ==============================================================
def plot_summary_2x2(
    tau_list,
    avg_costs,
    under_costs,
    over_costs,
    P_values,
    models,
    save_name="summary_2x2.png",
):
    # 顶会标准2x2布局尺寸
    fig, axes = plt.subplots(2, 2, figsize=(8, 6))
    # 优化子图间距，避免重叠
    fig.subplots_adjust(wspace=0.25, hspace=0.3)

    panels = [
        (axes[0, 0], avg_costs,   "Average Newsvendor Cost"),
        (axes[0, 1], P_values,    "Prescriptive Power (P)"),
        (axes[1, 0], over_costs,  "Average Overage Cost"),
        (axes[1, 1], under_costs, "Average Underage Cost"),
    ]

    tau_label = r"$\tau$" if rcParams["text.usetex"] else "τ"
    
    # 绘制子图
    for ax, data, ylabel in panels:
        for model_name, values in data.items():
            s = STYLE_MAP[model_name]
            ax.plot(
                tau_list, values,
                color=s["color"],
                marker=s["marker"],
                linestyle=s["ls"],
                linewidth=s["lw"],
                markersize=s["ms"],
                markeredgecolor="white",
                markeredgewidth=0.4,
                markerfacecolor=s["color"],
                label=s["label"],
                zorder=3,
            )
        
        # 子图坐标轴配置
        ax.set_xlabel(tau_label, labelpad=4)
        ax.set_ylabel(ylabel, labelpad=4)
        ax.set_xticks(tau_list[::2])
        ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
        ax.tick_params(axis='both', length=3, pad=3)
        
        # P值图添加基线
        if "Prescriptive Power" in ylabel:
            ax.axhline(y=0, color="#969696", ls=":", lw=1.0, alpha=0.9, zorder=1)

    # 统一图例（顶部多列布局，不遮挡数据）
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center",
        ncol=4,  # 4列布局，平衡美观与可读性
        bbox_to_anchor=(0.5, 1.02),
        frameon=False,
        fontsize=8
    )

    # 精简总标题
    fig.suptitle("Model Comparison on Newsvendor Cost", fontsize=11, fontweight="normal", y=1.05)
    
    # 保存高分辨率图片
    fig.savefig(os.path.join(SAVE_DIR, save_name), dpi=600, bbox_inches="tight")
    
    plt.close(fig)
    print(f"  ✔  Saved → {save_name}")

# ==============================================================
# 主流程（增加模型可用性检查）
# ==============================================================
def evaluate_and_plot(models, tau_list):
    setup_style()

    # 预检查模型文件是否存在
    available_models = []
    for m in models:
        test_tau = tau_list[0]
        dir_path = DIR_MAP[m]
        file_name = FILENAME_MAP[m].format(test_tau)
        file_path = os.path.join(dir_path, file_name)
        if os.path.exists(file_path):
            available_models.append(m)
            print(f"[INFO] 模型 {m} 可用")
        else:
            print(f"[WARNING] 模型 {m} 不可用（文件不存在）")
    
    if not available_models:
        raise ValueError("[ERROR] 没有可用的模型文件，请检查路径配置")
    models = available_models

    # 读取数据
    avg_costs   = {m: [] for m in models}
    under_costs = {m: [] for m in models}
    over_costs  = {m: [] for m in models}

    for tau in tau_list:
        print(f"[INFO] 处理 τ = {tau}")
        for m in models:
            try:
                cost, under, over = load_daily_stats(m, tau)
                avg_costs[m].append(cost)
                under_costs[m].append(under)
                over_costs[m].append(over)
            except Exception as e:
                print(f"[ERROR] 加载模型 {m} (τ={tau}) 失败：{str(e)}")
                raise

    # 计算Prescriptive Power
    P_values = {}
    if "saa" in models:
        P_values = {
            m: compute_P(avg_costs["saa"], avg_costs[m])
            for m in models if m != "saa"
        }

    # 绘制独立图表
    plot_metric_vs_tau(
        tau_list, avg_costs,
        ylabel="Average Newsvendor Cost",
        save_name="1_cost_vs_tau.png",
    )

    if P_values:
        plot_metric_vs_tau(
            tau_list, P_values,
            ylabel="Prescriptive Power (P)",
            save_name="2_P_vs_tau.png",
            hline=0.0, hline_label="SAA Baseline",
        )

    plot_metric_vs_tau(
        tau_list, over_costs,
        ylabel="Average Overage Cost",
        save_name="3_overage_vs_tau.png",
    )

    plot_metric_vs_tau(
        tau_list, under_costs,
        ylabel="Average Underage Cost",
        save_name="4_underage_vs_tau.png",
    )

    # 绘制2×2汇总图
    if P_values:
        plot_summary_2x2(
            tau_list,
            avg_costs,
            under_costs,
            over_costs,
            P_values,
            models,
            save_name="5_summary_2x2.png",
        )

# ==============================================================
# 主程序入口
# ==============================================================
if __name__ == "__main__":
    tau_list = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
    # 根据实际文件存在情况调整模型列表
    models = ["saa", "mlp", "jeo", "rf", "knn"]

    try:
        evaluate_and_plot(models, tau_list)
        print("\n[SUCCESS] 所有图表生成完成！")
        print(f"[INFO] 图表保存路径：{SAVE_DIR}")
    except Exception as e:
        print(f"\n[FATAL ERROR] 程序执行失败：{str(e)}")
        import traceback
        traceback.print_exc()