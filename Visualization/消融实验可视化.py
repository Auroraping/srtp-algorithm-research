import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# =====================================================
# 路径设置
# =====================================================
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# SAA 和 JEO 路径保持不变
SAA_DIR = os.path.join(ROOT, "SAA", "results")
JEO_DIR = os.path.join(ROOT, "JEO", "DeepSets", "outputs", "test_results")

# SEO 路径：指向 experiments 根目录
SEO_EXP_DIR = os.path.join(ROOT, "SEO", "random_forests", "experiments")

# 输出目录
OUT_DIR = os.path.join(ROOT, "Visualization", "Ablation_Study")
os.makedirs(OUT_DIR, exist_ok=True)

# SEO 的三个变体文件夹名 (必须与之前的脚本生成的一致)
SEO_VARIANTS = {
    "A": "Variant_A_Aggressive",
    "B": "Variant_B_Conservative",
    "C": "Variant_C_Calibrated"
}

# =====================================================
# τ 列表
# =====================================================
tau_list = [0.50, 0.70, 0.75, 0.80, 0.85, 0.90]

# =====================================================
# 统一读取函数
# =====================================================
def load_daily_stats(method, tau, variant_key=None):
    """
    method: 'saa' / 'jeo' / 'seo'
    tau: float
    variant_key: 'A', 'B', 'C' (only for seo)
    """
    if method == "saa":
        fp = os.path.join(SAA_DIR, f"saa_daily_cost_tau_{tau:.2f}.csv")
    elif method == "jeo":
        fp = os.path.join(JEO_DIR, f"jeo_daily_cost_tau_{tau:.2f}.csv")
    elif method == "seo":
        folder_name = SEO_VARIANTS[variant_key]
        # 注意：之前的计算脚本把结果存到了 experiments/Variant_X/results/ 下
        fp = os.path.join(SEO_EXP_DIR, folder_name, "results", f"seo_daily_cost_tau_{tau:.2f}.csv")
    else:
        raise ValueError("Unknown method")

    if not os.path.exists(fp):
        print(f"Warning: File not found {fp}")
        return None, None, None

    df = pd.read_csv(fp)
    # 根据你的列名，可能是 "cost" 或 "total_cost"，这里做个兼容
    cost_col = "total_cost" if "total_cost" in df.columns else "cost"
    
    return (
        df[cost_col].mean(),
        df["shortage_cost"].mean(),
        df["holding_cost"].mean()
    )

# =====================================================
# 数据收集容器
# =====================================================
data = {
    "saa": {"cost": [], "under": [], "over": []},
    "jeo": {"cost": [], "under": [], "over": []},
    "seo_a": {"cost": [], "under": [], "over": []}, # Aggressive
    "seo_b": {"cost": [], "under": [], "over": []}, # Conservative
    "seo_c": {"cost": [], "under": [], "over": []}, # Calibrated
}

print(">>> Loading Data...")

for tau in tau_list:
    # --- SAA ---
    c, u, o = load_daily_stats("saa", tau)
    data["saa"]["cost"].append(c)
    data["saa"]["under"].append(u)
    data["saa"]["over"].append(o)

    # --- JEO ---
    c, u, o = load_daily_stats("jeo", tau)
    data["jeo"]["cost"].append(c)
    data["jeo"]["under"].append(u)
    data["jeo"]["over"].append(o)

    # --- SEO A ---
    c, u, o = load_daily_stats("seo", tau, "A")
    data["seo_a"]["cost"].append(c)
    data["seo_a"]["under"].append(u)
    data["seo_a"]["over"].append(o)

    # --- SEO B ---
    c, u, o = load_daily_stats("seo", tau, "B")
    data["seo_b"]["cost"].append(c)
    data["seo_b"]["under"].append(u)
    data["seo_b"]["over"].append(o)

    # --- SEO C ---
    c, u, o = load_daily_stats("seo", tau, "C")
    data["seo_c"]["cost"].append(c)
    data["seo_c"]["under"].append(u)
    data["seo_c"]["over"].append(o)

print(">>> Data Loaded. Plotting...")

# =====================================================
# 绘图通用设置
# =====================================================
# 定义图例样式，方便统一修改
styles = {
    "saa":   {"label": "SAA (Baseline)", "color": "black", "marker": "o", "ls": "--", "alpha": 0.6},
    "jeo":   {"label": "JEO (DeepSets)", "color": "#2ca02c", "marker": "^", "ls": "-",  "lw": 2.5}, # 绿色，加粗
    "seo_a": {"label": "SEO-A (Aggressive)", "color": "#d62728", "marker": "x", "ls": ":"},  # 红色
    "seo_b": {"label": "SEO-B (Conservative)", "color": "#9467bd", "marker": "d", "ls": ":"},  # 紫色
    "seo_c": {"label": "SEO-C (Calibrated)", "color": "#ff7f0e", "marker": "s", "ls": "-"},  # 橙色
}

def plot_metric(metric_key, title, ylabel, filename):
    plt.figure(figsize=(9, 6))
    
    # SAA
    plt.plot(tau_list, data["saa"][metric_key], **styles["saa"])
    
    # SEO Variants
    plt.plot(tau_list, data["seo_a"][metric_key], **styles["seo_a"])
    plt.plot(tau_list, data["seo_b"][metric_key], **styles["seo_b"])
    plt.plot(tau_list, data["seo_c"][metric_key], **styles["seo_c"])
    
    # JEO
    plt.plot(tau_list, data["jeo"][metric_key], **styles["jeo"])

    plt.xlabel(r"Critical Ratio $\tau$", fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.title(title, fontsize=14)
    plt.grid(alpha=0.3)
    plt.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, filename), dpi=300)
    # plt.show()
    print(f"✔ Saved: {filename}")

# =====================================================
# 1. Total Cost
# =====================================================
plot_metric("cost", "Total Cost Comparison: Ablation Study", "Avg Cost", "1_ablation_cost.png")

# =====================================================
# 2. Underage Cost (缺货)
# =====================================================
plot_metric("under", "Underage Cost Comparison", "Avg Underage Cost", "2_ablation_underage.png")

# =====================================================
# 3. Overage Cost (积压) - 重点看这个！
# =====================================================
plot_metric("over", "Overage Cost Comparison", "Avg Overage Cost", "3_ablation_overage.png")


# =====================================================
# 4. Prescriptive Power P
# =====================================================
def compute_P_list(saa_list, model_list):
    res = []
    for s, m in zip(saa_list, model_list):
        if s is None or m is None: res.append(None)
        elif s == 0: res.append(0)
        else: res.append(1 - m/s)
    return res

plt.figure(figsize=(9, 6))

# 计算 P 值
p_jeo = compute_P_list(data["saa"]["cost"], data["jeo"]["cost"])
p_seo_a = compute_P_list(data["saa"]["cost"], data["seo_a"]["cost"])
p_seo_b = compute_P_list(data["saa"]["cost"], data["seo_b"]["cost"])
p_seo_c = compute_P_list(data["saa"]["cost"], data["seo_c"]["cost"])

# 画图
plt.plot(tau_list, p_seo_a, **styles["seo_a"])
plt.plot(tau_list, p_seo_b, **styles["seo_b"])
plt.plot(tau_list, p_seo_c, **styles["seo_c"])
plt.plot(tau_list, p_jeo, **styles["jeo"])

plt.axhline(0, color="gray", linestyle="-", linewidth=1.5, label="SAA Baseline") # SAA is 0

plt.xlabel(r"Critical Ratio $\tau$", fontsize=12)
plt.ylabel(r"Prescriptive Power $P(\tau)$", fontsize=12)
plt.title("Prescriptive Power Analysis", fontsize=14)
plt.grid(alpha=0.3)
plt.legend(fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "4_ablation_P_value.png"), dpi=300)
print(f"✔ Saved: 4_ablation_P_value.png")

print("\n>>> 可视化完成！请查看 Visualization/Ablation_Study 文件夹。")