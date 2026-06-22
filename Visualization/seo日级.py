import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as mcolors

# ============================================================
# 路径
# ============================================================
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TEST_FP = os.path.join(ROOT, "SEO", "data", "test_data.csv")
SEO_DIR = os.path.join(ROOT, "SEO", "random_forests", "results")
JEO_DIR = os.path.join(ROOT, "JEO", "DeepSets", "outputs", "test_results")

OUT_DIR = os.path.join(ROOT, "Visualization")
os.makedirs(OUT_DIR, exist_ok=True)

tau_list = [0.70]

# ============================================================
# 读取真实需求
# ============================================================
df_true = pd.read_csv(TEST_FP)
df_true["decision_day"] = pd.to_datetime(df_true["decision_day"]).dt.date

days = sorted(df_true["decision_day"].unique())
day_index = list(range(len(days)))

real_D = []
for day in days:
    D_t = (df_true[df_true["decision_day"] == day]["tag"]
           * df_true[df_true["decision_day"] == day]["weight"]).sum()
    real_D.append(D_t)
real_D = np.array(real_D)

# ============================================================
# 读取 SEO 各 τ 的 q_hat
# ============================================================
seo_q = {}

for tau in tau_list:
    df_tau = pd.read_csv(os.path.join(SEO_DIR, f"seo_daily_cost_tau_{tau:.2f}.csv"))
    df_tau["decision_day"] = pd.to_datetime(df_tau["decision_day"]).dt.date
    
    q_list = []
    for day in days:
        q_list.append(df_tau[df_tau["decision_day"] == day]["q_hat"].values[0])

    seo_q[tau] = np.array(q_list)

# ============================================================
# 读取 JEO q_hat
# ============================================================
jeo_q = {}

for tau in tau_list:
    df_tau = pd.read_csv(os.path.join(JEO_DIR, f"jeo_daily_cost_tau_{tau:.2f}.csv"))
    df_tau["decision_day"] = pd.to_datetime(df_tau["decision_day"]).dt.date

    q_list = []
    for day in days:
        q_list.append(df_tau[df_tau["decision_day"] == day]["q_hat"].values[0])

    jeo_q[tau] = np.array(q_list)


# ============================================================
# 绘图（Time Series）
# ============================================================
plt.figure(figsize=(14,6))

# === Real Demand ===
plt.plot(day_index, real_D,
         color="black", linewidth=2.2,
         label="Real Demand $D_t$")

# === SEO (多 τ) ===
cmap = cm.get_cmap("plasma", len(tau_list))
norm = mcolors.Normalize(vmin=min(tau_list), vmax=max(tau_list))

for tau in tau_list:
    plt.plot(day_index, seo_q[tau],
             linewidth=1.1,
             alpha=0.6,
             color=cmap(norm(tau)),
             label=f"SEO $q_{{\\tau={tau:.2f}}}$")

# === JEO (多 τ，颜色统一用绿色序列) ===
for tau in tau_list:
    plt.plot(day_index, jeo_q[tau],
             linewidth=1.6,
             alpha=0.9,
             color="tab:green",
             label=f"JEO $q_{{\\tau={tau:.2f}}}$" if tau==tau_list[0] else None)

# === Labeling ===
plt.xlabel("Day Index", fontsize=14)
plt.ylabel("Demand / Quantile", fontsize=14)
plt.title("SEO vs JEO Predicted Quantiles over Days", fontsize=16, pad=10)
plt.grid(alpha=0.25)

plt.legend(loc="upper right", fontsize=10)
plt.tight_layout()

save_path = os.path.join(OUT_DIR, "seo_jeo_quantiles_over_days.png")
plt.savefig(save_path, dpi=300)
plt.show()

print("Saved to:", save_path)
