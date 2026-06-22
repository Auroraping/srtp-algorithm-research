import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# 路径
# ============================================================
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RF_PROB_FP = os.path.join(ROOT, "SEO", "random_forests", "rf_probs.csv")
TEST_FP    = os.path.join(ROOT, "SEO", "data", "test_data.csv")

SEO_DIR = os.path.join(ROOT, "SEO", "random_forests", "results")

OUT_DIR = os.path.join(ROOT, "Visualization", "seo_pred_quantiles")
os.makedirs(OUT_DIR, exist_ok=True)

tau_list = [0.50]

# ============================================================
# 数据加载
# ============================================================
rf_df   = pd.read_csv(RF_PROB_FP)
test_df = pd.read_csv(TEST_FP)

rf_df["decision_day"]   = pd.to_datetime(rf_df["decision_day"]).dt.date
test_df["decision_day"] = pd.to_datetime(test_df["decision_day"]).dt.date

days = sorted(test_df["decision_day"].unique())

# ============================================================
# 计算预测均值 E[D_hat] = sum_j w_j * p_j
# ============================================================
pred_mean = []
real_D    = []

# SEO q_hat 存成 {tau: list}
pred_q = {tau: [] for tau in tau_list}

for day in days:
    rf_day   = rf_df[rf_df["decision_day"] == day]
    true_day = test_df[test_df["decision_day"] == day]

    # ---------- 真实需求 ----------
    D_t = (true_day["tag"] * true_day["weight"]).sum()
    real_D.append(D_t)

    # ---------- SEO 预测均值 ----------
    if len(rf_day) == 0:
        pred_mean.append(0)
    else:
        mean_t = (rf_day["weight"] * rf_day["rf_prob"]).sum()
        pred_mean.append(mean_t)

    # ---------- 每个 tau 的分位点 q_hat 从 daily CSV 读取 ----------
    for tau in tau_list:
        fp = os.path.join(SEO_DIR, f"seo_daily_cost_tau_{tau:.2f}.csv")
        df_tau = pd.read_csv(fp)
        df_tau["decision_day"] = pd.to_datetime(df_tau["decision_day"]).dt.date

        q_t = df_tau[df_tau["decision_day"] == day]["q_hat"].values[0]
        pred_q[tau].append(q_t)

# 列转 numpy
real_D = np.array(real_D)
pred_mean = np.array(pred_mean)
pred_q = {tau: np.array(v) for tau, v in pred_q.items()}

# ============================================================
# 绘图
# ============================================================
plt.figure(figsize=(9,7))

# ---- 预测均值 ----
plt.scatter(real_D, pred_mean, s=12, alpha=0.7, label="Predicted Mean")

# ---- 每个 tau 的分位点 ----
for tau in tau_list:
    plt.scatter(real_D, pred_q[tau], s=10, alpha=0.5, label=f"q_hat_tau={tau:.2f}")

# ---- 参考线 y=x ----
lim = max(real_D.max(), pred_mean.max(), *[pred_q[tau].max() for tau in tau_list])
plt.plot([0, lim], [0, lim], "--", color="red", label="y=x")

plt.xlabel("Real Daily Demand $D_t$", fontsize=12)
plt.ylabel("Predicted Mean & Quantiles", fontsize=12)
plt.title("SEO Prediction Behavior: Mean & Quantiles vs Real Demand", fontsize=14)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(os.path.join(OUT_DIR, "seo_real_vs_pred_quantiles.png"), dpi=300)
plt.show()

print("Saved to:", OUT_DIR)
