import os
import numpy as np
import pandas as pd

# ==========================================================
# 路径设置（按你的目录）
# ==========================================================
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR  = os.path.join(ROOT, "knn")
os.makedirs(OUT_DIR, exist_ok=True)

# ⭐ KNN 概率预测文件
knn_prob_path = os.path.join(OUT_DIR, "knn_probs.csv")

# 测试集真实数据
test_path = os.path.join(DATA_DIR, "test_data.csv")


# ==========================================================
# FFT 求权重泊松二项分布
# ==========================================================
def weighted_poisson_binomial_fft(p_list, w_list):
    p = np.asarray(p_list).ravel()
    w = np.asarray(w_list).ravel()

    assert p.shape == w.shape
    if not np.allclose(w, np.round(w)):
        raise ValueError("weights must be integers")

    w = w.astype(np.int64)
    total_weight = w.sum()

    if total_weight == 0:
        return np.array([1.0])

    N = 1 << int(total_weight).bit_length()

    pmf = np.zeros(N)
    pmf[0] = 1.0

    for pi, wi in zip(p, w):
        if wi == 0:
            continue
        kernel = np.zeros(N)
        kernel[0] = 1 - pi
        kernel[wi] = pi

        pmf_fft = np.fft.rfft(pmf)
        kernel_fft = np.fft.rfft(kernel)
        pmf = np.fft.irfft(pmf_fft * kernel_fft, n=N)
        pmf = np.maximum(pmf, 0)

    pmf = pmf[:total_weight + 1]
    pmf /= pmf.sum()
    return pmf


# ==========================================================
# left-continuous quantile（报童 q*）
# ==========================================================
def get_quantile(pmf, tau):
    cdf = np.cumsum(pmf)
    return int(np.searchsorted(cdf, tau, side="left"))


# ==========================================================
# KNN-SEO 测试集成本
# ==========================================================
def evaluate_seo_cost(knn_df, true_df, tau):

    c_p = tau
    c_h = 1 - tau

    knn_df["decision_day"] = pd.to_datetime(knn_df["decision_day"]).dt.date
    true_df["decision_day"] = pd.to_datetime(true_df["decision_day"]).dt.date

    all_days = sorted(true_df["decision_day"].unique())

    records = []

    for day in all_days:
        df_day = knn_df[knn_df["decision_day"] == day]

        if len(df_day) == 0:
            q_hat = 0
        else:
            p_list = df_day["knn_prob"].values
            w_list = df_day["weight"].values
            pmf = weighted_poisson_binomial_fft(p_list, w_list)
            q_hat = get_quantile(pmf, tau)

        true_day = true_df[true_df["decision_day"] == day]
        d_true = true_day["tag"] @ true_day["weight"]

        shortage_cost = c_p * max(0, d_true - q_hat)
        holding_cost  = c_h * max(0, q_hat - d_true)
        cost = shortage_cost + holding_cost

        records.append({
            "decision_day": day,
            "q_hat": q_hat,
            "real_demand": d_true,
            "shortage_cost": shortage_cost,
            "holding_cost": holding_cost,
            "cost": cost
        })

    df = pd.DataFrame(records).sort_values("decision_day")
    total_cost = df["cost"].sum()
    avg_cost = df["cost"].mean()

    return total_cost, avg_cost, df


# ==========================================================
# 打印测试日期范围
# ==========================================================
def print_test_date_range(test_df):
    test_df["decision_day"] = pd.to_datetime(test_df["decision_day"]).dt.date
    days = sorted(test_df["decision_day"].unique())
    print("\n================= 测试集日期范围 =================")
    print(f"📅 覆盖天数：{len(days)} 天")
    print(f"📅 起止：{days[0]} —— {days[-1]}")
    print("=================================================\n")


# ==========================================================
# 主程序
# ==========================================================
knn_df = pd.read_csv(knn_prob_path)
true_df = pd.read_csv(test_path)

print_test_date_range(true_df)

tau_list = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]

print(">>> Evaluating KNN-SEO on test set ...")

summary_records = []

# ⭐ 每个 τ 单独计算
for tau in tau_list:
    print("\n===================================================")
    print(f"🔍 Evaluating τ = {tau} ...")

    total_cost, avg_cost, daily_df = evaluate_seo_cost(
        knn_df=knn_df,
        true_df=true_df,
        tau=tau
    )

    print(f"✅ KNN-SEO 总成本 (τ={tau}): {total_cost}")
    print(f"✅ KNN-SEO 平均成本 (τ={tau}): {avg_cost}")

    # 保存 daily csv
    result_path = os.path.join(OUT_DIR, "results", f"knn_seo_daily_cost_tau_{tau:.2f}.csv")
    os.makedirs(os.path.dirname(result_path), exist_ok=True)
    daily_df.to_csv(result_path, index=False)

    summary_records.append({
        "tau": tau,
        "total_cost": total_cost,
        "avg_cost": avg_cost,
        "daily_cost_path": result_path
    })

# 保存 summary
summary_df = pd.DataFrame(summary_records).sort_values("tau")
summary_path = os.path.join(OUT_DIR, "results", "knn_seo_summary.csv")
summary_df.to_csv(summary_path, index=False)

print("\n================= KNN-SEO Summary Saved =================")
print(f"📄 路径: {summary_path}")
print("=======================================================\n")
