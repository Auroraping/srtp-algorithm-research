import os
import numpy as np
import pandas as pd

# ==========================================================
# 路径设置（与 grid_search、train_best_rf 对齐）
# ==========================================================
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR  = os.path.join(ROOT, "random_forests")
os.makedirs(OUT_DIR, exist_ok=True)

rf_prob_path = os.path.join(OUT_DIR, "rf_probs.csv")     # RF 概率预测
test_path    = os.path.join(DATA_DIR, "test_data.csv")   # 测试集真实数据

# ==========================================================
# FFT 求权重泊松二项分布
# ==========================================================
def weighted_poisson_binomial_fft(p_list, w_list):
    """
    p_list: 每个申请预测概率 p_ij
    w_list: 每个申请对应 weight（整数）
    输出：pmf[0..sum(weights)]
    """
    p = np.asarray(p_list).ravel()
    w = np.asarray(w_list).ravel()

    assert p.shape == w.shape
    if not np.allclose(w, np.round(w)):
        raise ValueError("权重必须为整数")

    w = w.astype(np.int64)
    total_weight = w.sum()

    if total_weight == 0:
        return np.array([1.0])

    # FFT 长度取最近 2 次幂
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
# 计算(报童模型的) left-continuous quantile
# ==========================================================    
def get_quantile(pmf, τ):
    """
    q* = min{x : F(x) >= τ}
    报童模型的 left-continuous quantile
    """
    cdf = np.cumsum(pmf)
    return int(np.searchsorted(cdf, τ, side="left"))


# ==========================================================
# 计算 SEO 在测试集上的报童成本
# ==========================================================
def evaluate_seo_cost(rf_df, true_df, τ):
    """
    rf_df: 每条申请的 rf_prob、weight、decision_day
    true_df: test_data.csv（真实发血）
    τ: 报童分位点 = c_p / (c_p + c_h)
    可比性限制 cp + ch = 1 所以 c_p = τ, c_h = 1 - τ
    """
    c_p = τ
    c_h = 1 - τ

    # ----------------------------------------------------------
    # 日期标准化
    # ----------------------------------------------------------
    rf_df["decision_day"] = pd.to_datetime(rf_df["decision_day"]).dt.date
    true_df["decision_day"] = pd.to_datetime(true_df["decision_day"]).dt.date

    # ----------------------------------------------------------
    # 所有测试天
    # ----------------------------------------------------------
    all_days = sorted(true_df["decision_day"].unique())

    records = []

    for day in all_days:
        rf_day = rf_df[rf_df["decision_day"] == day]

        # 若当天没有任何 RF 申请 → 需求=0
        if len(rf_day) == 0:
            q_hat = 0
        else:
            p_list = rf_day["rf_prob"].values
            w_list = rf_day["weight"].values
            pmf_rf = weighted_poisson_binomial_fft(p_list, w_list)
            q_hat = get_quantile(pmf_rf, τ)

        # 真实需求
        true_df_day = true_df[true_df["decision_day"] == day]
        d_true = true_df_day["tag"] @ true_df_day["weight"]

        # 报童成本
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
# 输出测试集日期范围
# ==========================================================
def print_test_date_range(test_df):
    """
    输出测试集的日期范围与天数
    test_df 必须包含字段：decision_day
    """

    # 统一转换为日期
    test_df["decision_day"] = pd.to_datetime(test_df["decision_day"]).dt.date

    days = sorted(test_df["decision_day"].unique())

    start = days[0]
    end = days[-1]
    num_days = len(days)

    print("\n================= 测试集日期范围 =================")
    print(f"📅 覆盖天数：{num_days} 天")
    print(f"🗓 期间：{start}  ——  {end}")
    print("=================================================\n")


# ==========================================================
# 主程序
# ==========================================================
rf_df = pd.read_csv(rf_prob_path)
true_df = pd.read_csv(test_path)
print_test_date_range(true_df)

tau_list = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]  #  τ 值敏感性分析

print(">>> Evaluating SEO cost on test set ...")

summary_records = []

for τ in tau_list:
    print("\n===================================================")
    print(f"🔍 正在评估 τ = {τ} ...")

    total_cost, avg_cost, daily_df = evaluate_seo_cost(
        rf_df=rf_df,
        true_df=true_df,
        τ=τ
    )

    # 打印结果
    print(f"✅ SEO 测试集总成本 (τ={τ}): {total_cost}")
    print(f"✅ SEO 测试集平均成本 (τ={τ}): {avg_cost}")

    # 保存每日成本明细
    out_path = os.path.join(OUT_DIR, "results", f"seo_daily_cost_tau_{τ:.2f}.csv")
    daily_df.to_csv(out_path, index=False)
    print(f"✔ 每日成本明细已保存到: {out_path}")

    # ---- 收集 summary 记录 ----
    summary_records.append({
        "tau": τ,
        "total_cost": total_cost,
        "avg_cost": avg_cost,
        "daily_cost_path": out_path
    })

# ==========================================================
# 保存最终 summary
# ==========================================================
summary_df = pd.DataFrame(summary_records).sort_values("tau")

summary_path = os.path.join(OUT_DIR, "results", "seo_summary.csv")
summary_df.to_csv(summary_path, index=False)

print("\n================= SEO Summary 已保存 =================")
print(f"📄 路径: {summary_path}")
print("=======================================================\n")