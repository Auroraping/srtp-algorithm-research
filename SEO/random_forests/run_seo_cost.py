import os
import numpy as np
import pandas as pd

# ==========================================================
# 0. 全局设置
# ==========================================================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__)) # SEO/random_forests/
ROOT = os.path.dirname(CURRENT_DIR) # SEO/
DATA_DIR = os.path.join(ROOT, "data")
EXPERIMENTS_DIR = os.path.join(CURRENT_DIR, "experiments")

# 测试集真实数据 (所有变体共用)
test_path = os.path.join(DATA_DIR, "test_data.csv")

# 三个变体文件夹名称
VARIANTS = [
    "Variant_A_Aggressive",
    "Variant_B_Conservative",
    "Variant_C_Calibrated"
]

# Tau 列表
TAU_LIST = [0.50, 0.70, 0.75, 0.80, 0.85, 0.90]

# ==========================================================
# 1. 核心算法函数 (完全复用你的逻辑)
# ==========================================================
def weighted_poisson_binomial_fft(p_list, w_list):
    """
    FFT 计算权重泊松二项分布 PMF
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

    N = 1 << int(total_weight).bit_length()

    pmf = np.zeros(N)
    pmf[0] = 1.0

    for pi, wi in zip(p, w):
        if wi == 0: continue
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

def get_quantile(pmf, tau):
    cdf = np.cumsum(pmf)
    return int(np.searchsorted(cdf, tau, side="left"))

def evaluate_seo_cost(rf_df, true_df, tau):
    """
    计算特定 tau 下的报童成本
    """
    c_p = tau
    c_h = 1 - tau

    # 日期标准化
    rf_df = rf_df.copy()
    true_df = true_df.copy()
    rf_df["decision_day"] = pd.to_datetime(rf_df["decision_day"]).dt.date
    true_df["decision_day"] = pd.to_datetime(true_df["decision_day"]).dt.date

    all_days = sorted(true_df["decision_day"].unique())
    records = []

    # 预分组加速
    rf_groups = rf_df.groupby("decision_day")
    true_groups = true_df.groupby("decision_day")

    for day in all_days:
        # 1. 预测决策 q_hat
        if day in rf_groups.groups:
            rf_day = rf_groups.get_group(day)
            p_list = rf_day["rf_prob"].values
            w_list = rf_day["weight"].values
            pmf_rf = weighted_poisson_binomial_fft(p_list, w_list)
            q_hat = get_quantile(pmf_rf, tau)
        else:
            q_hat = 0

        # 2. 真实需求 d_true
        if day in true_groups.groups:
            true_df_day = true_groups.get_group(day)
            d_true = (true_df_day["tag"] * true_df_day["weight"]).sum()
        else:
            d_true = 0

        # 3. 算成本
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
# 主程序
# ==========================================================
if __name__ == "__main__":
    print(">>> [Data] Loading Ground Truth...")
    true_df = pd.read_csv(test_path)

    print(f">>> 开始计算 {len(VARIANTS)} 个变体的成本...\n")

    for variant in VARIANTS:
        print("="*60)
        print(f"▶ Processing Variant: {variant}")
        
        # 1. 确定该变体的路径
        variant_dir = os.path.join(EXPERIMENTS_DIR, variant)
        prob_path = os.path.join(variant_dir, "rf_probs.csv")
        
        # 结果保存目录: experiments/Variant_X/results/
        # (保持和你原脚本习惯一致，单独开个 results 文件夹)
        results_dir = os.path.join(variant_dir, "results")
        os.makedirs(results_dir, exist_ok=True)

        if not os.path.exists(prob_path):
            print(f"❌ 找不到预测文件: {prob_path}，跳过。")
            continue
            
        rf_df = pd.read_csv(prob_path)
        summary_records = []

        # 2. 遍历 Tau 计算成本
        for tau in TAU_LIST:
            print(f"  - Calculating for tau = {tau:.2f} ...")
            
            total_cost, avg_cost, daily_df = evaluate_seo_cost(
                rf_df=rf_df,
                true_df=true_df,
                tau=tau
            )
            
            # --- 保存文件 1: 每日明细 ---
            # 命名格式: seo_daily_cost_tau_0.xx.csv
            daily_out_path = os.path.join(results_dir, f"seo_daily_cost_tau_{tau:.2f}.csv")
            daily_df.to_csv(daily_out_path, index=False)
            # print(f"    ✔ Saved: {os.path.basename(daily_out_path)}")

            # 记录到 summary
            summary_records.append({
                "tau": tau,
                "total_cost": total_cost,
                "avg_cost": avg_cost,
                "avg_shortage": daily_df["shortage_cost"].mean(),
                "avg_holding": daily_df["holding_cost"].mean(),
                "file_path": daily_out_path
            })

        # --- 保存文件 2: 该变体的汇总 Summary ---
        # 命名格式: seo_summary.csv
        summary_df = pd.DataFrame(summary_records).sort_values("tau")
        summary_out_path = os.path.join(results_dir, "seo_summary.csv")
        summary_df.to_csv(summary_out_path, index=False)
        
        print(f"  ✅ Summary Saved: {summary_out_path}")
        print("-" * 60)

    print("\n>>> 所有计算完成！")