import os
import numpy as np
import pandas as pd

# ==========================================================
# 路径设置：本脚本放在 srtp工程/SAA/ 下
# ==========================================================
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(THIS_DIR)                         # srtp工程 根目录
SEO_DATA_DIR = os.path.join(ROOT, "SEO", "data")
OUT_DIR = os.path.join(THIS_DIR, "results")
os.makedirs(OUT_DIR, exist_ok=True)

train_path = os.path.join(SEO_DATA_DIR, "train_data.csv")
test_path  = os.path.join(SEO_DATA_DIR, "test_data.csv")


# ==========================================================
# 工具函数：按天汇总真实需求
# ==========================================================
def build_daily_demand(df):
    """
    输入：SEO 风格的明细表（每行一条申请）
        必须包含: decision_day, tag, weight
    输出：DataFrame，按天聚合后的真实需求
        columns: decision_day, real_demand
    """
    df = df.copy()
    df["decision_day"] = pd.to_datetime(df["decision_day"]).dt.date
    # 每条申请真实需求 = tag * weight
    df["real_demand"] = df["tag"] * df["weight"]
    daily = (
        df.groupby("decision_day", as_index=False)["real_demand"]
          .sum()
          .sort_values("decision_day")
    )
    return daily


# ==========================================================
# 经验分位数（左连续）：q* = min{x: F(x) >= tau}
# ==========================================================
def empirical_quantile(values, tau):
    """
    values: 1D array-like (daily demand samples on TRAIN)
    tau   : in (0,1)
    返回：左连续经验分位数
    """
    arr = np.sort(np.asarray(values))
    n = len(arr)
    # 经验CDF: F(k) = (#<=k)/n
    # 左连续分位：第 ceil(tau * n) 个样本
    idx = int(np.ceil(tau * n)) - 1
    idx = max(0, min(idx, n - 1))
    return float(arr[idx])


# ==========================================================
# 计算在 TEST 上的 SAA 报童成本（固定 q）
# ==========================================================
def evaluate_saa_on_test(daily_test, q_star, tau):
    """
    daily_test: DataFrame with columns [decision_day, real_demand]
    q_star    : 从训练集经验分布得到的订货量
    tau       : newsvendor quantile
    返回：avg_cost, under_cost_avg, over_cost_avg, daily_df
    """
    c_p, c_h = tau, 1 - tau

    d = daily_test["real_demand"].values
    q = q_star

    shortage = np.maximum(0.0, d - q)
    overage  = np.maximum(0.0, q - d)

    shortage_cost = c_p * shortage
    holding_cost  = c_h * overage
    cost = shortage_cost + holding_cost

    daily_df = daily_test.copy()
    daily_df["q_hat"] = q
    daily_df["shortage_cost"] = shortage_cost
    daily_df["holding_cost"]  = holding_cost
    daily_df["cost"] = cost

    avg_cost = float(cost.mean())
    under_avg = float(shortage_cost.mean())
    over_avg  = float(holding_cost.mean())

    return avg_cost, under_avg, over_avg, daily_df


# ==========================================================
# 主程序
# ==========================================================
if __name__ == "__main__":
    print(">>> Loading SEO train/test data for SAA baseline ...")
    train_df = pd.read_csv(train_path, low_memory=False)
    test_df  = pd.read_csv(test_path, low_memory=False)

    daily_train = build_daily_demand(train_df)
    daily_test  = build_daily_demand(test_df)

    print(f"Train days: {len(daily_train)}, "
          f"{daily_train['decision_day'].min()} ~ {daily_train['decision_day'].max()}")
    print(f"Test  days: {len(daily_test)}, "
          f"{daily_test['decision_day'].min()} ~ {daily_test['decision_day'].max()}")

    # 你目前用到的 tau 列表，可以按需扩展
    tau_list = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]

    records = []

    for tau in tau_list:
        print(f"\n==== SAA for tau = {tau} ====")

        q_star = empirical_quantile(daily_train["real_demand"].values, tau)
        print(f"Train empirical quantile q* = {q_star:.3f}")

        avg_cost, under_avg, over_avg, daily_df = evaluate_saa_on_test(
            daily_test, q_star, tau
        )

        print(f"SAA Test Avg Cost     : {avg_cost:.4f}")
        print(f"SAA Under Cost (avg)  : {under_avg:.4f}")
        print(f"SAA Over  Cost (avg)  : {over_avg:.4f}")

        # 保存逐日成本（结构和 SEO 的 daily_cost 一致）
        daily_out = os.path.join(OUT_DIR, f"saa_daily_cost_tau_{tau:.2f}.csv")
        daily_df.to_csv(daily_out, index=False)
        print(f"✔ Daily SAA cost saved to: {daily_out}")

        records.append({
            "tau": tau,
            "q_train": q_star,
            "test_avg_cost": avg_cost,
            "under_cost": under_avg,
            "over_cost": over_avg
        })

    # 汇总表，用于后续画 cost / P 图
    summary_df = pd.DataFrame(records).sort_values("tau")
    summary_path = os.path.join(OUT_DIR, "saa_summry.csv")
    summary_df.to_csv(summary_path, index=False)

    print("\n===== SAA Summary =====")
    print(summary_df)
    print(f"Saved to: {summary_path}")
