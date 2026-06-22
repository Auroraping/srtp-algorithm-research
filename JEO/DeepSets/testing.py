"""
===============================================================
    evaluating.py — Evaluate Final DeepSets Models on Test Set
    Author: YourName
===============================================================
"""

import os
import sys
import torch
import pandas as pd
from ast import literal_eval

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.append(ROOT)

from model.deepsets import DeepSetsNewsvendor
from scripts.evaluator import evaluate_test


def build_model_from_row(row, input_dim):
    return DeepSetsNewsvendor(
        input_dim=input_dim,
        phi_hidden=literal_eval(row["phi_hidden"]),
        hidden_dim=int(row["hidden_dim"]),
        rho_hidden=literal_eval(row["rho_hidden"]),
        out_dim=1,
        pooling=row["pooling"]
    )


if __name__ == "__main__":
    print("\n========== Final Evaluation on TEST Set ==========\n")

    # ------------------- 路径准备 -------------------
    data_dir = os.path.join(ROOT, "data", "processed")
    test_fp = os.path.join(data_dir, "test_data.csv")

    grid_dir = os.path.join(ROOT, "experiments", "grid_results")
    summary_fp = os.path.join(grid_dir, "final_tau_summary.csv")

    output_dir = os.path.join(ROOT, "outputs")
    model_dir = os.path.join(output_dir, "models")
    test_dir = os.path.join(output_dir, "test_results")

    os.makedirs(test_dir, exist_ok=True)

    # ------------------- 数据加载 -------------------
    df_summary = pd.read_csv(summary_fp)
    df_test = pd.read_csv(test_fp)

    feature_cols = [
        'RHD血型','科室名称','输血要求','血液大类',
        '血红蛋白','血小板','凝血酶原时间','红细胞压积',
        '活化部分凝血活酶时间','delta','weight'
    ]
    time_col = "decision_day"
    label_col = "real_demand"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device = {device}\n")

    results = []

    # ------------------- 对每个 τ 的最终模型进行测试 -------------------
    for _, row in df_summary.iterrows():

        tau = float(row["tau"])
        model_path = os.path.join(model_dir, f"tau_{tau:.2f}.pth")

        print(f"\n==== Evaluating τ = {tau:.2f} ====")

        # 构建模型（结构必须与训练一致）
        model = build_model_from_row(row, input_dim=len(feature_cols))
        model.load_state_dict(torch.load(model_path, map_location=device))

        # 评估（现在多返回一个 daily_df）
        log_file = os.path.join(test_dir, f"test_tau_{tau:.2f}.log")

        test_loss, under, over, daily_df = evaluate_test(
            model=model,
            df_test=df_test,
            time_col=time_col,
            feature_cols=feature_cols,
            label_col=label_col,
            tau=tau,
            device=device
        )

        # 保存每个 τ 的日级成本明细
        daily_csv_fp = os.path.join(
            test_dir,
            f"jeo_daily_cost_tau_{tau:.2f}.csv"
        )
        daily_df.to_csv(daily_csv_fp, index=False)
        print(f"✔ Daily JEO cost saved to: {daily_csv_fp}")

        results.append({
            "tau": tau,
            "test_loss": test_loss,
            "under_cost": under,
            "over_cost": over,
            "model_path": model_path,
            "daily_csv": daily_csv_fp   # 把路径也写进 summary
        })

    # ------------------- 保存测试结果 summary -------------------
    df_results = pd.DataFrame(results).sort_values("tau")
    csv_fp = os.path.join(test_dir, "jeo_summry.csv")
    df_results.to_csv(csv_fp, index=False)

    print("\n========== Final Test Results ==========")
    print(df_results)
    print(f"Saved summary to: {csv_fp}")
