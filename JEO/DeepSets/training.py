"""
===============================================================
    training.py — Train Final DeepSets-Newsvendor Models
    Author: YourName

    作用：
        - 读取 grid_search 的最佳超参（final_tau_summary.csv）
        - 合并 train_final.csv + val_data.csv → full_train
        - 对每个 τ 重训最终模型（使用最佳超参）
        - 保存最终模型到 outputs/models/tau_xx.pth
===============================================================
"""

import os
import sys
import torch
import pandas as pd
from ast import literal_eval
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.append(ROOT)

from model.deepsets import DeepSetsNewsvendor
from model.losses import NewsvendorLoss
from utils.dataset import DailySetDataset, build_daily_sets_from_df, collate_fn
from scripts.trainer import trainer


def build_model_from_row(row, input_dim):
    """根据 grid_search 的结果构建模型"""
    return DeepSetsNewsvendor(
        input_dim=input_dim,
        phi_hidden=literal_eval(row["phi_hidden"]),
        hidden_dim=int(row["hidden_dim"]),
        rho_hidden=literal_eval(row["rho_hidden"]),
        out_dim=1,
        pooling=row["pooling"]
    )


if __name__ == "__main__":
    print("\n========== Final Training (DeepSets JEO) ==========\n")

    # ------------------- 路径准备 -------------------
    data_dir = os.path.join(ROOT, "data", "processed")
    grid_dir = os.path.join(ROOT, "experiments", "grid_results")
    output_dir = os.path.join(ROOT, "outputs")
    model_dir = os.path.join(output_dir, "models")
    log_dir = os.path.join(output_dir, "logs")

    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    # ------------------- 读取数据 -------------------
    df_train = pd.read_csv(os.path.join(data_dir, "train_final.csv"))
    df_val = pd.read_csv(os.path.join(data_dir, "val_data.csv"))
    df_full = pd.concat([df_train, df_val], ignore_index=True)

    feature_cols = [
        'RHD血型','科室名称','输血要求','血液大类',
        '血红蛋白','血小板','凝血酶原时间','红细胞压积',
        '活化部分凝血活酶时间','delta','weight'
    ]
    time_col = "decision_day"
    label_col = "real_demand"

    # full train dataset（按天聚合）
    full_sets, full_labels = build_daily_sets_from_df(
        df_full, time_col, feature_cols, label_col
    )

    # ------------------- 读取 grid summary -------------------
    summary_fp = os.path.join(grid_dir, "final_tau_summary.csv")
    df_summary = pd.read_csv(summary_fp)

    # ------------------- 训练参数 -------------------
    config_path = os.path.join(ROOT, "configs", "grid.yaml")
    import yaml
    config = yaml.safe_load(open(config_path, "r", encoding="utf-8"))

    epochs = config["epochs"]
    patience = config["patience"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device = {device}\n")

    # ------------------- 对每个 τ 重训最终模型 -------------------
    for _, row in df_summary.iterrows():

        tau = float(row["tau"])
        lr = float(row["lr"])
        batch_size = int(row["batch_size"])
        loss_type = row["loss_type"]

        print(f"\n==== Training Final Model for τ={tau} ====")

        dataset = DailySetDataset(full_sets, full_labels)
        loader = DataLoader(dataset, batch_size=batch_size,
                            shuffle=True, collate_fn=collate_fn)

        # 构建模型
        model = build_model_from_row(row, input_dim=len(feature_cols))

        criterion = NewsvendorLoss(tau, loss_type=loss_type)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        model_path = os.path.join(model_dir, f"tau_{tau:.2f}.pth")
        log_path = os.path.join(log_dir, f"train_tau_{tau:.2f}.log")

        trainer(model, criterion, optimizer,
                loader, loader,
                epochs=epochs, device=device, patience=patience,
                save_path=model_path, save_optimizer=False,
                seed=42, log_file=log_path)

        print(f"[SAVED] Final model saved: {model_path}")

    print("\n========== All Final Models Trained ==========\n")
