"""
DeepSets-Newsvendor Grid Search (τ-parameterization)
Tau list is passed as a main-function parameter (NOT hardcoded)
"""

import os
import sys
import yaml
import torch
import pandas as pd
import itertools
from tqdm import tqdm
from torch.utils.data import DataLoader

# ---------------------------------------------------------------
# Setup project root for proper absolute imports
# ---------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT)

from model.deepsets import DeepSetsNewsvendor
from model.losses import NewsvendorLoss
from utils.dataset import DailySetDataset, build_daily_sets_from_df, collate_fn
from scripts.trainer import trainer


# ===============================================================
# Hard-loss evaluator for validation set (business strict loss)
# ===============================================================
@torch.no_grad()
def evaluate_val(model, val_loader, tau, device):
    criterion = NewsvendorLoss(tau, loss_type="hard")
    model.eval()

    total, count = 0.0, 0
    for X_pad, mask, y in val_loader:
        X_pad, mask, y = X_pad.to(device), mask.to(device), y.to(device)
        loss = criterion(model(X_pad, mask), y)
        total += loss.item() * y.size(0)
        count += y.size(0)

    return total / count


# ===============================================================
# Grid search for ONE tau
# ===============================================================
def run_grid_for_tau(
    df_train, df_val,
    feature_cols, time_col, label_col,
    config,
    tau,
    device
):
    print(f"\n========== Running Grid Search for τ={tau} ==========")

    # Hyperparam spaces
    phi_space      = config["phi_space"]
    hidden_space   = config["hidden_dim_space"]
    rho_space      = config["rho_space"]
    pooling_space  = config["pooling_space"]
    loss_space     = config["loss_space"]
    lr_space       = config["lr_space"]
    batch_space    = config["batch_space"]

    epochs         = config["epochs"]
    patience       = config["patience"]

    # -------------------------------------------------------
    # 结果目录：experiments/grid_results/
    # -------------------------------------------------------
    grid_dir = os.path.join(ROOT, "experiments", "grid_results")  
    os.makedirs(grid_dir, exist_ok=True)                          
    out_csv = os.path.join(grid_dir, f"grid_results_tau_{tau}.csv")  

    # Prepare daily Tensor lists
    train_sets, train_labels = build_daily_sets_from_df(df_train, time_col, feature_cols, label_col)
    val_sets,   val_labels   = build_daily_sets_from_df(df_val,   time_col, feature_cols, label_col)

    # Cartesian product of hyperparams EXCLUDING tau
    search_space = list(itertools.product(
        phi_space,
        hidden_space,
        rho_space,
        pooling_space,
        loss_space,
        lr_space,
        batch_space
    ))
    print(f"Hyperparam combinations = {len(search_space)}")

    results = []

    # -----------------------------------------------------------
    # Iterate each hyperparam combination
    # -----------------------------------------------------------
    for (phi_hidden, hidden_dim, rho_hidden,
         pooling, loss_type, lr, batch_size) in tqdm(search_space):

        # loaders
        train_loader = DataLoader(
            DailySetDataset(train_sets, train_labels),
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collate_fn
        )
        val_loader = DataLoader(
            DailySetDataset(val_sets, val_labels),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_fn
        )

        # Build model
        model = DeepSetsNewsvendor(
            input_dim=len(feature_cols),
            phi_hidden=phi_hidden,
            hidden_dim=hidden_dim,
            rho_hidden=rho_hidden,
            out_dim=1,
            pooling=pooling
        )

        criterion = NewsvendorLoss(tau, loss_type)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        # 临时模型路径（训练时用，之后删掉）
        temp_path = os.path.join(ROOT, "experiments", f"temp_best_tau_{tau}.pth")  # <<<

        # train（内部会保存到 temp_path，并在函数结尾 load 回 best）
        trainer(model, criterion, optimizer,
                train_loader, val_loader,
                epochs, device, patience, temp_path)

        # 此时 model 已经是 best，无需再 load_state_dict
        val_loss = evaluate_val(model, val_loader, tau, device)  # <<<

        # 网格搜索后不保留任何 pth
        if os.path.exists(temp_path):                            # <<<
            os.remove(temp_path)                                 # <<<

        # store result row
        results.append({
            "tau": tau,
            "phi_hidden": str(phi_hidden),
            "hidden_dim": hidden_dim,
            "rho_hidden": str(rho_hidden),
            "pooling": pooling,
            "loss_type": loss_type,
            "lr": lr,
            "batch_size": batch_size,
            "val_loss": val_loss
        })

    df = pd.DataFrame(results).sort_values("val_loss")
    df.to_csv(out_csv, index=False)

    return df, out_csv


# ===============================================================
# MULTI-TAU EXECUTION (MAIN ENTRY)
# tau_list is passed as a function parameter
# ===============================================================
def run_multi_tau(tau_list):
    """
    MAIN ENTRY FOR MULTIPLE TAUs
    """
    # load config
    config_path = os.path.join(ROOT, "configs", "grid.yaml")
    config = yaml.safe_load(open(config_path, "r", encoding="utf-8"))

    # load data
    data_dir = os.path.join(ROOT, "data", "processed")
    df_train = pd.read_csv(os.path.join(data_dir, "train_final.csv"))
    df_val   = pd.read_csv(os.path.join(data_dir, "val_data.csv"))

    feature_cols = [
        'RHD血型','科室名称','输血要求','血液大类',
        '血红蛋白','血小板','凝血酶原时间','红细胞压积',
        '活化部分凝血活酶时间','delta','weight'
    ]
    time_col  = "decision_day"
    label_col = "real_demand"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device =", device)

    summary_rows = []

    for tau in tau_list:
        df_tau, csv_path = run_grid_for_tau(
            df_train, df_val,
            feature_cols, time_col, label_col,
            config, tau, device
        )

        best = df_tau.iloc[0].copy()
        best["csv"] = csv_path
        summary_rows.append(best)

    summary = pd.DataFrame(summary_rows).sort_values("tau")

    # 把总 summary 也放在 experiments/grid_results/ 目录下
    grid_dir = os.path.join(ROOT, "experiments", "grid_results")   # <<<
    os.makedirs(grid_dir, exist_ok=True)                           # <<<
    summary_path = os.path.join(grid_dir, "final_tau_summary.csv") # <<<
    summary.to_csv(summary_path, index=False)                      # <<<

    print("\n========= FINAL SUMMARY =========")
    print(summary)
    print(f"Saved to {summary_path}")


# ===============================================================
# __main__ BLOCK
# You control tau_list HERE
# ===============================================================
if __name__ == "__main__":

    # ⭐⭐ 你只需要在这里改动 tau_list ⭐⭐
    tau_list = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]

    run_multi_tau(tau_list)
