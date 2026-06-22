"""
===================================================================
  evaluator.py — Evaluate DeepSets model on Test Set
  Author: YourName

  IMPORTANT:
    Evaluation MUST use "hard" Newsvendor loss with normalized
        c_p = τ
        c_h = 1 - τ
    This ensures consistent business-level comparability.
===================================================================
"""

import torch
import pandas as pd
from torch.utils.data import DataLoader
from tqdm import tqdm

from utils.dataset import DailySetDataset, collate_fn, build_daily_sets_from_df
from model.losses import NewsvendorLoss


def evaluate_test(model, df_test, time_col, feature_cols, label_col,
                  tau, device):
    """
    Parameters:
        model        : trained DeepSets model
        df_test      : DataFrame
        time_col     : grouping column (e.g. 'decision_day')
        feature_cols : feature names
        label_col    : aggregated label (daily true demand)
        tau          : target quantile τ
        device       : 'cuda' or 'cpu'

    Returns:
        test_loss_avg (float)  : 平均 hard newsvendor loss
        under_cost_avg (float) : 平均欠供成本（按天）
        over_cost_avg  (float) : 平均超供成本（按天）
        daily_df (DataFrame)   : 日级结果明细：
            ['decision_day', 'q_hat', 'real_demand',
             'shortage_cost', 'holding_cost', 'cost']
    """

    c_p, c_h = tau, 1 - tau  # normalized costs

    # --------- Build daily groups (features & labels) ----------
    daily_sets, daily_labels = build_daily_sets_from_df(
        df_test, time_col, feature_cols, label_col
    )

    # 注意：这里默认 build_daily_sets_from_df 的顺序
    # 与 df_test 按 time_col 排序后 groupby 的顺序一致
    # 我们单独取出有序的日期列表，用来拼回日级结果
    # （如果你在 build_daily_sets_from_df 里已经 sort 了，
    #  这里效果是对齐的）
    day_list = (
        df_test[[time_col]]
        .drop_duplicates()
        .sort_values(time_col)[time_col]
        .tolist()
    )

    assert len(day_list) == len(daily_labels), \
        "day_list 与 daily_labels 长度不一致，请检查 time_col / build_daily_sets_from_df 的顺序逻辑"

    test_loader = DataLoader(
        DailySetDataset(daily_sets, daily_labels),
        batch_size=16, shuffle=False, collate_fn=collate_fn
    )

    # Hard newsvendor loss for evaluation
    criterion = NewsvendorLoss(tau, loss_type="hard")

    total_loss = 0.0
    n_total = 0

    under_cost_total = 0.0
    over_cost_total = 0.0

    # 为了构造日级输出，收集所有 y_true / y_pred
    all_y_true = []
    all_y_pred = []

    model.eval()
    model.to(device)

    with torch.no_grad():
        for X_pad, mask, y in tqdm(test_loader, desc="Evaluating on Test"):

            X_pad, mask, y = X_pad.to(device), mask.to(device), y.to(device)

            y_pred = model(X_pad, mask)  # shape: [B, 1] or [B]
            y_pred = y_pred.view(-1)     # [B]
            y = y.view(-1)               # [B]

            loss = criterion(y_pred, y)

            batch_size = y.size(0)

            total_loss += loss.item() * batch_size
            n_total += batch_size

            # Cost decomposition (per-sample, 再求和)
            mask_short = (y_pred < y).float()
            mask_over  = 1.0 - mask_short

            under_cost_total += (c_p * (y - y_pred) * mask_short).sum().item()
            over_cost_total  += (c_h * (y_pred - y) * mask_over).sum().item()

            # 收集用于日级输出
            all_y_true.extend(y.cpu().tolist())
            all_y_pred.extend(y_pred.cpu().tolist())

    # --------- 日级 DataFrame 构造 ---------
    assert len(all_y_true) == len(day_list), \
        "all_y_true 与 day_list 长度不一致，检查 DataLoader / shuffle=False 等配置"

    records = []
    for day, d_true, q_hat in zip(day_list, all_y_true, all_y_pred):
        d_true = float(d_true)
        q_hat = float(q_hat)

        shortage_cost = c_p * max(0.0, d_true - q_hat)
        holding_cost  = c_h * max(0.0, q_hat - d_true)
        cost = shortage_cost + holding_cost

        records.append({
            "decision_day": day,
            "q_hat": q_hat,
            "real_demand": d_true,
            "shortage_cost": shortage_cost,
            "holding_cost": holding_cost,
            "cost": cost
        })

    daily_df = pd.DataFrame(records).sort_values("decision_day")

    # --------- 汇总指标（按天平均） ---------
    test_loss_avg = total_loss / n_total
    under_cost_avg = under_cost_total / n_total
    over_cost_avg = over_cost_total / n_total

    print("\n================ Test Report ================")
    print(f"Hard Test Loss (avg) : {test_loss_avg:.4f}")
    print(f"Underage Cost (avg)  : {under_cost_avg:.4f}")
    print(f"Overage  Cost (avg)  : {over_cost_avg:.4f}")
    print("==============================================")

    return test_loss_avg, under_cost_avg, over_cost_avg, daily_df
