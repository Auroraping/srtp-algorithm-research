import os
import json
import pandas as pd
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier

RANDOM = 42

# ==========================================================
# 路径设置
# ==========================================================
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR  = os.path.join(ROOT, "random_forests")
os.makedirs(OUT_DIR, exist_ok=True)

train_path = os.path.join(DATA_DIR, "train_data.csv")

print(">>> Loading training data...")
train_data = pd.read_csv(train_path, low_memory=False)

X_train = train_data.drop(columns=["tag", "decision_day"])
y_train = train_data["tag"]
print(f"✔ 特征数量 = {X_train.shape[1]}")
print(f"✔ 样本数 = {len(train_data)}")
print(f"✔ 正样本比例 = {y_train.mean():.6%}（共 {y_train.sum()} 个正样本）\n")

# =========================================================
# 模型与参数空间
# =========================================================
rf = RandomForestClassifier(
    random_state=RANDOM,
    class_weight="balanced",
    n_jobs=-1
)

param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [None, 20],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2]
}

grid_size = (
    len(param_grid["n_estimators"])
    * len(param_grid["max_depth"])
    * len(param_grid["min_samples_split"])
    * len(param_grid["min_samples_leaf"])
)

print(f">>> Grid size = {grid_size}\n")


# =========================================================
# 交叉验证 —— 使用 AUC
# AUC 更适合稀疏正样本
# =========================================================
scoring = "roc_auc"

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM
)

grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    scoring=scoring,      
    cv=cv,
    verbose=2,        
    n_jobs=-1
)

# =========================================================
# 运行 Grid Search
# =========================================================
print(">>> Running Grid Search...\n")
grid_search.fit(X_train, y_train)

best_params = grid_search.best_params_
best_auc = grid_search.best_score_

print(f"✔ 最优参数: {best_params}")
print(f"✔ 最优 AUC: {best_auc:.6f}")

# =========================================================
# 保存整个网格的 AUC 结果（grid summary）
# =========================================================
cv_results = pd.DataFrame(grid_search.cv_results_)

# 只保留有用的信息：各超参 + AUC 均值/方差/排名
summary_cols = [c for c in cv_results.columns if c.startswith("param_")]
summary_cols += ["mean_test_score", "std_test_score", "rank_test_score"]

grid_summary = cv_results[summary_cols].copy()
grid_summary = grid_summary.rename(
    columns={
        "mean_test_score": "auc_mean",
        "std_test_score": "auc_std",
        "rank_test_score": "auc_rank"
    }
)

# 按 AUC 从高到低排序，方便你一眼看前几名
grid_summary = grid_summary.sort_values("auc_mean", ascending=False)

grid_summary_path = os.path.join(OUT_DIR, "rf_grid_summary.csv")
grid_summary.to_csv(grid_summary_path, index=False, encoding="utf-8")

print(f"\n>>> Grid Search 详细结果已保存到: {grid_summary_path}")
print("（包含每个参数组合的 auc_mean / auc_std / auc_rank）")


# =========================================================
# 保存最优参数
# =========================================================
best_params_path = os.path.join(OUT_DIR, "best_params.json")
with open(best_params_path, "w", encoding="utf-8") as f:
    json.dump(best_params, f, indent=4, ensure_ascii=False)

print("\n>>> 最优参数已保存到:", best_params_path)
print("=======================================================\n")
