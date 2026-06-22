import os
import json
import pandas as pd
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier

RANDOM = 42

# ==========================================================
# 路径设置（与 RF / Logistic 保持一致）
# ==========================================================
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR  = os.path.join(ROOT, "knn")
os.makedirs(OUT_DIR, exist_ok=True)

train_path = os.path.join(DATA_DIR, "train_data.csv")

print(">>> Loading training data...")
train_data = pd.read_csv(train_path, low_memory=False)

X_train = train_data.drop(columns=["tag", "decision_day"])
y_train = train_data["tag"]

print(f"✔ 特征数量 = {X_train.shape[1]}")
print(f"✔ 样本数 = {len(train_data)}")
print(f"✔ 正样本比例 = {y_train.mean():.6%}\n")


# ==========================================================
# KNN 模型与参数空间
# ==========================================================
knn = KNeighborsClassifier()

param_grid = {
    "n_neighbors": [5, 10, 20, 30],
    "weights": ["uniform", "distance"],
    "metric": ["euclidean", "manhattan"]
}

grid_size = (
    len(param_grid["n_neighbors"])
    * len(param_grid["weights"])
    * len(param_grid["metric"])
)
print(f">>> Grid size = {grid_size}\n")


# ==========================================================
# AUC 作为评分指标
# ==========================================================
scoring = "roc_auc"

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM
)

grid_search = GridSearchCV(
    estimator=knn,
    param_grid=param_grid,
    scoring=scoring,
    cv=cv,
    verbose=2,
    n_jobs=-1
)


# ==========================================================
# 运行 Grid Search
# ==========================================================
print(">>> Running Grid Search...\n")
grid_search.fit(X_train, y_train)

best_params = grid_search.best_params_
best_auc = grid_search.best_score_

print(f"✔ 最优参数: {best_params}")
print(f"✔ 最优 AUC: {best_auc:.6f}")


# ==========================================================
# 保存 Grid Summary
# ==========================================================
cv_results = pd.DataFrame(grid_search.cv_results_)

summary_cols = [c for c in cv_results.columns if c.startswith("param_")]
summary_cols += ["mean_test_score", "std_test_score", "rank_test_score"]

grid_summary = cv_results[summary_cols].rename(
    columns={
        "mean_test_score": "auc_mean",
        "std_test_score": "auc_std",
        "rank_test_score": "auc_rank"
    }
)

grid_summary = grid_summary.sort_values("auc_mean", ascending=False)
grid_summary_path = os.path.join(OUT_DIR, "knn_grid_summary.csv")
grid_summary.to_csv(grid_summary_path, index=False)

print(f"\n>>> Grid summary saved to {grid_summary_path}")


# ==========================================================
# 保存最优参数
# ==========================================================
best_params_path = os.path.join(OUT_DIR, "best_params.json")
with open(best_params_path, "w") as f:
    json.dump(best_params, f, indent=4)

print("\n>>> best_params.json saved:", best_params_path)
print("=======================================================\n")
