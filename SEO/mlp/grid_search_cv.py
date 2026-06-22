import os
import json
import pandas as pd
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier

RANDOM = 42

# ==========================================================
# 路径设置
# ==========================================================
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR  = os.path.join(ROOT, "mlp")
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
# Pipeline: StandardScaler + MLP
# ==========================================================
mlp_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", MLPClassifier(
        max_iter=300,            # early_stopping=True 会自动提前停止
        early_stopping=True,
        random_state=RANDOM
    ))
])


# ==========================================================
# 参数空间（核心优化后的网格）
# ==========================================================
param_grid = {
    "clf__hidden_layer_sizes": [
        (32,), (64,), (128,), (256,),
        (128, 64),
        (256, 128),
        (128, 64, 32)
    ],

    "clf__activation": ["relu", "tanh"],

    # L2 正则强度：适配 114k 大数据量
    "clf__alpha": [1e-4, 1e-3, 1e-2],

    # 学习率：必须偏小，否则会震荡
    "clf__learning_rate_init": [1e-3, 3e-4, 1e-4],
}

grid_size = (
    len(param_grid["clf__hidden_layer_sizes"]) *
    len(param_grid["clf__activation"]) *
    len(param_grid["clf__alpha"]) *
    len(param_grid["clf__learning_rate_init"])
)
print(f">>> Grid size = {grid_size}\n")  # 7 × 2 × 3 × 3 = 126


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
    estimator=mlp_pipe,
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
        "rank_test_score": "auc_rank",
    }
)

grid_summary = grid_summary.sort_values("auc_mean", ascending=False)

summary_path = os.path.join(OUT_DIR, "mlp_grid_summary.csv")
grid_summary.to_csv(summary_path, index=False)
print(f"\n>>> Grid summary saved to {summary_path}")


# ==========================================================
# 保存最优参数
# ==========================================================
best_params_path = os.path.join(OUT_DIR, "best_params.json")
with open(best_params_path, "w") as f:
    json.dump(best_params, f, indent=4)

print("\n>>> best_params.json saved.")
print("=======================================================\n")
