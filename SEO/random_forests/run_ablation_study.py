import os
import json
import pandas as pd
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.ensemble import RandomForestClassifier

# ==========================================================
# 0. 全局设置 & 路径适配
# ==========================================================
RANDOM = 42
N_JOBS = -1  # 调用所有核

# 适配你的目录结构：SEO/random_forests/run_ablation_study.py
# 向上两级找到 SEO 根目录
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(CURRENT_DIR)  # SEO/
DATA_DIR = os.path.join(ROOT, "data")

# 输出目录：我们将在 random_forests 下创建一个 experiments 文件夹
BASE_OUT_DIR = os.path.join(CURRENT_DIR, "experiments")
os.makedirs(BASE_OUT_DIR, exist_ok=True)

# ==========================================================
# 1. 数据加载 (只做一次，避免重复IO)
# ==========================================================
train_path = os.path.join(DATA_DIR, "train_data.csv")

print(f">>> [Data] Loading: {train_path}")
if not os.path.exists(train_path):
    raise FileNotFoundError(f"找不到训练数据: {train_path}")

train_data = pd.read_csv(train_path, low_memory=False)

# 排除非特征列 (保持和你原有逻辑一致)
# 假设你的 drop 列表是 ["tag", "decision_day"]，如有其他列请自行添加
drop_cols = ["tag", "decision_day"]
X_train = train_data.drop(columns=drop_cols, errors='ignore') 
y_train = train_data["tag"]

print(f"✔ 特征数量 = {X_train.shape[1]}")
print(f"✔ 样本数   = {len(train_data)}")
print(f"✔ 正样本率 = {y_train.mean():.6%} (Count: {y_train.sum()})\n")

# ==========================================================
# 2. 定义消融实验配置 (Ablation Variants)
# ==========================================================
# 这就是我们讨论的 "激进 - 保守 - 校准" 三组对照
experiments = [
    {
        "id": "Variant_A_Aggressive",
        "desc": "Original (Balanced + AUC)",
        "class_weight": "balanced",
        "scoring": "roc_auc",
        "metric_name": "auc"
    },
    {
        "id": "Variant_B_Conservative",
        "desc": "Naive (None + Accuracy)",
        "class_weight": None,
        "scoring": "accuracy",
        "metric_name": "accuracy"
    },
    {
        "id": "Variant_C_Calibrated",
        "desc": "Proposed (None + Neg Brier)",
        "class_weight": None,
        "scoring": "neg_brier_score", # 负的Brier分数，越接近0越好
        "metric_name": "neg_brier"
    }
]

# 通用参数空间 (保持你原有的设置)
param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [None, 20],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2]
}

# ==========================================================
# 3. 循环运行实验
# ==========================================================
print(f">>> 开始运行 {len(experiments)} 组消融实验...\n")

for exp in experiments:
    exp_id = exp["id"]
    cw = exp["class_weight"]
    scoring = exp["scoring"]
    
    # 为每个变体创建独立的子文件夹，防止 best_params.json 互相覆盖
    # 路径例如: SEO/random_forests/experiments/Variant_A_Aggressive/
    current_out_dir = os.path.join(BASE_OUT_DIR, exp_id)
    os.makedirs(current_out_dir, exist_ok=True)
    
    print("="*60)
    print(f"▶ 正在运行: {exp['desc']}")
    print(f"  - 文件夹: {exp_id}")
    print(f"  - 权重(class_weight): {cw}")
    print(f"  - 目标(scoring): {scoring}")
    print("="*60)

    # --- A. 初始化模型 (注入不同的 class_weight) ---
    rf = RandomForestClassifier(
        random_state=RANDOM,
        class_weight=cw,
        n_jobs=N_JOBS
    )

    # --- B. 配置 Grid Search (注入不同的 scoring) ---
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM)
    
    grid_search = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        scoring=scoring,
        cv=cv,
        verbose=1,
        n_jobs=N_JOBS
    )

    # --- C. 训练 ---
    grid_search.fit(X_train, y_train)

    # --- D. 保存结果 ---
    best_params = grid_search.best_params_
    best_score = grid_search.best_score_
    
    print(f"\n✔ [{exp_id}] 最优得分 ({scoring}): {best_score:.6f}")
    
    # 1. 保存 Grid Summary (CSV)
    cv_results = pd.DataFrame(grid_search.cv_results_)
    
    # 筛选列
    summary_cols = [c for c in cv_results.columns if c.startswith("param_")]
    summary_cols += ["mean_test_score", "std_test_score", "rank_test_score"]
    
    grid_summary = cv_results[summary_cols].copy()
    grid_summary = grid_summary.rename(columns={
        "mean_test_score": f"{exp['metric_name']}_mean",
        "std_test_score": f"{exp['metric_name']}_std",
        "rank_test_score": "rank"
    })
    
    # 排序：GridSearchCV 总是找最大值，所以无论是 AUC, Accuracy 还是 neg_brier，都是从大到小排
    grid_summary = grid_summary.sort_values(f"{exp['metric_name']}_mean", ascending=False)
    
    csv_path = os.path.join(current_out_dir, "grid_summary.csv")
    grid_summary.to_csv(csv_path, index=False, encoding="utf-8")
    
    # 2. 保存 Best Params (JSON) - 供后续 Evaluation 脚本读取
    # 我多加了一些元数据，方便你后续分析
    output_json = {
        "experiment_id": exp_id,
        "scoring_metric": scoring,
        "best_score": best_score,
        "class_weight": str(cw), # 转字符串防止 json 报错
        "best_params": best_params
    }
    
    json_path = os.path.join(current_out_dir, "best_params.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(output_json, f, indent=4, ensure_ascii=False)

    print(f"✔ 结果已保存至: {current_out_dir}\n")

print(">>> 所有消融实验运行完毕！请进行下一步 Evaluation。")