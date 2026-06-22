import os
import json
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, brier_score_loss, classification_report
from sklearn.ensemble import RandomForestClassifier

# ==========================================================
# 0. 全局设置 & 路径适配
# ==========================================================
RANDOM = 42
N_JOBS = -1

# 定位到 SEO/ 根目录
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(CURRENT_DIR) 
DATA_DIR = os.path.join(ROOT, "data")
EXPERIMENTS_DIR = os.path.join(CURRENT_DIR, "experiments")

# ==========================================================
# 1. 加载数据 (Train + Test)
# ==========================================================
# 注意：这里我们使用 全量训练集 (Train) 进行最终训练，在 测试集 (Test) 上做评估
train_path = os.path.join(DATA_DIR, "train_data.csv")
test_path = os.path.join(DATA_DIR, "test_data.csv")

print(">>> [Data] Loading Training & Testing data...")
train_data = pd.read_csv(train_path, low_memory=False)
test_data = pd.read_csv(test_path, low_memory=False)

# 特征列处理
drop_cols = ["tag", "decision_day"]
X_train = train_data.drop(columns=drop_cols, errors='ignore')
y_train = train_data["tag"]

X_test = test_data.drop(columns=drop_cols, errors='ignore')
y_test = test_data["tag"]

print(f"✔ Train样本数: {len(X_train)} | Test样本数: {len(X_test)}")
print(f"✔ 真实发血率 (Test Set Base Rate): {y_test.mean():.4%}\n")

# ==========================================================
# 2. 定义要评估的变体目录
# ==========================================================
# 这些名字必须和 run_ablation_study.py 生成的文件夹一致
variants = [
    "Variant_A_Aggressive",
    "Variant_B_Conservative",
    "Variant_C_Calibrated"
]

# ==========================================================
# 3. 循环评估
# ==========================================================
print(f">>> 开始评估 {len(variants)} 个变体...\n")

for variant_name in variants:
    variant_dir = os.path.join(EXPERIMENTS_DIR, variant_name)
    json_path = os.path.join(variant_dir, "best_params.json")
    
    print("="*60)
    print(f"▶ Processing: {variant_name}")
    
    if not os.path.exists(json_path):
        print(f"❌ 错误: 找不到配置文件 {json_path}，跳过。")
        continue

    # --- A. 读取配置 ---
    with open(json_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    
    best_params = config["best_params"]
    
    # 处理 class_weight (JSON里存的是字符串 "None" 或 "balanced")
    cw_str = config.get("class_weight", "None") 
    if cw_str == "None" or cw_str is None:
        class_weight = None
    else:
        class_weight = cw_str # e.g., "balanced"

    print(f"  - Class Weight: {class_weight}")
    print(f"  - Best Params : {best_params}")

    # --- B. 重新训练模型 (Full Train) ---
    print("  - Training final model...")
    rf = RandomForestClassifier(
        **best_params,
        class_weight=class_weight, # 动态注入！
        random_state=RANDOM,
        n_jobs=N_JOBS
    )
    rf.fit(X_train, y_train)

    # --- C. 预测 (Test) ---
    # 拿到概率值
    y_prob = rf.predict_proba(X_test)[:, 1]
    y_pred = rf.predict(X_test)

    # --- D. 关键指标诊断 (Diagnosis) ---
    auc = roc_auc_score(y_test, y_prob)
    brier = brier_score_loss(y_test, y_prob)
    mean_pred = y_prob.mean()
    base_rate = y_test.mean()
    bias_ratio = mean_pred / base_rate

    print(f"\n  🔍 [诊断报告]")
    print(f"  -----------------------------")
    print(f"  1. AUC (排序能力) : {auc:.4f}")
    print(f"  2. Brier (概率准确): {brier:.4f} (越低越好)")
    print(f"  3. 平均预测概率   : {mean_pred:.4%} (真实值: {base_rate:.4%})")
    
    # 自动判断偏差方向
    if bias_ratio > 1.1:
        print(f"  👉 结论: 模型倾向于 [高估] (预测均值是真实的 {bias_ratio:.1f} 倍)")
    elif bias_ratio < 0.9:
        print(f"  👉 结论: 模型倾向于 [低估] (预测均值是真实的 {bias_ratio:.1f} 倍)")
    else:
        print(f"  👉 结论: 模型概率 [校准良好]")

    # --- E. 保存结果供下一步 FFT 使用 ---
    # 我们把预测概率和权重拼回去，保存为 rf_probs.csv
    rf_output = pd.DataFrame({
        "decision_day": test_data["decision_day"],
        "rf_prob": y_prob,
        "weight": test_data["weight"],
        "real_tag": y_test # 方便画校准曲线
    })
    
    out_csv_path = os.path.join(variant_dir, "rf_probs.csv")
    rf_output.to_csv(out_csv_path, index=False)
    print(f"\n  ✅ 预测结果已保存: {out_csv_path}")

print("\n" + "="*60)
print(">>> 所有变体评估完成！")
print("下一步：请运行 cost 计算脚本，读取各文件夹下的 rf_probs.csv 进行 FFT 卷积。")