import os
import json
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
RANDOM = 42

# ==========================================================
# 路径设置
# ==========================================================
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR  = os.path.join(ROOT, "random_forests")
os.makedirs(OUT_DIR, exist_ok=True)

best_params_path = os.path.join(OUT_DIR, "best_params.json")
train_path = os.path.join(DATA_DIR, "train_data.csv")
test_path = os.path.join(DATA_DIR, "test_data.csv")
distribution_path = os.path.join(OUT_DIR, "rf_probs.csv")

# ==========================================================
# 加载训练数据
# ==========================================================
print(">>> Loading training data...")
train_data = pd.read_csv(train_path, low_memory=False)
X_train = train_data.drop(columns=["tag", "decision_day"])
y_train = train_data["tag"]

print(f"✔ 特征数量 = {X_train.shape[1]}")
print(f"✔ 样本数 = {len(train_data)}")
print(f"✔ 正样本比例 = {y_train.mean():.6%}（共 {y_train.sum()} 个正样本）\n")

# ==========================================================
# 读取 Grid Search 的最优参数
# ==========================================================
print(">>> Loading best_params.json ...")
with open(best_params_path, "r", encoding="utf-8") as f:
    best_params = json.load(f)

print("✔ 读取到的最优参数:", best_params)

# ==========================================================
# 使用最优参数训练最终 RandomForest 模型
# ==========================================================
print("\n>>> Training final RandomForest with best params...")

best_rf = RandomForestClassifier(
    **best_params,          # ← 重点：使用网格搜索的参数
    random_state=RANDOM,
    class_weight="balanced",
    n_jobs=-1
)

best_rf.fit(X_train, y_train)

print("✔ 最终模型训练完成！")

# ==========================================================
# 在测试集上评估最终模型    
# ==========================================================
print(">>> Loading test data...")
test_data = pd.read_csv(test_path, low_memory=False)
X_test = test_data.drop(columns=["tag", "decision_day"])
y_test = test_data["tag"]

y_pred = best_rf.predict(X_test)
auc = roc_auc_score(y_test, best_rf.predict_proba(X_test)[:, 1])
print(f"✔ 测试集 AUC = {auc:.6f}")
print("分类报告:\n", classification_report(y_test, y_pred))

# ==========================================================
# 保存预测概率
# ==========================================================
probs = best_rf.predict_proba(X_test)[:, 1]
rf_output = pd.DataFrame({
    "decision_day": test_data["decision_day"],
    "rf_prob": probs,
    "weight": test_data["weight"]
})
rf_output.to_csv(distribution_path, index=False)
print("✅ 随机森林预测概率保存完成: rf_probs.csv")