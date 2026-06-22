import os
import json
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import roc_auc_score, classification_report

RANDOM = 42

# ==========================================================
# 路径设置
# ==========================================================
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR  = os.path.join(ROOT, "knn")
os.makedirs(OUT_DIR, exist_ok=True)

best_params_path = os.path.join(OUT_DIR, "best_params.json")
train_path = os.path.join(DATA_DIR, "train_data.csv")
test_path = os.path.join(DATA_DIR, "test_data.csv")
distribution_path = os.path.join(OUT_DIR, "knn_probs.csv")


# ==========================================================
# 加载训练数据
# ==========================================================
print(">>> Loading training data...")
train_data = pd.read_csv(train_path, low_memory=False)
X_train = train_data.drop(columns=["tag", "decision_day"])
y_train = train_data["tag"]

print(f"✔ 样本 = {len(train_data)} | 正例比例 = {y_train.mean():.6%}")


# ==========================================================
# 加载最优参数
# ==========================================================
print(">>> Loading best_params.json ...")
with open(best_params_path, "r") as f:
    best_params = json.load(f)

print("✔ 最优参数:", best_params)


# ==========================================================
# 训练最终 KNN 模型
# ==========================================================
print("\n>>> Training final KNN...")
best_knn = KNeighborsClassifier(**best_params)
best_knn.fit(X_train, y_train)
print("✔ Final KNN trained.")


# ==========================================================
# 测试集评估
# ==========================================================
print(">>> Loading test data...")
test_data = pd.read_csv(test_path, low_memory=False)

X_test = test_data.drop(columns=["tag", "decision_day"])
y_test = test_data["tag"]

probs = best_knn.predict_proba(X_test)[:, 1]
pred = best_knn.predict(X_test)

auc = roc_auc_score(y_test, probs)
print(f"✔ 测试集 AUC = {auc:.6f}")
print("分类报告:\n", classification_report(y_test, pred))


# ==========================================================
# 保存预测概率
# ==========================================================
knn_output = pd.DataFrame({
    "decision_day": test_data["decision_day"],
    "knn_prob": probs,
    "weight": test_data["weight"]
})

knn_output.to_csv(distribution_path, index=False)
print("👉 knn_probs.csv saved.")
