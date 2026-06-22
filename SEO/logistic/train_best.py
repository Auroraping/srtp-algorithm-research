import os
import json
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

RANDOM = 42

# ==========================================================
# 路径设置
# ==========================================================
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR  = os.path.join(ROOT, "logistic")
os.makedirs(OUT_DIR, exist_ok=True)

best_params_path = os.path.join(OUT_DIR, "best_params.json")
train_path = os.path.join(DATA_DIR, "train_data.csv")
test_path = os.path.join(DATA_DIR, "test_data.csv")
distribution_path = os.path.join(OUT_DIR, "logistic_probs.csv")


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
# 加载最佳参数
# ==========================================================
print(">>> Loading best_params.json ...")
with open(best_params_path, "r", encoding="utf-8") as f:
    best_params = json.load(f)

print("✔ 读取到的最优参数:", best_params)


# ==========================================================
# 训练最终 Logistic 模型
# ==========================================================
print("\n>>> Training final LogisticRegression with best params...")

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

best_logistic = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(
        **{k.replace("clf__", ""): v for k, v in best_params.items()},
        max_iter=2000,
        random_state=42
    ))
])

best_logistic.fit(X_train, y_train)


print("✔ 最终模型训练完成！")


# ==========================================================
# 测试集评估
# ==========================================================
print(">>> Loading test data...")
test_data = pd.read_csv(test_path, low_memory=False)
X_test = test_data.drop(columns=["tag", "decision_day"])
y_test = test_data["tag"]

y_pred = best_logistic.predict(X_test)
auc = roc_auc_score(y_test, best_logistic.predict_proba(X_test)[:, 1])
print(f"✔ 测试集 AUC = {auc:.6f}")
print("分类报告:\n", classification_report(y_test, y_pred))


# ==========================================================
# 保存预测概率
# ==========================================================
probs = best_logistic.predict_proba(X_test)[:, 1]

logistic_output = pd.DataFrame({
    "decision_day": test_data["decision_day"],
    "logistic_prob": probs,
    "weight": test_data["weight"]
})

logistic_output.to_csv(distribution_path, index=False)
print("✅ 逻辑回归预测概率保存完成:", distribution_path)
