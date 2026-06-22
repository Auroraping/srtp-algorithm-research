import os
import json
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, classification_report

RANDOM = 42

# ==========================================================
# 路径设置
# ==========================================================
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR  = os.path.join(ROOT, "mlp")
os.makedirs(OUT_DIR, exist_ok=True)

best_params_path = os.path.join(OUT_DIR, "best_params.json")
train_path = os.path.join(DATA_DIR, "train_data.csv")
test_path = os.path.join(DATA_DIR, "test_data.csv")
probs_path = os.path.join(OUT_DIR, "mlp_probs.csv")


# ==========================================================
# 读取训练数据
# ==========================================================
print(">>> Loading training data...")
train_data = pd.read_csv(train_path, low_memory=False)
X_train = train_data.drop(columns=["tag", "decision_day"])
y_train = train_data["tag"]

print(f"✔ 样本数 = {len(train_data)}")


# ==========================================================
# 读取最佳参数
# ==========================================================
print(">>> Loading best_params.json ...")
with open(best_params_path, "r") as f:
    best_params = json.load(f)
print("✔ 最优参数:", best_params)


# 将 Grid Search 的 clf__* 参数去掉前缀
clf_params = {k.replace("clf__", ""): v for k, v in best_params.items()}


# ==========================================================
# 构建最终 MLP Pipeline
# ==========================================================
print("\n>>> Training final MLP model ...")

best_mlp = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", MLPClassifier(
        **clf_params,
        max_iter=300,           # 依然 early stopping
        early_stopping=True,
        random_state=RANDOM
    ))
])

best_mlp.fit(X_train, y_train)
print("✔ Final MLP trained.")


# ==========================================================
# 在测试集上评估
# ==========================================================
print(">>> Loading test data...")
test_data = pd.read_csv(test_path, low_memory=False)

X_test = test_data.drop(columns=["tag", "decision_day"])
y_test = test_data["tag"]

probs = best_mlp.predict_proba(X_test)[:, 1]
preds = best_mlp.predict(X_test)

auc = roc_auc_score(y_test, probs)
print(f"✔ 测试集 AUC = {auc:.6f}")
print(classification_report(y_test, preds))


# ==========================================================
# 保存预测概率
# ==========================================================
out_df = pd.DataFrame({
    "decision_day": test_data["decision_day"],
    "mlp_prob": probs,
    "weight": test_data["weight"]
})
out_df.to_csv(probs_path, index=False)

print("👉 mlp_probs.csv saved.")
