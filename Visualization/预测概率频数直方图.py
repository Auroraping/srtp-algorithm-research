import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve


# ============================================================
# 模型 -> 路径 -> 概率列名映射
# ============================================================
def get_prob_file_config(ROOT):
    return {
        "rf": {
            "path": os.path.join(ROOT, "SEO", "random_forests", "rf_probs.csv"),
            "col": "rf_prob"
        },
        "logistic": {
            "path": os.path.join(ROOT, "SEO", "logistic", "logistic_probs.csv"),
            "col": "logistic_prob"
        },
        "knn": {
            "path": os.path.join(ROOT, "SEO", "knn", "knn_probs.csv"),
            "col": "knn_prob"
        },
        "mlp": {
            "path": os.path.join(ROOT, "SEO", "mlp", "mlp_probs.csv"),
            "col": "mlp_prob"
        }
    }


# ============================================================
# 通用：加载模型概率
# ============================================================
def load_model_probs(model_name, config):
    fp = config[model_name]["path"]
    col = config[model_name]["col"]

    if not os.path.exists(fp):
        raise FileNotFoundError(f"[ERROR] 概率文件不存在：{fp}")

    df = pd.read_csv(fp)

    if col not in df.columns:
        raise ValueError(f"[ERROR] {fp} 中找不到列 {col}")

    if "tag" in df.columns:
        y_true = df["tag"].values
    else:
        y_true = None

    return df[col].values, y_true


# ============================================================
# 绘制概率直方图
# ============================================================
def plot_hist(probs, model_name, save_dir):
    plt.figure(figsize=(7,5))
    plt.hist(probs, bins=40, color="steelblue", alpha=0.75, edgecolor="black")
    plt.xlabel(f"{model_name} Predicted Probability")
    plt.ylabel("Count")
    plt.title(f"Histogram of {model_name} Predicted Probabilities")
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(os.path.join(save_dir, f"{model_name}_prob_histogram.png"), dpi=300)
    plt.close()


# ============================================================
# 主入口：对多个模型画图
# ============================================================
def visualize_all_models(models, ROOT):

    # 输出目录
    save_dir = os.path.join(ROOT, "Visualization", "seo_prob_distributions")
    os.makedirs(save_dir, exist_ok=True)

    # 模型配置
    config = get_prob_file_config(ROOT)

    for model in models:
        print(f"\n=======================")
        print(f"📌 处理模型: {model}")
        print(f"=======================\n")

        probs, y_true = load_model_probs(model, config)

        # ① 概率直方图
        plot_hist(probs, model, save_dir)
        print(f"  ✔ 保存直方图: {model}_prob_histogram.png")

    print("\n🎉 所有模型的预测概率可视化已完成！")
    print("保存目录:", save_dir)


# ============================================================
# 主程序（你只改这里的模型列表）
# ============================================================
if __name__ == "__main__":
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # 想画哪个就写哪个
    models = ["rf", "logistic", "knn", "mlp"]

    visualize_all_models(models, ROOT)
