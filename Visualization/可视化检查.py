import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve

# ============================================================
# 路径
# ============================================================
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RF_FP = os.path.join(ROOT, "SEO", "random_forests", "rf_probs.csv")

OUT_DIR = os.path.join(ROOT, "Visualization", "rf_probs_visualization")
os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================
# 加载概率文件
# ============================================================
df = pd.read_csv(RF_FP)

if "rf_prob" not in df.columns:
    raise ValueError("rf_probs.csv 必须包含列 rf_prob")

# 真实标签（是否发血）
if "tag" in df.columns:
    y_true = df["tag"].values
else:
    print("⚠️ 未找到真实标签 tag，部分图将无法绘制")
    y_true = None


# ============================================================
# 1. RF 概率直方图（全局分布）
# ============================================================
plt.figure(figsize=(7,5))
plt.hist(df["rf_prob"], bins=40, color="steelblue", alpha=0.7, edgecolor="black")
plt.xlabel("RF Predicted Probability", fontsize=12)
plt.ylabel("Count", fontsize=12)
plt.title("Histogram of RF Predicted Probabilities", fontsize=14)
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "rf_prob_histogram.png"), dpi=300)
plt.show()


# ============================================================
# 2. RF 概率 vs 权重（揭示权重造成的尾部放大）
# ============================================================
if "weight" in df.columns:
    plt.figure(figsize=(7,5))
    plt.scatter(df["weight"], df["rf_prob"], alpha=0.15, s=12, color="darkorchid")
    plt.xlabel("Request Weight (w_j)", fontsize=12)
    plt.ylabel("RF Predicted Probability (p_j)", fontsize=12)
    plt.title("RF Probability vs Weight", fontsize=14)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "rf_prob_vs_weight.png"), dpi=300)
    plt.show()


# ============================================================
# 3. RF 概率按真实标签的分布（看模型是否偏高）
# ============================================================
if y_true is not None:
    plt.figure(figsize=(7,5))
    plt.hist(df[df["tag"]==1]["rf_prob"], bins=40, alpha=0.6,
             label="Positive (y=1)", color="tomato", edgecolor="black")
    plt.hist(df[df["tag"]==0]["rf_prob"], bins=40, alpha=0.6,
             label="Negative (y=0)", color="skyblue", edgecolor="black")
    plt.xlabel("RF Predicted Probability", fontsize=12)
    plt.ylabel("Count", fontsize=12)
    plt.title("RF Probability Distribution by Label", fontsize=14)
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "rf_prob_by_label.png"), dpi=300)
    plt.show()


# ============================================================
# 4. Calibration Curve（RF概率是否偏高的最强证据）
# ============================================================
if y_true is not None:
    prob_true, prob_pred = calibration_curve(y_true, df["rf_prob"], n_bins=10)

    plt.figure(figsize=(7,6))
    plt.plot(prob_pred, prob_true, "o-", color="darkgreen", label="RF Calibration Curve")
    plt.plot([0,1], [0,1], "--", color="gray", label="Perfect Calibration")

    plt.xlabel("Predicted Probability", fontsize=12)
    plt.ylabel("Empirical Probability", fontsize=12)
    plt.title("RF Probability Calibration Curve", fontsize=14)
    plt.legend()
    plt.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "rf_calibration_curve.png"), dpi=300)
    plt.show()


print("RF Probability Visualization saved to:", OUT_DIR)
