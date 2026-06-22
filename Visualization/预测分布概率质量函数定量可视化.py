import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import skew, kurtosis


# ==========================================================
# 1. FFT 求 weighted Poisson-Binomial PMF
# ==========================================================
def weighted_poisson_binomial_fft(p_list, w_list):
    p = np.asarray(p_list).ravel()
    w = np.asarray(w_list).ravel()

    assert p.shape == w.shape
    if not np.allclose(w, np.round(w)):
        raise ValueError("权重必须为整数")

    w = w.astype(np.int64)
    total_weight = w.sum()

    if total_weight == 0:
        return np.array([1.0])

    N = 1 << int(total_weight).bit_length()  # 最近的 2 次幂

    pmf = np.zeros(N)
    pmf[0] = 1.0

    for pi, wi in zip(p, w):
        if wi == 0:
            continue

        kernel = np.zeros(N)
        kernel[0] = 1 - pi
        kernel[wi] = pi

        pmf_fft = np.fft.rfft(pmf)
        kernel_fft = np.fft.rfft(kernel)
        pmf = np.fft.irfft(pmf_fft * kernel_fft, n=N)
        pmf = np.maximum(pmf, 0)

    pmf = pmf[:total_weight + 1]
    pmf /= pmf.sum()
    return pmf


import numpy as np
import matplotlib.pyplot as plt
import os

# ==========================================================
# 2. PMF 的偏度、峰度（手动按定义计算）
# ==========================================================
def pmf_stats(pmf: np.ndarray):
    """
    pmf: 一维数组，长度为 K+1，sum(pmf)=1，对应 X=0,1,...,K 的概率

    返回:
        skewness:      E[(X-μ)^3] / σ^3
        kurtosis:      E[(X-μ)^4] / σ^4   （非 excess，正态分布约等于 3）
    """
    pmf = np.asarray(pmf, dtype=float)
    pmf = pmf / pmf.sum()  # 归一化以防数值误差

    x = np.arange(len(pmf))

    # 一阶矩：均值
    mean = np.sum(x * pmf)

    # 二、三、四阶中心矩
    diff = x - mean
    m2 = np.sum((diff ** 2) * pmf)
    m3 = np.sum((diff ** 3) * pmf)
    m4 = np.sum((diff ** 4) * pmf)

    if m2 <= 0:
        # 极端退化情况：方差为 0（所有质量在一个点上）
        skewness = 0.0
        kurt = 0.0
    else:
        std = np.sqrt(m2)
        skewness = m3 / (std ** 3)
        kurt = m4 / (std ** 4)  # 普通 kurtosis，正态分布 ≈ 3

    return skewness, kurt


# ==========================================================
# 3. 画 PMF + 在图上写偏度/峰度数值
# ==========================================================
def plot_pmf_with_stats(pmf, model_name, save_dir):
    skew_val, kurt_val = pmf_stats(pmf)

    os.makedirs(save_dir, exist_ok=True)
    plt.figure(figsize=(10, 4))

    x = np.arange(len(pmf))
    plt.bar(x, pmf, color="tab:blue", alpha=0.8)
    plt.title(f"PMF of Weighted Poisson-Binomial — {model_name}", fontsize=14)
    plt.xlabel("Demand Value")
    plt.ylabel("PMF")

    text = f"Skewness = {skew_val:.3f}\nKurtosis = {kurt_val:.3f}"
    plt.text(
        0.95, 0.95,
        text,
        horizontalalignment="right",
        verticalalignment="top",
        transform=plt.gca().transAxes,
        fontsize=12,
        bbox=dict(facecolor='white', alpha=0.7)
    )

    plt.grid(alpha=0.25)
    plt.tight_layout()
    out_path = os.path.join(save_dir, f"{model_name}_pmf_stats.png")
    plt.savefig(out_path, dpi=300)
    plt.close()

    return skew_val, kurt_val



# ==========================================================
# 4. 单模型入口函数
# ==========================================================
def analyze_model_pmf(csv_path, model_name, prob_col, weight_col, save_dir):
    df = pd.read_csv(csv_path)

    p_list = df[prob_col].values
    w_list = df[weight_col].values

    pmf = weighted_poisson_binomial_fft(p_list, w_list)
    skew_val, kurt_val = plot_pmf_with_stats(pmf, model_name, save_dir)

    return {
        "model": model_name,
        "skewness": skew_val,
        "kurtosis": kurt_val,
        "pmf_length": len(pmf)
    }


# ==========================================================
# 5. 主函数 main()：一次分析所有模型
# ==========================================================
def main():

    print("\n========== PMF Analysis (All Models) ==========\n")

    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    CONFIGS = [
        {
            "name": "rf",
            "csv": os.path.join(ROOT, "SEO", "random_forests", "rf_probs.csv"),
            "prob_col": "rf_prob",
            "weight_col": "weight",
        },
        {
            "name": "knn",
            "csv": os.path.join(ROOT, "SEO", "knn", "knn_probs.csv"),
            "prob_col": "knn_prob",
            "weight_col": "weight",
        },
        {
            "name": "mlp",
            "csv": os.path.join(ROOT, "SEO", "mlp", "mlp_probs.csv"),
            "prob_col": "mlp_prob",
            "weight_col": "weight",
        }
    ]

    OUT_DIR = os.path.join(ROOT, "Visualization", "PMF_Analysis")
    os.makedirs(OUT_DIR, exist_ok=True)

    summary_records = []

    for cfg in CONFIGS:
        print(f"→ Analyzing {cfg['name']} ...")

        result = analyze_model_pmf(
            csv_path=cfg["csv"],
            model_name=cfg["name"],
            prob_col=cfg["prob_col"],
            weight_col=cfg["weight_col"],
            save_dir=os.path.join(OUT_DIR, cfg["name"])
        )
        summary_records.append(result)

    # 保存 summary
    summary_df = pd.DataFrame(summary_records)
    summary_df.to_csv(os.path.join(OUT_DIR, "pmf_summary.csv"), index=False)

    print("\nPMF analysis completed. Summary saved to pmf_summary.csv")
    print(summary_df)


# ==========================================================
# 程序入口
# ==========================================================
if __name__ == "__main__":
    main()
