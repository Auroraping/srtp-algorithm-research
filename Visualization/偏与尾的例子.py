import numpy as np
import matplotlib.pyplot as plt
from itertools import combinations
from collections import defaultdict

def weighted_poisson_binomial_distribution(w, p):
    """
    计算加权泊松二项分布的概率质量函数(PMF)
    
    参数:
        w: 权重向量 (list/numpy array)
        p: 概率向量 (list/numpy array)
    
    返回:
        dict: {取值: 概率}
    """
    n = len(w)
    pmf = defaultdict(float)
    
    # 初始状态：0个试验成功，概率为1
    pmf[0] = 1.0
    
    # 动态规划计算所有可能组合的概率
    for i in range(n):
        current_w = w[i]
        current_p = p[i]
        # 必须先复制当前pmf，避免在迭代过程中修改字典
        temp_pmf = pmf.copy()
        pmf.clear()
        
        # 对于每个已有的状态
        for value, prob in temp_pmf.items():
            # 第i个试验失败
            pmf[value] += prob * (1 - current_p)
            # 第i个试验成功
            pmf[value + current_w] += prob * current_p
    
    # 转换为排序后的数组
    values = np.array(sorted(pmf.keys()))
    probabilities = np.array([pmf[v] for v in values])
    
    return values, probabilities

def visualize_weighted_poisson_binomial(w, p, title="Weighted Poisson Binomial Distribution"):
    """
    可视化加权泊松二项分布
    
    参数:
        w: 权重向量
        p: 概率向量
        title: 图表标题
    """
    # 计算分布
    values, probs = weighted_poisson_binomial_distribution(w, p)
    
    # 计算累积分布
    cdf = np.cumsum(probs)
    
    # 计算期望
    expectation = np.sum(values * probs)
    
    # 计算中位数（0.5分位点）
    median_idx = np.argmax(cdf >= 0.5)
    median = values[median_idx]
    
    # 创建图表
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    
    # 绘制PMF
    ax1.bar(values, probs, color='skyblue', edgecolor='navy', alpha=0.7)
    ax1.axvline(expectation, color='red', linestyle='--', linewidth=2, label=f'Expectation = {expectation:.2f}')
    ax1.axvline(median, color='green', linestyle='--', linewidth=2, label=f'Median = {median:.2f}')
    ax1.set_ylabel('Probability')
    ax1.set_title('Probability Mass Function (PMF)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 绘制CDF
    ax2.step(values, cdf, where='mid', color='navy', linewidth=2)
    ax2.axhline(0.5, color='gray', linestyle=':', alpha=0.7)
    ax2.axvline(median, color='green', linestyle='--', linewidth=2, label=f'Median = {median:.2f}')
    ax2.set_xlabel('Value')
    ax2.set_ylabel('Cumulative Probability')
    ax2.set_title('Cumulative Distribution Function (CDF)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()
    
    # 打印关键统计信息
    print(f"权重向量 w = {w}")
    print(f"概率向量 p = {p}")
    print(f"期望 E[X] = {expectation:.4f}")
    print(f"中位数 (0.5分位点) = {median}")
    print(f"方差 Var[X] = {np.sum((values - expectation)**2 * probs):.4f}")

# 示例使用
if __name__ == "__main__":
    # 示例1：SEO/JEO中的典型场景（高权重低概率）
    w1 = [1, 1, 3, 4, 10]  # 权重（订单量）
    p1 = [0.6, 0.5, 0.3, 0.2, 0.1]  # 概率（下单概率）
    visualize_weighted_poisson_binomial(w1, p1, "SEO/JEO Demand Distribution (High Weight, Low Probability)")
    
    # 示例2：对称分布场景
    w2 = [3, 2, 2, 3]
    p2 = [0.2, 0.3, 0.7, 0.8]
    visualize_weighted_poisson_binomial(w2, p2, "Symmetric Weighted Poisson Binomial Distribution")
    
    # 示例3：左偏分布场景
    w3 = [8, 3, 1]
    p3 = [0.9, 0.2, 0.1]
    visualize_weighted_poisson_binomial(w3, p3, "Left-skewed Weighted Poisson Binomial Distribution")
    