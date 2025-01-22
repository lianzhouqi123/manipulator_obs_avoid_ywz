import numpy as np
from sklearn.mixture import GaussianMixture
from scipy.stats import multivariate_normal


def conditional_gmm(gmm, fixed_values, fixed_indices):
    """
    计算条件分布 p(x_remaining | x_fixed)

    参数:
    gmm: 训练好的 GaussianMixture 模型
    fixed_values: 固定的维度的值
    fixed_indices: 固定的维度的索引
    """
    n_components = gmm.n_components
    n_features = gmm.means_.shape[1]
    remaining_indices = np.setdiff1d(np.arange(n_features), fixed_indices)

    cond_means = []
    cond_covariances = []
    cond_weights = []

    for k in range(n_components):
        mean_k = gmm.means_[k]
        cov_k = gmm.covariances_[k]
        weight_k = gmm.weights_[k]

        # 划分均值和协方差矩阵
        mean_fixed = mean_k[fixed_indices]
        mean_remaining = mean_k[remaining_indices]

        cov_fixed_fixed = cov_k[np.ix_(fixed_indices, fixed_indices)]
        cov_remaining_remaining = cov_k[np.ix_(remaining_indices, remaining_indices)]
        cov_fixed_remaining = cov_k[np.ix_(fixed_indices, remaining_indices)]
        cov_remaining_fixed = cov_k[np.ix_(remaining_indices, fixed_indices)]

        # 计算条件分布的均值和协方差
        cov_inv = np.linalg.inv(cov_fixed_fixed)
        cond_mean = mean_remaining + cov_remaining_fixed @ cov_inv @ (fixed_values - mean_fixed)
        cond_cov = cov_remaining_remaining - cov_remaining_fixed @ cov_inv @ cov_fixed_remaining

        # 计算条件权重
        cond_weight = weight_k * multivariate_normal.pdf(fixed_values, mean=mean_fixed, cov=cov_fixed_fixed)

        cond_means.append(cond_mean)
        cond_covariances.append(cond_cov)
        cond_weights.append(cond_weight)

    # 归一化权重
    cond_weights = np.array(cond_weights) / np.sum(cond_weights)

    return cond_means, cond_covariances, cond_weights

if __name__ == "__main__":
    # 示例数据：7维数据
    np.random.seed(0)
    data = np.random.randn(1000, 7)  # 生成1000个7维样本

    # 训练GMM模型
    gmm = GaussianMixture(n_components=3, random_state=0)
    gmm.fit(data)

    # 固定的值和索引
    fixed_values = np.array([1.0, 2.0, 3.0])
    fixed_indices = np.arange(3)  # 前3个维度

    # 计算条件分布
    cond_means, cond_covariances, cond_weights = conditional_gmm(gmm, fixed_values, fixed_indices)

    # 打印条件分布的参数
    for k in range(len(cond_means)):
        print(f"Component {k + 1}:")
        print(f"  Mean: {cond_means[k]}")
        print(f"  Covariance:\n{cond_covariances[k]}")
        print(f"  Weight: {cond_weights[k]}\n")

    # 选择一个分量生成样本
    component_idx = np.random.choice(len(cond_weights), p=cond_weights)
    cond_gmm = multivariate_normal(mean=cond_means[component_idx], cov=cond_covariances[component_idx])

    # 生成样本
    sample = cond_gmm.rvs()
    print("Generated sample from conditional distribution:", sample)
