import torch
import torch.distributions as dist
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from func import  *

# 定义三个正态分布的均值和协方差矩阵
means = torch.tensor([
    [1.0, 1.0],
    [-1.0, -1.0],
    [1.0, -1.0]
])

covariances = torch.tensor([
    [[1.0, 0.5], [0.5, 1.0]],
    [[1.0, -0.5], [-0.5, 1.0]],
    [[1.0, 0.0], [0.0, 1.0]]
])

# 定义混合权重
weights = torch.tensor([0.3, 0.3, 0.4])

# 创建高斯混合分布
mixture = dist.MixtureSameFamily(
    mixture_distribution=dist.Categorical(probs=weights),
    component_distribution=dist.MultivariateNormal(loc=means, covariance_matrix=covariances)
)

# 生成1000个样本
n_samples = 1000
X = mixture.sample((n_samples,))

# # 可视化生成的样本
# plt.scatter(samples[:, 0], samples[:, 1], alpha=0.5)
# plt.title('Generated Samples from Mixture of Gaussians')
# plt.xlabel('X1')
# plt.ylabel('X2')
# plt.show()

# 最合适的component数量
n_components_range = range(2, 10)  # 从2到10个分量
lowest_aic = np.inf
best_n_components = None

for n_components in n_components_range:
    gmm = GaussianMixture(n_components=n_components, covariance_type='full', random_state=0)
    gmm.fit(X)
    aic = gmm.aic(X)
    if aic < lowest_aic:
        lowest_aic = aic
        best_n_components = n_components

print(f"Best number of components by AIC: {best_n_components}")

# 拟合GMM模型
# n_clusters = 3
# gmm = GaussianMixture(n_components=n_clusters, covariance_type='full', random_state=0)
gmm = GaussianMixture(n_components=best_n_components, covariance_type='full', random_state=0)
gmm.fit(X)

# 获取模型参数
means = gmm.means_
covariances = gmm.covariances_
weights = gmm.weights_

print("Means:", means)
print("Covariances:", covariances)
print("Weights:", weights)

# 生成新的数据样本
new_samples = generate_gmm_samples(n_samples=500, weights=weights, means=means, covariances=covariances)

# 可视化原始数据
plt.scatter(X[:, 0], X[:, 1], alpha=0.5, label='Original Data')
# 可视化生成的数据
plt.scatter(new_samples[:, 0], new_samples[:, 1], alpha=0.5, label='Generated Data', c='red')
plt.legend()
plt.title('Original vs Generated Data')
plt.show()
