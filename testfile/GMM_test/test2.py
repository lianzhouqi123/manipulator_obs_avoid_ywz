import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from func import  *


# 示例数据
n_samples = 1000
n_clusters = 3
centers = [[3, 3], [-1, -1], [1, -1]]
covariances = [np.eye(2), np.eye(2), np.eye(2)]
X = np.vstack([np.random.multivariate_normal(center, cov, n_samples // n_clusters) for center, cov in zip(centers, covariances)])

# 拟合GMM模型
gmm = GaussianMixture(n_components=n_clusters, covariance_type='full', random_state=0)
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