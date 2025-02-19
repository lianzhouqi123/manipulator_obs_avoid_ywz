from sklearn.mixture import GaussianMixture
import numpy as np


# 示例数据
n_samples = 1000
n_clusters = 3
centers = [[1, 1], [-1, -1], [1, -1]]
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