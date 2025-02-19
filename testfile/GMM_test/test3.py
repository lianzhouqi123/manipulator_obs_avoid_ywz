from sklearn.mixture import GaussianMixture
import numpy as np

# 示例数据
# data = np.random.randn(1000, 7)  # 假设数据是7维的
n_samples = 1000
n_clusters = 3
centers = [[3, 3], [-1, -1], [1, -1]]
covariances = [np.eye(2), np.eye(2), np.eye(2)]
data = np.vstack([np.random.multivariate_normal(center, cov, n_samples // n_clusters) for center, cov in zip(centers, covariances)])

# 尝试不同的分量数量
n_components_range = range(2, 10)  # 从2到10个分量
lowest_aic = np.inf
best_n_components = None

for n_components in n_components_range:
    gmm = GaussianMixture(n_components=n_components, covariance_type='full', random_state=0)
    gmm.fit(data)
    aic = gmm.aic(data)
    if aic < lowest_aic:
        lowest_aic = aic
        best_n_components = n_components

print(f"Best number of components by AIC: {best_n_components}")