from sklearn.mixture import GaussianMixture
from sklearn.model_selection import KFold
from sklearn.metrics import silhouette_score
import numpy as np
from developsuit.DRL_utils.Buffer.buffer_gmm4 import Buffer_gmm4

# 示例数据
load_file = "../../result/gmm/617-1/"

buffer_save_1epi_max = 20
half_timestep = 300  # 回合数半衰期
decay_rate_time = 0.5  # 半衰期时剩的量
half_DR = 0.3  # 难度值半衰点
decay_halftime_DR = 5  # 半衰点半衰时长
env_create_info_size = 7
buffer_gmm = Buffer_gmm4(env_create_info_size, half_DR, half_timestep, decay_halftime_DR, decay_rate_time,
                             buffer_save_1epi_max)
buffer_gmm.load(load_file)
data = buffer_gmm.data.copy()
DR = buffer_gmm.difficult_rate.copy()

# 尝试不同的分量数量
n_components_range = range(800, 1200, 30)  # 从2到10个分量
lowest_aic = np.inf
best_n_components = None

# 定义交叉验证的折数
k = 5
kf = KFold(n_splits=k, shuffle=True, random_state=0)

# 存储每次迭代的性能指标
log_likelihoods = []
silhouette_scores = []

for n_components in n_components_range:
    for train_index, test_index in kf.split(data):
        X_train, X_test = data[train_index], data[test_index]

        # 训练GMM模型
        gmm = GaussianMixture(n_components=n_components, covariance_type="diag", random_state=0)  # 假设已知高斯分布数量为3
        gmm.fit(X_train)

        # 计算对数似然
        log_likelihood = gmm.score(X_test)  # 计算验证集的平均对数似然
        log_likelihoods.append(log_likelihood)

        # 计算轮廓系数
        labels = gmm.predict(X_test)
        silhouette = silhouette_score(X_test, labels)
        silhouette_scores.append(silhouette)

    # 输出平均性能指标
    print(n_components, f"平均对数似然: {np.mean(log_likelihoods)}, 平均轮廓系数: {np.mean(silhouette_scores)}")

# for n_components in n_components_range:
#     gmm = GaussianMixture(n_components=n_components, covariance_type='full', random_state=0)
#     gmm.fit(data)
#     aic = gmm.aic(data)
#     bic = gmm.bic(data)
#     if aic < lowest_aic:
#         lowest_aic = aic
#         best_n_components = n_components
#     print(n_components, aic, bic)
#
# print(f"Best number of components by AIC: {best_n_components}")