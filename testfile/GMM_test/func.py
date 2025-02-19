import numpy as np


def generate_gmm_samples(n_samples, weights, means, covariances):
    K = len(weights)
    samples = np.zeros((n_samples, means[0].shape[0]))
    component_indices = np.random.choice(K, size=n_samples, p=weights)
    for k in range(K):
        indices = np.where(component_indices == k)[0]
        samples[indices, :] = np.random.multivariate_normal(mean=means[k], cov=covariances[k], size=len(indices))
    return samples
