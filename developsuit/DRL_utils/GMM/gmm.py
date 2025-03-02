import numpy as np
from sklearn.mixture import GaussianMixture
import pickle
import joblib



class GMM_model:
    def __init__(self, n_components=None):
        if n_components is None:
            n_components = 2
        self.gmm = GaussianMixture(n_components=n_components, covariance_type='full', random_state=0)

    def fit_from_buffer(self, buffer):
        self.gmm.fit(buffer.data)

    def get_n_components_from_buffer(self, n_components_range, buffer):
        lowest_aic = np.inf
        best_n_components = None

        for n_components in n_components_range:
            gmm = GaussianMixture(n_components=n_components, covariance_type='full', random_state=0)
            gmm.fit(buffer.data)
            aic = gmm.aic(buffer.data)
            if aic < lowest_aic:
                lowest_aic = aic
                best_n_components = n_components
                self.gmm = gmm

        return best_n_components, lowest_aic

    def sample(self, n_samples):
        K = len(self.weights)
        samples = np.zeros((n_samples, self.means[0].shape[0]))
        component_indices = np.random.choice(K, size=n_samples, p=self.weights)
        for k in range(K):
            indices = np.where(component_indices == k)[0]
            samples[indices, :] = np.random.multivariate_normal(mean=self.means[k], cov=self.covariances[k],
                                                                size=len(indices))
        samples = np.clip(samples, -1., 1.)

        return samples

    def save_model(self, save_file, name=None):
        if name is None:
            with open(f"{save_file}/gmm_model.pkl", "wb") as f:
                pickle.dump(self.gmm, f)
        else:
            with open(f"{save_file}/gmm_model" + name + ".pkl", "wb") as f:
                pickle.dump(self.gmm, f)

    def load_model(self, load_file, name=None):
        if name is None:
            self.gmm = joblib.load(f"{load_file}/gmm_model.pkl")
        else:
            self.gmm = joblib.load(f"{load_file}/gmm_model" + name + ".pkl")
        self.gmm.random_state = np.random.randint(0, 2 ** 16 - 1)

    @ property
    def means(self):
        return self.gmm.means_

    @property
    def covariances(self):
        return self.gmm.covariances_

    @property
    def weights(self):
        return self.gmm.weights_

    @property
    def n_components(self):
        return self.gmm.n_components
