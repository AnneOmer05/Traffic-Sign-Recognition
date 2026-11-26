"""Three-stage classifier.
Stage 1: RandomForest on global features (HOG + colour) -> 5 classes.
Stage 2: SVC on digit-crop HOG, only for samples stage 1 sends to {0, 1} (20 vs 30 km/h).
Stage 3: Scaled SVC on digit-crop HOG + disc_block, only for samples predicted as {1, 2} (30 vs No Heavy Trucks)."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
import features
from sklearn.kernel_approximation import AdditiveChi2Sampler
from sklearn.pipeline import make_pipeline



class TwoStage:
    def __init__(self, seed=0, n_trees=300, w3=5.0):
        self.w3 = w3
        self.s1 = make_pipeline(AdditiveChi2Sampler(sample_steps=3),
                                LinearSVC(C=0.01, class_weight="balanced", max_iter=5000, random_state=seed))
        self.s2 = SVC(C=10, class_weight="balanced", random_state=seed)
        self.sc3 = StandardScaler()
        self.s3 = SVC(C=10, class_weight="balanced", random_state=seed)


    def _s2_feats(self, X):
        n, nd, n3 = features.N_GLOBAL, features.N_DIGIT, features.NDISC
        return np.hstack([X[:, n:n + nd], X[:, n + nd + n3:]])

    def _s3_transform(self, X_sub, fit=False):
        Z = self.sc3.fit_transform(X_sub) if fit else self.sc3.transform(X_sub)
        Z[:, -features.NDISC:] *= self.w3
        return Z

    # X [number of images, 4789 (number of features)] is the feature vector for each image.
    # y [number of images] is the correct class label for each image.
    def fit(self, X, y):
        n, nd, n3 = features.N_GLOBAL, features.N_DIGIT, features.NDISC
        self.s1.fit(X[:, :n], y)
        m2 = np.isin(y, [0, 1])  # samples that are either 20 or 30 km/h
        self.s2.fit(self._s2_feats(X[m2]), y[m2])
        # samples that are either 30 km/h or No Heavy Trucks
        m3 = np.isin(y, [1, 2])
        self.s3.fit(self._s3_transform(X[m3, n:n + nd + n3], fit=True), y[m3])
        return self

    def predict(self, X):
        n, nd, n3 = features.N_GLOBAL, features.N_DIGIT, features.NDISC
        p = self.s1.predict(X[:, :n])
        sel2 = np.isin(p, [0, 1])
        if sel2.any():
            p[sel2] = self.s2.predict(self._s2_feats(X[sel2]))
        sel3 = np.isin(p, [1, 2])
        if sel3.any():
            p[sel3] = self.s3.predict(
                self._s3_transform(X[sel3, n:n + nd + n3], fit=False))
        return p
