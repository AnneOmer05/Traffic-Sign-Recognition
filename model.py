"""Two-stage classifier.
Stage 1: RandomForest on global features (HOG + colour) -> 5 classes.
Stage 2: SVC on digit-crop HOG, only for samples stage 1 sends to {0, 1} (20 vs 30 km/h)."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import features
from sklearn.kernel_approximation import AdditiveChi2Sampler
from sklearn.svm import SVC, LinearSVC
from sklearn.pipeline import make_pipeline

class TwoStage:
    def __init__(self, seed=0, n_trees=300):
        # self.s1 = RandomForestClassifier(n_trees, class_weight="balanced", random_state=seed, n_jobs=2)
        self.s1 = make_pipeline(AdditiveChi2Sampler(sample_steps=3),
                        LinearSVC(C=0.01, class_weight="balanced", max_iter=5000, random_state=seed))
        self.s2 = SVC(C=1, class_weight="balanced")
      
    
    # X [number of images, 3614 (number of features)]  is the feature vector for each image.
    # y [number of images] is the correct class label for each image.
    def fit(self, X, y):
        n = features.N_GLOBAL
        self.s1.fit(X[:, :n], y)
        m = np.isin(y, [0, 1]) # samples that are either 20 or 30 km/h
        self.s2.fit(X[m][:, n:], y[m])  # Train the second stage classifier only on samples that are either 20 or 30 km/h
        return self

    
    def predict(self, X):
        n = features.N_GLOBAL
        p = self.s1.predict(X[:, :n])
        sel = np.isin(p, [0, 1])
        if sel.any():
            p[sel] = self.s2.predict(X[sel][:, n:])
        return p

