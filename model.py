"""Four-stage classifier (7 classes: 0..6).

Stage 1 predicts all classes; stages 2-4 then re-decide the confusable pairs.

  1. chi2-mapped LinearSVC on the global features -> 7 classes.
  2. {0, 1} (20 vs 30 km/h): SVC on digit HOG + signed digit HOG,
     with minority bias b2.
  3. {1, 2} (30 km/h vs No Heavy Trucks): scaled SVC on digit HOG + redness
     digit HOG + disc descriptor (weighted by w3), blended with stage 1 (a).
  4. {3, 6} (Priority at Intersection vs Uneven Road): SVC on the
     triangle-crop HOGs, blended with stage 1 (a4), with minority bias b4.
"""

import numpy as np
from sklearn.kernel_approximation import AdditiveChi2Sampler
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

import features

# Start of each block in the feature vector (order defined by features.extract)
I_DIGIT = features.N_GLOBAL
I_DISC = I_DIGIT + features.N_DIGIT
I_DIGIT_S = I_DISC + features.NDISC
I_RED_DIGIT = I_DIGIT_S + features.N_DIGIT_S


class FourStage:
    def __init__(self, seed=0, w3=12.0, b2=0.25, a=0.25, a4=0.25, b4=-0.10):
        self.w3 = w3  # weight of the disc descriptor in stage 3
        self.b2 = b2  # stage 2 decision threshold
        self.a = a  # weight of stage 1 in stage 3
        self.a4 = a4  # weight of stage 1 in stage 4
        self.b4 = b4  # stage 4 decision threshold
        self.s1 = make_pipeline(
            AdditiveChi2Sampler(sample_steps=3),
            LinearSVC(
                C=0.01, class_weight="balanced", max_iter=5000, random_state=seed
            ),
        )
        self.s2 = SVC(C=10, class_weight="balanced", random_state=seed)
        self.sc3 = StandardScaler()
        self.s3 = SVC(C=10, class_weight="balanced", random_state=seed)
        self.s4 = SVC(C=10, class_weight="balanced", random_state=seed)

    # Feature selection per stage
    def _s1_feats(self, X):
        """Stage 1: global features."""
        return X[:, : features.N_GLOBAL]

    def _s2_feats(self, X):
        """Stage 2: digit HOG + signed digit HOG."""
        return np.hstack(
            [
                X[:, I_DIGIT:I_DISC],
                X[:, I_DIGIT_S:I_RED_DIGIT],
            ]
        )

    def _s3_feats(self, X):
        """Stage 3: digit HOG + redness digit HOG + disc.

        The disc block must stay LAST, so that w3 weights only the disc.
        """
        return np.hstack(
            [
                X[:, I_DIGIT:I_DISC],
                X[:, I_RED_DIGIT : I_RED_DIGIT + features.N_RED_DIGIT],
                X[:, I_DISC:I_DIGIT_S],
            ]
        )

    def _s3_transform(self, X_sub, fit=False):
        """Standardise the stage 3 features and up-weight the disc block."""
        Z = self.sc3.fit_transform(X_sub) if fit else self.sc3.transform(X_sub)
        Z[:, -features.NDISC :] *= self.w3
        return Z

    def _s4_feats(self, X):
        """Stage 4: both triangle-crop HOGs (the last block of the vector)."""
        return X[:, -features.N_TRI :]

    # Training
    def fit(self, X, y):
        self.s1.fit(self._s1_feats(X), y)

        m2 = np.isin(y, [0, 1])
        self.s2.fit(self._s2_feats(X[m2]), y[m2])

        m3 = np.isin(y, [1, 2])
        self.s3.fit(self._s3_transform(self._s3_feats(X[m3]), fit=True), y[m3])

        m4 = np.isin(y, [3, 6])
        if len(np.unique(y[m4])) == 2:  # skipped if either class is missing
            self.s4.fit(self._s4_feats(X[m4]), y[m4])
        return self

    # Prediction
    def predict(self, X):
        p = self.s1.predict(self._s1_feats(X))

        sel2 = np.isin(p, [0, 1])
        if sel2.any():
            score = self.s2.decision_function(self._s2_feats(X[sel2]))
            p[sel2] = np.where(score > self.b2, 1, 0)

        sel3 = np.isin(p, [1, 2])
        if sel3.any():
            # negated so that a positive score means class 1
            score = -self.s3.decision_function(
                self._s3_transform(self._s3_feats(X[sel3]))
            )
            d1 = self.s1.decision_function(self._s1_feats(X[sel3]))
            p[sel3] = np.where(self.a * (d1[:, 1] - d1[:, 2]) + score > 0, 1, 2)

        sel4 = np.isin(p, [3, 6])
        if sel4.any() and hasattr(self.s4, "support_"):
            score = self.s4.decision_function(self._s4_feats(X[sel4]))
            d1 = self.s1.decision_function(self._s1_feats(X[sel4]))
            p[sel4] = np.where(self.a4 * (d1[:, 6] - d1[:, 3]) + score > self.b4, 6, 3)

        return p
