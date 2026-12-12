"""Four-stage classifier (7 classes: 0..6).
Stage 1: chi2-mapped LinearSVC on global features (grey HOG + colour + redness HOG + blueness HOG) -> 7 classes.
Stage 2: SVC on digit-crop HOG + signed digit HOG for {0, 1} (20 vs 30 km/h) with minority bias b2 = 0.25.
Stage 3: Scaled SVC on digit-crop HOG + redness digit HOG + disc_block (w3 = 12) blended with Stage 1 (a = 0.25) for {1, 2}.
Stage 4: SVC on fixed triangle-interior HOG + signed HOG (rows 28-90%, cols 18-82%, no find_ring) blended with
         Stage 1 (a4 = 0.25) and minority bias (b4 = -0.10) for {3, 6} (Priority at Intersection vs Uneven Road)."""
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
import features
from sklearn.kernel_approximation import AdditiveChi2Sampler
from sklearn.pipeline import make_pipeline


class TwoStage:
    def __init__(self, seed=0, n_trees=300, w3=12.0, b2=0.25, a=0.25, a4=0.25, b4=-0.10):
        self.w3 = w3
        self.b2 = b2
        self.a = a
        self.a4 = a4
        self.b4 = b4
        self.s1 = make_pipeline(AdditiveChi2Sampler(sample_steps=3),
                                LinearSVC(C=0.01, class_weight="balanced", max_iter=5000, random_state=seed))
        self.s2 = SVC(C=10, class_weight="balanced", random_state=seed)
        self.sc3 = StandardScaler()
        self.s3 = SVC(C=10, class_weight="balanced", random_state=seed)
        self.s4 = SVC(C=10, class_weight="balanced", random_state=seed)

    def _s2_feats(self, X):
        """Stage 2 (20 vs 30): digit HOG + signed digit HOG."""
        n, nd, n3 = features.N_GLOBAL, features.N_DIGIT, features.NDISC
        s = n + nd + n3
        return np.hstack([X[:, n:n + nd], X[:, s:s + features.N_DIGIT_S]])

    def _s3_in(self, X):
        """Stage 3 (30 vs trucks): digit HOG + redness digit HOG + disc (disc LAST, so w3 weights only the disc)."""
        n, nd, n3 = features.N_GLOBAL, features.N_DIGIT, features.NDISC
        r = n + nd + n3 + features.N_DIGIT_S
        return np.hstack([X[:, n:n + nd], X[:, r:r + features.N_RED_DIGIT], X[:, n + nd:n + nd + n3]])

    def _s3_transform(self, X_sub, fit=False):
        Z = self.sc3.fit_transform(X_sub) if fit else self.sc3.transform(X_sub)
        Z[:, -features.NDISC:] *= self.w3
        return Z

    def _s4_feats(self, X):
        """Stage 4 (3 Priority vs 6 Uneven Road): fixed triangle-interior HOG + signed HOG."""
        return X[:, -features.N_TRI:]

    def fit(self, X, y):
        n = features.N_GLOBAL
        self.s1.fit(X[:, :n], y)
        m2 = np.isin(y, [0, 1])
        self.s2.fit(self._s2_feats(X[m2]), y[m2])
        m3 = np.isin(y, [1, 2])
        self.s3.fit(self._s3_transform(self._s3_in(X[m3]), fit=True), y[m3])
        m4 = np.isin(y, [3, 6])
        if m4.any() and len(np.unique(y[m4])) == 2:
            self.s4.fit(self._s4_feats(X[m4]), y[m4])
        return self

    def predict(self, X):
        n = features.N_GLOBAL
        p = self.s1.predict(X[:, :n])
        sel2 = np.isin(p, [0, 1])
        if sel2.any():
            df = self.s2.decision_function(self._s2_feats(X[sel2]))
            p[sel2] = np.where(df > getattr(self, "b2", 0.0), 1, 0)
        sel3 = np.isin(p, [1, 2])
        if sel3.any():
            s3 = -self.s3.decision_function(self._s3_transform(self._s3_in(X[sel3]), fit=False))
            d1 = self.s1.decision_function(X[sel3, :n])
            p[sel3] = np.where(getattr(self, "a", 0.0) * (d1[:, 1] - d1[:, 2]) + s3 > 0, 1, 2)
        sel4 = np.isin(p, [3, 6])
        if sel4.any() and hasattr(self.s4, "support_"):
            s4 = self.s4.decision_function(self._s4_feats(X[sel4]))
            d1_4 = self.s1.decision_function(X[sel4, :n])
            p[sel4] = np.where(getattr(self, "a4", 0.0) * (d1_4[:, 6] - d1_4[:, 3]) + s4 > getattr(self, "b4", 0.0), 6, 3)
        return p
