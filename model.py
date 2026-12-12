"""Three-stage classifier.
Stage 1: chi2-mapped LinearSVC on global features (grey HOG + colour + redness HOG) -> 5 classes.
Stage 2: SVC on digit-crop HOG, only for samples stage 1 sends to {0, 1} (20 vs 30 km/h).
         A bias b2 > 0 makes the stage say "30" only when its score is clearly positive, which favours class 0
         (class 0 had high precision but low recall). b2 = 0 reproduces the previous behaviour.
Stage 3: Scaled SVC on digit-crop HOG + redness digit HOG + disc_block, only for samples predicted as {1, 2}
         (30 vs No Heavy Trucks).
         w3 = how much the 23 brightness-invariant disc_block numbers count against the 1764 digit-HOG numbers
         (12 was most robust to damaged images in dev CV; 5 before).
         The final 1-vs-2 decision adds stage 1's opinion with weight a: two different views of the sign, so a defect
         that fools one view is often outvoted by the other (a = 0 -> stage 3 decides alone, the previous behaviour)."""
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
import features
from sklearn.kernel_approximation import AdditiveChi2Sampler
from sklearn.pipeline import make_pipeline


class TwoStage:
    def __init__(self, seed=0, n_trees=300, w3=12.0, b2=0.25, a=0.25, b4=-0.15):
        self.w3 = w3
        self.b2 = b2                      # stage-2 bias (chosen from a sweep: plateau 0.20-0.35 on dev CV)
        self.a = a                        # weight of stage 1's opinion in the 1-vs-2 decision (0 = stage 3 alone)
        # stage-4 bias on {3, 6} (slightly favours smaller class 6)
        self.b4 = b4
        self.s1 = make_pipeline(AdditiveChi2Sampler(sample_steps=3),
                                LinearSVC(C=0.01, class_weight="balanced", max_iter=5000, random_state=seed))
        self.s2 = SVC(C=10, class_weight="balanced", random_state=seed)
        self.sc3 = StandardScaler()
        self.s3 = SVC(C=10, class_weight="balanced", random_state=seed)
        self.s4 = SVC(C=10, class_weight="balanced", random_state=seed)

    # Feature vector layout (features.extract):
    # [global (N_GLOBAL) | digit HOG (N_DIGIT) | disc (NDISC) | signed digit HOG (N_DIGIT_S) | redness digit HOG]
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

    # X [number of images, number of features] is the feature vector for each image.
    # y [number of images] is the correct class label for each image.
    def fit(self, X, y):
        n = features.N_GLOBAL
        self.s1.fit(X[:, :n], y)
        m2 = np.isin(y, [0, 1])  # samples that are either 20 or 30 km/h
        self.s2.fit(self._s2_feats(X[m2]), y[m2])
        # samples that are either 30 km/h or No Heavy Trucks
        m3 = np.isin(y, [1, 2])
        self.s3.fit(self._s3_transform(self._s3_in(X[m3]), fit=True), y[m3])
        # Priority at Intersection vs Uneven Road (both white-interior red triangles)
        m4 = np.isin(y, [3, 6])
        if m4.any() and len(np.unique(y[m4])) == 2:
            self.s4.fit(self._s4_feats(X[m4]), y[m4])
        return self

    def predict(self, X):
        n = features.N_GLOBAL
        p = self.s1.predict(X[:, :n])
        sel2 = np.isin(p, [0, 1])
        if sel2.any():
            # SVC classes_ = [0, 1]: decision_function > 0 means class 1. Requiring > b2 favours class 0.
            df = self.s2.decision_function(self._s2_feats(X[sel2]))
            p[sel2] = np.where(df > getattr(self, "b2", 0.0), 1, 0)
        sel3 = np.isin(p, [1, 2])
        if sel3.any():
            # 1 vs 2 = stage-3 score + a * stage-1 score (both "how sure is it class 1"):
            # stage 3 (SVC, classes_ [1, 2]): decision > 0 means class 2, so its class-1 score is minus that;
            # stage 1 (one-vs-rest LinearSVC): margin of class 1 minus margin of class 2.
            s3 = -self.s3.decision_function(self._s3_transform(self._s3_in(X[sel3]), fit=False))
            d1 = self.s1.decision_function(X[sel3, :n])
            p[sel3] = np.where(getattr(self, "a", 0.0) * (d1[:, 1] - d1[:, 2]) + s3 > 0, 1, 2)
            
        sel4 = np.isin(p, [3, 6])
        if sel4.any() and hasattr(self.s4, "support_"):
            p[sel4] = self.s4.predict(self._s4_feats(X[sel4]))
            
        return p
