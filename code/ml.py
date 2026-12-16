"""My implementations of the algorithms I derive by hand in the report, using only NumPy:
softmax regression (free, and restricted to one score) trained by gradient descent, ridge regression in closed form, PCA by eigendecomposition,
and a 1-D Gaussian mixture fit with EM. They have the same fit/predict shape as scikit-learn so the experiment
code can treat them like library models. check_ml.py tests each one."""
import numpy as np


class SoftmaxRegression:
    """Multiclass logistic regression, trained by full-batch gradient descent from W = 0.
    J(W, b) = -(1/N) sum_i s_i log p_{i,y_i} + lam ||W||^2,  with p_i = softmax(W^T x_i + b).
    s_i is the class weight of play i, so the rare late-skip class counts as much as the others."""

    def __init__(self, lam=1e-3, lr=0.2, iters=3000, tol=1e-9):
        self.lam, self.lr, self.iters, self.tol = lam, lr, iters, tol

    def predict_proba(self, X):
        Z = X @ self.W + self.b
        Z = Z - Z.max(axis=1, keepdims=True)            # shift each row so exp() can't overflow
        E = np.exp(Z)
        return E / E.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    def loss_grad(self, X, y, s):
        N = len(y)
        P = self.predict_proba(X)
        J = -np.sum(s * np.log(P[np.arange(N), y] + 1e-15)) / N + self.lam * np.sum(self.W ** 2)
        G = P.copy()
        G[np.arange(N), y] -= 1                           # P - Y  (Y = one-hot labels)
        G *= s[:, None] / N
        return J, X.T @ G + 2 * self.lam * self.W, G.sum(axis=0)

    def fit(self, X, y, sample_weight=None):
        y = np.asarray(y, dtype=int)
        s = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        self.W, self.b = np.zeros((X.shape[1], y.max() + 1)), np.zeros(y.max() + 1)
        lr, self.loss_ = self.lr, []
        for _ in range(self.iters):
            J, dW, db = self.loss_grad(X, y, s)
            if self.loss_ and J > self.loss_[-1]:
                lr /= 2                                   # the last step overshot: take smaller steps
            self.loss_.append(J)
            self.W -= lr * dW
            self.b -= lr * db
            if len(self.loss_) > 1 and abs(self.loss_[-2] - J) < self.tol * abs(J):
                break
        return self


class OneScoreSoftmax(SoftmaxRegression):
    """A softmax restricted to ONE score: z_k = a_k * (w^T x) + b_k with a = -1, 0, +1 for the classes in the order
    given (outer, middle, outer). Any 3-class softmax can be written exactly as z = (-g, h, +g) + const with
    g = (z_last - z_first)/2 and h = z_middle - (z_first + z_last)/2; this model keeps g linear in x and makes h a
    constant (w_middle = (w_first + w_last)/2), so it is the free softmax with one restriction. Same loss, same descent."""

    def __init__(self, order=(0, 1, 2), **kw):
        super().__init__(**kw)
        self.order = order

    def _a(self):
        a = np.zeros(3)
        a[self.order[0]], a[self.order[2]] = -1.0, 1.0
        return a

    def score(self, X):
        return X @ self.w

    def predict_proba(self, X):
        Z = np.outer(self.score(X), self._a()) + self.b
        Z = Z - Z.max(axis=1, keepdims=True)
        E = np.exp(Z)
        return E / E.sum(axis=1, keepdims=True)

    def loss_grad(self, X, y, s):
        N = len(y)
        P = self.predict_proba(X)
        J = -np.sum(s * np.log(P[np.arange(N), y] + 1e-15)) / N + self.lam * np.sum(self.w ** 2)
        G = P.copy()
        G[np.arange(N), y] -= 1
        G *= s[:, None] / N
        return J, X.T @ (G @ self._a()) + 2 * self.lam * self.w, G.sum(axis=0)

    def fit(self, X, y, sample_weight=None):
        y = np.asarray(y, dtype=int)
        s = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        self.w, self.b = np.zeros(X.shape[1]), np.zeros(3)
        lr, self.loss_ = self.lr, []
        for _ in range(self.iters):
            J, dw, db = self.loss_grad(X, y, s)
            if self.loss_ and J > self.loss_[-1]:
                lr /= 2
            self.loss_.append(J)
            self.w -= lr * dw
            self.b -= lr * db
            if len(self.loss_) > 1 and abs(self.loss_[-2] - J) < self.tol * abs(J):
                break
        return self


class Ridge:
    """Least squares with an L2 penalty: w = (Xc^T Xc + lam I)^-1 Xc^T yc on centered data (bias not penalized)."""

    def __init__(self, lam=1.0):
        self.lam = lam

    def fit(self, X, y):
        self.x_mean, self.y_mean = X.mean(axis=0), y.mean()
        Xc, yc = X - self.x_mean, y - self.y_mean
        self.w = np.linalg.solve(Xc.T @ Xc + self.lam * np.eye(X.shape[1]), Xc.T @ yc)
        return self

    def predict(self, X):
        return (X - self.x_mean) @ self.w + self.y_mean


class PCA:
    """Eigenvectors of the covariance matrix, largest eigenvalue first."""

    def __init__(self, k=2):
        self.k = k

    def fit(self, X):
        self.mean = X.mean(axis=0)
        Xc = X - self.mean
        vals, vecs = np.linalg.eigh(Xc.T @ Xc / len(X))      # symmetric matrix -> real eigenpairs, ascending
        order = np.argsort(vals)[::-1]
        self.var_ratio = vals[order] / vals.sum()
        V = vecs[:, order[:self.k]]
        V = V * np.sign(V[np.abs(V).argmax(axis=0), np.arange(self.k)])   # largest loading of each axis positive
        self.components = V.T
        return self

    def transform(self, X):
        return (X - self.mean) @ self.components.T


class GMM1D:
    """1-D Gaussian mixture fit with EM. boundary() gives the point between the two means where the
    weighted components cross; that is the learned label cutoff."""

    def __init__(self, k=2, iters=1000, tol=1e-10):
        self.k, self.iters, self.tol = k, iters, tol

    def _log_joint(self, x):           # log( pi_k N(x | mu_k, var_k) ) for every point and component
        return (np.log(self.pi) - 0.5 * np.log(2 * np.pi * self.var)
                - (x[:, None] - self.mu) ** 2 / (2 * self.var))

    def fit(self, x):
        x = np.asarray(x, dtype=float)
        self.mu = np.quantile(x, np.linspace(0.1, 0.9, self.k))
        self.var, self.pi = np.full(self.k, x.var()), np.full(self.k, 1 / self.k)
        self.loglik_ = []
        for _ in range(self.iters):
            L = self._log_joint(x)                                   # E-step, in log space for stability
            top = L.max(axis=1, keepdims=True)
            log_px = top[:, 0] + np.log(np.exp(L - top).sum(axis=1))
            g = np.exp(L - log_px[:, None])                          # responsibilities gamma_ik
            self.loglik_.append(log_px.sum())
            Nk = g.sum(axis=0)                                       # M-step
            self.pi = Nk / len(x)
            self.mu = g.T @ x / Nk
            self.var = np.maximum((g * (x[:, None] - self.mu) ** 2).sum(axis=0) / Nk, 1e-10)
            if len(self.loglik_) > 1 and abs(self.loglik_[-1] - self.loglik_[-2]) < self.tol * abs(self.loglik_[-1]):
                break
        order = np.argsort(self.mu)
        self.mu, self.var, self.pi = self.mu[order], self.var[order], self.pi[order]
        return self

    def boundary(self):
        """Solve pi1 N(x|mu1,v1) = pi2 N(x|mu2,v2): taking logs gives a x^2 + b x + c = 0."""
        (m1, m2), (v1, v2), (p1, p2) = self.mu[:2], self.var[:2], self.pi[:2]
        a = 1 / (2 * v2) - 1 / (2 * v1)
        b = m1 / v1 - m2 / v2
        c = m2 ** 2 / (2 * v2) - m1 ** 2 / (2 * v1) + np.log(p1 / p2) - 0.5 * np.log(v1 / v2)
        roots = np.roots([a, b, c]).real
        return float(roots[(roots > m1) & (roots < m2)][0])
