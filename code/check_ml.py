"""Checks my hand-written algorithms (ml.py) against the math and against scikit-learn on synthetic data."""
import warnings
import numpy as np
warnings.filterwarnings("ignore")
from sklearn.decomposition import PCA as SkPCA
from sklearn.linear_model import LogisticRegression, Ridge as SkRidge
from sklearn.mixture import GaussianMixture
from scipy.optimize import minimize
from ml import GMM1D, PCA, OneScoreSoftmax, Ridge, SoftmaxRegression

rng = np.random.default_rng(0)
N, d, K = 3000, 5, 3
X = rng.normal(size=(N, d))
y = (X @ rng.normal(size=(d, K)) + rng.gumbel(size=(N, K))).argmax(axis=1)   # labels drawn from a softmax model
counts = np.bincount(y, minlength=K)
s = (N / (K * counts))[y]                                                     # balanced class weights
ok = True

def report(name, value, limit):
    global ok
    ok &= value < limit
    print(f"{'PASS' if value < limit else 'FAIL'}  {name}: {value:.2e} (limit {limit:g})")

# 1) softmax regression
lam = 1e-2
m = SoftmaxRegression(lam=lam)
m.W, m.b = rng.normal(size=(d, K)) * 0.1, np.zeros(K)
J, dW, db = m.loss_grad(X, y, s)
num, eps = np.zeros_like(dW), 1e-6
for i in range(d):
    for k in range(K):
        m.W[i, k] += eps; up = m.loss_grad(X, y, s)[0]
        m.W[i, k] -= 2 * eps; down = m.loss_grad(X, y, s)[0]
        m.W[i, k] += eps
        num[i, k] = (up - down) / (2 * eps)
report("softmax gradient vs finite differences (max abs diff)", np.abs(num - dW).max(), 1e-6)
m = SoftmaxRegression(lam=lam, lr=0.5, iters=50000, tol=1e-13).fit(X, y, s)
report("softmax: largest loss increase between steps", max(np.diff(m.loss_).max(), 0), 1e-12)
sk = LogisticRegression(C=1 / (2 * lam * N), tol=1e-12, max_iter=10000).fit(X, y, sample_weight=s)
report("softmax vs scikit-learn LogisticRegression (max abs prob diff)", np.abs(m.predict_proba(X) - sk.predict_proba(X)).max(), 1e-4)

# 2) ridge regression
t = X @ rng.normal(size=d) + rng.normal(size=N)
report("ridge vs scikit-learn Ridge (max abs coef diff)", np.abs(Ridge(10.0).fit(X, t).w - SkRidge(alpha=10.0).fit(X, t).coef_).max(), 1e-8)

# 3) PCA
Xc = X @ rng.normal(size=(d, d))                       # correlated features
p, q = PCA(2).fit(Xc), SkPCA(2).fit(Xc)
report("PCA components orthonormal (max |V V^T - I|)", np.abs(p.components @ p.components.T - np.eye(2)).max(), 1e-10)
report("PCA vs scikit-learn (max abs diff, sign-free)", np.abs(np.abs(p.components) - np.abs(q.components_)).max(), 1e-8)
report("PCA variance ratios vs scikit-learn", np.abs(p.var_ratio[:2] - q.explained_variance_ratio_).max(), 1e-8)

# 4) 1-D Gaussian mixture by EM
x = np.concatenate([rng.normal(0.01, 0.01, 4000), rng.normal(0.3, 0.2, 1500)])
g = GMM1D(2).fit(x)
report("EM: largest log-likelihood decrease", max(-np.diff(g.loglik_).min(), 0), 1e-6)
h = GaussianMixture(2, tol=1e-10, max_iter=2000, reg_covar=1e-12, random_state=0).fit(x[:, None])   # no variance padding, like mine
o = np.argsort(h.means_.ravel())
report("GMM means vs scikit-learn", np.abs(g.mu - h.means_.ravel()[o]).max(), 1e-4)
report("GMM weights vs scikit-learn", np.abs(g.pi - h.weights_[o]).max(), 1e-4)
grid = np.linspace(g.mu[0], g.mu[1], 200001)
dens = h.predict_proba(grid[:, None])[:, o]
report("boundary vs scikit-learn's crossing point", abs(g.boundary() - grid[np.argmax(dens[:, 1] > dens[:, 0])]), 1e-4)
# 5) one-score softmax (the free softmax with w_middle = (w_first + w_last) / 2)
t = X @ rng.normal(size=d) + rng.logistic(size=N)
yo = np.digitize(t, [-0.5, 1.0])                        # ordered labels drawn from a one-score model
w8 = rng.uniform(0.5, 2, N)
q = OneScoreSoftmax(lam=1e-2)
q.w, q.b = rng.normal(size=d) * 0.1, rng.normal(size=3) * 0.1
J, dw, db = q.loss_grad(X, yo, w8)
num = []
for arr, i in [(q.w, i) for i in range(d)] + [(q.b, i) for i in range(3)]:
    arr[i] += eps; up = q.loss_grad(X, yo, w8)[0]; arr[i] -= 2 * eps; down = q.loss_grad(X, yo, w8)[0]; arr[i] += eps
    num.append((up - down) / (2 * eps))
report("one-score softmax gradient vs finite differences", np.abs(np.array(num) - np.r_[dw, db]).max(), 1e-6)
q = OneScoreSoftmax(lam=1e-2, lr=0.5, iters=50000, tol=1e-14).fit(X, yo, w8)
report("one-score softmax: largest loss increase between steps", max(np.diff(q.loss_).max(), 0), 1e-12)
def nll(th):
    r_ = OneScoreSoftmax(lam=1e-2); r_.w, r_.b = th[:d], th[d:]
    J, dw, db = r_.loss_grad(X, yo, w8)
    return J, np.r_[dw, db]
th = minimize(nll, np.zeros(d + 3), jac=True, method="L-BFGS-B", options={"gtol": 1e-12, "ftol": 1e-15, "maxiter": 10000}).x
r_ = OneScoreSoftmax(lam=1e-2); r_.w, r_.b = th[:d], th[d:]
report("one-score softmax vs SciPy L-BFGS on the same loss (max abs prob diff)", np.abs(q.predict_proba(X) - r_.predict_proba(X)).max(), 1e-4)
F = SoftmaxRegression(lam=0); F.W = np.c_[-q.w, 0 * q.w, q.w]; F.b = q.b
report("one-score softmax = free softmax with w_mid = (w_first + w_last)/2", np.abs(F.predict_proba(X) - q.predict_proba(X)).max(), 1e-12)
print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
