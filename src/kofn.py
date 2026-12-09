"""General k-of-n formulation: false-positive rate of a k-of-n threshold rule under measurement noise.
Independent errors -> Poisson-binomial distribution of the number of flagged parameters; correlated errors -> Monte Carlo."""
import numpy as np, pandas as pd, json
from scipy.stats import norm
J = json.load(open("params/parametri_aggregati_simulazione.json"))
MU, SDI = np.array(J["MU"]), np.array(J["SDI"]); C = np.array(J["corr"])
w, U = np.linalg.eigh(C); C = (U*np.clip(w, 1e-3, None))@U.T; d = np.sqrt(np.diag(C)); C = C/np.outer(d, d); L = np.linalg.cholesky(C)
def per_param_fp(sd, rng, N=400000):
    lev = MU[0] + SDI[0]*rng.standard_normal(N); e0, e1 = sd[0]*rng.standard_normal(N), sd[0]*rng.standard_normal(N)
    nt0, nt1 = np.exp(lev+e0), np.exp(lev+e1)
    p_nt = np.mean((nt1/nt0 - 1 > .30) & (nt1 - nt0 > 700))
    s2 = np.sqrt(2)*sd
    return np.array([p_nt, norm.cdf(np.log(.8), 0, s2[1]), norm.cdf(-35, 0, s2[2]), norm.cdf(-5, 0, s2[3])])
def poisson_binomial(p):
    pmf = np.array([1.0])
    for pj in p: pmf = np.convolve(pmf, [1-pj, pj])
    return pmf
def corr_sim(sd, p_ev, rng, N=400000):
    lev = MU + SDI*rng.standard_normal((N, 4))
    e0 = (rng.standard_normal((N, 4)) @ L.T)*sd; e1 = (rng.standard_normal((N, 4)) @ L.T)*sd
    y0, y1 = lev+e0, lev+e1; dd = y1-y0
    F = np.zeros((N, 6), bool)
    F[:, 0] = (dd[:, 0] > np.log(1.3)) & (np.exp(y1[:, 0]) - np.exp(y0[:, 0]) > 700)
    F[:, 1] = dd[:, 1] < np.log(.8); F[:, 2] = dd[:, 2] < -35; F[:, 3] = dd[:, 3] < -5
    F[:, 4] = rng.random(N) < p_ev[0]; F[:, 5] = rng.random(N) < p_ev[1]
    return np.bincount(F.sum(1), minlength=7)/N
if __name__ == "__main__":
    rng = np.random.default_rng(11); rows = []
    for lab, sd in (("REML", np.array(J["sd_reml"])), ("robust", np.array(J["sd_mad"]))):
        p4 = per_param_fp(sd, rng); p6 = np.concatenate([p4, [.05, .02]])
        ind = poisson_binomial(p6); cor = corr_sim(sd, (.05, .02), rng)
        for k in range(1, 5):
            rows.append(dict(noise=lab, k=k, FPR_independent=ind[k:].sum(), FPR_correlated=cor[k:].sum()))
        rows.append(dict(noise=lab, k="per-parameter", FPR_independent=";".join(f"{x:.3f}" for x in p6), FPR_correlated=""))
    T = pd.DataFrame(rows); T.to_csv("results/kofn_fpr.csv", index=False); print(T.to_string())
    # design chart: FPR of a k-of-n rule with equal per-parameter false-positive probability p (independent errors)
    P = np.linspace(0, .4, 81); G = []
    for n in (4, 6, 8):
        for k in (1, 2, 3):
            for p in P: G.append(dict(n=n, k=k, p=p, FPR=poisson_binomial([p]*n)[k:].sum()))
    pd.DataFrame(G).to_csv("results/kofn_design.csv", index=False)
    