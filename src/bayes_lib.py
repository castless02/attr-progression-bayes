"""Modello gerarchico multivariato (empirical Bayes) per la probabilita' individuale di progressione.
Per ogni marcatore v: y_ikv = b0_v + b1_v t + a_iv + c_iv t + e_ikv, (a_iv, c_iv) ~ N(0, G_v),
errori della stessa visita correlati tra marcatori: e_ik ~ N(0, Sigma). Iperparametri stimati con REML
(per marcatore) e correlazioni dai residui; posterior gaussiana esatta degli effetti casuali dato il modello."""
import numpy as np, pandas as pd, warnings, statsmodels.formula.api as smf
warnings.filterwarnings("ignore")
V = ["lnNT", "lnEGFR", "sixmwt", "kccq"]
def fit_hyper(D):
    H = {}; res = {}
    for v in V:
        d = D[["pid", "t", v]].dropna(); n = d.groupby("pid").size(); d = d[d.pid.isin(n[n >= 2].index)]
        m = None
        for rf in ("~t", "~1"):
            try:
                m = smf.mixedlm(f"{v} ~ t", d, groups=d.pid, re_formula=rf).fit(reml=True, method="lbfgs")
                if np.isfinite(m.scale): break
            except Exception: m = None
        G = np.zeros((2, 2)); G[:] = 0
        if rf == "~t": G = m.cov_re.values.copy()
        else: G[0, 0] = m.cov_re.values[0, 0]
        G[1, 1] = max(G[1, 1], 1e-6 * m.scale + 1e-8); G[0, 0] = max(G[0, 0], 1e-6)
        H[v] = dict(b=m.fe_params.values.copy(), G=G, s2=m.scale)
        rr = d.assign(r=m.resid.values); res[v] = rr.set_index(["pid", rr.t.round(4)])["r"]
    Rd = pd.DataFrame(res); Rd = Rd[~Rd.index.duplicated()]
    C = Rd.corr(min_periods=8).reindex(index=V, columns=V).fillna(0).values.copy(); np.fill_diagonal(C, 1)
    w, U = np.linalg.eigh(C); C = (U * np.clip(w, 1e-3, None)) @ U.T; d_ = np.sqrt(np.diag(C)); C = C / np.outer(d_, d_)
    s = np.array([np.sqrt(H[v]["s2"]) for v in V]); H["Sigma"] = C * np.outer(s, s)
    return H
THR = dict(nt_rel=np.log(1.3), nt_abs=700, egfr=np.log(.8), mwt=-35, kccq=-5)
def posterior_prob(g, H, horizon=1.0, t0=None, ndraw=4000, rng=None, events=0, events_known=True):
    """g: visite di un paziente (colonne t, V). Restituisce P(>=2 criteri veri su 12 mesi), prob per marcatore."""
    rng = rng or np.random.default_rng(0)
    t0 = g.t.min() if t0 is None else t0
    rows = []
    for k, r in enumerate(g.itertuples()):
        for j, v in enumerate(V):
            y = getattr(r, v)
            if pd.notna(y): rows.append((k, j, r.t, y))
    Ginv = np.zeros((8, 8)); 
    for j, v in enumerate(V): Ginv[2*j:2*j+2, 2*j:2*j+2] = np.linalg.inv(H[v]["G"])
    if rows:
        n = len(rows); Z = np.zeros((n, 8)); r_ = np.zeros(n); Rm = np.zeros((n, n))
        for a, (k, j, t, y) in enumerate(rows):
            b = H[V[j]]["b"]; Z[a, 2*j] = 1; Z[a, 2*j+1] = t; r_[a] = y - b[0] - b[1] * t
            for c, (k2, j2, _, _) in enumerate(rows):
                if k2 == k: Rm[a, c] = H["Sigma"][j, j2]
        Ri = np.linalg.inv(Rm); P = Z.T @ Ri @ Z + Ginv; Vp = np.linalg.inv(P); mp = Vp @ Z.T @ Ri @ r_
    else:
        Vp = np.linalg.inv(Ginv); mp = np.zeros(8)
    Vp = (Vp + Vp.T) / 2
    u = rng.multivariate_normal(mp, Vp, ndraw)
    ex = np.zeros((ndraw, 4), bool)
    for j, v in enumerate(V):
        b = H[v]["b"]; lev0 = b[0] + b[1]*t0 + u[:, 2*j] + u[:, 2*j+1]*t0
        dlt = (b[1] + u[:, 2*j+1]) * horizon
        if v == "lnNT": ex[:, j] = (dlt > THR["nt_rel"]) & (np.exp(lev0 + dlt) - np.exp(lev0) > THR["nt_abs"])
        elif v == "lnEGFR": ex[:, j] = dlt < THR["egfr"]
        elif v == "sixmwt": ex[:, j] = dlt < THR["mwt"]
        else: ex[:, j] = dlt < THR["kccq"]
    p2 = ((ex.sum(1) + events) >= 2).mean()
    return p2, ex.mean(0)

# ---- Modello a due classi (stabile / in progressione) con ipotesi cliniche prespecificate ----
# Classe progressione: cambiamento atteso a 12 mesi clinicamente rilevante; classe stabile: nessun cambiamento.
# P(progressione | dati) = pi*L1 / (pi*L1 + (1-pi)*L0), con verosimiglianza marginale gaussiana
# (intercette casuali, pendenze con dispersione intra-classe, errori correlati nella stessa visita) e
# verosimiglianza bernoulliana degli eventi (ODI, ricovero HF).
EFF_PROG = np.array([np.log(1.6), np.log(.75), -50.0, -10.0])
EV_MODEL = dict(odi=(.10, .30), hfh=(.03, .20))
def _logmvn(r, S):
    L = np.linalg.cholesky(S); z = np.linalg.solve(L, r)
    return -0.5*z @ z - np.log(np.diag(L)).sum() - 0.5*len(r)*np.log(2*np.pi)
def lc_prob(g, H, pi=0.30, eff=EFF_PROG, tau_frac=0.25, odi=None, hfh=None, t0=None):
    t0 = g.t.min() if t0 is None else t0
    obs = []
    for k, r in enumerate(g.itertuples()):
        for j, v in enumerate(V):
            y = getattr(r, v)
            if pd.notna(y): obs.append((k, j, r.t - t0, y))
    ll = np.zeros(2)
    if obs:
        n = len(obs); R = np.zeros((n, n)); A = np.zeros((n, n)); B = np.zeros((n, n)); mu0 = np.zeros(n); y = np.zeros(n); tt = np.zeros(n)
        for a, (k, j, t, yy) in enumerate(obs):
            v = V[j]; mu0[a] = H[v]["b"][0] + H[v]["b"][1]*t0 + 0*t; y[a] = yy; tt[a] = t
            for c, (k2, j2, t2, _) in enumerate(obs):
                if k2 == k: R[a, c] = H["Sigma"][j, j2]
                if j2 == j:
                    A[a, c] = H[v]["G"][0, 0]
                    B[a, c] = t*t2*(tau_frac*abs(eff[j]))**2
        for c in (0, 1):
            m = mu0 + (eff[[o[1] for o in obs]]*tt if c == 1 else 0)
            ll[c] = _logmvn(y - m, A + B + R + 1e-9*np.eye(n))
    for val, (p0, p1) in ((odi, EV_MODEL["odi"]), (hfh, EV_MODEL["hfh"])):
        if val is None or (isinstance(val, float) and np.isnan(val)): continue
        ll[0] += np.log(p0 if val else 1-p0); ll[1] += np.log(p1 if val else 1-p1)
    lo = np.log(pi) + ll[1] - np.log(1-pi) - ll[0]
    return 1/(1+np.exp(-np.clip(lo, -50, 50)))

# ---- Versione per dominio (modello principale): versione probabilistica della regola 2025 ----
# Classe del paziente c in {stabile, progressione} con prior pi; dato c, ogni dominio continuo d
# (NT-proBNP, eGFR, 6MWT, KCCQ) progredisce (z_d=1) con probabilita' q_c; eventi (ODI, ricovero HF)
# Bernoulli con probabilita' dipendente da c. Si enumerano le 2 x 16 configurazioni (c, z).
# Uscite: P(c = progressione | dati) e P(sum z_d + eventi osservati >= 2 | dati).
import itertools as _it
Q_DOM = (0.05, 0.75)
def lc2_prob(g, H, pi=0.30, eff=EFF_PROG, tau_frac=0.25, odi=None, hfh=None, t0=None, q=Q_DOM, ev_model=None):
    ev_model = ev_model or EV_MODEL
    t0 = g.t.min() if t0 is None else t0
    obs = []
    for k, r in enumerate(g.itertuples()):
        for j, v in enumerate(V):
            y = getattr(r, v)
            if pd.notna(y): obs.append((k, j, r.t - t0, y))
    n = len(obs)
    if n:
        R = np.zeros((n, n)); A = np.zeros((n, n)); mu0 = np.zeros(n); y = np.zeros(n); tt = np.zeros(n); jj = np.array([o[1] for o in obs])
        TT = np.zeros((n, n))
        for a, (k, j, t, yy) in enumerate(obs):
            v = V[j]; mu0[a] = H[v]["b"][0] + H[v]["b"][1]*t0; y[a] = yy; tt[a] = t
            for c, (k2, j2, t2, _) in enumerate(obs):
                if k2 == k: R[a, c] = H["Sigma"][j, j2]
                if j2 == j: A[a, c] = H[v]["G"][0, 0]; TT[a, c] = t*t2
    nev = sum(int(x) for x in (odi, hfh) if x is not None and not (isinstance(x, float) and np.isnan(x)))
    logp = {}
    for z in _it.product((0, 1), repeat=4):
        z = np.array(z)
        if n:
            m = mu0 + eff[jj]*z[jj]*tt
            B = TT*np.outer(z[jj]*tau_frac*np.abs(eff[jj]), z[jj]*tau_frac*np.abs(eff[jj])) + TT*np.outer((1-z[jj])*0.25*tau_frac*np.abs(eff[jj]), (1-z[jj])*0.25*tau_frac*np.abs(eff[jj]))*(jj[:, None] == jj[None, :])
            B = B*(jj[:, None] == jj[None, :])
            lly = _logmvn(y - m, A + B + R + 1e-9*np.eye(n))
        else: lly = 0.0
        for c in (0, 1):
            lp = np.log(pi if c else 1-pi) + (np.log(q[c])*z + np.log(1-q[c])*(1-z)).sum()
            for val, key in ((odi, "odi"), (hfh, "hfh")):
                if val is None or (isinstance(val, float) and np.isnan(val)): continue
                p_ = ev_model[key][c]; lp += np.log(p_ if val else 1-p_)
            logp[(c, tuple(z))] = lp + lly
    L = np.array(list(logp.values())); w = np.exp(L - L.max()); w /= w.sum()
    keys = list(logp.keys())
    p_class = sum(wi for wi, k in zip(w, keys) if k[0] == 1)
    p_rule = sum(wi for wi, k in zip(w, keys) if sum(k[1]) + nev >= 2)
    p_dom = np.array([sum(wi for wi, k in zip(w, keys) if k[1][d]) for d in range(4)])
    return p_class, p_rule, p_dom

# ---- Stima empirica della prevalenza a priori (EM su pi): le verosimiglianze non dipendono da pi ----
def lc2_terms(g, H, **kw):
    """Restituisce le log-verosimiglianze per configurazione (c, z) senza il termine log pi."""
    kw = dict(kw); kw["pi"] = 0.5
    t0 = kw.pop("t0", None); out = {}
    # riusa lc2_prob in modo da restare coerenti: calcola log-pesi con pi=0.5 (costante) tramite chiamata interna
    import types
    pc, pr, pd_ = lc2_prob(g, H, t0=t0, **kw)
    return None
def lc2_logw(g, H, eff=EFF_PROG, tau_frac=0.25, odi=None, hfh=None, t0=None, q=Q_DOM, ev_model=None):
    ev_model = ev_model or EV_MODEL
    t0 = g.t.min() if t0 is None else t0
    obs = []
    for k, r in enumerate(g.itertuples()):
        for j, v in enumerate(V):
            y = getattr(r, v)
            if pd.notna(y): obs.append((k, j, r.t - t0, y))
    n = len(obs)
    if n:
        R = np.zeros((n, n)); A = np.zeros((n, n)); mu0 = np.zeros(n); y = np.zeros(n); tt = np.zeros(n); jj = np.array([o[1] for o in obs]); TT = np.zeros((n, n))
        for a, (k, j, t, yy) in enumerate(obs):
            v = V[j]; mu0[a] = H[v]["b"][0] + H[v]["b"][1]*t0; y[a] = yy; tt[a] = t
            for c, (k2, j2, t2, _) in enumerate(obs):
                if k2 == k: R[a, c] = H["Sigma"][j, j2]
                if j2 == j: A[a, c] = H[v]["G"][0, 0]; TT[a, c] = t*t2
        same = (jj[:, None] == jj[None, :])
    nev = sum(int(x) for x in (odi, hfh) if x is not None and not (isinstance(x, float) and np.isnan(x)))
    L0 = []; L1 = []; NZ = []
    for z in _it.product((0, 1), repeat=4):
        z = np.array(z)
        if n:
            m = mu0 + eff[jj]*z[jj]*tt
            s1 = z[jj]*tau_frac*np.abs(eff[jj]); s0 = (1-z[jj])*0.25*tau_frac*np.abs(eff[jj])
            B = TT*(np.outer(s1, s1) + np.outer(s0, s0))*same
            lly = _logmvn(y - m, A + B + R + 1e-9*np.eye(n))
        else: lly = 0.0
        for c, L in ((0, L0), (1, L1)):
            lp = (np.log(q[c])*z + np.log(1-q[c])*(1-z)).sum()
            for val, key in ((odi, "odi"), (hfh, "hfh")):
                if val is None or (isinstance(val, float) and np.isnan(val)): continue
                p_ = ev_model[key][c]; lp += np.log(p_ if val else 1-p_)
            L.append(lp + lly)
        NZ.append(z.sum() + nev)
    return np.array(L0), np.array(L1), np.array(NZ)
def post_from_logw(L0, L1, NZ, pi):
    a = np.concatenate([L0 + np.log(1-pi), L1 + np.log(pi)]); w = np.exp(a - a.max()); w /= w.sum()
    k = len(L0); return w[k:].sum(), w[np.concatenate([NZ, NZ]) >= 2].sum()
def em_pi(terms, pi=0.3, it=200):
    for _ in range(it):
        pc = np.array([post_from_logw(*t, pi)[0] for t in terms]); new = np.clip(pc.mean(), .02, .98)
        if abs(new - pi) < 1e-5: break
        pi = new
    return pi
