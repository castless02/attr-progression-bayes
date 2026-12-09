"""Simulation for the CBM manuscript: threshold rules, Bayesian model (with hyperparameter variants)
and per-patient features for machine-learning comparators. Uses only aggregate parameters
estimated from the cohort (params/parametri_aggregati_simulazione.json)."""
import numpy as np, pandas as pd, json, sys, os, time, multiprocessing as mp
from bayes_lib import fit_hyper, lc2_logw, post_from_logw, V
J = json.load(open("params/parametri_aggregati_simulazione.json"))
MU, SDI, PAV = map(np.array, (J["MU"], J["SDI"], J["PAV"]))
Cr = np.array(J["corr"]); w, U = np.linalg.eigh(Cr); Cr = (U*np.clip(w, 1e-3, None))@U.T; d_ = np.sqrt(np.diag(Cr)); Cr = Cr/np.outer(d_, d_); LC = np.linalg.cholesky(Cr)
EFFS = {"rilevante": np.array([np.log(1.6), np.log(.75), -50, -10]), "al limite": np.array([np.log(1.35), np.log(.78), -40, -7]),
        "marcato": np.array([np.log(2.2), np.log(.6), -80, -18])}
DRIFT = np.array([np.log(1.1), np.log(.95), -10, -2])
NOISE = {"REML": np.array(J["sd_reml"]), "MAD": np.array(J["sd_mad"]),
         # literature (controlled test-retest) noise: NT-proBNP RCV 61.7% (Meijers 2017), eGFR RCV 16.5% (Thoeni 2022),
         # 6MWD MDD95 32.4 m (Shoemaker 2013), KCCQ-OS SD of 6-week change 11.22 (Hejjaji 2021); sigma = RCV/(1.96*sqrt2) or SDchange/sqrt2
         "LIT": np.array([0.617/(1.96*np.sqrt(2)), 0.165/(1.96*np.sqrt(2)), 32.4/(1.96*np.sqrt(2)), 11.22/np.sqrt(2)])}
BASE = dict(rumore="REML", visite="0-6-12", mancanti="completi", prevalenza=.35, effetto="rilevante", profilo="tutti", errori="gauss", deriva="no")
SCEN = {"base": {}, "rumore MAD": dict(rumore="MAD"), "visite 0-12": dict(visite="0-12"), "visite 0-6-12-18": dict(visite="0-6-12-18"),
        "mancanti reali": dict(mancanti="reale"), "prevalenza 15%": dict(prevalenza=.15), "effetto al limite": dict(effetto="al limite"),
        "effetto marcato": dict(effetto="marcato"), "progressione parziale (2 su 4)": dict(profilo="parziale"),
        "errori a code pesanti (t3)": dict(errori="t3"), "deriva lieve negli stabili": dict(deriva="si"),
        "sfavorevole combinato": dict(mancanti="reale", prevalenza=.15, profilo="parziale", errori="t3", deriva="si"),
        "sfavorevole, visite 0-6-12-18": dict(visite="0-6-12-18", mancanti="reale", prevalenza=.15, profilo="parziale", errori="t3", deriva="si"),
        "rumore letteratura": dict(rumore="LIT"), "rumore letteratura, mancanti reali": dict(rumore="LIT", mancanti="reale")}
# model variants for the hyperparameter sensitivity analysis (name -> kwargs for lc2_logw)
VARIANTS = {"main": {}, "q_0.02_0.90": dict(q=(.02, .90)), "q_0.10_0.60": dict(q=(.10, .60)), "tau_0.10": dict(tau_frac=.10),
            "tau_0.50": dict(tau_frac=.50), "eff_assunto_al_limite": dict(eff=EFFS["al limite"]), "eff_assunto_marcato": dict(eff=EFFS["marcato"])}

def generate(seed, scen):
    c = dict(BASE, **SCEN[scen]); rng = np.random.default_rng(seed); N = 60
    sd = NOISE[c["rumore"]]; EFF = EFFS[c["effetto"]]; prog = rng.random(N) < c["prevalenza"]
    times = {"0-12": [0, 1.0], "0-6-12": [0, .5, 1.0], "0-6-12-18": [0, .5, 1.0, 1.5]}[c["visite"]]
    rows = []
    for i in range(N):
        lev = MU + SDI*rng.standard_normal(4)
        if prog[i]:
            mask = np.ones(4) if c["profilo"] == "tutti" else np.isin(np.arange(4), rng.choice(4, 2, replace=False)).astype(float)
            slope = mask*EFF*(1 + .25*rng.standard_normal(4))
        else:
            slope = DRIFT*(1 + .5*rng.standard_normal(4)) if c["deriva"] == "si" else np.zeros(4)
        for t in times:
            tt = t + (rng.uniform(-1, 1)/12 if t > 0 else 0)
            z = rng.standard_normal(4) if c["errori"] == "gauss" else rng.standard_t(3, 4)/np.sqrt(3)
            y = lev + slope*tt + (LC @ z)*sd
            y[3] = np.clip(y[3], 0, 100); y[2] = max(y[2], 0)
            if c["mancanti"] == "reale": y = np.where(rng.random(4) < PAV, y, np.nan)
            rows.append(dict(pid=i, t=tt, lnNT=y[0], lnEGFR=y[1], sixmwt=y[2], kccq=y[3]))
    D = pd.DataFrame(rows)
    odi = np.where(prog, rng.random(N) < .35, rng.random(N) < .05); hfh = np.where(prog, rng.random(N) < .15, rng.random(N) < .02)
    odi_av = rng.random(N) < (.86 if c["mancanti"] == "reale" else 1)
    return c, D, prog, odi, hfh, odi_av, rng

def features(g, odi_obs, hfh):
    """Fixed-length features for ML: change 0->12, change 0->6, OLS slope, n obs, baseline; events. NaN when unavailable."""
    f = {}
    for v in V:
        s = g[["t", v]].dropna()
        base = s[v].iloc[0] if len(s) and s.t.iloc[0] < .05 else np.nan
        x12 = s[(s.t > .75) & (s.t < 1.25)][v]; x6 = s[(s.t > .25) & (s.t < .75)][v]
        f[f"{v}_d12"] = (x12.iloc[0] - base) if len(x12) and not np.isnan(base) else np.nan
        f[f"{v}_d6"] = (x6.iloc[0] - base) if len(x6) and not np.isnan(base) else np.nan
        sw = s[s.t <= 1.1] if g.t.max() <= 1.3 else s
        f[f"{v}_slope"] = np.polyfit(sw.t, sw[v], 1)[0] if len(sw) >= 2 and sw.t.std() > 0 else np.nan
        f[f"{v}_n"] = len(s); f[f"{v}_base"] = base
    f["odi"] = np.nan if odi_obs is None else odi_obs; f["hfh"] = hfh
    return f

def one(args):
    seed, scen, mode = args
    c, D, prog, odi, hfh, odi_av, rng = generate(seed, scen)
    out = []
    if mode == "train":
        for i in range(len(prog)):
            g = D[D.pid == i].sort_values("t"); oo = int(odi[i]) if odi_av[i] else None
            out.append(dict(seed=seed, scenario=scen, prog=int(prog[i]), **features(g, oo, int(hfh[i]))))
        return out
    try: H = fit_hyper(D)
    except Exception: return None
    if c["visite"] == "0-12":
        s_ext = NOISE["REML"]; H["Sigma"] = Cr*np.outer(s_ext, s_ext)
        for j, v in enumerate(V): H[v]["s2"] = s_ext[j]**2
    k = np.sqrt(2)*np.array([np.sqrt(H[v]["s2"]) for v in V])*0.84
    terms = {vn: [] for vn in VARIANTS}
    for i in range(len(prog)):
        g = D[D.pid == i].sort_values("t"); a = g.iloc[0]; b = g.iloc[(g.t - 1).abs().argmin()]
        ev = int(odi[i] and odi_av[i]) + int(hfh[i]); fl, rc = [], []
        if pd.notna(a.lnNT) and pd.notna(b.lnNT):
            d = b.lnNT-a.lnNT; ab = np.exp(b.lnNT)-np.exp(a.lnNT); fl.append(d > np.log(1.3) and ab > 700); rc.append(d > np.log(1.3)+k[0] and ab > 700)
        if pd.notna(a.lnEGFR) and pd.notna(b.lnEGFR): d = b.lnEGFR-a.lnEGFR; fl.append(d < np.log(.8)); rc.append(d < np.log(.8)-k[1])
        if pd.notna(a.sixmwt) and pd.notna(b.sixmwt): d = b.sixmwt-a.sixmwt; fl.append(d < -35); rc.append(d < -35-k[2])
        if pd.notna(a.kccq) and pd.notna(b.kccq): d = b.kccq-a.kccq; fl.append(d < -5); rc.append(d < -5-k[3])
        gr = g if c["visite"] == "0-6-12-18" else g[g.t <= 1.1]
        oo = int(odi[i]) if odi_av[i] else None
        r = dict(seed=seed, scenario=scen, prog=int(prog[i]), rule=int(sum(fl)+ev >= 2), rule3=int(sum(fl)+ev >= 3), rule_rc=int(sum(rc)+ev >= 2),
                 n_eval=len(fl)+int(odi_av[i])+1, **features(g, oo, int(hfh[i])))
        for vn, kw in VARIANTS.items():
            tm = lc2_logw(gr, H, odi=oo, hfh=int(hfh[i]), t0=0.0, **kw); terms[vn].append(tm)
            pc, pr = post_from_logw(*tm, .30); r[f"p_{vn}"] = pr
            if vn == "main":
                for pi in (.15, .50): r[f"p_main_pi{int(pi*100)}"] = post_from_logw(*tm, pi)[1]
        out.append(r)
    return out

if __name__ == "__main__":
    mode = sys.argv[1]; NC = int(sys.argv[2]); os.makedirs(f"sim_{mode}", exist_ok=True)
    seed0 = 1000 if mode == "test" else 500000   # training seeds never overlap test seeds
    for j, sc in enumerate(SCEN):
        f = f"sim_{mode}/{j:02d}.csv"
        if os.path.exists(f): continue
        t0 = time.time()
        with mp.Pool(2) as pool:
            res = [x for r in pool.map(one, [(seed0*(j+1) + c_, sc, mode) for c_ in range(NC)], chunksize=5) if r for x in r]
        pd.DataFrame(res).to_csv(f, index=False); print(mode, sc, len(res), round(time.time()-t0), flush=True)
    print("DONE", flush=True)
