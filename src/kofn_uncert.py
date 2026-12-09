"""(1) Propagate the uncertainty of the noise estimates (joint patient bootstrap, 500 replicates) into the FPR of k-of-n rules.
(2) FPR with noise values taken from controlled test-retest studies in the literature."""
import numpy as np, pandas as pd
import kofn as K
B = pd.read_csv("params/bootstrap_rumore.csv"); V = ["lnNT", "lnEGFR", "sixmwt", "kccq"]
LIT = np.array([0.617/(1.96*np.sqrt(2)), 0.165/(1.96*np.sqrt(2)), 32.4/(1.96*np.sqrt(2)), 11.22/np.sqrt(2)])
rng = np.random.default_rng(21); rows = []
for lab, pre in (("REML", "reml_"), ("robust", "rob_")):
    for b, r in B.iterrows():
        sd = r[[pre+v for v in V]].values.astype(float)
        p6 = np.concatenate([K.per_param_fp(sd, rng, N=60000), [.05, .02]]); ind = K.poisson_binomial(p6)
        cor = K.corr_sim(sd, (.05, .02), rng, N=30000)
        rows.append(dict(noise=lab, rep=b, fpr2_ind=ind[2:].sum(), fpr2_cor=cor[2:].sum(), fpr3_cor=cor[3:].sum(),
                         **{f"p_{v}": p6[j] for j, v in enumerate(V)}))
U = pd.DataFrame(rows); U.to_csv("results/kofn_fpr_bootstrap.csv", index=False)
S = U.groupby("noise")[["fpr2_ind", "fpr2_cor", "fpr3_cor", "p_lnNT", "p_lnEGFR", "p_sixmwt", "p_kccq"]].quantile([.025, .5, .975]).round(3)
print(S.to_string())
p6 = np.concatenate([K.per_param_fp(LIT, rng), [.05, .02]]); ind = K.poisson_binomial(p6); cor = K.corr_sim(LIT, (.05, .02), rng)
L = dict(sd=LIT.round(3).tolist(), per_param=p6.round(3).tolist(), fpr2_ind=ind[2:].sum(), fpr2_cor=cor[2:].sum(), fpr3_cor=cor[3:].sum(),
         fpr2_noevents_cor=None)
# also: what share of the rule's FPR is due to the two events alone (no measurement noise)?
p0 = np.array([0, 0, 0, 0, .05, .02]); L["fpr2_events_only"] = K.poisson_binomial(p0)[2:].sum()
print(L); pd.Series(L).to_json("results/kofn_fpr_literature.json")
