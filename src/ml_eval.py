"""Train ML comparators on independent simulated cohorts and evaluate all methods on the test scenarios."""
import pandas as pd, numpy as np, glob, warnings
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
import statsmodels.api as sm
warnings.filterwarnings("ignore")
TE = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("sim_test/*.csv"))], ignore_index=True)
TR = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("sim_train/*.csv"))], ignore_index=True)
FEAT = [c for c in TR.columns if c.endswith(("_d12", "_d6", "_slope", "_n", "_base")) or c in ("odi", "hfh")]
def lr(): return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
def gb(): return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
models = {}
for regime, tr in (("base", TR[TR.scenario == "base"]), ("pooled", TR)):
    for name, mk in (("LR", lr), ("GB", gb)):
        m = mk().fit(tr[FEAT], tr.prog); models[f"{name}-{regime}"] = m
        print("trained", name, regime, len(tr), flush=True)
for k, m in models.items(): TE[f"p_{k}"] = m.predict_proba(TE[FEAT])[:, 1]
TE.to_csv("results/cbm_test_predictions.csv", index=False)
def calib(y, p):
    p = np.clip(p, 1e-4, 1-1e-4); lp = np.log(p/(1-p))
    try:
        s = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
        i = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit().params[0]
        return s, i
    except Exception: return np.nan, np.nan
METHODS = {"2025 rule": "rule", "3-of-6 rule": "rule3", "Reliable-change rule": "rule_rc", "Bayesian": "p_main",
           "LR (base-trained)": "p_LR-base", "GB (base-trained)": "p_GB-base", "LR (pooled)": "p_LR-pooled", "GB (pooled)": "p_GB-pooled"}
rows = []; rng = np.random.default_rng(3)
for sc, g in TE.groupby("scenario", sort=False):
    y = g.prog.values; fpr_rule = g[y == 0].rule.mean()
    seeds = g.seed.unique(); boot_idx = [np.concatenate([np.where(g.seed.values == s)[0] for s in rng.choice(seeds, len(seeds))]) for _ in range(200)]
    for lab, col in METHODS.items():
        s = g[col].values; binary = lab.endswith("rule")
        cls = s if binary else (s >= .5).astype(int)
        r = dict(scenario=sc, method=lab, FPR=cls[y == 0].mean(), SENS=cls[y == 1].mean())
        bs = np.array([[cls[ix][y[ix] == 0].mean(), cls[ix][y[ix] == 1].mean()] for ix in boot_idx])
        r["FPR_mcse"], r["SENS_mcse"] = bs.std(0)
        if not binary:
            r["AUC"] = roc_auc_score(y, s); r["Brier"] = np.mean((s-y)**2)
            thr = np.quantile(s[y == 0], 1-fpr_rule); r["SENS_at_rule_FPR"] = (s[y == 1] > thr).mean()
            r["cal_slope"], r["cal_intercept"] = calib(y, s)
        rows.append(r)
R = pd.DataFrame(rows); R.to_csv("results/cbm_method_comparison.csv", index=False)
# hyperparameter sensitivity of the Bayesian model
VAR = [c for c in TE.columns if c.startswith("p_") and c not in ("p_main",) and not c.startswith(("p_LR", "p_GB"))] + ["p_main"]
S = []
for sc in ["base", "progressione parziale (2 su 4)", "mancanti reali", "sfavorevole combinato"]:
    g = TE[TE.scenario == sc]; y = g.prog.values
    for v in VAR:
        s = g[v].values; S.append(dict(scenario=sc, variant=v[2:], FPR=(s[y == 0] >= .5).mean(), SENS=(s[y == 1] >= .5).mean(), AUC=roc_auc_score(y, s)))
pd.DataFrame(S).to_csv("results/cbm_sensitivity.csv", index=False)
pd.set_option("display.width", 250, "display.max_rows", 300)
print(R.pivot_table(index="scenario", columns="method", values=["FPR", "SENS"], sort=False).round(2).to_string())
print(R[R.AUC.notna()].pivot_table(index="scenario", columns="method", values="AUC", sort=False).round(3).to_string())
print(pd.DataFrame(S).round(3).to_string())
