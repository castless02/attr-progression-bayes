"""Probability of true progression for one patient, using the published aggregate parameters.

Run from the repository root:  python examples/example_patient.py
"""
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, "src")
from bayes_lib import lc2_prob, V   # V = ["lnNT", "lnEGFR", "sixmwt", "kccq"]

P = json.load(open("params/parametri_aggregati_simulazione.json"))

def hyperparameters(noise="reml"):
    """Population hyperparameters built from the aggregate cohort estimates (no patient data needed)."""
    sd = np.array(P["sd_reml"] if noise == "reml" else P["sd_mad"])
    H = {v: dict(b=np.array([P["MU"][j], 0.0]), G=np.array([[P["SDI"][j] ** 2, 0.0], [0.0, 1e-8]]), s2=sd[j] ** 2)
         for j, v in enumerate(V)}
    H["Sigma"] = np.array(P["corr"]) * np.outer(sd, sd)
    return H

# One row per visit: t in years from the first visit; NT-proBNP (ng/L) and eGFR on the log scale; empty = not measured
visits = pd.DataFrame({
    "t":      [0.0, 0.5, 1.0],
    "lnNT":   np.log([1800, 2300, 2900]),
    "lnEGFR": np.log([62, 58, 55]),
    "sixmwt": [380, 360, 330],
    "kccq":   [72, 70, 63],
})

p_class, p_2of6, p_param = lc2_prob(visits, hyperparameters("reml"), pi=0.30, odi=None, hfh=0)
print(f"P(progression in at least 2 of 6 criteria) = {p_2of6:.2f}")
for name, p in zip(["NT-proBNP", "eGFR", "6MWD", "KCCQ"], p_param):
    print(f"  P({name} truly worsening) = {p:.2f}")
