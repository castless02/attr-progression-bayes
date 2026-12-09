"""Tutte le figure dell'articolo con stile unico: larghezza = larghezza del testo (6.47 in, Elsevier 3p),
font 8 pt, esportate in PDF vettoriale senza ritaglio, quindi in LaTeX scala 1:1."""
import json, itertools, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import roc_curve
from scipy.stats import norm
TW = 468/72.27   # \textwidth in pollici
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#666666", "xtick.color": "#555555", "ytick.color": "#555555", "axes.grid": True, "axes.linewidth": .7,
    "grid.color": "#e8e8e8", "grid.linewidth": .5, "axes.axisbelow": True, "legend.frameon": False, "axes.titlelocation": "left",
    "lines.linewidth": 1.5, "pdf.fonttype": 42, "figure.constrained_layout.use": True,
    "figure.constrained_layout.h_pad": 0.02, "figure.constrained_layout.w_pad": 0.02})
C1, C2, C3, C4, GR, INK = "#257de0", "#f47230", "#00b894", "#8e44ad", "#9a9a9a", "#2b2b2b"
OUT = "figures/"
def save(f, n): f.savefig(OUT + n + ".pdf"); f.savefig(OUT + n + ".png", dpi=300); plt.close(f)
J = json.load(open("params/parametri_aggregati_simulazione.json"))

# 1. schema dello studio
f, ax = plt.subplots(figsize=(TW, 2.45)); ax.set_xlim(0, 104); ax.set_ylim(0, 40); ax.axis("off")
def box(x, y, w, h, title, body, col):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=col + "1f", ec=col, lw=1.0))
    ax.text(x + w/2, y + h - 1.8, title, ha="center", va="top", fontsize=7.5, weight="bold", color=INK)
    ax.text(x + w/2, y + (h - 5)/2, body, ha="center", va="center", fontsize=6.8, color=INK, linespacing=1.3)
def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, lw=.9, color="#555555"))
box(0.5, 10, 18.5, 20, "1. Routine data", "60 patients\n193 visits\nNT-proBNP, eGFR,\n6MWD, KCCQ,\ndiuretics, admissions", GR)
box(22.5, 10, 18.5, 20, "2. Visit noise", "mixed models\n(REML, robust),\nbootstrap,\ntest-retest data", C1)
box(44.5, 22, 22, 16, "3a. k-of-n rule", "Poisson-binomial\nfalse-positive rate", C2)
box(44.5, 1.5, 22, 17, "3b. Bayesian model", "32 latent states,\nexact posterior,\nmissing data allowed", C3)
box(70.5, 22, 33, 16, "4. Simulation (ADEMP)", "15 scenarios: rules, ML,\nBayesian model", C4)
box(70.5, 1.5, 33, 17, "5. Real cohort (36 patients)", "rule vs model;\nclinical adjudication\nof discordant cases", INK)
arrow(19.6, 20, 22.0, 20); arrow(41.6, 23, 44.0, 28); arrow(41.6, 17, 44.0, 11)
arrow(67.2, 30, 70.0, 30); arrow(67.2, 10, 70.0, 10); arrow(67.2, 13, 70.0, 24); arrow(67.2, 27, 70.0, 15)
save(f, "fig_workflow")

# 2. rumore visita-visita: variazione attesa in 12 mesi in un paziente stabile
P = [("NT-proBNP change (%)", 0.48, 0.28, "log", +0.30, "> +30%"), ("eGFR change (%)", 0.125, 0.085, "log", -0.20, "< −20%"),
     ("6MWD change (m)", 49, 27, "lin", -35, "< −35 m"), ("KCCQ change (points)", 12.8, 9.5, "lin", -5, "< −5 points")]
f, axs = plt.subplots(1, 4, figsize=(TW, 2.15))
for a, (lab, s1, s2, sc, thr, tl) in zip(axs, P):
    pr = []
    for s, col in ((s1, C1), (s2, C2)):
        sd = np.sqrt(2)*s
        if sc == "log":
            x = np.linspace(-0.85 if thr > 0 else -0.6, 2.1 if thr > 0 else 0.5, 600); d = np.log1p(x); pdf = norm.pdf(d, 0, sd)
            t = np.log1p(thr); p = 1-norm.cdf(t/sd) if thr > 0 else norm.cdf(t/sd); xx = x*100
        else:
            x = np.linspace(-4.2*s1, 4.2*s1, 600); pdf = norm.pdf(x, 0, sd); p = norm.cdf(thr/sd); xx = x
        pdf = pdf/pdf.max(); a.plot(xx, pdf, color=col)
        m = xx > thr*100 if thr > 0 and sc == "log" else (xx < thr*100 if sc == "log" else xx < thr)
        a.fill_between(xx, 0, pdf, where=m, color=col, alpha=.18, lw=0); pr.append(p)
    a.axvline(thr*100 if sc == "log" else thr, color=INK, lw=.8, ls="--")
    a.set_title(f"threshold {tl}")
    a.text(.98, .97, f"flagged:\n{pr[0]:.0%} REML\n{pr[1]:.0%} robust", transform=a.transAxes, ha="right", va="top", fontsize=6.5, color=INK, linespacing=1.25)
    a.set_xlabel(lab); a.set_yticks([]); a.set_ylim(0, 1.08); a.grid(axis="y", visible=False)
axs[0].set_ylabel("relative density")
axs[0].plot([], [], color=C1, label="REML noise"); axs[0].plot([], [], color=C2, label="robust noise")
f.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
save(f, "fig_noise")

# 3. k-su-n
G = pd.read_csv("results/kofn_design.csv"); K = pd.read_csv("results/kofn_fpr.csv")
f, ax = plt.subplots(1, 3, figsize=(TW, 2.2), sharey=True)
for a, n in zip(ax, (4, 6, 8)):
    for k, col in zip((1, 2, 3), (C2, C1, C3)):
        g = G[(G.n == n) & (G.k == k)]; a.plot(g.p, g.FPR, color=col, label=f"k = {k}")
    a.set_title(f"n = {n} parameters"); a.set_xlabel("per-parameter probability p")
    a.xaxis.set_major_formatter(PercentFormatter(1, decimals=0)); a.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
for lab, mk in (("REML", "o"), ("robust", "D")):
    pp = np.array([float(x) for x in K[(K.noise == lab) & (K.k == "per-parameter")].FPR_independent.iloc[0].split(";")])
    fpr = float(K[(K.noise == lab) & (K.k == "2")].FPR_independent.iloc[0])
    ax[1].scatter([pp.mean()], [fpr], color=INK, marker=mk, s=18, zorder=4)
    ax[1].annotate(f"cohort, {lab}: {fpr:.0%}", (pp.mean(), fpr), xytext=(7, -11) if lab == "REML" else (9, -13), textcoords="offset points", fontsize=6.5)
ax[0].set_ylabel("false-positive rate of the rule"); ax[0].legend(loc="upper left")
save(f, "fig_kofn")

# 4. curve ROC
T = pd.read_csv("results/cbm_test_predictions.csv")
SC = [("base", "Base case"), ("mancanti reali", "Real-world missingness"), ("rumore letteratura", "Literature (test-retest)\nnoise"),
      ("rumore letteratura, mancanti reali", "Literature noise\n+ missingness")]
f, axs = plt.subplots(1, 4, figsize=(TW, 2.25), sharey=True)
for a, (sc, lab) in zip(axs, SC):
    g = T[T.scenario == sc]; y = g.prog.values
    for col, c, nm in (("p_GB-base", C4, "Gradient boosting"), ("p_main", C3, "Bayesian model")):
        fp, tp, _ = roc_curve(y, g[col]); a.plot(fp, tp, color=c, lw=1.3, label=nm)
    for col, mk, nm in (("rule", "o", "2025 rule (2 of 6)"), ("rule3", "s", "3-of-6 rule"), ("rule_rc", "D", "Reliable-change rule")):
        r = g[col].values; a.scatter([r[y == 0].mean()], [r[y == 1].mean()], color=C1, marker=mk, s=20, zorder=4, edgecolor="white", lw=.5, label=nm)
    a.plot([0, 1], [0, 1], color="#cccccc", lw=.7, ls="--"); a.set_title(lab if "\n" in lab else lab + "\n ")
    a.set_xlabel("false-positive rate"); a.set_xlim(0, 1); a.set_ylim(0, 1.01); a.set_xticks([0, .5, 1]); a.set_xticklabels(["0", "0.5", "1"])
axs[0].set_ylabel("sensitivity")
f.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncol=5)
save(f, "fig_roc")

# 5. calibrazione
EN = {"base": "Base case", "mancanti reali": "Real-world missingness", "sfavorevole combinato": "Unfavourable combined"}
f, a = plt.subplots(figsize=(3.15, 2.85)); a.plot([0, 1], [0, 1], color=GR, lw=.8, ls="--")
for sc, col, mk in (("base", C1, "o"), ("mancanti reali", C2, "D"), ("sfavorevole combinato", C3, "s")):
    g = T[T.scenario == sc]; b = pd.cut(g.p_main, [0, .1, .3, .5, .7, .9, 1.0001], include_lowest=True)
    k = g.groupby(b, observed=True).agg(p=("p_main", "mean"), o=("prog", "mean"))
    a.plot(k.p, k.o, color=col, marker=mk, ms=4, label=EN[sc])
a.set_xlabel("predicted probability (binned)"); a.set_ylabel("observed proportion of progressors")
a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_aspect("equal"); a.legend(loc="upper left")
save(f, "fig_calibration")

# 6. esempio A e B
SD = np.array(J["sd_reml"]); EFF = np.array([np.log(1.6), np.log(.75), -50., -10.])
def lik(d, j, z):
    tau = .25 if z else .0625; s = np.sqrt(2*SD[j]**2 + (tau*EFF[j])**2); return norm.pdf(d, z*EFF[j], s)
def post(obs, pi=.3, q=(.05, .75), r={"odi": (.10, .30), "hf": (.03, .20)}, ev={"odi": 0, "hf": 0}):
    num = den = 0.
    for c in (0, 1):
        for zs in itertools.product((0, 1), repeat=4):
            w = pi if c else 1 - pi
            for z in zs: w *= q[c] if z else 1 - q[c]
            for kk, e in ev.items(): w *= r[kk][c] if e else 1 - r[kk][c]
            for j, d in obs.items(): w *= lik(d, j, zs[j])
            den += w; num += w * (sum(zs) + sum(ev.values()) >= 2)
    return num/den
LR = [("A", "KCCQ −6 points", lik(-6, 3, 1)/lik(-6, 3, 0)), ("A", "6MWD −40 m", lik(-40, 2, 1)/lik(-40, 2, 0)),
      ("B", "NT-proBNP +50%", lik(np.log(1.5), 0, 1)/lik(np.log(1.5), 0, 0)), ("B", "eGFR −30%", lik(np.log(.7), 1, 1)/lik(np.log(.7), 1, 0))]
ps = [post({}), post({3: -6., 2: -40.}), post({0: np.log(1.5), 1: np.log(.7)})]
f, (a1, a2) = plt.subplots(1, 2, figsize=(TW, 2.2), gridspec_kw={"width_ratios": [1.7, 1]})
yy = np.arange(4)[::-1]; vals = [v for *_, v in LR]
a1.barh(yy, vals, color=[C2 if p == "A" else C1 for p, *_ in LR], height=.55); a1.set_xscale("log"); a1.axvline(1, color=INK, lw=.7)
a1.set_yticks(yy); a1.set_yticklabels([f"Patient {p}: {t}" for p, t, _ in LR])
for y_, v in zip(yy, vals): a1.text(v*1.12, y_, f"{v:.1f}", va="center", fontsize=7, color=INK)
a1.set_xlim(.5, 20); a1.set_xticks([.5, 1, 2, 5, 10, 20]); a1.set_xticklabels(["0.5", "1", "2", "5", "10", "20"]); a1.minorticks_off()
a1.set_xlabel("likelihood ratio, progressing vs stable (log scale)"); a1.set_title("Weight of each change"); a1.grid(axis="y", visible=False)
a2.bar(["no data", "Patient A", "Patient B"], ps, color=[GR, C2, C1], width=.55); a2.axhline(.5, color=INK, lw=.7, ls="--")
a2.text(0.5, .51, "0.5", fontsize=6.5, color=INK, va="bottom", ha="center")
for i, p in enumerate(ps): a2.text(i, p + .02, f"{p:.2f}", ha="center", fontsize=7, color=INK)
a2.set_ylim(0, 1); a2.set_ylabel("P(progression in ≥2 of 6)"); a2.set_title("Posterior probability"); a2.grid(axis="x", visible=False)
save(f, "fig_example")

# 7. coorte reale
import os
if os.path.exists("private/real_cohort.csv"):   # patient-level data: not distributed with this repository
  B = pd.read_csv("private/real_cohort.csv").sort_values("P_2su6_pi30").reset_index(drop=True)
  ADJ = json.load(open("private/adjudication.json"))   # {patient pseudonym: 1 worsened / 0 stable}, discordant patients only
  f, ax = plt.subplots(figsize=(TW, 2.9)); x = np.arange(len(B))
  ax.vlines(x, B.P_2su6_pi15, B.P_2su6_pi50, color="#c8c8c8", lw=2.0, zorder=1)
  for i, r in B.iterrows():
      if r.pid in ADJ: ax.scatter(i, r.P_2su6_pi30, s=30, color=C2 if ADJ[r.pid] else C1, edgecolor="white", lw=.6, zorder=3)
      else: ax.scatter(i, r.P_2su6_pi30, s=18, color="white", edgecolor=GR, lw=.9, zorder=3)
      if r.regola_2su6 == 1: ax.scatter(i, 1.07, marker="D", s=14, color=INK, zorder=3)
      ax.text(i, -0.09, str(int(r.n_valutabili)), ha="center", fontsize=6, color="#555555")
  ax.axhline(.5, color=INK, lw=.7, ls="--")
  ax.set_xlim(-1, len(B)); ax.set_ylim(-.13, 1.12); ax.set_xticks([]); ax.set_yticks([0, .25, .5, .75, 1]); ax.set_ylabel("P(progression in ≥2 of 6)")
  ax.set_xlabel("patients ordered by probability (numbers: parameters evaluable by the rule)")
  h = [plt.Line2D([], [], marker="o", ls="", color=C2, ms=5, label="discordant, adjudicated worsened"),
       plt.Line2D([], [], marker="o", ls="", color=C1, ms=5, label="discordant, adjudicated stable"),
       plt.Line2D([], [], marker="o", ls="", mfc="white", mec=GR, ms=4, label="concordant (not adjudicated)"),
       plt.Line2D([], [], marker="D", ls="", color=INK, ms=3.5, label="positive by the 2025 rule"),
       plt.Line2D([], [], color="#c8c8c8", lw=2, label="range for π = 0.15–0.50")]
  f.legend(handles=h, loc="outside lower center", ncol=3)
  save(f, "fig_real")
print("LR", [round(v, 2) for v in vals], "P", [round(p, 3) for p in ps])
