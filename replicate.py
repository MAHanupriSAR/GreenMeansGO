# usage: python replicate.py [--data file.csv]
import argparse
import hashlib
import os
import urllib.request
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from rddensity import rddensity
from rdrobust import rdrobust
from scipy import stats

warnings.filterwarnings("ignore")

# dataset link and checksum
URL = (
    "https://raw.githubusercontent.com/gexijin/learnR/"
    "e61c0c068aa347c44ac764bc4d3f1ee642a603e4/datasets/video-game-sales-at-22-Dec-2016.csv"
)
SHA = "1da20cb70c66e1eebef9a64ed8d8a276e62b8e705e5f1bb9b04682a082721030"
ap = argparse.ArgumentParser()
ap.add_argument("--data", default="video_game_sales.csv")
path = ap.parse_args().data

# download the data if it is not here
if not os.path.exists(path):
    if path != "video_game_sales.csv":
        raise SystemExit(f"File not found: {path}")
    print("Downloading the dataset ...")
    urllib.request.urlretrieve(URL, path)
if hashlib.sha256(open(path, "rb").read()).hexdigest() != SHA:
    print("Note: this file differs from the default dataset.")

# store all results
ROWS = []


# print a heading
def section(t):
    print(f"\n{t}")


# print and store one number
def show(label, value, dec=3):
    ROWS.append((label, float(value)))
    print(f"{label:<55}{value:>12.{dec}f}")


# load data, keep games with a Metascore
raw = pd.read_csv(path)
raw["year"] = pd.to_numeric(raw.Year_of_Release, errors="coerce")
scored = raw[raw.Critic_Score.notna()]


# build variables for the chosen years
def prepare(lo, hi):
    g = scored[scored.year.between(lo, hi)].copy()
    g["S"], g["title"] = g.Critic_Score, g.Name
    g["lnY"] = np.log(g.Global_Sales)
    g["single"] = (g.groupby("Name").Name.transform("size") == 1) * 1.0
    g["pc"] = (g.Platform == "PC") * 1.0
    g["handheld"] = g.Platform.isin(["DS", "3DS", "PSP", "PSV", "GBA"]) * 1.0
    g["na_share"] = g.NA_Sales / g.Global_Sales
    g["ln_reviews"] = np.log(g.Critic_Count)
    g["lnNA"], g["lnEU"] = np.log(g.NA_Sales + 0.01), np.log(g.EU_Sales + 0.01)
    g["floor"] = (g.Global_Sales <= 0.0101) * 1.0
    top = g.groupby("Publisher").Name.nunique().nlargest(10).index
    g["top10"] = g.Publisher.isin(top) * 1.0
    return g


# main sample
s = prepare(2005, 2014)

# fixed effects
FE = ["Platform", "year", "Genre"]


# make dummy variables
def dummies(g, cols):
    if not cols:
        return pd.DataFrame(index=g.index)
    return pd.concat(
        [
            pd.get_dummies(g[c].astype(str), prefix=c, drop_first=True, dtype=float)
            for c in cols
        ],
        axis=1,
    )


# cluster ids
def groups(x):
    return {"groups": pd.factorize(x)[0]}


# RD regression with clustered SEs
def rd(
    g,
    y="lnY",
    c=74.5,
    h=9,
    fe=True,
    kernel="tri",
    p=1,
    controls=(),
    cluster="title",
    center=None,
):
    # fe: True, False or a list of columns; center: where R = 0 if not at the cutoff
    g = g.copy()
    g[cluster] = g[cluster].fillna("NA")
    g["R"] = g.S - (c if center is None else center)
    g = g[g.R.abs() < h]
    D = (g.S > c) * 1.0
    X = pd.DataFrame({"const": 1.0, "D": D})
    for j in range(1, p + 1):
        X[f"R{j}"] = g.R**j
        X[f"DR{j}"] = D * g.R**j
    for v in controls:
        X[v] = g[v]
    X = pd.concat([X, dummies(g, FE if fe is True else (fe or []))], axis=1)
    w = 1 - g.R.abs() / h if kernel == "tri" else np.ones(len(g))
    m = sm.WLS(g[y], X, weights=w).fit(cov_type="cluster", cov_kwds=groups(g[cluster]))
    m.b, m.se, m.p, m.n = m.params["D"], m.bse["D"], m.pvalues["D"], len(g)
    m.lo, m.hi = m.conf_int().loc["D"]
    return m


# print one row of Table 2
def row(label, m):
    ROWS.append((f"{label}: estimate", m.b))
    ROWS.append((f"{label}: SE", m.se))
    ROWS.append((f"{label}: N", m.n))
    print(f"{label:<35}{m.b:>9.3f}  (SE {m.se:.3f}, N {m.n})")


section("Section 2 and Table 1")

# sample size
show("Rows in dataset", len(raw), 0)
show("Rows with a Metascore", len(scored), 0)
show("Analysis sample", len(s), 0)
show("Titles", s.title.nunique(), 0)
show("Platforms", s.Platform.nunique(), 0)
show("Genres", s.Genre.nunique(), 0)

# reviews per game in early years
yr = scored.groupby("year").Critic_Count.mean()
show("Mean reviews 2001-03, lowest year", yr.loc[2001:2003].min(), 0)
show("Mean reviews 2001-03, highest year", yr.loc[2001:2003].max(), 0)


# compute one column of Table 1
def summary(g):
    return {
        "mean sales": g.Global_Sales.mean(),
        "median sales": g.Global_Sales.median(),
        "mean log sales": g.lnY.mean(),
        "SD log sales": g.lnY.std(),
        "NA share": g.na_share.mean(),
        "Metascore": g.S.mean(),
        "SD Metascore": g.S.std(),
        "reviews": g.Critic_Count.mean(),
        "release year": g.year.mean(),
        "top-10 publisher": g.top10.mean(),
        "single-platform": g.single.mean(),
        "PC": g.pc.mean(),
        "handheld": g.handheld.mean(),
        "N": len(g),
        "titles": g.title.nunique(),
    }


# Table 1
yellow_near = s[s.S.between(66, 74)]
green_near = s[s.S.between(75, 83)]
table1 = pd.DataFrame(
    {"All": summary(s), "Yellow": summary(yellow_near), "Green": summary(green_near)}
)
print(f"\n{'Table 1':<20}{'All':>12}{'Yellow':>12}{'Green':>12}")
decimals = [2, 2, 3, 2, 2, 1, 1, 1, 1, 2, 2, 2, 2, 0, 0]
for (name, values), dec in zip(table1.iterrows(), decimals):
    print(f"{name:<20}" + "".join(f"{v:>12.{dec}f}" for v in values))
for col in table1:
    for name, value in table1[col].items():
        ROWS.append((f"Table 1 {col}: {name}", value))

section("Section 4: density, heaping, balance")

# number of games at each score
n = s.S.value_counts()
show("Games at 75", n[75], 0)
show("Games at 74", n[74], 0)

# bumps at 75, 70 and 80
for k in (75, 70, 80):
    show(
        f"Bump at {k} over neighbours (%)",
        100 * (n[k] / ((n[k - 1] + n[k + 1]) / 2) - 1),
        0,
    )
    show(
        f"Frandsen test at {k}, k=0 (p)",
        stats.binomtest(int(n[k]), int(n[k - 1] + n[k] + n[k + 1]), 1 / 3).pvalue,
        2,
    )

# reviews at 75 and its neighbours
show("Reviews per game at 75", s[s.S == 75].Critic_Count.mean(), 1)
show("Reviews per game at 74 and 76", s[s.S.isin([74, 76])].Critic_Count.mean(), 1)

# density test
show(
    "rddensity (p)",
    float(np.ravel(rddensity(s.S.values, c=74.5).test["p_jk"])[0]),
    2,
)

# balance tests
for y in ("year", "top10", "ln_reviews"):
    m = rd(s, y=y, fe=False)
    show(f"Balance {y}: jump", m.b, 2)
    show(f"Balance {y}: SE", m.se, 2)
for g_ in ("Action", "Shooter"):
    s[g_] = (s.Genre == g_) * 1.0
show(
    "Smallest balance p-value",
    min(
        rd(s, y=y, fe=False).p
        for y in ("year", "top10", "single", "pc", "handheld", "Action", "Shooter")
    ),
    2,
)

section("Table 2, panel A")

# row 1: rdrobust
r = rdrobust(
    s.lnY.values,
    s.S.values,
    c=74.5,
    cluster=pd.factorize(s.title)[0],
    masspoints="adjust",
)
show("(1) rdrobust: estimate", r.coef.values.ravel()[0])
show("(1) rdrobust: SE", r.se.values.ravel()[0])
robust_se = r.se.values.ravel()[2]
show("(1) robust SE", robust_se)
show("(1) robust CI low", r.ci.values[2][0], 2)
show("(1) robust CI high", r.ci.values[2][1], 2)
show("(1) bandwidth", r.bws.values[0][0], 1)

# rows 2-7: baseline, fixed effects, other bandwidths
m2, m3 = rd(s, fe=False), rd(s)
row("(2) baseline", m2)
row("(3) equation (1)", m3)
show("(3) CI low", m3.lo)
show("(3) CI high", m3.hi)
row("(4) + controls", rd(s, controls=["ln_reviews", "top10"]))
m5 = rd(s, h=5, fe=False)
row("(5) h=5", m5)
row("(6) h=5 uniform", rd(s, h=5, fe=False, kernel="uni"))
row("(7) quadratic h=14", rd(s, h=14, fe=False, p=2))

# rows 8-9: single and multi-platform titles
row("(8) single-platform", rd(s[s.single == 1]))
multi = s[(s.single == 0) & s.S.between(66, 83)]
row("(9) title FE", rd(multi, fe=["title", "Platform"]))
show(
    "Titles straddling 75 (scores 66-83)",
    multi.groupby("title").S.agg(lambda x: (x >= 75).any() and (x < 75).any()).sum(),
    0,
)

# rows 10-13: donut, regions, no PC
row("(10) donut", rd(s[~s.S.isin([74, 75])], fe=False))
row("(11) North America", rd(s, y="lnNA"))
row("(12) Europe", rd(s, y="lnEU"))
row("(13) no PC", rd(s[s.pc == 0]))

# row 14: only scores 74 and 75
q = s[s.S.isin([74, 75])].copy()
q["D"] = (q.S == 75) * 1.0
Z = pd.concat([pd.Series(1.0, index=q.index, name="const"), dummies(q, FE)], axis=1)
m = sm.OLS(q.lnY, pd.concat([q.D, Z], axis=1)).fit(
    cov_type="cluster", cov_kwds=groups(q.title)
)
show("(14) 74 vs 75: estimate", m.params.D)
show("(14) 74 vs 75: SE", m.bse.D)
show("(14) N", len(q), 0)

# permutation test for row 14
A = np.eye(len(q)) - Z.values @ np.linalg.pinv(Z.values)
yr_ = A @ q.lnY.values
rng = np.random.default_rng(1)


def tau(D):
    d = A @ D
    return d @ yr_ / (d @ d)


t0 = abs(tau(q.D.values))
perm = np.mean([abs(tau(rng.permutation(q.D.values))) >= t0 for _ in range(5000)])
show("(14) permutation p (simulated, 5,000 draws)", perm, 2)

# row 15: drop likely merge errors
span = s.groupby("Name").year.transform(lambda x: x.max() - x.min())
bad = s.duplicated(["Name", "Platform"], keep=False) | (span >= 3)
show("Likely merge errors (rows)", bad.sum(), 0)
row("(15) merge errors dropped", rd(s[~bad]))

# row 16: releases 2001-2016
m16 = rd(prepare(2001, 2016))
row("(16) 2001-2016", m16)
show("(16) CI low", m16.lo, 2)
show("(16) CI high", m16.hi, 2)

# rows 17-18: split by period
mid = s.year.between(2007, 2012)
a, b = rd(s[mid]), rd(s[~mid])
row("(17) 2007-2012", a)
row("(18) 2005-06, 2013-14", b)
show("(17) p", a.p)
show("(18) p", b.p)

section("Table 2, panels B and C")

# rows 19-21: cutoff at 50
row("(19) at 50", rd(s, c=49.5, fe=False))
row("(20) at 50, FE", rd(s, c=49.5))
row("(21) + single-platform", rd(s, c=49.5, controls=["single"]))

# rows 22-23: placebo cutoffs
yellow, green = s[s.S.between(50, 74)], s[s.S >= 75]
row("(22) placebo 70", rd(yellow, c=69.5, h=5, fe=False))
row("(23) placebo 80", rd(green, c=79.5, h=5, fe=False))


# Table 2 rows as functions, to re-run on other samples
def r14(g):
    q = g[g.S.isin([74, 75])]
    X = pd.concat(
        [pd.DataFrame({"const": 1.0, "D": (q.S == 75) * 1.0}), dummies(q, FE)], axis=1
    )
    m = sm.OLS(q.lnY, X).fit(cov_type="cluster", cov_kwds=groups(q.title))
    m.b, m.p = m.params.D, m.pvalues.D
    return m


TAB = {
    2: lambda g: rd(g, fe=False),
    3: rd,
    4: lambda g: rd(g, controls=["ln_reviews", "top10"]),
    5: lambda g: rd(g, h=5, fe=False),
    6: lambda g: rd(g, h=5, fe=False, kernel="uni"),
    7: lambda g: rd(g, h=14, fe=False, p=2),
    8: lambda g: rd(g[g.single == 1]),
    9: lambda g: rd(g[(g.single == 0) & g.S.between(66, 83)], fe=["title", "Platform"]),
    10: lambda g: rd(g[~g.S.isin([74, 75])], fe=False),
    11: lambda g: rd(g, y="lnNA"),
    12: lambda g: rd(g, y="lnEU"),
    13: lambda g: rd(g[g.pc == 0]),
    14: r14,
    17: lambda g: rd(g[g.year.between(2007, 2012)]),
    18: lambda g: rd(g[~g.year.between(2007, 2012)]),
    19: lambda g: rd(g, c=49.5, fe=False),
    20: lambda g: rd(g, c=49.5),
    21: lambda g: rd(g, c=49.5, controls=["single"]),
    22: lambda g: rd(g[g.S.between(50, 74)], c=69.5, h=5, fe=False),
    23: lambda g: rd(g[g.S >= 75], c=79.5, h=5, fe=False),
}

# compare results with and without merge errors
full = {k: f(s) for k, f in TAB.items()}
cut = {k: f(s[~bad]) for k, f in TAB.items()}
mv = {k: cut[k].b - full[k].b for k in TAB}
k = max(mv, key=lambda i: abs(mv[i]))
show("Largest change after dropping merge errors", mv[k])

# significance across the table
sig = {k: v.p for k, v in full.items()} | {15: rd(s[~bad]).p, 16: m16.p}
print("Rows significant at 10%:", sorted(k for k, p in sig.items() if p < 0.10))
print("Rows significant at 5%:", sorted(k for k, p in sig.items() if p < 0.05))
show("Largest estimate in rows 2-7", max(abs(full[k].b) for k in range(2, 8)))

# Metascores of the two Need for Speed: Most Wanted games
nfs = (
    scored[scored.Name == "Need for Speed: Most Wanted"]
    .groupby("Platform")
    .Critic_Score.agg(["size", "nunique"])
)
print(nfs)

section("Section 5: interpretation and robustness")

# sales increase per Metascore point
g = s[s.S.between(60, 90)]
slope = (
    sm.OLS(
        g.lnY,
        pd.concat([pd.DataFrame({"const": 1.0, "S": g.S}), dummies(g, FE)], axis=1),
    )
    .fit()
    .params.S
)
show("Slope per point, 60-90 (log points)", slope)
show("Slope per point (%)", 100 * (np.exp(slope) - 1), 1)
show("Bound from (3) (%)", 100 * (np.exp(m3.hi) - 1), 0)

# raw gap between green and yellow
gap = green_near.lnY.mean() - yellow_near.lnY.mean()
show("Naive gap (log points)", gap, 2)
show("Naive gap (%)", 100 * (np.exp(gap) - 1), 0)
show(
    "Gap predicted by the slope",
    slope * (green_near.S.mean() - yellow_near.S.mean()),
    2,
)

# try many bandwidths and kernels
sweep = [
    rd(s, h=h, fe=f, kernel=k)
    for h in range(5, 15)
    for f in (False, True)
    for k in ("tri", "uni")
]
worst = max(sweep, key=lambda m: abs(m.b))
show("Largest departure, linear, h=5..14", worst.b, 2)
show("  its SE", worst.se, 2)

# move the cutoff to 74 and 75
sh = [rd(s, fe=False, center=c).b - m2.b for c in (74, 75)]
for c, change in zip((74, 75), sh):
    show(f"Change in baseline, cutoff at {c}", change)


# compare means in small windows
def window(w, fe):
    g = s[s.S.between(75 - w, 74 + w)]
    X = pd.concat(
        [
            pd.DataFrame({"const": 1.0, "D": (g.S >= 75) * 1.0}),
            dummies(g, FE if fe else []),
        ],
        axis=1,
    )
    return sm.OLS(g.lnY - slope * (g.S - 74.5), X).fit(
        cov_type="cluster", cov_kwds=groups(g.title)
    )


for fe in (True, False):
    W = [window(w, fe) for w in range(2, 10)]
    bs = [m.params.D for m in W]
    show(f"Windows of 2-9 points, FE={fe}: min", min(bs), 2)
    show(f"Windows of 2-9 points, FE={fe}: max", max(bs), 2)
show("  windows without FE significant at 5%", sum(m.pvalues.D < 0.05 for m in W), 0)

# cluster by publisher
show("Clustering by publisher: SE", rd(s, cluster="Publisher").se, 2)

# change the constant in the regional logs
for k in (0.001, 0.1):
    for reg in ("NA", "EU"):
        s["tmp"] = np.log(s[f"{reg}_Sales"] + k)
        m = rd(s, y="tmp")
        row(f"log({reg} + {k})", m)

# any sales, and log sales if any
for reg in ("NA", "EU"):
    s["any"] = (s[f"{reg}_Sales"] > 0) * 1.0
    m = rd(s, y="any")
    show(f"Any {reg} sales: jump", m.b, 2)
    show(f"Any {reg} sales: SE", m.se, 2)
    g = s[s["any"] == 1].copy()
    g["tmp"] = np.log(g[f"{reg}_Sales"])
    m = rd(g, y="tmp")
    show(f"Log {reg} sales if any: jump", m.b, 2)
    show(f"Log {reg} sales if any: SE", m.se, 2)

# data within 9 points of 75
win = s[s.S.between(66, 83)].copy()
win["R"] = win.S - 74.5
win["D"] = (win.R > 0) * 1.0
wt = 1 - win.R.abs() / 9
base = pd.DataFrame({"const": 1.0, "D": win.D, "R": win.R, "DR": win.D * win.R})

# Poisson model
m = sm.GLM(
    win.Global_Sales,
    pd.concat([base, dummies(win, FE)], axis=1),
    family=sm.families.Poisson(),
    var_weights=wt,
).fit(cov_type="cluster", cov_kwds=groups(win.title))
show("Poisson: estimate", m.params.D, 2)
show("Poisson: SE", m.bse.D, 2)

section("Section 5: stability, red threshold, placebos, power")

# difference between the two periods
M = win.year.between(2007, 2012) * 1.0
X = pd.concat(
    [
        base,
        pd.DataFrame({"MD": M * win.D, "MR": M * win.R, "MDR": M * win.D * win.R}),
        dummies(win, FE),
    ],
    axis=1,
)
m = sm.WLS(win.lnY, X, weights=wt).fit(cov_type="cluster", cov_kwds=groups(win.title))
show("Difference between periods: unadjusted p", m.pvalues.MD, 2)

# joint test across release years
Y = pd.get_dummies(win.year.astype(int), dtype=float)
X = pd.concat(
    [pd.Series(1.0, index=win.index, name="const")]
    + [
        Y.mul(v, axis=0).add_prefix(p)
        for p, v in (("D", win.D), ("R", win.R), ("DR", win.D * win.R))
    ]
    + [dummies(win, FE)],
    axis=1,
)
m = sm.WLS(win.lnY, X, weights=wt).fit(cov_type="cluster", cov_kwds=groups(win.title))
C = np.zeros((9, X.shape[1]))
for j in range(9):
    C[j, X.columns.get_loc(f"D{2005+j}")] = 1
    C[j, X.columns.get_loc(f"D{2006+j}")] = -1
show(
    "Joint test, equal jump in ten years (p)",
    m.wald_test(C, use_f=True, scalar=True).pvalue,
    2,
)

# early and late years separately
for lab, g in (("2005-06", s[s.year <= 2006]), ("2013-14", s[s.year >= 2013])):
    m = rd(g)
    show(f"{lab}: estimate", m.b, 2)
    show(f"{lab}: SE", m.se, 2)

# games around 50
red = s[s.S.between(41, 58)]
show("Games within nine points below 50", (red.S < 50).sum(), 0)
show("Games at the 0.01m floor in that window", red["floor"].sum(), 0)
m = rd(s, y="single", c=49.5, fe=False)
show("Single-platform jump at 50", m.b, 2)
show("  p", m.p)
m = rd(s, y="floor", c=49.5, fe=False)
show("Floor share jump at 50", m.b, 2)
show("  p", m.p, 2)

# all placebo cutoffs
P = [
    rd(yellow if c <= 70 else green, c=c - 0.5, h=5, fe=False)
    for c in list(range(55, 71)) + list(range(80, 91))
]
show("Placebo cutoffs", len(P), 0)
show("  larger than at 75", sum(abs(m.b) > abs(m5.b) for m in P), 0)
show("  significant at 5%", sum(m.p < 0.05 for m in P), 0)

# power
show("Minimum detectable effect, row 3 SE (%)", 100 * (np.exp(2.8 * m3.se) - 1), 0)
show("Minimum detectable effect, robust SE (%)", 100 * (np.exp(2.8 * robust_se) - 1), 0)

section("Section 6: launch-score drift, q = 0.5")

# bound if half the launch scores differ
show("Bound scaled by 1/q (%)", 100 * (np.exp(m3.hi / 0.5) - 1), 1)
for K in (1, 5):
    # half the scores drift by up to K points, never 0
    drift = np.array([x for x in range(-K, K + 1) if x])
    pr = np.array([0.5 * (v >= 75) + 0.5 * np.mean(v + drift >= 75) for v in win.S])
    fs = np.linalg.lstsq(
        base.values * np.sqrt(wt.values)[:, None], pr * np.sqrt(wt.values), rcond=None
    )[0][1]
    show(f"Local linear bound, drifts up to {K} (%)", 100 * (np.exp(m3.hi / fs) - 1), 0)

# save the sample for honest_ci.R
s[["title", "S", "lnY", "Platform", "year", "Genre"]].to_csv(
    "analysis_sample.csv", index=False
)

# draw Figure 2
f, (u, d) = plt.subplots(2, 1, figsize=(8, 6), sharex=True, height_ratios=[2.3, 1])
g = s[s.S.between(40, 95)]
av = g.groupby("S").lnY.mean()
ct = g.S.value_counts().sort_index()
u.scatter(av.index, av, s=10)
for c in (49.5, 74.5):
    for x in (u, d):
        x.axvline(c, color="grey", ls="--", lw=1)
    k = rd(s, c=c, fe=False).params
    for side, r_ in ((0, np.array([-8.5, 0])), (1, np.array([0, 8.5]))):
        u.plot(
            c + r_,
            k["const"] + side * k["D"] + (k["R1"] + side * k["DR1"]) * r_,
            "k",
        )
d.bar(ct.index, ct, color=["#444" if x % 5 == 0 else "#aaa" for x in ct.index])
u.set_ylabel("Mean log global sales")
d.set_ylabel("Games")
d.set_xlabel("Metascore")
f.tight_layout()
f.savefig("figure2.png", dpi=150)

# save results
pd.DataFrame(ROWS, columns=["quantity", "value"]).to_csv("results.csv", index=False)
