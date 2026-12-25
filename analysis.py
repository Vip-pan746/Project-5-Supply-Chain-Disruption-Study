"""Disruption contagion in supply chains: edge-conditioned delayed Hawkes model.

Part 1 of 3 (STEPS 1-9): configuration, Olist download, simulator, disruption events,
embedding excitation matrix, Hawkes models, validation tuning and training (5 seeds),
branching ratio, top contagion links and delay curves.

Run from the repository root:  python analysis.py
All settings are in the CFG dictionary in STEP 1 (CFG["FAST"] = False is the full paper run).
"""

# ############################################################
# STEP 1: ALL LIBRARIES, SEEDS, CONFIG AND FOLDERS
# ############################################################
# ============================================================
# STEP 1: Import all the tools, fix every random seed, set config
# ============================================================
import os, json, time, math, zipfile, warnings, itertools, urllib.request
from pathlib import Path
from collections import deque

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
import matplotlib.pyplot as plt
import networkx as nx
from scipy import stats
from scipy.special import gammainc as sp_gammainc, gammaln as sp_gammaln
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import AgglomerativeClustering
from sklearn.manifold import TSNE
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (roc_auc_score, adjusted_rand_score,
                             normalized_mutual_info_score, silhouette_score)
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
SEED = 0
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(max(1, os.cpu_count() or 1))
torch.set_default_dtype(torch.float32)

# ---------------------------------------------------------------
# CONFIG: every number used anywhere in the notebook lives here
# ---------------------------------------------------------------
CFG = dict(
    # event definition (trailing, strictly causal rolling z-score)
    W_ROLL=28,                     # trailing window (days) for rolling mean/sd
    K_THR=2.0,                     # canonical threshold k (analog of tau)
    K_GRID=[1.5, 2.0, 2.5, 3.0],   # threshold sensitivity
    W_GRID=[21, 28, 42],           # rolling-window sensitivity
    # model
    FAST=False,                      # False: full paper run (all grids, all seeds); True: quick Colab check
    # non-stationary baseline: log mu_i(t) += beta_i * log(trailing event rate of node i / train mean rate)
    TRATE=True, RATE_W=28, RATE_PRIOR=7.0,
    # residual edge-conditioned kernel: pi_ij = softmax(shared logits + delta_ij), penalty LAM_PI * sum delta^2
    LAM_PI=0.1, LAM_GRID=[0.01, 0.1, 1.0, 10.0], HID_GRID=[8, 16, 32], WD_GRID=[0.0, 1e-4, 1e-3],
    DIM=8, DIM_GRID=[2, 4, 8, 16], HID=16,
    EPOCHS=400, LR=0.03, SPLIT=0.70,
    SEEDS=[0, 1, 2, 3, 4],
    KW=40.0,                       # kernel truncation (days); compensator uses the same truncation
    # delayed Gamma bank (shape k, rate b): excitation starts at the next day boundary
    BANK_DELAY=[(1, 1.0), (1, 0.25), (3, 1.0), (5, 1.0), (8, 1.0), (12, 1.0)],
    BANK_DELAY_WIDE=[(1, 1.0), (1, 0.25), (2, 1.0), (3, 1.0), (5, 1.0), (8, 1.0), (12, 1.0), (18, 1.0)],
    BANK_EXP=[(1, 0.35), (1, 1.0), (1, 3.0), (1, 8.0)],      # paper-1 "default" bank
    BANK_FAST=[(1, 1.0), (1, 3.0)],                           # paper-1 "fast" bank
    R1_BANK=[(1, 0.35)],                                      # paper-1 R1 single exponential
    # neural TPP baselines
    TPP_EPOCHS=60, TPP_LR=0.01, TPP_SEEDS=[0, 1, 2, 3, 4],
    # simulator
    SIM_T=2000, SIM_BURN=100, SIM_REPS_FIT=5,
    INT_T=1000, INT_REPS=3, INT_H=30, INT_GAP=80, INT_FIRST=150,
    # bootstrap / permutation sizes
    N_BOOT_EDGE=50, N_PERM=1000, N_PLACEBO=1000, N_MC=2000, N_PERM_FIT=99,
    # figures
    DPI=300, SHOW=False,
)
if CFG["FAST"]:                     # quick check only; the paper numbers come from FAST = False
    CFG.update(N_BOOT_EDGE=20, N_PERM_FIT=19, N_PLACEBO=200, TPP_SEEDS=[0],
               LAM_GRID=[0.1, 1.0], HID_GRID=[16], WD_GRID=[0.0, 1e-3])

T_START = time.time()
ROOT = Path.cwd()
DATA = ROOT / "data" / "olist"
RES = ROOT / "results"
CACHE = RES / "cache"
for p in [DATA, RES, CACHE]:
    p.mkdir(parents=True, exist_ok=True)

def outdirs(tag):
    """results/<tag>/figures and results/<tag>/tables"""
    f, t = RES / tag / "figures", RES / tag / "tables"
    f.mkdir(parents=True, exist_ok=True); t.mkdir(parents=True, exist_ok=True)
    return f, t

# ---- journal plot style (same recipe as the paper-1 figure cells) ----
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": CFG["DPI"], "savefig.bbox": "tight", "pdf.fonttype": 42,
    "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.labelsize": 11, "axes.labelweight": "bold", "legend.fontsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
})
PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b",
           "#e377c2", "#17becf", "#bcbd22", "#7f7f7f"]

def finish(fig, fdir, name, show=None):
    """Save one figure as PNG + PDF and close it (show inline only if asked)."""
    fig.savefig(fdir / f"{name}.png")
    fig.savefig(fdir / f"{name}.pdf")
    if (CFG["SHOW"] if show is None else show):
        plt.show()
    plt.close(fig)

def group_colors(groups):
    u = list(dict.fromkeys(groups))
    return {g: PALETTE[i % len(PALETTE)] for i, g in enumerate(u)}

# ---- shared drawing helpers: excitation matrix and directed contagion network (paper-1 style) ----
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

def minmax(x, lo, hi):
    x = np.asarray(x, float)
    return lo + (hi - lo) * (x - x.min()) / (np.ptp(x) + 1e-12)

def stroke_text(ax, x, y, s, fs=8, **kw):
    t = ax.text(x, y, s, fontsize=fs, fontweight="bold", ha=kw.pop("ha", "center"), va=kw.pop("va", "center"),
                color="black", zorder=6, **kw)
    t.set_path_effects([pe.withStroke(linewidth=2.6, foreground="white")])
    return t

def type_order(ds):
    """node order used by every matrix figure: event type first, then node label (blocks = event types)."""
    types = list(dict.fromkeys(ds["etype"]))
    return sorted(range(ds["D"]), key=lambda j: (types.index(ds["etype"][j]), ds["labels"][j]))

def _blocks(ds, order):
    et = [ds["etype"][j] for j in order]
    b = [0] + [k for k in range(1, len(et)) if et[k] != et[k - 1]] + [len(et)]
    return b, [et[b[k]] for k in range(len(b) - 1)]

def excitation_panel(ax, fig, ds, M, title, vmax=None, cbar_label=r"$\Phi_{ij}$ (target $i$ $\leftarrow$ source $j$)"):
    """Off-diagonal excitation matrix (diagonal masked) on its own colour scale, ordered and boxed by event type."""
    o = type_order(ds); Mo = np.array(M, float)[np.ix_(o, o)].copy()
    np.fill_diagonal(Mo, np.nan)
    vmax = vmax if vmax is not None else (np.nanpercentile(Mo, 99) if np.isfinite(Mo).any() else 1.0)
    cmap = matplotlib.colormaps["magma_r"].copy(); cmap.set_bad("#d9d9d9")
    im = ax.imshow(np.ma.masked_invalid(Mo), cmap=cmap, vmin=0, vmax=max(vmax, 1e-12), aspect="equal",
                   interpolation="nearest")
    b, names = _blocks(ds, o)
    for x in b[1:-1]:
        ax.axhline(x - 0.5, color="#1f77b4", lw=1.6); ax.axvline(x - 0.5, color="#1f77b4", lw=1.6)
    D = len(o)
    fs = 7 if D <= 30 else (5.5 if D <= 45 else 4.5)
    ax.set_xticks(range(D)); ax.set_xticklabels([ds["labels"][j] for j in o], rotation=90, fontsize=fs)
    ax.set_yticks(range(D)); ax.set_yticklabels([ds["labels"][j] for j in o], fontsize=fs)
    for k, n in enumerate(names):                     # event-type names on the top and right margins
        c = (b[k] + b[k + 1] - 1) / 2
        ax.text(c, -1.2, n, ha="center", va="bottom", fontsize=9, fontweight="bold", color="#1f77b4")
        ax.text(D - 0.2, c, " " + n, ha="left", va="center", fontsize=9, fontweight="bold", color="#1f77b4")
    ax.set_xlabel("source j (cause)"); ax.set_ylabel("target i (effect)")
    ax.set_title(title, pad=22)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.10); cb.set_label(cbar_label, fontweight="bold")
    return im

def excitation_figure(ds, M, title, FD, name, M_before=None, unit="Phi"):
    """(a) [before,] after off-diagonal matrix on its own scale, (b) self-excitation per node - the diagonal no longer
    hides the cross-node contagion that the matrix is about."""
    o = type_order(ds); D = ds["D"]
    n = 3 if M_before is not None else 2
    fig = plt.figure(figsize=(9.5 * (n - 1) + 5, 10.5))
    gs = fig.add_gridspec(1, n, width_ratios=[1] * (n - 1) + [0.42], wspace=0.55)
    if M_before is not None:
        excitation_panel(fig.add_subplot(gs[0]), fig, ds, M_before, f"(a) BEFORE training: cross-node {unit}",
                         cbar_label=f"{unit}[i, j]")
    excitation_panel(fig.add_subplot(gs[n - 2]), fig, ds, M,
                     f"({'b' if n == 3 else 'a'}) {'AFTER training: ' if n == 3 else ''}cross-node {unit} (diagonal grey)",
                     cbar_label=f"{unit}[i, j]")
    ax = fig.add_subplot(gs[n - 1])
    gc = group_colors(ds["etype"]); y = np.arange(D)
    ax.barh(y, np.diag(M)[o], color=[gc[ds["etype"][j]] for j in o], edgecolor="black", lw=0.4,
            label="after" if M_before is not None else None)
    if M_before is not None:
        ax.scatter(np.diag(M_before)[o], y, marker="|", s=60, color="black", label="before", zorder=3)
        ax.legend(fontsize=8, loc="lower right")
    off = M.copy(); np.fill_diagonal(off, 0)
    ax.barh(y, -off.sum(0)[o], color="#9e9e9e", edgecolor="black", lw=0.3)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels([ds["labels"][j] for j in o], fontsize=6 if D > 30 else 7)
    ax.invert_yaxis()
    ax.set_xlabel(f"left (grey): out-going cross {unit} | right: self {unit}")
    ax.set_title(f"({'c' if n == 3 else 'b'}) self vs cross", pad=22)
    rho = np.abs(np.linalg.eigvals(M)).max()
    share = off.sum() / max(M.sum(), 1e-12)
    fig.suptitle(f"{title}\nspectral radius {rho:.3f} | cross-node share of total excitation {100 * share:.1f}%",
                 fontweight="bold", y=1.0)
    finish(fig, FD, name)

def _group_layout(G, etype, r_big=3.2, r_small=1.0):
    """nodes of one event type sit on a small circle around their own centre on a big circle (paper-1 sector layout)."""
    types = list(dict.fromkeys(etype[n] for n in G.nodes))
    pos = {}
    rmax = max(max(0.45, 0.2 * sum(etype[n] == t for n in G.nodes)) for t in types)
    r_big = max(r_big, 1.25 * rmax / np.sin(np.pi / max(len(types), 2)) + 0.6)   # clusters never overlap
    for a, t in enumerate(types):
        c = np.array([np.cos(2 * np.pi * a / len(types) + np.pi / 2), np.sin(2 * np.pi * a / len(types) + np.pi / 2)]) * r_big
        mem = [n for n in G.nodes if etype[n] == t]
        rs = max(0.45, 0.2 * len(mem))
        for k, n in enumerate(mem):
            ang = 2 * np.pi * k / max(len(mem), 1)
            pos[n] = c + (np.array([np.cos(ang), np.sin(ang)]) * rs if len(mem) > 1 else 0)
    return pos

def draw_contagion_graph(ds, W, title, FD, name, top_frac=0.05, threshold=None, layout="group", size_vals=None,
                         size_name="net transmission", edge_cvals=None, edge_cname=None, n_label=None,
                         color_by="etype", subtitle=None):
    """Directed contagion network j -> i with weight W[i, j] (target i, source j), diagonal ignored.
    Edges kept: W above `threshold`, or the top `top_frac` of positive off-diagonal entries.
    Isolated nodes are dropped (they were what squeezed the old figure). Width = weight, colour = weight or
    `edge_cvals` (e.g. expected delay), node size = |size_vals|, node colour = event type."""
    D = ds["D"]; Wo = np.array(W, float).copy(); np.fill_diagonal(Wo, 0)
    pv = Wo[Wo > 0]
    thr = threshold if threshold is not None else (np.quantile(pv, 1 - top_frac) if len(pv) else np.inf)
    G = nx.DiGraph()
    for i, j in zip(*np.where(Wo >= thr)):
        if Wo[i, j] > 0:
            G.add_edge(int(j), int(i), w=float(Wo[i, j]))
    lab = ds[color_by]; gc = group_colors(lab)
    if size_vals is None:
        size_vals = Wo.sum(0) - Wo.sum(1)
    fig, ax = plt.subplots(figsize=(13, 11))
    if G.number_of_edges() == 0:
        ax.text(0.5, 0.5, "no edge passes the threshold" + (f"\n{subtitle}" if subtitle else ""), ha="center",
                va="center", fontsize=15, transform=ax.transAxes)
        ax.axis("off"); ax.set_title(title); finish(fig, FD, name)
        return G
    if layout == "group":
        pos = _group_layout(G, lab)
    else:
        # pos = nx.spring_layout(G, seed=3, k=2.2 / np.sqrt(G.number_of_nodes()), iterations=500, weight=None)
        pos = nx.kamada_kawai_layout(G.to_undirected(), weight=None)     # spreads hub-and-spoke graphs evenly
        pos = {n: 5.0 * p for n, p in pos.items()}
    nodes = list(G.nodes)
    sz = minmax(np.abs(np.asarray(size_vals, float)), 250, 2200)
    ew = np.array([G[u][v]["w"] for u, v in G.edges])
    ec = ew if edge_cvals is None else np.array([edge_cvals[v, u] for u, v in G.edges])
    if edge_cvals is not None and np.ptp(ec) < 1e-3 * max(abs(ec.mean()), 1e-9):   # colour would carry no information
        subtitle = (subtitle + "; " if subtitle else "") + f"{edge_cname or 'edge value'} is ~constant ({ec.mean():.3f}) -> colour = Phi"
        ec, edge_cname = ew, r"edge weight $\Phi_{ij}$"
    cmap = matplotlib.colormaps["plasma"]
    norm = Normalize(float(ec.min()), float(ec.max()) + 1e-12)
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color=[cmap(norm(c)) for c in ec], width=0.8 + 5.0 * ew / ew.max(),
                           alpha=0.85, arrowsize=16, arrowstyle="-|>", node_size=[sz[n] for n in nodes],
                           nodelist=nodes, connectionstyle="arc3,rad=0.14", min_target_margin=6)
    nx.draw_networkx_nodes(G, pos, ax=ax, nodelist=nodes, node_color=[gc[lab[n]] for n in nodes],
                           node_size=[sz[n] for n in nodes], edgecolors="black", linewidths=1.3)
    n_label = n_label or (len(nodes) if len(nodes) <= 42 else 24)
    rank = sorted(nodes, key=lambda n: -(G.in_degree(n, "w") + G.out_degree(n, "w")))[:n_label]
    for n in rank:
        stroke_text(ax, pos[n][0], pos[n][1] + 0.18 + 0.00010 * sz[n], ds["labels"][n], fs=8)
    sm = ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.01); cb.formatter.set_useOffset(False); cb.update_ticks()
    cb.set_label(edge_cname or r"edge weight $\Phi_{ij}$", fontweight="bold")
    hd = [Line2D([0], [0], marker="o", ls="", mfc=c, mec="black", ms=10, label=g) for g, c in gc.items()
          if any(lab[n] == g for n in nodes)]
    ax.legend(handles=hd, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=min(len(hd), 6), fontsize=10,
              title=f"node colour = {'event type' if color_by == 'etype' else color_by}; size = |{size_name}|")
    xs = np.array([p[0] for p in pos.values()]); ys = np.array([p[1] for p in pos.values()])
    ax.set_xlim(xs.min() - 0.9, xs.max() + 0.9); ax.set_ylim(ys.min() - 0.7, ys.max() + 0.9)
    ax.axis("off")
    ax.set_title(title + f"\n{G.number_of_edges()} directed edges among {len(nodes)} nodes"
                 + (f" (threshold {thr:.4g})" if thr > 1e-200 else "")
                 + (f"\n{subtitle}" if subtitle else ""))
    finish(fig, FD, name)
    return G

print("torch", torch.__version__, "| numpy", np.__version__, "| pandas", pd.__version__)
print("threads:", torch.get_num_threads(), "| results ->", RES)

# ############################################################
# STEP 2: DOWNLOAD THE REAL DATA (Olist Brazilian e-commerce, public GitHub mirror)
# ############################################################
# ============================================================
# STEP 2: DOWNLOAD THE DATASET (cached in data/olist/)
# ============================================================
OLIST_URL = "https://raw.githubusercontent.com/Athospd/work-at-olist-data/master/datasets/{}"
OLIST_FILES = ["olist_orders_dataset.csv", "olist_order_items_dataset.csv",
               "olist_order_reviews_dataset.csv", "olist_products_dataset.csv",
               "olist_sellers_dataset.csv", "olist_customers_dataset.csv",
               "olist_geolocation_dataset.csv", "product_category_name_translation.csv"]

for fn in OLIST_FILES:
    dst = DATA / fn
    if dst.exists() and dst.stat().st_size > 1000:
        continue
    for attempt in range(3):
        try:
            urllib.request.urlretrieve(OLIST_URL.format(fn), dst)
            break
        except Exception as e:
            print(f"  retry {attempt + 1} for {fn}: {e}")
            time.sleep(3)
    print(f"downloaded {fn}: {dst.stat().st_size / 1e6:.1f} MB")

orders_raw = pd.read_csv(DATA / "olist_orders_dataset.csv")
items_raw = pd.read_csv(DATA / "olist_order_items_dataset.csv")
reviews_raw = pd.read_csv(DATA / "olist_order_reviews_dataset.csv",
                          usecols=["review_id", "order_id", "review_score", "review_creation_date"])
products_raw = pd.read_csv(DATA / "olist_products_dataset.csv")
sellers_raw = pd.read_csv(DATA / "olist_sellers_dataset.csv")
customers_raw = pd.read_csv(DATA / "olist_customers_dataset.csv")
geo_raw = pd.read_csv(DATA / "olist_geolocation_dataset.csv")
cat_tr = pd.read_csv(DATA / "product_category_name_translation.csv")

print("\n--- OUTPUT of this step (raw table shapes) ---")
for nm, df in [("orders", orders_raw), ("items", items_raw), ("reviews", reviews_raw),
               ("products", products_raw), ("sellers", sellers_raw),
               ("customers", customers_raw), ("geolocation", geo_raw)]:
    print(f"  {nm:12s} {df.shape}")
print("purchase dates:", orders_raw.order_purchase_timestamp.min(), "->",
      orders_raw.order_purchase_timestamp.max())

# ############################################################
# STEP 2b: SIMULATED DATA - MECHANISTIC MULTI-ECHELON SUPPLY-CHAIN SIMULATOR (1PL / 2PL / 3PL)
# ############################################################
# ============================================================
# STEP 2b: SIMULATOR
# ============================================================
RET_CAT = np.array([0, 0, 0, 1, 1, 1])                 # 0 = category X, 1 = category Y
BASE_D = np.array([20., 20., 20., 15., 15., 15.])      # mean daily demand per retailer
CAT_D = np.array([BASE_D[RET_CAT == 0].sum(), BASE_D[RET_CAT == 1].sum()])   # (60, 45)
L_DR, L_MD, L_SM = 2, 3, 4                             # nominal lead times (days)
CO2_EXP_UNIT = 3.0                                     # kg CO2 per expedited unit (express)
CO2_HOLD = 0.01                                        # kg CO2 per unit-day held (DC + store energy)

REGIMES = {
    "1PL": dict(shared=False, cap_mult=1.30, truck=30, co2_trip=110.0, co2_mode="trip",
                p_late=0.20, util_late=0.00, full_truck=False, ext_load=0.00,
                dis_p=1 / 300, dis_scope="local"),
    "2PL": dict(shared=True, cap_mult=1.40, truck=45, co2_trip=150.0, co2_mode="share",
                p_late=0.08, util_late=0.35, full_truck=False, ext_load=0.15,
                dis_p=1 / 300, dis_scope="global"),
    "3PL": dict(shared=True, cap_mult=1.45, truck=60, co2_trip=180.0, co2_mode="trip",
                p_late=0.10, util_late=0.10, full_truck=True, ext_load=0.00,
                dis_p=1 / 400, dis_scope="global"),
}
SUP_CAP = np.array([1.8 * (CAT_D[0] + 0.5 * CAT_D[1]), 1.8 * 0.5 * CAT_D[1]])   # (A, B)
MFG_CAP = 1.7 * CAT_D
HCAP = 1.6 * CAT_D                                     # DC handling limit (non-binding normally)


def simulate(regime, T, seed, forced=None):
    """Run the supply chain for T days. forced = dict(kind, idx, t0s[, mult]) injects interventions.
    Returns a dict of daily records (numpy arrays)."""
    P = REGIMES[regime]
    rng = np.random.default_rng(seed)
    H = T + 60
    forced = forced or {}
    f_kind, f_idx, f_t0 = forced.get("kind"), forced.get("idx"), set(forced.get("t0s", []))

    # ---------------- state ----------------
    fc_r = BASE_D.copy(); sd_r = 0.3 * BASE_D
    S_r = fc_r * (L_DR + 2) + 1.65 * sd_r * np.sqrt(L_DR + 2)
    ret_inv = S_r.copy(); arr_ret = np.zeros((H, 6)); transit_r = np.zeros(6)
    queues = [deque() for _ in range(6)]               # per-retailer backlog at its DC: [day, qty]
    back_r = np.zeros(6)
    cust = np.ones(6); churn_buf = np.zeros((H, 6)); sub_in = np.zeros(6)
    fc_dc = CAT_D.copy(); sd_dc = 0.3 * CAT_D
    dc_inv = CAT_D * 6; arr_dc = np.zeros((H, 2)); transit_dc = np.zeros(2)
    fc_m = CAT_D.copy(); mfg_fg = CAT_D * 4; mfg_back = np.zeros(2); mfg_back_q = [deque(), deque()]
    mfg_raw = CAT_D * 6; arr_raw = np.zeros((H, 2)); raw_onorder = np.zeros(2)
    sup_q = [deque(), deque()]                         # [day, mfg, qty]
    surge_left = np.zeros(6, int); surge_mult = np.ones(6)
    sup_out_left = np.zeros(2, int); sup_out_fac = np.ones(2)
    mfg_down_left = np.zeros(2, int); mfg_down_fac = np.ones(2)
    dis_left = np.zeros(2, int); dis_fac = np.ones(2)  # transport disruption (per DC, or both)
    hcut_left = np.zeros(2, int)
    ext = 0.0

    rec = {k: np.zeros((T, 6)) for k in ["ret_dem", "ret_inv", "ret_lost", "ret_churn"]}
    rec.update({k: np.zeros((T, 2)) for k in ["dc_inv", "dc_back", "dc_age", "dc_co2", "dc_trips",
                                               "dc_exp", "dc_hold", "dc_ship", "mfg_fg", "mfg_back",
                                               "sup_back", "sup_age"]})
    rec["sale"] = np.zeros(T); rec["util"] = np.zeros(T)

    for t in range(T):
        # ---- interventions (do-operations) ----
        if t in f_t0:
            if f_kind == "SUP_OUT":   sup_out_left[f_idx] = 10; sup_out_fac[f_idx] = 0.10
            if f_kind == "MFG_DOWN":  mfg_down_left[f_idx] = 6; mfg_down_fac[f_idx] = 0.0
            if f_kind == "DC_WIPE":   dc_inv[f_idx] = 0.0
            if f_kind == "DC_CAPCUT": hcut_left[f_idx] = 4
            if f_kind == "RET_WIPE":  ret_inv[f_idx] = 0.0
            if f_kind == "RET_SURGE": surge_left[f_idx] = 4; surge_mult[f_idx] = forced.get("mult", 3.0)
            if f_kind == "RET_OVER":  ret_inv[f_idx] += 3 * S_r[f_idx]

        # ---- exogenous shocks ----
        for s in range(2):
            if sup_out_left[s] == 0 and rng.random() < 1 / 250:
                sup_out_left[s] = rng.integers(6, 15); sup_out_fac[s] = 0.15
        for m in range(2):
            if mfg_down_left[m] == 0 and rng.random() < 1 / 400:
                mfg_down_left[m] = rng.integers(3, 7); mfg_down_fac[m] = 0.2
        for r in range(6):
            if surge_left[r] == 0 and rng.random() < 1 / 150:
                surge_left[r] = rng.integers(3, 7); surge_mult[r] = rng.uniform(2.2, 3.0)
        if P["dis_scope"] == "local":
            for d in range(2):
                if dis_left[d] == 0 and rng.random() < P["dis_p"]:
                    dis_left[d] = rng.integers(3, 7); dis_fac[d] = 0.3
        else:
            if dis_left[0] == 0 and rng.random() < P["dis_p"]:
                dis_left[:] = rng.integers(3, 7); dis_fac[:] = 0.3
        ext = 0.8 * ext + 0.2 * P["ext_load"] * (1 + 0.6 * rng.standard_normal())

        # ---- arrivals ----
        ret_inv += arr_ret[t]; transit_r -= arr_ret[t]
        dc_inv += arr_dc[t]; transit_dc -= arr_dc[t]
        mfg_raw += arr_raw[t]; raw_onorder -= arr_raw[t]

        # ---- suppliers ship FIFO ----
        for s in range(2):
            cap = SUP_CAP[s] * (sup_out_fac[s] if sup_out_left[s] > 0 else 1.0)
            q = sup_q[s]
            while cap > 1e-9 and q:
                day, m, qty = q[0]
                x = min(cap, qty); cap -= x
                arr_raw[t + L_SM, m] += x
                if x >= qty - 1e-9: q.popleft()
                else: q[0][2] = qty - x
            rec["sup_back"][t, s] = sum(e[2] for e in q)
            rec["sup_age"][t, s] = (t - q[0][0]) if q else 0

        # ---- manufacturers produce and ship to DC ----
        for m in range(2):
            cap = MFG_CAP[m] * (mfg_down_fac[m] if mfg_down_left[m] > 0 else 1.0)
            prod = max(0.0, min(cap, mfg_raw[m], mfg_back[m] + 3 * fc_m[m] - mfg_fg[m]))
            mfg_raw[m] -= prod; mfg_fg[m] += prod
            q = mfg_back_q[m]
            while mfg_fg[m] > 1e-9 and q:
                day, qty = q[0]
                x = min(mfg_fg[m], qty); mfg_fg[m] -= x; mfg_back[m] -= x
                arr_dc[t + L_MD, m] += x
                if x >= qty - 1e-9: q.popleft()
                else: q[0][1] = qty - x
            rec["mfg_fg"][t, m] = mfg_fg[m]; rec["mfg_back"][t, m] = mfg_back[m]
            # raw-material ordering (order-up-to)
            S_raw = fc_m[m] * (L_SM + 3) * 1.1
            o = max(0.0, S_raw - (mfg_raw[m] + raw_onorder[m]))
            if o > 0:
                raw_onorder[m] += o
                if m == 0:
                    sup_q[0].append([t, 0, o])
                else:
                    sup_q[0].append([t, 1, 0.5 * o]); sup_q[1].append([t, 1, 0.5 * o])

        # ---- DC -> retailer logistics (the 1PL / 2PL / 3PL layer) ----
        want = np.zeros(2); plan = [[], []]
        for d in range(2):
            rs = [r for r in range(6) if RET_CAT[r] == d and queues[r]]
            rs.sort(key=lambda r: queues[r][0][0])
            hcap = HCAP[d] * (0.2 if hcut_left[d] > 0 else 1.0)
            inv_left = dc_inv[d]
            budget = min(back_r[RET_CAT == d].sum(), inv_left, hcap)
            if P["full_truck"] and rs and (t - queues[rs[0]][0][0]) < 2:
                # 3PL multi-drop consolidation: dispatch only full trucks unless an order is >= 2 days old
                budget = math.floor(budget / P["truck"]) * P["truck"]
            for r in rs:
                x = min(back_r[r], budget)
                if x > 1e-9:
                    plan[d].append([r, x]); budget -= x; want[d] += x
        if P["shared"]:
            pool = P["cap_mult"] * CAT_D.sum() * (dis_fac[0] if dis_left[0] > 0 else 1.0)
            pool = max(0.0, pool * (1 - max(0.0, ext)))
            scale = min(1.0, pool / want.sum()) if want.sum() > 0 else 1.0
            capd = want * scale
            rec["util"][t] = want.sum() / max(pool, 1e-9)
        else:
            capd = np.array([P["cap_mult"] * CAT_D[d] * (dis_fac[d] if dis_left[d] > 0 else 1.0)
                             for d in range(2)])
            rec["util"][t] = want.sum() / max(capd.sum(), 1e-9)
        util = min(rec["util"][t], 1.5)
        for d in range(2):
            left = capd[d]; trips = 0.0; shipped = 0.0
            for r, x in plan[d]:
                x = min(x, left)
                if x <= 1e-9: continue
                left -= x; shipped += x; dc_inv[d] -= x; back_r[r] -= x
                rem = x
                while rem > 1e-9 and queues[r]:
                    qty = queues[r][0][1]
                    y = min(rem, qty); rem -= y
                    if y >= qty - 1e-9: queues[r].popleft()
                    else: queues[r][0][1] = qty - y
                late = rng.random() < (P["p_late"] + P["util_late"] * util)
                arr_ret[t + L_DR + int(late), r] += x; transit_r[r] += x
                if not P["full_truck"]:
                    trips += math.ceil(x / P["truck"])      # 1PL: one dedicated lane per retailer
            if P["full_truck"]:
                trips = math.ceil(shipped / P["truck"] - 1e-9)  # 3PL: one consolidated multi-drop route
            # expediting: stocked-out retailer with unshipped backlog gets an express lot
            exp_units = 0.0
            for r in range(6):
                if RET_CAT[r] != d or ret_inv[r] > 0 or back_r[r] <= 0 or dc_inv[d] <= 0: continue
                e = min(back_r[r], dc_inv[d], 0.5 * fc_r[r] * 2)
                dc_inv[d] -= e; back_r[r] -= e; exp_units += e
                rem = e
                while rem > 1e-9 and queues[r]:
                    qty = queues[r][0][1]; y = min(rem, qty); rem -= y
                    if y >= qty - 1e-9: queues[r].popleft()
                    else: queues[r][0][1] = qty - y
                arr_ret[t + 1, r] += e; transit_r[r] += e
            hold = dc_inv[d] + ret_inv[RET_CAT == d].sum()
            if P["co2_mode"] == "trip":
                co2_tr = trips * P["co2_trip"]
            else:
                co2_tr = shipped * P["co2_trip"] / (0.8 * P["truck"])
            rec["dc_trips"][t, d] = trips if P["co2_mode"] == "trip" else shipped / (0.8 * P["truck"])
            rec["dc_exp"][t, d] = exp_units; rec["dc_hold"][t, d] = hold
            rec["dc_co2"][t, d] = co2_tr + CO2_EXP_UNIT * exp_units + CO2_HOLD * hold
            rec["dc_ship"][t, d] = shipped + exp_units

        # ---- consumer demand, sales, lost sales, substitution, churn ----
        season = 1 + 0.15 * math.sin(2 * math.pi * t / 365.0)
        sale = 1.0 if (t % 365) in range(320, 327) else 0.0
        rec["sale"][t] = sale
        lam = BASE_D * season * (1 + 0.8 * sale) * np.where(surge_left > 0, surge_mult, 1.0) * cust
        dem = rng.poisson(lam) + sub_in
        sales = np.minimum(ret_inv, dem); lost = dem - sales
        ret_inv -= sales
        sub_in = np.zeros(6)
        for r in range(6):
            if lost[r] > 0:
                sib = [q for q in range(6) if RET_CAT[q] == RET_CAT[r] and q != r]
                sub_in[sib] += 0.25 * lost[r]          # 50% of lost demand moves to the 2 siblings
                nch = rng.binomial(int(round(lost[r])), 0.2)
                if nch > 0:
                    dl = rng.geometric(0.3, size=nch)
                    dl = dl[t + dl < H]
                    np.add.at(churn_buf[:, r], t + dl, 1.0)
        churn_now = churn_buf[t] + rng.poisson(0.4, 6)
        cust = np.clip(cust - churn_now / (BASE_D * 40) + 0.02 * (1 - cust), 0.3, 1.0)

        # ---- retailer forecasting and ordering (bullwhip source) ----
        err = dem - fc_r
        fc_r = fc_r + 0.25 * err
        sd_r = 0.8 * sd_r + 0.2 * 1.25 * np.abs(err)
        S_r = fc_r * (L_DR + 2) + 1.65 * sd_r * np.sqrt(L_DR + 2)
        o_r = np.maximum(0.0, S_r - (ret_inv + transit_r + back_r))
        for r in range(6):
            if o_r[r] > 1e-9:
                queues[r].append([t, o_r[r]]); back_r[r] += o_r[r]

        # ---- DC forecasting and ordering from manufacturer ----
        for d in range(2):
            od = o_r[RET_CAT == d].sum()
            e = od - fc_dc[d]; fc_dc[d] += 0.2 * e; sd_dc[d] = 0.8 * sd_dc[d] + 0.2 * 1.25 * abs(e)
            S_dc = fc_dc[d] * (L_MD + 3) + 1.65 * sd_dc[d] * math.sqrt(L_MD + 3)
            backd = back_r[RET_CAT == d].sum()
            o = max(0.0, S_dc - (dc_inv[d] + transit_dc[d] - backd))
            if o > 1e-9:
                mfg_back_q[d].append([t, o]); mfg_back[d] += o; transit_dc[d] += o
                fc_m[d] += 0.2 * (o - fc_m[d])
            else:
                fc_m[d] += 0.2 * (0.0 - fc_m[d])
        # transit_dc counts everything ordered but not yet arrived (MFG backlog + in transit)

        # ---- countdowns ----
        surge_left = np.maximum(surge_left - 1, 0); sup_out_left = np.maximum(sup_out_left - 1, 0)
        mfg_down_left = np.maximum(mfg_down_left - 1, 0); dis_left = np.maximum(dis_left - 1, 0)
        hcut_left = np.maximum(hcut_left - 1, 0)

        # ---- records ----
        rec["ret_dem"][t] = dem; rec["ret_inv"][t] = ret_inv; rec["ret_lost"][t] = lost
        rec["ret_churn"][t] = churn_now
        rec["dc_inv"][t] = dc_inv
        for d in range(2):
            rs = [r for r in range(6) if RET_CAT[r] == d]
            rec["dc_back"][t, d] = back_r[rs].sum()
            ages = [t - queues[r][0][0] for r in rs if queues[r]]
            rec["dc_age"][t, d] = max(ages) if ages else 0
    return rec


# ---- quick smoke run: one year per regime ----
t0 = time.time()
_demo = {g: simulate(g, 365, 0) for g in REGIMES}
print(f"--- OUTPUT of this step --- (3 x 365-day runs in {time.time() - t0:.1f}s)")
for g, r in _demo.items():
    fill = 1 - r["ret_lost"].sum() / r["ret_dem"].sum()
    print(f"  {g}: fill rate={fill:.3f}  stockout-days={int((r['ret_lost'] > 0).sum())}  "
          f"mean DC age={r['dc_age'].mean():.2f}d  CO2/unit={r['dc_co2'].sum() / r['dc_ship'].sum():.2f} kg")

# ############################################################
# STEP 3: DISRUPTION EVENTS - TURN RAW SERIES INTO EVENTS (threshold k plays the role of paper-1 tau) (same rules for simulation and Olist)
# ############################################################
# ============================================================
# STEP 3: EVENT EXTRACTION + DATASETS
# ============================================================
def trailing_z(x, w, count=False):
    s = pd.Series(np.asarray(x, float))
    m = s.rolling(w, min_periods=w).mean().shift(1)
    v = s.rolling(w, min_periods=w).var().shift(1)
    if count:
        sd = np.sqrt(np.maximum(np.maximum(v, m), 1.0))
    else:
        sd = np.maximum(np.sqrt(v), np.maximum(0.05 * m.abs(), 1e-6))
    z = ((s - m) / sd).values
    return np.nan_to_num(z, nan=0.0)


def onset(flag):
    f = np.asarray(flag, bool)
    prev = np.concatenate([[False], f[:-1]])
    return f & ~prev


def node_events(spec, k, w, start):
    """spec: dict(kind='state'|'z', x=series, size=series (state) or None, count=bool, minx=float)."""
    if spec["kind"] == "state":
        fl = onset(spec["x"] > 0)
        size = np.log1p(np.asarray(spec["size"], float))
    else:
        z = trailing_z(spec["x"], w, spec.get("count", False))
        hit = (z > k) & (np.asarray(spec["x"], float) >= spec.get("minx", -np.inf))
        fl = onset(hit)
        size = np.log1p(np.clip(z, 0, None)) if spec.get("size") is None else np.asarray(spec["size"], float)
    fl[:start] = False
    d = np.where(fl)[0]
    return d, size[d]


def build_dataset(name, specs, Tdays, Z, start, k, w, split, jitter_seed=0, extra=None):
    """specs: list of node dicts with keys label, group, group2, kind, x, size, count, minx."""
    days, marks, sizes = [], [], []
    for j, sp in enumerate(specs):
        d, s = node_events(sp, k, w, start)
        days.append(d); marks.append(np.full(len(d), j)); sizes.append(s)
    days = np.concatenate(days).astype(int); marks = np.concatenate(marks).astype(int)
    sizes = np.concatenate(sizes).astype(float)
    # re-index time so that day 0 = first usable day
    days = days - start
    T = int(Tdays - start)
    Tc = int(round(split * T))
    rng = np.random.default_rng(jitter_seed)
    times = days + rng.uniform(0.02, 0.98, len(days))
    o = np.argsort(times, kind="mergesort")
    times, days, marks, sizes = times[o], days[o], marks[o], sizes[o]
    D = len(specs)
    sizes = np.nan_to_num(sizes, nan=0.0)
    for j in range(D):                                  # train-mean normalisation of marks
        m = (marks == j) & (days < Tc)
        mean = sizes[m].mean() if m.sum() > 0 else 1.0
        sizes[marks == j] = sizes[marks == j] / max(mean, 1e-6)
    Zs = np.asarray(Z, float)[start:Tdays]
    ds = dict(name=name, times=times, days=days, marks=marks, sizes=sizes, D=D, T=T, Tc=Tc,
              Z=Zs, labels=[s["label"] for s in specs], group=[s["group"] for s in specs],
              group2=[s["group2"] for s in specs], kinds=[s["kind"] for s in specs],
              series={s["label"]: np.asarray(s["x"], float)[start:Tdays] for s in specs},
              k=k, w=w, start=start, jitter_seed=jitter_seed)
    if extra: ds.update(extra)
    return ds


def rejitter(ds, seed):
    """Same events, new within-day jitter (used by experiment E1)."""
    d2 = dict(ds)
    rng = np.random.default_rng(seed)
    t = ds["days"] + rng.uniform(0.02, 0.98, len(ds["days"]))
    o = np.argsort(t, kind="mergesort")
    for key in ["days", "marks", "sizes"]:
        d2[key] = ds[key][o]
    d2["times"] = t[o]
    return d2


# ---------------- simulation -> node specs ----------------
TIER = {"SUP": "Supplier", "MFG": "Manufacturer", "DC": "DC", "R": "Retailer"}

def sim_specs(rec):
    sp = []
    for s, nm in enumerate(["A", "B"]):
        sp.append(dict(label=f"SUP_{nm}:SHORT", group="SHORT", group2="Supplier", kind="state",
                       x=(rec["sup_age"][:, s] > 2).astype(float), size=rec["sup_back"][:, s]))
    for m, nm in enumerate(["X", "Y"]):
        sp.append(dict(label=f"MFG_{nm}:SHORT", group="SHORT", group2="Manufacturer", kind="state",
                       x=((rec["mfg_fg"][:, m] < 1e-9) & (rec["mfg_back"][:, m] > 0)).astype(float),
                       size=rec["mfg_back"][:, m]))
    for d, nm in enumerate(["X", "Y"]):
        sp.append(dict(label=f"DC_{nm}:SHORT", group="SHORT", group2="DC", kind="state",
                       x=((rec["dc_inv"][:, d] < 1e-9) & (rec["dc_back"][:, d] > 0)).astype(float),
                       size=rec["dc_back"][:, d]))
        sp.append(dict(label=f"DC_{nm}:DELAY", group="DELAY", group2="DC", kind="state",
                       x=(rec["dc_age"][:, d] > 2).astype(float), size=rec["dc_back"][:, d]))
        sp.append(dict(label=f"DC_{nm}:CO2", group="CO2", group2="DC", kind="z",
                       x=rec["dc_co2"][:, d], size=None, count=False))
    for r in range(6):
        sp.append(dict(label=f"R{r + 1}:SHORT", group="SHORT", group2="Retailer", kind="state",
                       x=(rec["ret_lost"][:, r] > 0).astype(float), size=rec["ret_lost"][:, r]))
        sp.append(dict(label=f"R{r + 1}:DSURGE", group="DSURGE", group2="Retailer", kind="z",
                       x=rec["ret_dem"][:, r], size=None, count=True))
        sp.append(dict(label=f"R{r + 1}:ISURGE", group="ISURGE", group2="Retailer", kind="z",
                       x=rec["ret_inv"][:, r], size=None, count=False))
        sp.append(dict(label=f"R{r + 1}:CUST", group="CUST", group2="Retailer", kind="z",
                       x=rec["ret_churn"][:, r], size=None, count=True, minx=2))
    return sp


def sim_covariates(T):
    t = np.arange(T)
    sale = (((t % 365) >= 320) & ((t % 365) < 327)).astype(float)
    return np.column_stack([sale, np.sin(2 * np.pi * t / 365), np.cos(2 * np.pi * t / 365)])

SIM_ZNAMES = ["sale", "sin_year", "cos_year"]

def node_meta_sim(label):
    ent, typ = label.split(":")
    tier = "Supplier" if ent.startswith("SUP") else "Manufacturer" if ent.startswith("MFG") else \
        "DC" if ent.startswith("DC") else "Retailer"
    cat = "X" if ent.endswith("X") or ent in ("R1", "R2", "R3") else \
        "Y" if ent.endswith("Y") or ent in ("R4", "R5", "R6") or ent == "SUP_B" else "shared"
    return ent, typ, tier, cat


def make_sim_dataset(regime, seed, T=None, k=None, w=None, rec=None, jitter_seed=0):
    T = T or CFG["SIM_T"]
    rec = rec if rec is not None else simulate(regime, T, seed)
    ds = build_dataset(f"SIM_{regime}", sim_specs(rec), T, sim_covariates(T), CFG["SIM_BURN"],
                       k or CFG["K_THR"], w or CFG["W_ROLL"], CFG["SPLIT"], jitter_seed,
                       extra=dict(regime=regime, sim_seed=seed, zname=SIM_ZNAMES))
    ds["tier"] = [node_meta_sim(l)[2] for l in ds["labels"]]
    ds["cat"] = [node_meta_sim(l)[3] for l in ds["labels"]]
    ds["etype"] = [node_meta_sim(l)[1] for l in ds["labels"]]
    return ds, rec


# ---------------- Olist -> node specs ----------------
def haversine_km(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = (np.sin((lat2 - lat1) * p / 2) ** 2 +
         np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2)
    return 2 * 6371 * np.arcsin(np.sqrt(a))

OL_START, OL_END = pd.Timestamp("2017-01-01"), pd.Timestamp("2018-08-30")
EF_ROAD = 0.105        # kg CO2 per tonne-km (illustrative road-freight factor; sensitivity x0.5 / x2)
CIRCUITY = 1.2         # road distance / great-circle distance

def olist_tables():
    o = orders_raw.copy()
    for c in ["order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
              "order_delivered_customer_date", "order_estimated_delivery_date"]:
        o[c] = pd.to_datetime(o[c], errors="coerce")
    it = items_raw.copy(); it["shipping_limit_date"] = pd.to_datetime(it["shipping_limit_date"], errors="coerce")
    pr = products_raw.merge(cat_tr, on="product_category_name", how="left")
    it = it.merge(pr[["product_id", "product_category_name_english", "product_weight_g"]], on="product_id", how="left")
    first = it.sort_values("order_item_id").groupby("order_id").first().reset_index()
    wsum = it.groupby("order_id")["product_weight_g"].sum().rename("weight_g")
    lim = it.groupby("order_id")["shipping_limit_date"].max().rename("limit")
    od = (o.merge(first[["order_id", "seller_id", "product_category_name_english"]], on="order_id", how="left")
           .merge(wsum, on="order_id", how="left").merge(lim, on="order_id", how="left"))
    od = od.rename(columns={"product_category_name_english": "cat"})
    gz = geo_raw.groupby("geolocation_zip_code_prefix")[["geolocation_lat", "geolocation_lng"]].mean()
    od = od.merge(customers_raw[["customer_id", "customer_zip_code_prefix"]], on="customer_id", how="left")
    od = od.merge(sellers_raw[["seller_id", "seller_zip_code_prefix"]], on="seller_id", how="left")
    od = od.join(gz, on="customer_zip_code_prefix").rename(columns={"geolocation_lat": "c_lat", "geolocation_lng": "c_lng"})
    od = od.join(gz, on="seller_zip_code_prefix").rename(columns={"geolocation_lat": "s_lat", "geolocation_lng": "s_lng"})
    od["dist_km"] = haversine_km(od.s_lat, od.s_lng, od.c_lat, od.c_lng) * CIRCUITY
    od["co2_kg"] = od["dist_km"] * (od["weight_g"] / 1e6) * EF_ROAD
    od["late_days"] = (od.order_delivered_customer_date.dt.normalize()
                       - od.order_estimated_delivery_date.dt.normalize()).dt.days
    od["seller_ontime"] = od.order_delivered_carrier_date <= od["limit"]
    rv = reviews_raw.copy()
    rv["review_creation_date"] = pd.to_datetime(rv["review_creation_date"], errors="coerce")
    rv = rv.merge(od[["order_id", "cat", "late_days", "order_status"]], on="order_id", how="left")
    return od, rv


def daily(series_dates, values=None, how="count"):
    idx = pd.date_range(OL_START, OL_END - pd.Timedelta(days=1), freq="D")
    d = pd.to_datetime(series_dates).dt.normalize()
    if how == "count":
        s = d.value_counts()
    else:
        s = pd.Series(values.values, index=d).groupby(level=0).agg(how)
    return s.reindex(idx).fillna(0.0 if how in ("count", "sum") else np.nan).values


OLIST_TYPES = ["DSURGE", "SHORT", "DELAY", "CUST", "CO2"]
OL_ZNAMES = ["dow1", "dow2", "dow3", "dow4", "dow5", "dow6", "black_friday", "xmas"]

def olist_covariates():
    idx = pd.date_range(OL_START, OL_END - pd.Timedelta(days=1), freq="D")
    dow = pd.get_dummies(idx.dayofweek).values[:, 1:].astype(float)
    bf = ((idx >= "2017-11-24") & (idx <= "2017-11-27")).astype(float)
    xm = ((idx >= "2017-12-18") & (idx <= "2018-01-05")).astype(float)
    return np.column_stack([dow, bf, xm]), idx


def olist_specs(od, rv, n_cat=8, cust_mode="ontime"):
    top = (od[od.cat.notna()].cat.value_counts().head(n_cat).index.tolist())
    sp = []
    unav = od[od.order_status.isin(["unavailable", "canceled"])]
    sp.append(dict(label="PLATFORM:SHORT", group="SHORT", group2="platform", kind="z",
                   x=daily(unav.order_purchase_timestamp), size=None, count=True, minx=2))
    for c in top:
        oc = od[od.cat == c]
        sp.append(dict(label=f"{c}:DSURGE", group="DSURGE", group2=c, kind="z",
                       x=daily(oc.order_purchase_timestamp), size=None, count=True, minx=2))
        sh = oc[oc.order_delivered_carrier_date.notna() & ~oc.seller_ontime]
        sp.append(dict(label=f"{c}:SHORT", group="SHORT", group2=c, kind="z",
                       x=daily(sh["limit"]), size=None, count=True, minx=2))
        lt = oc[(oc.late_days > 0) & oc.seller_ontime & (oc.order_status == "delivered")]
        xl = daily(lt.order_delivered_customer_date)
        ld = daily(lt.order_delivered_customer_date, lt.late_days.astype(float), how="mean")
        sp.append(dict(label=f"{c}:DELAY", group="DELAY", group2=c, kind="z", x=xl,
                       size=np.nan_to_num(ld, nan=0.0), count=True, minx=2))
        r_ = rv[(rv.cat == c) & (rv.review_score <= 2)]
        if cust_mode == "ontime":
            r_ = r_[r_.late_days <= 0]                  # cross-order: the reviewed order itself was on time
        sp.append(dict(label=f"{c}:CUST", group="CUST", group2=c, kind="z",
                       x=daily(r_.review_creation_date), size=None, count=True, minx=2))
        cc = oc[oc.order_delivered_carrier_date.notna() & oc.co2_kg.notna()]
        n_ = daily(cc.order_delivered_carrier_date)
        mco2 = daily(cc.order_delivered_carrier_date, cc.co2_kg, how="mean")
        mco2 = pd.Series(np.where(n_ >= 3, mco2, np.nan)).ffill().bfill().values
        sp.append(dict(label=f"{c}:CO2", group="CO2", group2=c, kind="z", x=mco2, size=None, count=False))
    return sp, top


def make_olist_dataset(k=None, w=None, cust_mode="ontime", jitter_seed=0):
    sp, top = olist_specs(OL_OD, OL_RV, cust_mode=cust_mode)
    Z, idx = olist_covariates()
    w = w or CFG["W_ROLL"]
    ds = build_dataset("OLIST", sp, len(idx), Z, w, k or CFG["K_THR"], w, CFG["SPLIT"], jitter_seed,
                       extra=dict(zname=OL_ZNAMES, dates=idx[w:], cats=top))
    ds["etype"] = [l.split(":")[1] for l in ds["labels"]]
    ds["cat"] = ds["group2"]
    ds["tier"] = ["Platform" if l.startswith("PLATFORM") else
                  {"DSURGE": "Demand", "SHORT": "Seller", "DELAY": "Carrier", "CUST": "Consumer",
                   "CO2": "Environment"}[l.split(":")[1]] for l in ds["labels"]]
    return ds


# ---------------- build the canonical datasets ----------------
t0 = time.time()
OL_OD, OL_RV = olist_tables()
DS_OL = make_olist_dataset()
SIM_REC = {}
DS_SIM = {}
for g in REGIMES:
    DS_SIM[g], SIM_REC[g] = make_sim_dataset(g, seed=100)
print(f"--- OUTPUT of this step --- ({time.time() - t0:.1f}s)")
for ds in [DS_OL] + list(DS_SIM.values()):
    tr = ds["days"] < ds["Tc"]
    print(f"  {ds['name']:9s} D={ds['D']:2d} T={ds['T']} Tc={ds['Tc']} events={len(ds['times'])} "
          f"(train {tr.sum()}, test {(~tr).sum()})  min/max per node="
          f"{np.bincount(ds['marks'], minlength=ds['D']).min()}/{np.bincount(ds['marks'], minlength=ds['D']).max()}")
print("Olist categories:", DS_OL["cats"])


# ---- main suite (moved here from the old STEP 7 so Fig01/Fig02 can be drawn right after the events) ----
SUITE = {"OLIST": DS_OL, "SIM_3PL": DS_SIM["3PL"]}

def event_figures(tag, ds):                     # Fig01 + Fig02, moved unchanged from the old basic_figures
    FD, TD = outdirs(tag)
    labels, groups = ds["labels"], ds["group"]
    gc = group_colors(groups)
    D = ds["D"]
    # ---- Fig 01: raw daily series (first 3 nodes of every event type) ----
    types = list(dict.fromkeys(groups))
    fig, axes = plt.subplots(len(types), 1, figsize=(11, 2.0 * len(types)), sharex=True)
    for ax, g in zip(np.atleast_1d(axes), types):
        for j in [j for j in range(D) if groups[j] == g][:3]:
            x = ds["series"][labels[j]]
            ax.plot(x, lw=0.7, label=labels[j])
        ax.set_ylabel(g); ax.legend(fontsize=7, loc="upper right", ncol=3)
    np.atleast_1d(axes)[-1].set_xlabel("day")
    fig.suptitle(f"Fig. 01 | {tag}: raw daily series behind each event type", fontweight="bold")
    finish(fig, FD, "Fig01_raw_series", show=True)
    # ---- Fig 02: event timeline ----
    fig, ax = plt.subplots(figsize=(11, 0.22 * D + 2))
    for j in range(D):
        m = ds["marks"] == j
        ax.scatter(ds["times"][m], np.full(m.sum(), j), s=6, color=gc[groups[j]])
    ax.axvline(ds["Tc"], color="k", ls="--", lw=1); ax.text(ds["Tc"], D, " train | test", fontsize=9)
    ax.set_yticks(range(D)); ax.set_yticklabels(labels, fontsize=6)
    ax.set_xlabel("day"); ax.set_title(f"Fig. 02 | {tag}: disruption events ({len(ds['times'])} total)")
    finish(fig, FD, "Fig02_event_timeline", show=True)

for tag, ds in SUITE.items():
    event_figures(tag, ds)
print("--- OUTPUT of this step --- Fig01 (raw series) and Fig02 (event timeline) saved for", list(SUITE))

# ############################################################
# STEP 4: EMBEDDING EXCITATION MATRIX - kernel bank, model class, initial alpha (BEFORE training, Fig03)
# ############################################################
# ============================================================
# STEP 4: KERNEL BANK + MODEL CLASS + INITIAL EXCITATION MATRIX
# ============================================================
def gpdf_np(x, k, r):
    x = np.asarray(x, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        lp = k * np.log(r) + (k - 1) * np.log(np.where(x > 0, x, 1.0)) - r * x - sp_gammaln(k)
    out = np.exp(lp)
    if np.isscalar(k) and k > 1:
        out = np.where(x > 0, out, 0.0)
    return out

def gcdf_np(x, k, r):
    return sp_gammainc(k, r * np.clip(np.asarray(x, float), 0, None))

def bank_mean_delay(bank):
    """mean lag in days (excitation starts at the next day boundary -> +1)"""
    return np.array([1.0 + k / r for k, r in bank])


def make_pairs(ds, W=None):
    """(target event k, source event l, tau = t_k - (day_l + 1)) for every source in the past W days."""
    W = W or CFG["KW"]
    t, d = ds["times"], ds["days"]
    hi = np.searchsorted(t, d, side="left")              # sources with t_l < day_k  <=> day_l < day_k
    lo = np.searchsorted(d, t - W - 1, side="right")     # day_l + 1 > t_k - W
    cnt = np.clip(hi - lo, 0, None)
    tgt = np.repeat(np.arange(len(t)), cnt)
    start = np.repeat(lo, cnt)
    off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    src = start + off
    tau = t[tgt] - (d[src] + 1.0)
    return tgt, src, tau


def feat_from_pairs(ds, pairs, bank, W=None):
    """h0[k, j, m] = sum_l phi_m(tau_kl) over sources of mark j ; h1 = same weighted by size."""
    W = W or CFG["KW"]
    tgt, src, tau = pairs
    N, D, M = len(ds["times"]), ds["D"], len(bank)
    h0 = np.zeros((N * D, M)); h1 = np.zeros((N * D, M))
    flat = tgt * D + ds["marks"][src]
    for m, (k, r) in enumerate(bank):
        ph = gpdf_np(tau, k, r) / gcdf_np(W, k, r)
        np.add.at(h0[:, m], flat, ph)
        np.add.at(h1[:, m], flat, ph * ds["sizes"][src])
    return h0.reshape(N, D, M), h1.reshape(N, D, M)


def source_mass(ds, bank, a, b, W=None):
    """G0[j, m], G1[j, m]: compensator mass on window (a, b] contributed by all sources of mark j."""
    W = W or CFG["KW"]
    o = ds["days"] + 1.0
    D, M = ds["D"], len(bank)
    G0 = np.zeros((D, M)); G1 = np.zeros((D, M))
    for m, (k, r) in enumerate(bank):
        mass = (gcdf_np(np.clip(b - o, 0, W), k, r) - gcdf_np(np.clip(a - o, 0, W), k, r)) / gcdf_np(W, k, r)
        G0[:, m] = np.bincount(ds["marks"], weights=mass, minlength=D)
        G1[:, m] = np.bincount(ds["marks"], weights=mass * ds["sizes"], minlength=D)
    return G0, G1


def rate_feat(ds):
    """R[d, i] = log((n_i(d) + p r_i) / ((L_d + p) r_i)): n_i(d) = events of node i on days [d-W, d-1],
    L_d = days available, r_i = TRAIN mean daily rate, p = prior pseudo-days. Uses only days < d (no leakage);
    shrinks to 0 when little history. Synthetic data carry a fixed copy (R_fixed)."""
    if "R_fixed" in ds:
        return ds["R_fixed"]
    T, D, W, p = ds["T"], ds["D"], CFG["RATE_W"], CFG["RATE_PRIOR"]
    C = np.zeros((T, D)); np.add.at(C, (ds["days"], ds["marks"]), 1.0)
    cs = np.vstack([np.zeros(D), np.cumsum(C, 0)])
    d = np.arange(T); lo = np.maximum(d - W, 0)
    n = cs[d] - cs[lo]; L = (d - lo)[:, None]
    r = C[:ds["Tc"]].mean(0) + 1e-3
    return np.log((n + p * r) / ((L + p) * r))


class Window:
    """Everything the likelihood needs on one window (a, b] (fixed kernel bank -> precomputed)."""
    def __init__(self, ds, bank, a, b, pairs=None, H=None):
        self.a, self.b = a, b
        sel = (ds["times"] > a) & (ds["times"] <= b)
        self.sel = np.where(sel)[0]
        self.n = len(self.sel)
        self.mk = torch.tensor(ds["marks"][sel], dtype=torch.long)
        self.Zev = torch.tensor(ds["Z"][ds["days"][sel]], dtype=torch.float32)
        self.Zwin = torch.tensor(ds["Z"][a:b], dtype=torch.float32)
        R = rate_feat(ds)
        self.Rev = torch.tensor(R[ds["days"][sel], ds["marks"][sel]], dtype=torch.float32)
        self.Rwin = torch.tensor(R[a:b], dtype=torch.float32)
        if H is None:
            pairs = pairs if pairs is not None else make_pairs(ds)
            H = feat_from_pairs(ds, pairs, bank)
        self.h0 = torch.tensor(H[0][sel], dtype=torch.float32)
        self.h1 = torch.tensor(H[1][sel], dtype=torch.float32)
        G0, G1 = source_mass(ds, bank, a, b)
        self.G0 = torch.tensor(G0, dtype=torch.float32); self.G1 = torch.tensor(G1, dtype=torch.float32)
        # raw material for learnable-rate kernels
        pairs = pairs if pairs is not None else make_pairs(ds)
        keep = np.isin(pairs[0], self.sel)
        pos = -np.ones(len(ds["times"]), int); pos[self.sel] = np.arange(self.n)
        self.p_tgt = torch.tensor(pos[pairs[0][keep]], dtype=torch.long)
        self.p_srcmark = torch.tensor(ds["marks"][pairs[1][keep]], dtype=torch.long)
        self.p_tau = torch.tensor(pairs[2][keep], dtype=torch.float32)
        self.p_size = torch.tensor(ds["sizes"][pairs[1][keep]], dtype=torch.float32)
        self.s_o = torch.tensor(ds["days"] + 1.0, dtype=torch.float32)
        self.s_mark = torch.tensor(ds["marks"], dtype=torch.long)
        self.s_size = torch.tensor(ds["sizes"], dtype=torch.float32)


class HawkesSC(nn.Module):
    """amode: 'emb' | 'dense' | 'diag' | 'none'; kmode: 'edge' (paper-1 R3) | 'resid' (proposed:
    shared logits + edge residual delta_ij from the hypernetwork, L2 penalty lam_pi) | 'shared'."""
    def __init__(self, D, K, bank, amode="emb", kmode="edge", dim=8, hid=16, marks=True,
                 cov=True, learn_rates=False, hyper_input="full", mu0=None, l1=0.0, self_exc=False,
                 trate=None, lam_pi=0.0):
        super().__init__()
        self.D, self.K, self.M, self.dim = D, K, len(bank), dim
        self.amode, self.kmode, self.hyper_input = amode, kmode, hyper_input
        self.use_marks, self.use_cov, self.learn_rates, self.l1 = marks, cov, learn_rates, l1
        self.self_exc = self_exc and amode == "emb"
        self.use_trate = CFG["TRATE"] if trate is None else trate
        self.lam_pi = lam_pi
        self.beta = nn.Parameter(torch.zeros(D)) if self.use_trate else None
        self.register_buffer("bk", torch.tensor([b[0] for b in bank], dtype=torch.float32))
        self.register_buffer("br0", torch.tensor([b[1] for b in bank], dtype=torch.float32))
        mu0 = np.full(D, 0.01) if mu0 is None else np.clip(mu0, 1e-4, None)
        self.log_mu = nn.Parameter(torch.tensor(np.log(mu0), dtype=torch.float32))
        self.gamma = nn.Parameter(torch.zeros(D, K)) if cov else None
        if amode == "emb":
            self.src = nn.Parameter(torch.randn(D, dim) * 0.1)
            self.tgt = nn.Parameter(torch.randn(D, dim) * 0.1)
            self.gain = nn.Parameter(torch.tensor(-4.0))
            if self.self_exc:
                self.log_self = nn.Parameter(torch.full((D,), -3.0))   # free diagonal (low-rank + diagonal)
        elif amode == "dense":
            self.log_a = nn.Parameter(torch.randn(D, D) * 0.1 - 4.5)
        elif amode == "diag":
            self.log_d = nn.Parameter(torch.randn(D) * 0.1 - 3.0)
        # amode == "none": no excitation at all (Poisson with covariate baseline)
        if self.M > 1 and kmode in ("edge", "resid"):
            self.hyper = nn.Sequential(nn.Linear(2 * dim, hid), nn.Tanh(), nn.Linear(hid, self.M))
        if self.M > 1 and kmode in ("shared", "resid"):
            self.log_w = nn.Parameter(torch.zeros(self.M))
        if self.M > 1 and kmode == "resid":            # start exactly at the shared kernel (delta = 0)
            nn.init.zeros_(self.hyper[2].weight); nn.init.zeros_(self.hyper[2].bias)
        self.eta_raw = nn.Parameter(torch.full((D,), -2.0)) if marks else None
        self.rho = nn.Parameter(torch.zeros(self.M)) if learn_rates else None

    # ---- pieces ----
    def alpha(self):
        if self.amode == "emb":
            A = F.softplus(self.tgt @ self.src.t() + self.gain)
            return A + torch.diag(F.softplus(self.log_self)) if self.self_exc else A
        if self.amode == "dense":
            return F.softplus(self.log_a)
        if self.amode == "none":
            return torch.zeros(self.D, self.D)
        return torch.diag(F.softplus(self.log_d))

    def pi(self):
        D, M = self.D, self.M
        if M == 1:
            return torch.ones(D, D, 1)
        if self.kmode in ("edge", "resid"):
            out = self._hyper_out()
            return torch.softmax(out + self.log_w.view(1, 1, M) if self.kmode == "resid" else out, -1)
        return torch.softmax(self.log_w, 0).view(1, 1, M).expand(D, D, M)

    def _hyper_out(self):
        D = self.D
        if True:
            T_ = self.tgt.unsqueeze(1).expand(D, D, self.dim)
            S_ = self.src.unsqueeze(0).expand(D, D, self.dim)
            if self.hyper_input == "src":
                T_ = torch.zeros_like(T_)
            elif self.hyper_input == "tgt":
                S_ = torch.zeros_like(S_)
            elif self.hyper_input == "none":
                T_, S_ = torch.zeros_like(T_), torch.zeros_like(S_)
            return self.hyper(torch.cat([T_, S_], -1))

    def eta(self):
        return F.softplus(self.eta_raw) if self.use_marks else torch.zeros(self.D)

    def rates(self):
        if self.learn_rates:
            return self.br0 * 2.0 ** torch.tanh(self.rho)      # bounded to [r0/2, 2 r0]
        return self.br0

    # ---- learnable-rate features (recomputed each step) ----
    def _dyn_feats(self, w):
        W = CFG["KW"]; r = self.rates(); k = self.bk
        tau = w.p_tau.unsqueeze(1)                                  # (P,1)
        Wt = torch.tensor(W)
        FW = torch.special.gammainc(k, r * Wt)
        lp = k * torch.log(r) + (k - 1) * torch.log(tau.clamp(min=1e-8)) - r * tau - torch.lgamma(k)
        ph = torch.exp(lp) / FW
        ph = torch.where((tau <= 0) & (k > 1), torch.zeros_like(ph), ph)
        idx = w.p_tgt * self.D + w.p_srcmark
        h0 = torch.zeros(w.n * self.D, self.M).index_add(0, idx, ph).view(w.n, self.D, self.M)
        h1 = torch.zeros(w.n * self.D, self.M).index_add(0, idx, ph * w.p_size.unsqueeze(1)).view(w.n, self.D, self.M)
        # clamp at 1e-6 (not 0): the incomplete-gamma gradient is NaN at exactly x = 0 (0 * log 0);
        # the induced mass error is < 1e-6 and cancels for sources that start after the window
        hi = (w.b - w.s_o).clamp(min=1e-6, max=W).unsqueeze(1)
        lo = (w.a - w.s_o).clamp(min=1e-6, max=W).unsqueeze(1)
        mass = (torch.special.gammainc(k, r * hi) - torch.special.gammainc(k, r * lo)) / FW
        G0 = torch.zeros(self.D, self.M).index_add(0, w.s_mark, mass)
        G1 = torch.zeros(self.D, self.M).index_add(0, w.s_mark, mass * w.s_size.unsqueeze(1))
        return h0, h1, G0, G1

    def loglik(self, w):
        """returns (sum of log-intensities at events in window, compensator on window)"""
        A, P, eta = self.alpha(), self.pi(), self.eta()
        if self.learn_rates:
            h0, h1, G0, G1 = self._dyn_feats(w)
        else:
            h0, h1, G0, G1 = w.h0, w.h1, w.G0, w.G1
        lb_ev = self.log_mu[w.mk]
        lb_win = self.log_mu.unsqueeze(0).expand(w.b - w.a, self.D)
        if self.use_cov:
            lb_ev = lb_ev + (w.Zev * self.gamma[w.mk]).sum(1)
            lb_win = lb_win + w.Zwin @ self.gamma.t()
        if self.use_trate:
            lb_ev = lb_ev + self.beta[w.mk] * w.Rev
            lb_win = lb_win + self.beta.unsqueeze(0) * w.Rwin
        base_ev = torch.exp(lb_ev)
        base_int = torch.exp(lb_win).sum()
        H = h0 + eta.view(1, -1, 1) * h1                                 # (n, D, M)
        AP = A.unsqueeze(-1) * P                                         # (D, D, M)
        exc_ev = (AP[w.mk] * H).sum((1, 2))
        lam = base_ev + exc_ev
        Gm = G0 + eta.view(-1, 1) * G1                                   # (D, M)
        comp = base_int + (AP * Gm.unsqueeze(0)).sum()
        return torch.log(lam.clamp(min=1e-12)).sum(), comp

    def penalty(self):
        p = self.l1 * self.alpha().abs().sum() if self.l1 > 0 else 0.0
        if self.kmode == "resid" and self.M > 1 and self.lam_pi > 0:
            p = p + self.lam_pi * (self._hyper_out() ** 2).sum()
        return p

    def branching(self):
        with torch.no_grad():
            Phi = self.alpha() * (1 + self.eta()).view(1, -1)
            return float(torch.linalg.eigvals(Phi).abs().max())



def train_counts_mu0(ds):
    tr = ds["days"] < ds["Tc"]
    return 0.5 * np.bincount(ds["marks"][tr], minlength=ds["D"]) / ds["Tc"] + 1e-4


A0_INIT = {}
def alpha_before(tag, ds):                      # moved unchanged from the old basic_figures (Fig03)
    FD, TD = outdirs(tag)
    D = ds["D"]
    # ---- Fig 03 / 05: alpha before vs after ----
    torch.manual_seed(0)
    m0 = HawkesSC(D, ds["Z"].shape[1], CFG["BANK_DELAY"], self_exc=True, mu0=train_counts_mu0(ds))
    with torch.no_grad():
        A0 = m0.alpha().numpy()
    # fig, ax = plt.subplots(figsize=(7, 6))
    # im = ax.imshow(A0, cmap="viridis"); plt.colorbar(im, ax=ax, label="alpha[i, j]")
    # ax.set_xlabel("source j"); ax.set_ylabel("target i")
    # ax.set_title(f"Fig. 03 | {tag}: excitation matrix BEFORE training")
    # finish(fig, FD, "Fig03_alpha_before", show=True)
    excitation_figure(ds, A0, f"Fig. 03 | {tag}: excitation matrix alpha BEFORE training", FD, "Fig03_alpha_before",
                      unit="alpha")
    return A0

for tag, ds in SUITE.items():
    A0_INIT[tag] = alpha_before(tag, ds)
print("--- OUTPUT of this step --- Fig03 (alpha BEFORE training) saved for", list(SUITE))

# ############################################################
# STEP 5: DEFINE THE HAWKES PROCESS (proposed edge-conditioned DELAYED kernel + every comparison model)
# ############################################################
# ============================================================
# STEP 5: HAWKES ENGINE
# ============================================================
MODEL_SPECS = {
    # name: (bank key, amode, kmode, marks, cov, learn_rates, self_exc)
    "R1 single-exp (paper-1)":          ("R1_BANK", "emb", "shared", False, False, False, False),
    "R2 shared exp-mixture (paper-1)":  ("BANK_EXP", "emb", "shared", False, False, False, False),
    "R3 edge-cond. exp (paper-1)":      ("BANK_EXP", "emb", "edge", False, False, False, False),
    "R2-D shared delayed":              ("BANK_DELAY", "emb", "shared", True, True, False, True),
    "R3-D-LB learnable delays":         ("BANK_DELAY", "emb", "resid", True, True, True, True),
    "Dense Hawkes (exp)":               ("R1_BANK", "dense", "shared", False, False, False, False),
    "L1-sparse Dense Hawkes (exp)":     ("R1_BANK", "dense", "shared", False, False, False, False),
    "Diagonal Hawkes (exp)":            ("R1_BANK", "diag", "shared", False, False, False, False),
    "PROPOSED R3-D edge-cond. delayed": ("BANK_DELAY", "emb", "resid", True, True, False, True),
}
PROPOSED = "PROPOSED R3-D edge-cond. delayed"




def _train_loop(m, wtr, epochs, lr, wval=None, every=10, wd=0.0):
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=wd)
    hist, vals = [], []
    for ep in range(epochs):
        opt.zero_grad()
        ll, comp = m.loglik(wtr)
        loss = (comp - ll) / max(wtr.n, 1) + m.penalty() / max(wtr.n, 1)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 10.0)
        opt.step()
        hist.append(float(loss))
        if wval is not None and ((ep + 1) % every == 0 or ep == epochs - 1):
            with torch.no_grad():
                lv, cv = m.loglik(wval)
            vals.append((ep + 1, float((lv - cv) / max(wval.n, 1))))
    return hist, vals


def fit_hawkes(ds, bank, amode="emb", kmode="edge", marks=True, cov=True, learn_rates=False,
               dim=None, hid=None, epochs=None, lr=None, seed=0, hyper_input="full", l1=0.0,
               self_exc=False, H=None, pairs=None, early_stop=True, wd=0.0, lam_pi=None, trate=None):
    """Two-pass early stopping (leakage-free): pass 1 trains on (0, Tv], Tv = 0.85 Tc, and picks the
    epoch with the best VALIDATION LL on (Tv, Tc]; pass 2 refits from the same seed on (0, Tc] for that
    many epochs. The test window (Tc, T] is touched once, after training."""
    dim = dim or ds.get("dim", CFG["DIM"]); hid = hid or CFG["HID"]   # ds["dim"] = validation-selected (STEP 7)
    epochs = epochs or CFG["EPOCHS"]; lr = lr or CFG["LR"]
    pairs = pairs if pairs is not None else make_pairs(ds)
    H = H if H is not None else feat_from_pairs(ds, pairs, bank)
    K = ds["Z"].shape[1]
    def new_model():
        torch.manual_seed(seed); np.random.seed(seed)
        return HawkesSC(ds["D"], K, bank, amode, kmode, dim, hid, marks, cov, learn_rates,
                        hyper_input, train_counts_mu0(ds), l1, self_exc, trate,
                        CFG["LAM_PI"] if lam_pi is None else lam_pi)
    best_ep, val_ll = epochs, np.nan
    if early_stop:
        Tv = int(round(0.85 * ds["Tc"]))
        m1 = new_model()
        _, vals = _train_loop(m1, Window(ds, bank, 0, Tv, pairs, H), epochs, lr,
                              Window(ds, bank, Tv, ds["Tc"], pairs, H), wd=wd)
        best_ep, val_ll = max(vals, key=lambda x: x[1])
    m = new_model()
    wtr = Window(ds, bank, 0, ds["Tc"], pairs, H)
    hist, _ = _train_loop(m, wtr, best_ep, lr, wd=wd)
    wte = Window(ds, bank, ds["Tc"], ds["T"], pairs, H)
    with torch.no_grad():
        ll_te, c_te = m.loglik(wte)
        ll_tr, c_tr = m.loglik(wtr)
    return dict(model=m, bank=bank, test_ll=float((ll_te - c_te) / max(wte.n, 1)),
                train_ll=float(ll_tr - c_tr), val_ll=val_ll, best_epoch=best_ep,
                n_train=wtr.n, n_test=wte.n,
                k_params=sum(p.numel() for p in m.parameters()), branching=m.branching(), hist=hist)


def fit_named(ds, name, seed=0, **kw):
    """Fit a model from MODEL_SPECS; any spec field (marks, cov, kmode, ...) can be overridden by keyword."""
    bk, am, km, mk, cv, lr_, se = MODEL_SPECS[name]
    args = dict(amode=am, kmode=km, marks=mk, cov=cv, learn_rates=lr_, self_exc=se,
                l1=0.05 if name.startswith("L1") else 0.0)
    args.update(ds.get("hp", {}).get(name, {}))       # validation-selected hyper-parameters (STEP 7)
    args.update(kw)
    bank = args.pop("bank", CFG[bk])
    return fit_hawkes(ds, bank, seed=seed, **args)


def export(res):
    """torch model -> plain numpy dict (everything the analysis cells need)."""
    m = res["model"]
    with torch.no_grad():
        P = dict(log_mu=m.log_mu.numpy().copy(),
                 beta=(m.beta.numpy().copy() if m.use_trate else None),
                 gamma=(m.gamma.numpy().copy() if m.use_cov else None),
                 A=m.alpha().numpy().copy(), pi=m.pi().numpy().copy(), eta=m.eta().numpy().copy(),
                 bk=m.bk.numpy().copy(), br=m.rates().numpy().copy(),
                 src=(m.src.numpy().copy() if m.amode == "emb" else None),
                 tgt=(m.tgt.numpy().copy() if m.amode == "emb" else None),
                 gain=(float(m.gain) if m.amode == "emb" else None),
                 test_ll=res["test_ll"], train_ll=res["train_ll"], branching=res["branching"],
                 val_ll=res["val_ll"], best_epoch=res["best_epoch"],
                 k_params=res["k_params"], n_train=res["n_train"], n_test=res["n_test"])
    P["Phi"] = P["A"] * (1 + P["eta"])[None, :]
    P["delay"] = (P["pi"] * (1 + P["bk"] / P["br"])[None, None, :]).sum(2)   # expected lag (days) per edge
    return P


# ---------------- numpy evaluators on an exported model ----------------
def _bank(P):
    return list(zip(P["bk"], P["br"]))

def base_rate(P, ds, days):
    days = np.asarray(days, int)
    lb = np.repeat(P["log_mu"][None, :], len(days), 0)
    if P["gamma"] is not None:
        lb = lb + ds["Z"][days] @ P["gamma"].T
    if P.get("beta") is not None:
        lb = lb + P["beta"][None, :] * rate_feat(ds)[days]
    return np.exp(lb)

def intensity_events(P, ds, pairs=None):
    """lambda_{m_k}(t_k) and the (background, triggered) split for every event."""
    pairs = pairs if pairs is not None else make_pairs(ds)
    H0, H1 = feat_from_pairs(ds, pairs, _bank(P))
    Hm = H0 + P["eta"][None, :, None] * H1
    AP = P["A"][:, :, None] * P["pi"]
    mk = ds["marks"]
    bg = base_rate(P, ds, ds["days"])[np.arange(len(mk)), mk]
    trig = (AP[mk] * Hm).sum((1, 2))
    return bg + trig, bg, trig

def cum_comp(P, ds, q, marks_only=None):
    """Cumulative compensator Lambda(q) on (0, q] for sorted query times q; per target node
    if marks_only is None returns (Q, D)."""
    q = np.asarray(q, float)
    D = ds["D"]; W = CFG["KW"]
    bank = _bank(P)
    # baseline: integral of piecewise-constant daily rate
    br = base_rate(P, ds, np.arange(ds["T"]))                         # (T, D)
    cb = np.vstack([np.zeros(D), np.cumsum(br, 0)])                  # cb[d] = integral over days < d
    qd = np.clip(np.floor(q).astype(int), 0, ds["T"])
    frac = q - qd
    base = cb[qd] + frac[:, None] * br[np.clip(qd, 0, ds["T"] - 1)]
    o = ds["days"] + 1.0
    w_l = 1 + P["eta"][ds["marks"]] * ds["sizes"]
    AP = P["A"][:, :, None] * P["pi"]                                 # (D, D, M)
    out = base.copy()
    for m, (k, r) in enumerate(bank):
        FW = gcdf_np(W, k, r)
        for c0 in range(0, len(q), 256):
            qq = q[c0:c0 + 256]
            mass = gcdf_np(np.clip(qq[:, None] - o[None, :], 0, W), k, r) / FW * w_l[None, :]   # (Q, N)
            per_src = np.zeros((len(qq), D))
            for j in range(D):
                sel = ds["marks"] == j
                if sel.any():
                    per_src[:, j] = mass[:, sel].sum(1)
            out[c0:c0 + 256] += per_src @ AP[:, :, m].T
    return out

def intensity_at(P, ds, q):
    """lambda(q) for all nodes at query times q -> (Q, D)."""
    q = np.asarray(q, float); W = CFG["KW"]
    D = ds["D"]
    lam = base_rate(P, ds, np.clip(np.floor(q).astype(int), 0, ds["T"] - 1))
    o = ds["days"] + 1.0
    w_l = 1 + P["eta"][ds["marks"]] * ds["sizes"]
    AP = P["A"][:, :, None] * P["pi"]
    for m, (k, r) in enumerate(_bank(P)):
        FW = gcdf_np(W, k, r)
        for c0 in range(0, len(q), 256):
            qq = q[c0:c0 + 256]
            tau = qq[:, None] - o[None, :]
            ph = np.where((tau >= 0) & (tau < W), gpdf_np(np.clip(tau, 0, None), k, r) / FW, 0.0) * w_l[None, :]
            per_src = np.zeros((len(qq), D))
            for j in range(D):
                sel = ds["marks"] == j
                if sel.any():
                    per_src[:, j] = ph[:, sel].sum(1)
            lam[c0:c0 + 256] += per_src @ AP[:, :, m].T
    return lam

def window_ll_np(P, ds, a, b):
    lam, _, _ = intensity_events(P, ds)
    sel = (ds["times"] > a) & (ds["times"] <= b)
    Ca, Cb = cum_comp(P, ds, [a, b]).sum(1)
    return float((np.log(np.clip(lam[sel], 1e-12, None)).sum() - (Cb - Ca)) / sel.sum())

def per_event_scores(P, ds, a, b):
    """score_k = log lambda_{m_k}(t_k) - total compensator on (t_{k-1}, t_k]; sums to the window LL."""
    lam, _, _ = intensity_events(P, ds)
    idx = np.where((ds["times"] > a) & (ds["times"] <= b))[0]
    q = np.concatenate([[a], ds["times"][idx]])
    C = cum_comp(P, ds, q).sum(1)
    return np.log(np.clip(lam[idx], 1e-12, None)) - np.diff(C)


def total_effect(Phi):
    """(I - Phi)^-1 - I : expected number of descendants at i of ONE event at j (all generations)."""
    D = Phi.shape[0]
    rho = np.abs(np.linalg.eigvals(Phi)).max()
    if rho >= 1:
        S = np.zeros_like(Phi); Pk = np.eye(D)
        for _ in range(30):
            Pk = Pk @ Phi; S += Pk
        return S, rho
    return np.linalg.inv(np.eye(D) - Phi) - np.eye(D), rho


def mc_cascade(P, j, horizon=60, n_mc=2000, seed=0, max_gen=12):
    """Monte-Carlo branching cascade from one event at node j at t=0 (mean mark).
    Returns counts (n_mc, D) within horizon and mean first-arrival time per node."""
    rng = np.random.default_rng(seed)
    D = P["A"].shape[0]
    Phi = P["Phi"]; pi = P["pi"]; bk, br = P["bk"], P["br"]
    counts = np.zeros((n_mc, D)); first = np.full((n_mc, D), np.nan)
    for s in range(n_mc):
        gen = [(j, 0.0)]
        for _ in range(max_gen):
            new = []
            for (src, t0) in gen:
                nk = rng.poisson(Phi[:, src])
                for i in np.where(nk > 0)[0]:
                    comp = rng.choice(len(bk), size=nk[i], p=pi[i, src] / pi[i, src].sum())
                    lag = np.floor(t0) + 1 + rng.gamma(bk[comp], 1 / br[comp])
                    for tt in lag[lag <= horizon]:
                        new.append((i, tt)); counts[s, i] += 1
                        if np.isnan(first[s, i]) or tt < first[s, i]:
                            first[s, i] = tt
            gen = new
            if not gen:
                break
    return counts, np.nanmean(first, 0)


# ---- correctness check: torch likelihood == numpy likelihood ----
t0 = time.time()
_r = fit_named(DS_SIM["3PL"], PROPOSED, seed=0, epochs=60)
_P = export(_r)
_ll_np = window_ll_np(_P, DS_SIM["3PL"], DS_SIM["3PL"]["Tc"], DS_SIM["3PL"]["T"])
_sc = per_event_scores(_P, DS_SIM["3PL"], DS_SIM["3PL"]["Tc"], DS_SIM["3PL"]["T"])
print("--- OUTPUT of this step ---")
print(f"  torch test LL/event = {_r['test_ll']:.6f} | numpy = {_ll_np:.6f} | per-event mean = {_sc.mean():.6f} "
      f"| |diff| = {abs(_r['test_ll'] - _ll_np):.2e}  ({time.time() - t0:.1f}s)")
_tail = np.diff(cum_comp(_P, DS_SIM["3PL"], [DS_SIM["3PL"]["times"][DS_SIM["3PL"]["times"] <= DS_SIM["3PL"]["T"]].max(),
                                             DS_SIM["3PL"]["T"]]).sum(1))[0]
assert abs(_r["test_ll"] - _ll_np) < 1e-4, "torch / numpy likelihood mismatch"
assert abs((_sc.sum() - _tail) / len(_sc) - _ll_np) < 1e-4, "per-event decomposition mismatch"
print("  likelihood checks passed (torch == numpy; per-event scores + tail compensator == window LL)")

PAIRS = {tag: make_pairs(ds) for tag, ds in SUITE.items()}     # moved here from the old STEP 7

# ############################################################
# STEP 6: VALIDATION TUNING -> TRAINING (5 seeds) -> EXCITATION MATRIX AFTER TRAINING
# ############################################################
# ============================================================
# STEP 6: TUNE + FIT + ALPHA AFTER
# ============================================================
import pickle
FITS = {}

def fit_proposed_seeds(tag, ds, seeds=None):
    seeds = seeds or CFG["SEEDS"]
    f = CACHE / f"proposed_{tag}.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))
    out = []
    H = feat_from_pairs(ds, PAIRS[tag], CFG["BANK_DELAY"])
    for s in seeds:
        r = fit_named(ds, PROPOSED, seed=s, pairs=PAIRS[tag], H=H)
        P = export(r); P["hist"] = r["hist"]; P["seed"] = s
        out.append(P)
        print(f"  [{tag}] seed {s}: test LL/event={P['test_ll']:.4f}  val={P['val_ll']:.4f}  "
              f"epochs={P['best_epoch']}  branching={P['branching']:.3f}")
    pickle.dump(out, open(f, "wb"))
    return out

def select_dim(tag, ds):
    """Embedding dimension chosen on the VALIDATION window (Tv, Tc] only (seed 0); the test window is not used.
    The selected d is stored in ds["dim"] and used by every embedding model on this dataset."""
    f = CACHE / f"dim_{tag}.json"
    if f.exists():
        return json.load(open(f))["dim"]
    H = feat_from_pairs(ds, PAIRS[tag], CFG["BANK_DELAY"])
    val = {d: fit_named(ds, PROPOSED, seed=0, dim=d, pairs=PAIRS[tag], H=H)["val_ll"] for d in CFG["DIM_GRID"]}
    best = int(max(val, key=val.get))
    json.dump(dict(dim=best, val={str(k): v for k, v in val.items()}), open(f, "w"))
    print(f"  [{tag}] validation LL by dim: " + ", ".join(f"d={k}: {v:.4f}" for k, v in val.items()) + f" -> d={best}")
    return best

def tune(tag, ds):
    """Validation-only hyper-parameter selection (seed 0; test window never used):
    1) embedding dim d for the proposed model;
    2) proposed: residual penalty lam_pi x hypernetwork width x weight decay (full grid);
    3) every other Hawkes model: its own weight decay (so baselines are tuned with the same budget per knob).
    Stores ds["dim"] and ds["hp"][model] -> used automatically by fit_named."""
    ds["dim"] = select_dim(tag, ds)
    f = CACHE / f"hp_{tag}.json"
    if f.exists():
        ds["hp"] = json.load(open(f)); return ds["hp"]
    pairs = PAIRS.get(tag) if tag in PAIRS else make_pairs(ds)
    H = feat_from_pairs(ds, pairs, CFG["BANK_DELAY"])
    rows = []
    for lam in CFG["LAM_GRID"]:
        for hid in CFG["HID_GRID"]:
            for wd in CFG["WD_GRID"]:
                r = fit_named(ds, PROPOSED, seed=0, lam_pi=lam, hid=hid, wd=wd, pairs=pairs, H=H)
                rows.append(dict(model=PROPOSED, lam_pi=lam, hid=hid, wd=wd, val_ll=r["val_ll"]))
    g = pd.DataFrame(rows); b = g.loc[g.val_ll.idxmax()]
    hp = {PROPOSED: dict(lam_pi=float(b.lam_pi), hid=int(b.hid), wd=float(b.wd))}
    for name in MODEL_SPECS:
        if name == PROPOSED:
            continue
        base = dict(lam_pi=hp[PROPOSED]["lam_pi"], hid=hp[PROPOSED]["hid"]) if name.startswith("R3-D") else {}
        v = {}
        for wd in CFG["WD_GRID"]:
            v[wd] = fit_named(ds, name, seed=0, wd=wd, pairs=pairs, **base)["val_ll"]
            rows.append(dict(model=name, lam_pi=base.get("lam_pi", np.nan), hid=base.get("hid", np.nan), wd=wd, val_ll=v[wd]))
        hp[name] = dict(base, wd=float(max(v, key=v.get)))
    FD, TD = outdirs(tag)
    pd.DataFrame(rows).round(5).to_csv(TD / "table_hp_selection.csv", index=False)
    if len(CFG["LAM_GRID"]) > 1 and len(CFG["HID_GRID"]) > 1:
        pv = g[g.wd == b.wd].pivot(index="lam_pi", columns="hid", values="val_ll")
        fig, ax = plt.subplots(figsize=(6, 4.5))
        im = ax.imshow(pv.values, cmap="viridis", aspect="auto"); plt.colorbar(im, ax=ax, label="validation LL / event")
        ax.set_xticks(range(pv.shape[1])); ax.set_xticklabels(pv.columns); ax.set_xlabel("hypernetwork width")
        ax.set_yticks(range(pv.shape[0])); ax.set_yticklabels(pv.index); ax.set_ylabel("residual penalty lambda_pi")
        for a_ in range(pv.shape[0]):
            for c_ in range(pv.shape[1]):
                ax.text(c_, a_, f"{pv.values[a_, c_]:.3f}", ha="center", va="center", color="w", fontsize=8)
        ax.set_title(f"Fig. 08b | {tag}: residual-kernel hyper-parameters (wd={b.wd:g}, validation)")
        finish(fig, FD, "Fig08b_hp_grid")
    json.dump(hp, open(f, "w"), indent=1)
    print(f"  [{tag}] selected on validation: proposed {hp[PROPOSED]}; "
          + ", ".join(f"{k.split(' (')[0]} wd={v['wd']:g}" for k, v in hp.items() if k != PROPOSED))
    ds["hp"] = hp
    return hp

for tag, ds in SUITE.items():
    tune(tag, ds)
    FITS[tag] = fit_proposed_seeds(tag, ds)

def alpha_after(tag, ds, P):                    # Fig04 / Fig05 / Fig05b, moved unchanged from the old basic_figures
    FD, TD = outdirs(tag)
    labels, D = ds["labels"], ds["D"]
    A0 = A0_INIT[tag]                            # alpha at initialisation, computed in STEP 4
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(P["hist"], color=PALETTE[0]); ax.set_xlabel("epoch"); ax.set_ylabel("NLL / event (train)")
    ax.set_title(f"Fig. 04 | {tag}: training loss ({P['best_epoch']} epochs chosen on validation)")
    finish(fig, FD, "Fig04_loss_curve", show=True)
    # the diagonal (self-excitation) is ~10x the cross entries, so one shared colour scale hid every cross edge:
    # cross-node matrix now on its own scale (diagonal grey) + self vs cross bars, nodes boxed by event type
    # fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    # vmax = np.percentile(P["A"], 99)
    # for ax, M_, tt in [(axes[0], A0, "BEFORE training"), (axes[1], P["A"], "AFTER training")]:
    #     im = ax.imshow(M_, cmap="viridis", vmin=0, vmax=vmax)
    #     ax.set_xticks(range(D)); ax.set_xticklabels(labels, rotation=90, fontsize=5)
    #     ax.set_yticks(range(D)); ax.set_yticklabels(labels, fontsize=5); ax.set_title(tt)
    # fig.colorbar(im, ax=axes, label="alpha[i, j] (target i <- source j)")
    # fig.suptitle(f"Fig. 05 | {tag}: excitation matrix before vs after training", fontweight="bold")
    # finish(fig, FD, "Fig05_alpha_before_after", show=True)
    excitation_figure(ds, P["A"], f"Fig. 05 | {tag}: excitation matrix alpha before vs after training", FD,
                      "Fig05_alpha_before_after", M_before=A0, unit="alpha")
    excitation_figure(ds, P["Phi"], f"Fig. 05b | {tag}: fitted branching matrix Phi = alpha x mean mark factor "
                      f"(the contagion matrix)", FD, "Fig05b_excitation_matrix_Phi", unit="Phi")

for tag, ds in SUITE.items():
    alpha_after(tag, ds, FITS[tag][0])

# ---- helpers shared by all later cells + the paper-1 excitation-matrix figures (moved from the old STEP 19) ----
# ============================================================
from scipy.spatial.distance import cdist, pdist
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

N_PERM_SHAP = 100 if CFG["FAST"] else 300
N_PERM_SIL = 199 if CFG["FAST"] else 999
N_PERM_COJ = 200 if CFG["FAST"] else 1000
N_E1 = 3 if CFG["FAST"] else 5
if "P_MAIN" not in globals():
    P_MAIN = {tag: FITS[tag][0] for tag in SUITE}

# ---------------- fast numpy test-window evaluator (exact: checked against window_ll_np) ----------------
def ll_cache(tag, ds, P):
    pairs = PAIRS[tag]
    H0, H1 = feat_from_pairs(ds, pairs, _bank(P))
    te = np.where(ds["times"] > ds["Tc"])[0]
    G0, G1 = source_mass(ds, _bank(P), ds["Tc"], ds["T"])
    return dict(H0=H0[te], H1=H1[te], te=te, G0=G0, G1=G1, days_te=np.arange(ds["Tc"], ds["T"]))

def fast_ll(P, ds, c):
    mk = ds["marks"][c["te"]]
    bg = base_rate(P, ds, ds["days"][c["te"]])[np.arange(len(mk)), mk]
    AP = P["A"][:, :, None] * P["pi"]
    Hm = c["H0"] + P["eta"][None, :, None] * c["H1"]
    lam = bg + (AP[mk] * Hm).sum((1, 2))
    comp = base_rate(P, ds, c["days_te"]).sum() + (AP * (c["G0"] + P["eta"][:, None] * c["G1"])[None]).sum()
    return float((np.log(np.clip(lam, 1e-12, None)).sum() - comp) / len(mk))

def with_(P, **kw):
    Q = dict(P); Q.update(kw)
    Q["Phi"] = Q["A"] * (1 + Q["eta"])[None, :]
    return Q

# ---------------- common pieces ----------------
def ctx(tag, ds):
    P = P_MAIN[tag]; D = ds["D"]
    et = np.array(ds["etype"]); secs = list(dict.fromkeys(ds["etype"]))
    return dict(P=P, D=D, et=et, secs=secs, S=len(secs), scol=group_colors(ds["etype"]),
                sidx={s: np.where(et == s)[0] for s in secs}, off=~np.eye(D, dtype=bool),
                lab=np.array(ds["labels"]), nj=np.bincount(ds["marks"], minlength=D).astype(float))

def type_handles(C):
    return [Line2D([0], [0], marker="o", ls="", mfc=C["scol"][s], mec="black", ms=9, label=s) for s in C["secs"]]

def legend_side(ax, C):
    ax.legend(handles=type_handles(C), loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=9, title="event type")

def heat(Mx, xl, yl, title, FD, name, cbar, cmap="viridis", fmt="{:.2f}", symmetric=False, xlab="", ylab="",
         figsize=(8.6, 7.4), vmin=None, vmax=None):
    cm = matplotlib.colormaps[cmap].copy(); cm.set_bad("#eeeeee")
    fig, ax = plt.subplots(figsize=figsize)
    kw = dict(vmin=vmin, vmax=vmax)
    if symmetric:
        vm = float(np.nanmax(np.abs(Mx))) + 1e-12; kw = dict(vmin=-vm, vmax=vm)
    im = ax.imshow(np.ma.masked_invalid(Mx), cmap=cm, aspect="auto", **kw)
    ax.set_xticks(range(len(xl))); ax.set_xticklabels(xl, rotation=45, ha="right")
    ax.set_yticks(range(len(yl))); ax.set_yticklabels(yl)
    if Mx.size <= 400:
        for a in range(Mx.shape[0]):
            for b in range(Mx.shape[1]):
                if np.isfinite(Mx[a, b]):
                    stroke_text(ax, b, a, fmt.format(Mx[a, b]), fs=8.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label(cbar, fontweight="bold")
    ax.set_xlabel(xlab); ax.set_ylabel(ylab); ax.set_title(title)
    finish(fig, FD, name)

def type_block(M_ts, C, offdiag_only=True, agg="mean"):
    """[target, source] node matrix -> [source type a, target type b] block mean (or sum)."""
    out = np.full((C["S"], C["S"]), np.nan)
    for a, sa in enumerate(C["secs"]):
        for b, sb in enumerate(C["secs"]):
            r, c = C["sidx"][sb], C["sidx"][sa]
            blk = M_ts[np.ix_(r, c)]
            msk = (r[:, None] != c[None, :]) if offdiag_only else np.ones_like(blk, bool)
            if msk.any():
                out[a, b] = blk[msk].mean() if agg == "mean" else blk[msk].sum()
    return out

def bar_h(vals, names, colors, title, FD, name, xlabel, fmt="{:.3f}", err=None, symmetric=False, figsize=None):
    vals = np.asarray(vals, float)
    fig, ax = plt.subplots(figsize=figsize or (9, 0.38 * len(vals) + 1.8))
    y = np.arange(len(vals))
    ax.barh(y, vals, xerr=err, color=colors, edgecolor="black", lw=0.8, capsize=3)
    for k, v in enumerate(vals):
        ax.text(v, k, " " + fmt.format(v) + " ", va="center", ha="left" if v >= 0 else "right", fontsize=8.5)
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=9)
    ax.axvline(0, color="black", lw=1)
    lim = float(np.nanmax(np.abs(vals) + (np.asarray(err) if err is not None else 0))) * 1.35 + 1e-12
    ax.set_xlim(-lim if (symmetric or (vals < 0).any()) else 0, lim if (vals > 0).any() or symmetric else lim * 0.3)
    ax.set_xlabel(xlabel); ax.set_title(title)
    finish(fig, FD, name)

def mean_delay_bank(P):
    return 1.0 + P["bk"] / P["br"]                     # mean lag of each delayed Gamma component (days)

def entropy_pi(P):
    p = np.clip(P["pi"], 1e-12, 1)
    return -(p * np.log(p)).sum(2) / np.log(p.shape[2])

# =========================================================================================
# EXCITATION MATRIX (main ask: clear cross-node contagion matrix)
# =========================================================================================
def stage_exc(tag, ds, C):
    FD, TD = outdirs(tag)
    P = C["P"]; Phi = P["Phi"]
    Phis = np.mean([p["Phi"] for p in FITS[tag]], 0)
    excitation_figure(ds, Phis, f"Fig. EXC1 | {tag}: contagion (branching) matrix Phi, mean of {len(FITS[tag])} seeds",
                      FD, "EXC1_excitation_matrix")
    Bm = type_block(Phis, C, agg="mean")
    heat(Bm, C["secs"], C["secs"], f"Fig. EXC2 | {tag}: event type -> event type excitation (mean cross-node Phi)",
         FD, "EXC2_type_block_matrix", "mean Phi per node pair", cmap="magma_r", fmt="{:.4f}",
         xlab="target event type", ylab="source event type")
    pd.DataFrame(Bm, index=[f"from {s}" for s in C["secs"]], columns=[f"to {s}" for s in C["secs"]]).round(5).to_csv(
        TD / "table_EXC2_type_block.csv")
    sd = np.std([p["Phi"] for p in FITS[tag]], 0)
    cv = np.where(Phis > 0, sd / np.maximum(Phis, 1e-12), np.nan)
    excitation_figure(ds, cv, f"Fig. EXC3 | {tag}: seed stability of Phi (coefficient of variation over seeds)", FD,
                      "EXC3_excitation_matrix_seed_cv", unit="CV")
    if "Phi_true" in ds or "A_true" in ds:
        Mt = ds.get("Phi_true", ds.get("A_true"))
        excitation_figure(ds, Phis, f"Fig. EXC4 | {tag}: estimated (b) vs TRUE (a) branching matrix", FD,
                          "EXC4_true_vs_estimated", M_before=Mt, unit="Phi")
    o = np.argsort(-(Phis * C["off"]).ravel())[:20]
    pd.DataFrame([dict(source=C["lab"][f % C["D"]], target=C["lab"][f // C["D"]], Phi_mean=Phis.ravel()[f],
                       Phi_sd=sd.ravel()[f], delay_days=P["delay"].ravel()[f]) for f in o]).round(5).to_csv(
        TD / "table_EXC_top20_edges.csv", index=False)

for tag, ds in SUITE.items():
    stage_exc(tag, ds, ctx(tag, ds))
print("--- OUTPUT of this step --- Fig04, Fig05, Fig05b, EXC1-EXC4 saved for", list(SUITE))

# ############################################################
# STEP 7: BRANCHING RATIO (stability of the fitted contagion process)
# ############################################################
def branching(tag, ds, P):                      # moved unchanged from the old basic_figures
    FD, TD = outdirs(tag)
    # ---- branching ratio ----
    TE, rho = total_effect(P["Phi"])
    print(f"  [{tag}] branching ratio rho(Phi) = {rho:.3f} -> {'STABLE' if rho < 1 else 'UNSTABLE'}")
    pd.DataFrame([dict(dataset=tag, branching=rho, test_ll=P["test_ll"], val_ll=P["val_ll"],
                       best_epoch=P["best_epoch"], n_train=P["n_train"], n_test=P["n_test"])]
                 ).to_csv(TD / "branching_ratio.csv", index=False)
    return rho

for tag, ds in SUITE.items():
    branching(tag, ds, FITS[tag][0])
print("--- OUTPUT of this step --- branching_ratio.csv saved")

# ############################################################
# STEP 8: TOP CONTAGION LINKS (five strongest cross-node Phi)
# ############################################################
TOP5 = {}
def top_links(tag, ds, P):                      # moved unchanged from the old basic_figures (Fig06)
    FD, TD = outdirs(tag)
    labels, D = ds["labels"], ds["D"]
    # ---- Fig 06: top-5 links ----
    Phi = P["Phi"].copy(); np.fill_diagonal(Phi, 0)
    flat = np.argsort(Phi.ravel())[::-1][:5]
    rows = [(labels[f % D], labels[f // D], Phi.ravel()[f], P["delay"].ravel()[f]) for f in flat]
    top = pd.DataFrame(rows, columns=["source", "target", "Phi", "mean_delay_days"])
    top.to_csv(TD / "top5_links.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.barh([f"{a} -> {b}" for a, b, _, _ in rows][::-1], top["Phi"][::-1], color=PALETTE[1])
    ax.set_xlabel("branching weight Phi[target, source]")
    ax.set_title(f"Fig. 06 | {tag}: five strongest cross-node contagion links")
    finish(fig, FD, "Fig06_top5_links", show=True)
    return flat

for tag, ds in SUITE.items():
    TOP5[tag] = top_links(tag, ds, FITS[tag][0])
print("--- OUTPUT of this step --- top5_links.csv + Fig06 saved")

# ############################################################
# STEP 9: DELAY CURVES - kernel bank and the learned edge kernels of the top-5 links
# ############################################################
def kernel_curves(tag, ds, P, flat):            # moved unchanged from the old basic_figures (Fig07)
    FD, TD = outdirs(tag)
    labels, D = ds["labels"], ds["D"]
    # ---- Fig 07: kernel bank and learned edge kernels (delay curves) ----
    lag = np.linspace(0, 25, 400)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for m, (k, r) in enumerate(CFG["BANK_DELAY"]):
        axes[0].plot(lag + 1, gpdf_np(lag, k, r) / gcdf_np(CFG["KW"], k, r),
                     label=f"Gamma(k={k}, b={r}): mean lag {1 + k / r:.1f}d")
    axes[0].set_xlabel("lag after the source day (days)"); axes[0].set_ylabel("density")
    axes[0].set_title("bank components"); axes[0].legend(fontsize=8)
    for f in flat:
        i, j = f // D, f % D
        ker = sum(P["pi"][i, j, m] * gpdf_np(lag, k, r) / gcdf_np(CFG["KW"], k, r)
                  for m, (k, r) in enumerate(CFG["BANK_DELAY"]))
        axes[1].plot(lag + 1, ker, label=f"{labels[j]} -> {labels[i]} ({P['delay'][i, j]:.1f}d)")
    axes[1].set_xlabel("lag (days)"); axes[1].set_title("learned edge kernels (top-5 links)")
    axes[1].legend(fontsize=7)
    fig.suptitle(f"Fig. 07 | {tag}: delayed excitation kernels", fontweight="bold")
    finish(fig, FD, "Fig07_kernels", show=True)

for tag, ds in SUITE.items():
    kernel_curves(tag, ds, FITS[tag][0], TOP5[tag])
print("--- OUTPUT of this step --- Fig07 (delay curves) saved")
