"""Part 3 of 3 (STEPS 10-32): full results analysis, embedding geometry and network figures,
statistical tests, temporal placebo, edge significance and benchmark networks, low rank structure,
explainability and experiments E1-E5, interventional ground truth, 1PL/2PL/3PL regimes, carbon,
mechanism checks, summary, leakage audit and the zip of all results.

Needs the state built by analysis.py and run_ablation.py, so it runs run_ablation.py (and through
it analysis.py) first unless that has already been executed in the same Python session.
Run from the repository root:  python make_figures.py
"""
import os
_HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
if "CFG" not in globals() or "ABL_DONE" not in globals():
    exec(compile(open(os.path.join(_HERE, "run_ablation.py"), encoding="utf-8").read(), "run_ablation.py", "exec"), globals())


# ############################################################
# STEP 10: FULL RESULTS ANALYSIS
# ############################################################
# ============================================================
# STEP 10: FULL RESULTS ANALYSIS
# ============================================================
from sklearn.metrics import roc_auc_score
from sklearn.cluster import KMeans
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.linalg import orthogonal_procrustes
import re

def get_fit(tag, ds, name, seed=0, key=None, **kw):
    """fit + export a named Hawkes model, cached on disk (re-used by every later step)."""
    key = key or name
    f = CACHE / f"fit_{tag}_{re.sub('[^A-Za-z0-9]+', '_', key)}_s{seed}.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))
    if name == PROPOSED and key == name and tag in FITS and seed < len(FITS[tag]):
        return FITS[tag][seed]
    kw.setdefault("pairs", PAIRS.get(tag) if ds is SUITE.get(tag) else None)
    r = fit_poisson_cov(ds, seed) if name == "Poisson + covariates" else fit_named(ds, name, seed=seed, **kw)
    P = export(r); P["seed"] = seed
    pickle.dump(P, open(f, "wb"))
    return P


P_MAIN = {tag: FITS[tag][0] for tag in SUITE}

# ---------- 10.1 interpretation ----------
def stage_interp(tag, ds, P):
    FD, TD = outdirs(tag)
    TE, rho = total_effect(P["Phi"])
    TEo = TE.copy(); np.fill_diagonal(TEo, 0)
    out_s, in_s = TEo.sum(0), TEo.sum(1)
    freq = np.bincount(ds["marks"][ds["days"] < ds["Tc"]], minlength=ds["D"]) / ds["Tc"]
    df = pd.DataFrame(dict(node=ds["labels"], etype=ds["etype"], tier=ds["tier"], out_effect=out_s,
                           in_effect=in_s, net_transmission=out_s - in_s, events_per_day_train=freq,
                           self_branching=np.diag(P["Phi"])))
    df.sort_values("net_transmission", ascending=False).round(4).to_csv(TD / "table_net_transmission.csv", index=False)
    rs, pv = stats.spearmanr(freq, out_s - in_s)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    gc = group_colors(ds["group"])
    for g in dict.fromkeys(ds["group"]):
        m = np.array(ds["group"]) == g
        ax.scatter(freq[m], (out_s - in_s)[m], color=gc[g], label=g, s=35)
    for j in np.argsort(np.abs(out_s - in_s))[::-1][:6]:
        ax.annotate(ds["labels"][j], (freq[j], (out_s - in_s)[j]), fontsize=7)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("own event frequency (events/day, train)"); ax.set_ylabel("net transmission (out - in total effect)")
    ax.set_title(f"Fig. 12 | {tag}: net transmitters vs receivers (Spearman {rs:.2f}, p={pv:.3f})")
    ax.legend(fontsize=8); finish(fig, FD, "Fig12_net_transmission")
    return df

# ---------- 10.2 GOF (time rescaling) ----------
def rescaled_gaps(P, ds, a, b):
    """For every node: compensator increments between its consecutive test events -> Exp(1) under the model."""
    out = {}
    for j in range(ds["D"]):
        t = ds["times"][(ds["marks"] == j) & (ds["times"] > a) & (ds["times"] <= b)]
        if len(t) < 5:
            continue
        C = cum_comp(P, ds, np.concatenate([[a], t]))[:, j]
        out[j] = np.diff(C)
    return out

def stage_gof(tag, ds, models):
    FD, TD = outdirs(tag)
    rows, qq = [], {}
    for nm, P in models.items():
        g = rescaled_gaps(P, ds, ds["Tc"], ds["T"])
        allg = np.concatenate(list(g.values()))
        qq[nm] = allg
        for j, x in g.items():
            ks = stats.kstest(x, "expon")
            rows.append(dict(model=nm, node=ds["labels"][j], n=len(x), ks_stat=ks.statistic, p=ks.pvalue))
    df = pd.DataFrame(rows)
    df.round(4).to_csv(TD / "table_gof_ks_per_node.csv", index=False)
    summ = df.groupby("model").agg(nodes=("node", "count"), median_ks=("ks_stat", "median"),
                                   frac_pass_5pct=("p", lambda p: (p > 0.05).mean())).reset_index()
    pooled = {nm: stats.kstest(x, "expon").statistic for nm, x in qq.items()}
    summ["pooled_ks"] = summ.model.map(pooled)
    summ.round(4).to_csv(TD / "table_gof_ks.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 6))
    for i, (nm, x) in enumerate(qq.items()):
        xs = np.sort(x); th = stats.expon.ppf((np.arange(1, len(xs) + 1) - 0.5) / len(xs))
        ax.plot(th, xs, ".", ms=3, label=f"{nm} (KS {pooled[nm]:.3f})", color=PALETTE[i])
    mx = np.percentile(np.concatenate(list(qq.values())), 99)
    ax.plot([0, mx], [0, mx], "k--", lw=1); ax.set_xlim(0, mx); ax.set_ylim(0, mx)
    ax.set_xlabel("Exp(1) quantile"); ax.set_ylabel("rescaled inter-event time")
    ax.legend(fontsize=7); ax.set_title(f"Fig. 13 | {tag}: time-rescaling QQ (test window)")
    finish(fig, FD, "Fig13_gof_qq")
    print(f"  [{tag}] GOF:\n", summ.round(3).to_string(index=False))
    return summ

# ---------- 10.3 headline ----------
def paired_test(sa, sb, n_boot=2000, seed=0):
    d = sa - sb
    rng = np.random.default_rng(seed)
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    w = stats.wilcoxon(sa, sb, zero_method="zsplit") if np.any(d != 0) else None
    return d.mean(), np.percentile(bs, [2.5, 97.5]), (w.pvalue if w is not None else 1.0)

def stage_headline(tag, ds, rivals):
    FD, TD = outdirs(tag)
    runs = pd.read_csv(TD / "comparison_runs.csv")
    rows = []
    sP = per_event_scores(P_MAIN[tag], ds, ds["Tc"], ds["T"])
    for nm in rivals:
        Pr = get_fit(tag, ds, nm, 0)
        sR = per_event_scores(Pr, ds, ds["Tc"], ds["T"])
        dm, ci, p = paired_test(sP, sR)
        ps = runs[runs.model == PROPOSED].set_index("seed").test_ll
        rs = runs[runs.model == nm].set_index("seed").test_ll if nm in set(runs.model) else pd.Series(dtype=float)
        common = ps.index.intersection(rs.index)
        rows.append(dict(rival=nm, proposed_mean=ps.mean(), proposed_sd=ps.std(),
                         rival_mean=rs.mean() if len(rs) else np.nan, rival_sd=rs.std() if len(rs) else np.nan,
                         seeds_proposed_better=int((ps[common] > rs[common]).sum()) if len(common) else np.nan,
                         n_seeds=len(common), per_event_diff=dm, ci_lo=ci[0], ci_hi=ci[1], wilcoxon_p=p))
    df = pd.DataFrame(rows)
    df.round(4).to_csv(TD / "table_headline.csv", index=False)
    print(f"  [{tag}] headline (proposed - rival, per-event test LL, seed 0):\n",
          df[["rival", "per_event_diff", "ci_lo", "ci_hi", "wilcoxon_p", "seeds_proposed_better"]].round(4).to_string(index=False))
    return df

# ---------- 10.4 ladder ----------
LADDER = ["Poisson + covariates", "R1 single-exp (paper-1)", "R2 shared exp-mixture (paper-1)",
          "R3 edge-cond. exp (paper-1)", "R2-D shared delayed", PROPOSED]

def stage_ladder(tag, ds):
    FD, TD = outdirs(tag)
    runs = pd.read_csv(TD / "comparison_runs.csv")
    g = runs.groupby("model").test_ll.agg(["mean", "std"]).reindex(LADDER)
    g["gain_vs_previous"] = g["mean"].diff()
    g.round(4).to_csv(TD / "table_ladder.csv")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.errorbar(range(len(LADDER)), g["mean"], yerr=g["std"].fillna(0), marker="o", capsize=4, color=PALETTE[0])
    ax.set_xticks(range(len(LADDER)))
    ax.set_xticklabels([l.replace(" (paper-1)", "\n(paper-1)").replace("PROPOSED ", "PROPOSED\n") for l in LADDER], fontsize=7)
    ax.set_ylabel("held-out LL / event"); ax.set_title(f"Fig. 14 | {tag}: model ladder")
    finish(fig, FD, "Fig14_ladder")
    return g

# ---------- 10.5 early warning ----------
def day_expectations(P, ds, days):
    """Expected events per node on day d = Lambda(d+1) - Lambda(d); uses events on days < d only."""
    C = cum_comp(P, ds, np.concatenate([days, [days[-1] + 1]]).astype(float))
    return np.diff(C, axis=0)

def stage_early_warning(tag, ds, models):
    FD, TD = outdirs(tag)
    days = np.arange(ds["Tc"], ds["T"])
    Y = np.zeros((len(days), ds["D"]))
    te = ds["days"] >= ds["Tc"]
    Y[ds["days"][te] - ds["Tc"], ds["marks"][te]] = 1
    rows = []
    for nm, P in models.items():
        E = day_expectations(P, ds, days)
        prob = 1 - np.exp(-E)
        for et in dict.fromkeys(ds["etype"]):
            cols = [j for j in range(ds["D"]) if ds["etype"][j] == et]
            y, s = Y[:, cols].ravel(), prob[:, cols].ravel()
            if 0 < y.sum() < len(y):
                rows.append(dict(model=nm, event_type=et, auroc=roc_auc_score(y, s), positives=int(y.sum()),
                                 brier=np.mean((s - y) ** 2)))
            # within-node AUROC (removes the node-frequency effect)
            aucs = [roc_auc_score(Y[:, j], prob[:, j]) for j in cols if 0 < Y[:, j].sum() < len(days)]
            if aucs:
                rows[-1]["within_node_auroc"] = np.mean(aucs)
    df = pd.DataFrame(rows)
    df.round(4).to_csv(TD / "table_early_warning.csv", index=False)
    piv = df.pivot(index="event_type", columns="model", values="within_node_auroc")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    piv.plot.bar(ax=ax, color=PALETTE[:piv.shape[1]], rot=0)
    ax.axhline(0.5, color="k", lw=0.7, ls="--"); ax.set_ylabel("within-node AUROC (test days)")
    ax.set_title(f"Fig. 15 | {tag}: next-day early warning by event type"); ax.legend(fontsize=7)
    finish(fig, FD, "Fig15_early_warning")
    print(f"  [{tag}] early warning (within-node AUROC):\n", piv.round(3).to_string())
    return df

# ---------- 10.6 robustness ----------
def top_edges(Phi, n=10):
    Q = Phi.copy(); np.fill_diagonal(Q, 0)
    return set(np.argsort(Q.ravel())[::-1][:n])

def stage_robustness(tag, ds):
    FD, TD = outdirs(tag)
    f = TD / "table_robustness.csv"
    base = P_MAIN[tag]; E0 = top_edges(base["Phi"])
    Q0 = base["Phi"].copy(); np.fill_diagonal(Q0, 0)
    rows = []
    for kind, grid in [("k", CFG["K_GRID"]), ("w", CFG["W_GRID"])]:
        for v in grid:
            if (kind == "k" and v == CFG["K_THR"]) or (kind == "w" and v == CFG["W_ROLL"]):
                P, dv = base, ds
            else:
                dv = ds_variant(tag, **{kind: v})
                P = get_fit(tag, dv, PROPOSED, 0, key=f"robust_{kind}{v}", pairs=make_pairs(dv))
            if dv["D"] != ds["D"]:
                continue
            Q = P["Phi"].copy(); np.fill_diagonal(Q, 0)
            rows.append(dict(param=kind, value=v, n_events=len(dv["times"]), test_ll=P["test_ll"],
                             branching=P["branching"], top10_jaccard=len(E0 & top_edges(P["Phi"])) / len(E0 | top_edges(P["Phi"])),
                             spearman_offdiag=stats.spearmanr(Q0.ravel(), Q.ravel())[0]))
    df = pd.DataFrame(rows); df.round(4).to_csv(f, index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, kind in zip(axes, ["k", "w"]):
        s = df[df.param == kind]
        ax.plot(s.value, s.spearman_offdiag, "o-", label="Spearman of Phi vs canonical", color=PALETTE[0])
        ax.plot(s.value, s.top10_jaccard, "s-", label="top-10 edge Jaccard", color=PALETTE[1])
        ax.set_xlabel({"k": "event threshold k", "w": "rolling window w (days)"}[kind]); ax.set_ylim(0, 1.05); ax.legend(fontsize=8)
    fig.suptitle(f"Fig. 16 | {tag}: robustness of the contagion network", fontweight="bold")
    finish(fig, FD, "Fig16_robustness")
    return df

# ---------- 10.7 embedding geometry ----------
STAGE10 = {}
for tag, ds in SUITE.items():
    t0 = time.time()
    models = {"PROPOSED": P_MAIN[tag],
              "R3 exp (paper-1)": get_fit(tag, ds, "R3 edge-cond. exp (paper-1)", 0),
              "Poisson + cov": get_fit(tag, ds, "Poisson + covariates", 0)}
    STAGE10[tag] = dict(
        interp=stage_interp(tag, ds, P_MAIN[tag]),
        gof=stage_gof(tag, ds, models),
        headline=stage_headline(tag, ds, ["R3 edge-cond. exp (paper-1)", "R2-D shared delayed",
                                          "Dense Hawkes (exp)", "Poisson + covariates"]),
        ladder=stage_ladder(tag, ds),
        ew=stage_early_warning(tag, ds, models),
        robust=stage_robustness(tag, ds),
    )
    print(f"  [{tag}] STEP 10 done in {time.time() - t0:.0f}s")
print("--- OUTPUT of this step --- Step-10 stage tables + Fig12-Fig16 saved")

# ############################################################
# STEP 14: EMBEDDING GEOMETRY + DECLUTTERED NETWORK
# ############################################################
def gauge_fix(P):
    """alpha depends only on tgt @ src.T, so embeddings are identified up to an invertible map.
    Gauge fix: SVD of the low-rank logit matrix L = tgt src^T = U S V^T; tgt* = U sqrt(S), src* = V sqrt(S)."""
    L = P["tgt"] @ P["src"].T
    U, S, Vt = np.linalg.svd(L)
    d = P["tgt"].shape[1]
    return U[:, :d] * np.sqrt(S[:d]), Vt[:d].T * np.sqrt(S[:d]), S

def knn_purity(X, lab, k=3):
    Dm = ((X[:, None] - X[None]) ** 2).sum(-1); np.fill_diagonal(Dm, np.inf)
    nn = np.argsort(Dm, 1)[:, :k]
    lab = np.asarray(lab)
    return (lab[nn] == lab[:, None]).mean()

def stage_geometry(tag, ds):
    FD, TD = outdirs(tag)
    rng = np.random.default_rng(0)
    rows = []
    Xs = []
    for P in FITS[tag]:
        T_, S_, _ = gauge_fix(P)
        Xs.append(np.hstack([S_, T_]))
    X = Xs[0]
    for lname, lab in [("event type", ds["etype"]), ("tier/actor", ds["tier"]), ("category", ds["cat"])]:
        k = len(set(lab))
        if k < 2:
            continue
        cl = KMeans(k, n_init=10, random_state=0).fit_predict(X)
        obs = knn_purity(X, lab)
        perm = np.array([knn_purity(X, rng.permutation(lab)) for _ in range(CFG["N_PERM"] // 5)])
        rows.append(dict(label=lname, n_groups=k, ARI=adjusted_rand_score(lab, cl),
                         NMI=normalized_mutual_info_score(lab, cl), knn_purity=obs,
                         perm_mean=perm.mean(), perm_p=(1 + (perm >= obs).sum()) / (1 + len(perm))))
    geo = pd.DataFrame(rows)
    stab = []
    for a in range(len(Xs)):
        for b in range(a + 1, len(Xs)):
            R, _ = orthogonal_procrustes(Xs[b], Xs[a])
            err = np.linalg.norm(Xs[b] @ R - Xs[a]) / np.linalg.norm(Xs[a])
            Qa, Qb = FITS[tag][a]["Phi"].copy(), FITS[tag][b]["Phi"].copy()
            np.fill_diagonal(Qa, 0); np.fill_diagonal(Qb, 0)
            stab.append(dict(seed_a=a, seed_b=b, procrustes_rel_err=err,
                             phi_spearman=stats.spearmanr(Qa.ravel(), Qb.ravel())[0]))
    stab = pd.DataFrame(stab)
    Q = P_MAIN[tag]["Phi"].copy(); np.fill_diagonal(Q, 0)
    asym = np.linalg.norm(Q - Q.T) / np.linalg.norm(Q + Q.T)
    geo["asymmetry_index"] = asym
    geo["seed_phi_spearman_mean"] = stab.phi_spearman.mean()
    geo["procrustes_err_mean"] = stab.procrustes_rel_err.mean()
    geo.round(4).to_csv(TD / "table_embedding_geometry.csv", index=False)
    stab.round(4).to_csv(TD / "table_seed_stability.csv", index=False)
    print(f"  [{tag}] geometry:\n", geo.round(3).to_string(index=False))
    # Fig 17: t-SNE
    gc = group_colors(ds["group"])
    Y2 = TSNE(2, perplexity=min(10, ds["D"] - 2), random_state=0, init="pca").fit_transform(X)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    for g in dict.fromkeys(ds["group"]):
        m = np.array(ds["group"]) == g
        ax.scatter(Y2[m, 0], Y2[m, 1], color=gc[g], label=g, s=40)
    for j in range(ds["D"]):
        ax.annotate(ds["labels"][j], Y2[j], fontsize=6)
    ax.legend(fontsize=8); ax.set_title(f"Fig. 17 | {tag}: t-SNE of gauge-fixed [source | target] embeddings")
    finish(fig, FD, "Fig17_tsne")
    # Fig 18: dendrogram on total-effect profiles
    TE, _ = total_effect(P_MAIN[tag]["Phi"])
    prof = np.hstack([TE, TE.T])
    fig, ax = plt.subplots(figsize=(12, 5))
    dendrogram(linkage(prof, "ward"), labels=ds["labels"], leaf_rotation=90, leaf_font_size=7, ax=ax)
    ax.set_title(f"Fig. 18 | {tag}: hierarchical clustering of contagion profiles (in + out total effect)")
    finish(fig, FD, "Fig18_dendrogram")
    # Fig 19: decluttered network. The old version kept every node, so the isolated ones pushed the layout apart
    # and squeezed the connected core into one blob. Paper-1 recipe: top 3% edges, isolates dropped,
    # node size = net transmission; nodes grouped by event type, edge colour = expected delay.
    # thr = np.percentile(Q[Q > 0], 95)
    # G = nx.DiGraph()
    # G.add_nodes_from(range(ds["D"]))
    # for i, j in zip(*np.where(Q >= thr)):
    #     G.add_edge(j, i, weight=Q[i, j])
    # pos = nx.kamada_kawai_layout(G.to_undirected()) if G.number_of_edges() else nx.circular_layout(G)
    # fig, ax = plt.subplots(figsize=(10, 8))
    # nx.draw_networkx_nodes(G, pos, node_color=[gc[ds["group"][n]] for n in G.nodes], node_size=260, ax=ax)
    # nx.draw_networkx_labels(G, pos, {n: ds["labels"][n] for n in G.nodes}, font_size=6, ax=ax)
    # w = np.array([G[u][v]["weight"] for u, v in G.edges]) if G.number_of_edges() else np.array([1.0])
    # nx.draw_networkx_edges(G, pos, width=1 + 4 * w / w.max(), arrowsize=12, alpha=0.7, ax=ax,
    #                        connectionstyle="arc3,rad=0.1")
    # ax.axis("off"); ax.set_title(f"Fig. 19 | {tag}: decluttered contagion network (top 5% of Phi)")
    # finish(fig, FD, "Fig19_network_decluttered")
    TEo, _ = total_effect(P_MAIN[tag]["Phi"]); np.fill_diagonal(TEo, 0)
    draw_contagion_graph(ds, Q, f"Fig. 19 | {tag}: decluttered directed contagion network (top 3% of cross-node Phi)",
                         FD, "Fig19_network_decluttered", top_frac=0.03, size_vals=TEo.sum(0) - TEo.sum(1),
                         edge_cvals=P_MAIN[tag]["delay"], edge_cname="expected delay (days)")
    return geo

for tag, ds in SUITE.items():
    STAGE10[tag]["geo"] = stage_geometry(tag, ds)
print("--- OUTPUT of this step --- Fig17-Fig19 + geometry tables saved")

# ############################################################
# STEPS 15-16: STATISTICAL TESTS (paper-1 stats cell: LRT, BIC, DM, permutation, synthetic recovery)
# ############################################################
# ============================================================
# STEPS 15-16: STATISTICS
# ============================================================
N_PERM_FIT = CFG["N_PERM_FIT"]      # refits for P1 (99 -> p-value resolution 0.01)
N_PLACEBO_EVAL = CFG["N_PLACEBO"]   # placebo draws for P2 (cheap: no refitting)

# ---------- synthetic Hawkes simulator with the proposed delayed kernel ----------
def simulate_hawkes(P, ds, seed=0, mark_size=1.0, max_gen=20):
    """Cluster (branching) simulation; parent on day l triggers children on day l + 1 + Gamma lag.
    The baseline (calendar covariates + trailing-rate feature of the real data) is treated as exogenous,
    so the synthetic data carry the same R (R_fixed): the truth is exactly representable by the model."""
    rng = np.random.default_rng(seed)
    T, Z = ds["T"], ds["Z"]
    D = P["A"].shape[0]
    mu = base_rate(P, ds, np.arange(T))
    Phi = P["A"] * (1 + P["eta"] * mark_size)[None, :]
    days, marks = [], []
    gen = [(d, i) for d in range(T) for i in range(D) for _ in range(rng.poisson(mu[d, i]))]
    for _ in range(max_gen):
        days += [g[0] for g in gen]; marks += [g[1] for g in gen]
        new = []
        for (d, j) in gen:
            nk = rng.poisson(Phi[:, j])
            for i in np.where(nk > 0)[0]:
                p = P["pi"][i, j] / P["pi"][i, j].sum()
                for c in rng.choice(len(p), size=nk[i], p=p):
                    lag = rng.gamma(P["bk"][c], 1.0 / P["br"][c])
                    if lag < CFG["KW"]:
                        dd = int(d + 1 + lag)
                        if dd < T:
                            new.append((dd, i))
        if not new:
            break
        gen = new
    days, marks = np.array(days, int), np.array(marks, int)
    t = days + rng.uniform(0.02, 0.98, len(days)); o = np.argsort(t)
    Tc = int(round(CFG["SPLIT"] * T))
    return dict(name="SYNTH", times=t[o], days=days[o], marks=marks[o], sizes=np.full(len(o), mark_size),
                D=D, T=T, Tc=Tc, Z=Z, labels=[f"n{j}" for j in range(D)], group=["n"] * D,
                R_fixed=rate_feat(ds), dim=ds.get("dim"), hp=ds.get("hp", {}))

def stage_S2(tag, ds, P_true):
    FD, TD = outdirs(tag)
    rows, ex = [], None
    Qt = P_true["Phi"].copy(); np.fill_diagonal(Qt, 0)
    top = Qt.ravel() >= np.percentile(Qt[Qt > 0], 90)
    for rep in range(CFG["SIM_REPS_FIT"]):
        syn = simulate_hawkes(P_true, ds, seed=1000 + rep)
        res = {}
        for nm in [PROPOSED, "R3 edge-cond. exp (paper-1)", "R2-D shared delayed"]:
            Pf = export(fit_named(syn, nm, seed=0))
            Q = Pf["Phi"].copy(); np.fill_diagonal(Q, 0)
            res[nm] = Pf
            rows.append(dict(rep=rep, model=nm, n_events=len(syn["times"]),
                             phi_spearman=stats.spearmanr(Qt.ravel(), Q.ravel())[0],
                             top10pct_auc=roc_auc_score(top, Q.ravel()),
                             branching_true=P_true["branching"], branching_hat=Pf["branching"],
                             delay_mae_top=np.abs(Pf["delay"].ravel()[top] - P_true["delay"].ravel()[top]).mean(),
                             test_ll=Pf["test_ll"]))
        if ex is None:
            ex = res
    df = pd.DataFrame(rows)
    agg = df.groupby("model").mean(numeric_only=True).drop(columns="rep").round(4)
    agg.to_csv(TD / "table_S2_recovery.csv")
    print(f"  [{tag}] S2 recovery:\n", agg[["phi_spearman", "top10pct_auc", "delay_mae_top", "branching_hat"]].to_string())
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    Qh = ex[PROPOSED]["Phi"].copy(); np.fill_diagonal(Qh, 0)
    axes[0].scatter(Qt.ravel(), Qh.ravel(), s=6, alpha=0.6, color=PALETTE[0])
    mx = max(Qt.max(), Qh.max()); axes[0].plot([0, mx], [0, mx], "k--", lw=1)
    axes[0].set_xlabel("true Phi[i, j]"); axes[0].set_ylabel("estimated Phi[i, j] (proposed)")
    axes[1].scatter(P_true["delay"].ravel()[top], ex[PROPOSED]["delay"].ravel()[top], s=14, color=PALETTE[1])
    axes[1].plot([2, 13], [2, 13], "k--", lw=1)
    axes[1].set_xlabel("true mean delay (days), top-10% edges"); axes[1].set_ylabel("estimated mean delay")
    fig.suptitle(f"Fig. 20 | {tag}: synthetic recovery (truth = fitted proposed model)", fontweight="bold")
    finish(fig, FD, "Fig20_synthetic_recovery")
    return agg

def stage_S3(tag):
    FD, TD = outdirs(tag)
    c = pd.read_csv(TD / "comparison_table.csv")
    c = c[c.family != "neural TPP"][["model", "family", "k_params", "aic", "bic", "test_ll_mean"]]
    c["delta_bic"] = c.bic - c.bic.min()
    c.sort_values("bic").round(2).to_csv(TD / "table_S3_bic.csv", index=False)
    return c

def daily_score(ds, s):
    idx = np.where((ds["times"] > ds["Tc"]) & (ds["times"] <= ds["T"]))[0]
    return pd.Series(s).groupby(ds["days"][idx]).sum().reindex(np.arange(ds["Tc"], ds["T"]), fill_value=0.0).values

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[o]).clip(max=1)
    out = np.empty(m); out[o] = adj
    return out

def dm_test(d, lag=None):
    """Diebold-Mariano with Newey-West HAC variance; d = daily loss differential."""
    n = len(d); lag = lag or int(np.floor(n ** (1 / 3)))
    dc = d - d.mean()
    v = dc @ dc / n
    for L in range(1, lag + 1):
        v += 2 * (1 - L / (lag + 1)) * (dc[L:] @ dc[:-L]) / n
    stat = d.mean() / np.sqrt(v / n)
    return stat, 2 * (1 - stats.norm.cdf(abs(stat)))

def stage_S4(tag, ds):
    FD, TD = outdirs(tag)
    sP = daily_score(ds, per_event_scores(P_MAIN[tag], ds, ds["Tc"], ds["T"]))
    rows = []
    for nm in ["R1 single-exp (paper-1)", "R2 shared exp-mixture (paper-1)", "R3 edge-cond. exp (paper-1)",
               "R2-D shared delayed", "Dense Hawkes (exp)", "Diagonal Hawkes (exp)", "Poisson + covariates"]:
        Pr = get_fit(tag, ds, nm, 0)
        # note: per-event scores include the compensator between events, so daily sums are full daily LL
        sR = daily_score(ds, per_event_scores(Pr, ds, ds["Tc"], ds["T"]))
        st, p = dm_test(sP - sR)
        rows.append(dict(rival=nm, mean_daily_gain=(sP - sR).mean(), DM_stat=st, p_value=p))
    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df.p_value.values)
    df.round(4).to_csv(TD / "table_S4_dm.csv", index=False)
    print(f"  [{tag}] S4 Diebold-Mariano:\n", df.round(4).to_string(index=False))
    return df

def stage_S5(tag, ds):
    FD, TD = outdirs(tag)
    pairs_ = [(PROPOSED, "Poisson + covariates", "any excitation"),
              (PROPOSED, "R2-D shared delayed", "edge-conditioned kernel"),
              ("R3 edge-cond. exp (paper-1)", "R2 shared exp-mixture (paper-1)", "edge-conditioned kernel (exp bank)"),
              ("R2 shared exp-mixture (paper-1)", "R1 single-exp (paper-1)", "kernel mixture")]
    rows = []
    for full, red, what in pairs_:
        Pf, Pr = get_fit(tag, ds, full, 0), get_fit(tag, ds, red, 0)
        lr = 2 * (Pf["train_ll"] - Pr["train_ll"]); dfree = max(Pf["k_params"] - Pr["k_params"], 1)
        rows.append(dict(full=full, reduced=red, tests=what, LR=lr, df=dfree, p_chi2=1 - stats.chi2.cdf(max(lr, 0), dfree),
                         val_full=Pf["val_ll"], val_reduced=Pr["val_ll"]))
    df = pd.DataFrame(rows); df.round(4).to_csv(TD / "table_S5_lrt.csv", index=False)
    return df

def stage_S6(tag, ds):
    FD, TD = outdirs(tag)
    P = P_MAIN[tag]
    Q = P["Phi"].copy(); np.fill_diagonal(Q, 0)
    sel = Q.ravel() >= np.percentile(Q[Q > 0], 75)
    x = P["delay"].ravel()[sel].reshape(-1, 1)
    g1 = GaussianMixture(1, random_state=0).fit(x); g2 = GaussianMixture(2, random_state=0).fit(x)
    row = dict(n_edges=len(x), bic_1=g1.bic(x), bic_2=g2.bic(x), prefers=("2 modes" if g2.bic(x) < g1.bic(x) else "1 mode"),
               means_2=";".join(f"{m:.2f}" for m in np.sort(g2.means_.ravel())))
    pd.DataFrame([row]).round(3).to_csv(TD / "table_S6_delay_modes.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(x.ravel(), bins=25, color=PALETTE[0], alpha=0.8)
    ax.set_xlabel("expected contagion delay of edge (days)"); ax.set_ylabel("edges (top 25% by Phi)")
    ax.set_title(f"Fig. 21 | {tag}: edge-delay distribution ({row['prefers']} by BIC)")
    finish(fig, FD, "Fig21_delay_distribution")
    return row

def circ_shift_train(ds, rng):
    d2 = dict(ds)
    tr = ds["days"] < ds["Tc"]
    t = ds["times"].copy()
    for j in range(ds["D"]):
        m = tr & (ds["marks"] == j)
        t[m] = (t[m] + rng.uniform(0, ds["Tc"])) % ds["Tc"]
    o = np.argsort(t, kind="mergesort")
    for k_ in ["marks", "sizes"]:
        d2[k_] = ds[k_][o]
    d2["times"] = t[o]; d2["days"] = np.floor(t[o]).astype(int)
    return d2

def stage_perm(tag, ds):
    FD, TD = outdirs(tag)
    f = TD / "table_perm.csv"
    if not f.exists():
        rng = np.random.default_rng(7)
        pois = get_fit(tag, ds, "Poisson + covariates", 0)["val_ll"]
        obs = P_MAIN[tag]["val_ll"] - pois
        null = []
        for b in range(N_PERM_FIT):
            dp = circ_shift_train(ds, rng)
            rp = fit_named(dp, PROPOSED, seed=0)
            null.append(rp["val_ll"] - fit_poisson_cov(dp)["val_ll"])
        pd.DataFrame(dict(stat=["observed"] + ["permuted"] * len(null), val_gain=[obs] + null)).to_csv(f, index=False)
    d = pd.read_csv(f)
    obs = d.val_gain[d.stat == "observed"].iloc[0]; null = d.val_gain[d.stat == "permuted"].values
    p = (1 + (null >= obs).sum()) / (1 + len(null))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(null, bins=12, color="grey", alpha=0.8, label="circular-shift null")
    ax.axvline(obs, color=PALETTE[1], lw=2, label=f"observed (p={p:.3f})")
    ax.set_xlabel("validation LL gain over Poisson+cov (per event)"); ax.legend()
    ax.set_title(f"Fig. 22 | {tag}: cross-excitation permutation test")
    finish(fig, FD, "Fig22_permutation")
    print(f"  [{tag}] P1 permutation: observed gain {obs:.4f}, null mean {null.mean():.4f}, p={p:.3f}")
    return p

def stage_stats_figs(tag, ds, C):               # S03-S05 part of the old STEP 19 stage, unchanged lines
    FD, TD = outdirs(tag)
    b = pd.read_csv(TD / "table_S3_bic.csv").sort_values("bic", ascending=False).reset_index(drop=True)
    cols = [PALETTE[1] if m == PROPOSED else (PALETTE[3] if "Poisson" in m else PALETTE[0]) for m in b.model]
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(b) + 1.8))
    ax.barh(b.model, b.bic, color=cols, edgecolor="black", lw=0.8)
    for k, v in enumerate(b.bic):
        ax.text(v, k, f" {v:.1f}", va="center", fontsize=9)
    lo, hi = b.bic.min(), b.bic.max()
    ax.set_xlim(lo - 0.1 * (hi - lo), hi + 0.15 * (hi - lo))
    ax.set_xlabel("BIC on the training window (lower is better)")
    ax.set_title(f"Fig. S3 | {tag}: BIC by model (red = proposed)"); finish(fig, FD, "S03_bic_by_model")
    d = pd.read_csv(TD / "table_S4_dm.csv")
    fig, ax = plt.subplots(figsize=(max(9, 1.3 * len(d)), 5.6))
    cols = [PALETTE[2] if (m > 0 and p < 0.05) else (PALETTE[3] if m > 0 else PALETTE[1])
            for m, p in zip(d.mean_daily_gain, d.p_holm)]
    ax.bar(range(len(d)), d.mean_daily_gain, color=cols, edgecolor="black", width=0.6)
    for k, (m, s, p) in enumerate(zip(d.mean_daily_gain, d.DM_stat, d.p_holm)):
        ax.text(k, m, f"{m:+.3f}\nDM={s:.2f}\np_Holm={p:.2g}", ha="center", va="bottom" if m >= 0 else "top", fontsize=8)
    ax.axhline(0, color="black", lw=1.2)
    ax.set_xticks(range(len(d))); ax.set_xticklabels([f"vs\n{r}" for r in d.rival], fontsize=7.5, rotation=30, ha="right")
    ym = float(np.abs(d.mean_daily_gain).max())
    ax.set_ylim(min(-0.3 * ym, d.mean_daily_gain.min() * 1.5), 1.6 * ym)
    ax.set_ylabel("mean daily test log-score gain of PROPOSED")
    ax.set_title(f"Fig. S4 | {tag}: Diebold-Mariano (HAC) test, proposed vs each rival\n"
                 "green = significant gain after Holm, orange = gain not significant, red = rival better")
    finish(fig, FD, "S04_diebold_mariano")
    l = pd.read_csv(TD / "table_S5_lrt.csv")
    fig, ax = plt.subplots(figsize=(9, 5.4))
    ax.bar(range(len(l)), l.LR, color=[PALETTE[1] if f == PROPOSED else PALETTE[0] for f in l.full], edgecolor="black", width=0.55)
    for k, (s, df_, p) in enumerate(zip(l.LR, l.df, l.p_chi2)):
        ax.text(k, s, f"{s:.1f}\ndf={int(df_)}\np={p:.2g}", ha="center", va="bottom" if s >= 0 else "top", fontsize=9)
    ax.axhline(0, color="black", lw=1)
    ax.set_xticks(range(len(l))); ax.set_xticklabels([f"{t}\n({r} -> {f.split(' (')[0][:22]})" for t, r, f in
                                                      zip(l.tests, l.reduced, l.full)], fontsize=7.5)
    ax.set_ylabel("LR = 2 (LL_full - LL_reduced), training window")
    ax.set_title(f"Fig. S5 | {tag}: likelihood-ratio tests along the nested chain\n"
                 "(negative LR: early-stopped / penalised full model has lower training LL - no evidence for the extra block)")
    finish(fig, FD, "S05_likelihood_ratio")

STATS = {}
for tag, ds in SUITE.items():
    t0 = time.time()
    STATS[tag] = dict(S2=stage_S2(tag, ds, P_MAIN[tag]), S3=stage_S3(tag), S4=stage_S4(tag, ds),
                      S5=stage_S5(tag, ds), S6=stage_S6(tag, ds), P1=stage_perm(tag, ds))
    stage_stats_figs(tag, ds, ctx(tag, ds))
    print(f"  [{tag}] STEPS 15-16 done in {time.time() - t0:.0f}s")
print("--- OUTPUT of this step --- statistical tests S2-S6, permutation, S03-S05 saved")

# ############################################################
# STEP 17: TEMPORAL PLACEBO
# ############################################################
def placebo_ll(P, ds, rng):
    """Shift every SOURCE event by a random circular offset; target events and baseline unchanged."""
    d2 = dict(ds)
    sh = (ds["times"] + rng.uniform(20, ds["T"] - 20)) % ds["T"]
    lam_bg = base_rate(P, ds, ds["days"])[np.arange(len(ds["marks"])), ds["marks"]]
    # excitation from shifted sources evaluated at the real target times
    q = ds["times"]
    D = ds["D"]; o = np.floor(sh) + 1.0
    w_l = 1 + P["eta"][ds["marks"]] * ds["sizes"]
    AP = P["A"][:, :, None] * P["pi"]
    te = (q > ds["Tc"])
    qt, mt = q[te], ds["marks"][te]
    trig = np.zeros(te.sum())
    comp = 0.0
    for m, (k, r) in enumerate(_bank(P)):
        FW = gcdf_np(CFG["KW"], k, r)
        tau = qt[:, None] - o[None, :]
        ph = np.where((tau >= 0) & (tau < CFG["KW"]), gpdf_np(np.clip(tau, 0, None), k, r) / FW, 0) * w_l[None, :]
        trig += (AP[mt][:, ds["marks"], m] * ph).sum(1)
        mass = (gcdf_np(np.clip(ds["T"] - o, 0, CFG["KW"]), k, r) - gcdf_np(np.clip(ds["Tc"] - o, 0, CFG["KW"]), k, r)) / FW * w_l
        comp += (AP[:, ds["marks"], m].sum(0) * mass).sum()
    base_c = base_rate(P, ds, np.arange(ds["Tc"], ds["T"])).sum()
    return (np.log(lam_bg[te] + trig).sum() - comp - base_c) / te.sum()

def stage_placebo(tag, ds):
    FD, TD = outdirs(tag)
    P = P_MAIN[tag]
    rng = np.random.default_rng(11)
    real = window_ll_np(P, ds, ds["Tc"], ds["T"])
    null = np.array([placebo_ll(P, ds, rng) for _ in range(N_PLACEBO_EVAL)])
    p = (1 + (null >= real).sum()) / (1 + len(null))
    pd.DataFrame([dict(real_test_ll=real, placebo_mean=null.mean(), placebo_sd=null.std(), p=p)]).round(5).to_csv(
        TD / "table_placebo.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(null, bins=30, color="grey", alpha=0.8, label="placebo (sources time-shifted)")
    ax.axvline(real, color=PALETTE[1], lw=2, label=f"real timing (p={p:.3f})")
    ax.set_xlabel("test LL / event"); ax.legend(); ax.set_title(f"Fig. 23 | {tag}: temporal placebo")
    finish(fig, FD, "Fig23_temporal_placebo")
    print(f"  [{tag}] P2 placebo: real {real:.4f} vs placebo {null.mean():.4f}±{null.std():.4f}, p={p:.3f}")
    return p

def stage_cojump(tag, ds, C):                   # Fig23/Fig24 part of the old STEP 19 stage, unchanged lines
    FD, TD = outdirs(tag)
    # Fig23 / Fig24: co-jump temporal placebo (paper-1 recipe; train window only)
    Cn = daily_counts(ds, ds["Tc"]); D = ds["D"]; Tc = ds["Tc"]
    def coj(Cm):
        R = np.nan_to_num(np.corrcoef(Cm.T)); np.fill_diagonal(R, 0); R = np.clip(R, 0, None)
        return float(np.abs(np.linalg.eigvals(R)).max()), float(R.sum())
    obs_r, obs_m = coj(Cn)
    rng = np.random.default_rng(1)
    nr, nm = np.empty(N_PERM_COJ), np.empty(N_PERM_COJ)
    for k in range(N_PERM_COJ):
        Cs = np.zeros_like(Cn)
        for j in range(D):
            n_j = int(Cn[:, j].sum())
            if n_j:
                dd = rng.choice(Tc, size=n_j, replace=n_j > Tc)
                np.add.at(Cs[:, j], dd, 1.0)
        nr[k], nm[k] = coj(Cs)
    pr = (1 + (nr >= obs_r).sum()) / (N_PERM_COJ + 1); pm = (1 + (nm >= obs_m).sum()) / (N_PERM_COJ + 1)
    pd.DataFrame([dict(stat="spectral radius", observed=obs_r, null_mean=nr.mean(), null_sd=nr.std(), p=pr),
                  dict(stat="total co-jump mass", observed=obs_m, null_mean=nm.mean(), null_sd=nm.std(), p=pm)]).round(5).to_csv(
        TD / "table_cojump_placebo.csv", index=False)
    for null, obs, p, xl, ttl, nm_ in [(nr, obs_r, pr, "spectral radius of the co-jump correlation network",
                                        "Fig. 23 | temporal placebo: spectral radius", "Fig23_placebo_spectral_radius"),
                                       (nm, obs_m, pm, "total co-jump mass", "Fig. 24 | temporal placebo: total co-jump mass",
                                        "Fig24_placebo_total_mass")]:
        fig, ax = plt.subplots(figsize=(8, 5.4))
        ax.hist(null, bins=40, color=PALETTE[0], alpha=0.6, density=True, edgecolor="white")
        ax.axvline(obs, color=PALETTE[1], lw=3.2, label=f"observed = {obs:.3f}")
        ax.axvline(null.mean(), color="black", lw=2, ls="--", label=f"null mean = {null.mean():.3f}")
        ax.set_xlabel(xl); ax.set_ylabel("null density"); ax.legend()
        ax.set_title(f"{ttl} ({tag})\np = {p:.4g} ({N_PERM_COJ} nulls: each node's event days redrawn on the train window)")
        finish(fig, FD, nm_)
    print(f"  [{tag}] co-jump placebo: rho {obs_r:.3f} vs {nr.mean():.3f} (p={pr:.4f}); mass {obs_m:.2f} vs {nm.mean():.2f} (p={pm:.4f})")

for tag, ds in SUITE.items():
    STATS[tag]["P2"] = stage_placebo(tag, ds)
    stage_cojump(tag, ds, ctx(tag, ds))
print("--- OUTPUT of this step --- temporal placebo + co-jump placebo saved")

# ############################################################
# STEPS 18-25: EDGE SIGNIFICANCE, BENCHMARK NETWORKS, HUBS, GROUP-LEVEL TRANSMISSION, NETWORK FIGURES
# ############################################################
# ============================================================
# STEPS 18-25: SIGNIFICANCE + NETWORKS
# ============================================================
def bh(p, q=0.10):
    p = np.asarray(p); m = len(p); o = np.argsort(p)
    thr = q * np.arange(1, m + 1) / m
    ok = p[o] <= thr
    k = np.where(ok)[0].max() + 1 if ok.any() else 0
    sig = np.zeros(m, bool); sig[o[:k]] = True
    qv = np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    qq = np.empty(m); qq[o] = np.clip(qv, 0, 1)
    return sig, qq

def offdiag(D):
    return ~np.eye(D, dtype=bool)

def stage_edge_sig(tag, ds):
    FD, TD = outdirs(tag)
    P = P_MAIN[tag]; D = ds["D"]
    f = CACHE / f"boot_{tag}.npy"
    if f.exists():
        B = np.load(f)
    else:
        B = []
        for b in range(CFG["N_BOOT_EDGE"]):
            syn = simulate_hawkes(P, ds, seed=5000 + b)
            B.append(export(fit_named(syn, PROPOSED, seed=0))["Phi"])
        B = np.array(B); np.save(f, B)
    se = B.std(0, ddof=1) + 1e-9
    Phi = P["A"] * (1 + P["eta"])[None, :]          # same mark size (1) as the bootstrap simulator
    z = Phi / se
    od = offdiag(D)
    pv = 1 - stats.norm.cdf(z[od])
    sig, qv = bh(pv, 0.10)
    I, J = np.where(od)
    tab = pd.DataFrame(dict(source=[ds["labels"][j] for j in J], target=[ds["labels"][i] for i in I],
                            Phi=Phi[od], boot_se=se[od], z=z[od], p=pv, q_BH=qv, significant=sig,
                            delay_days=P["delay"][od]))
    tab.sort_values("z", ascending=False).round(4).to_csv(TD / "table_B1_edge_significance.csv", index=False)
    print(f"  [{tag}] B1: {sig.sum()} of {od.sum()} directed edges significant at BH q=0.10")
    Zm = np.zeros((D, D)); Zm[od] = z[od]
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(Zm, cmap="magma"); plt.colorbar(im, ax=ax, label="z = Phi / bootstrap SE")
    ax.set_xticks(range(D)); ax.set_xticklabels(ds["labels"], rotation=90, fontsize=5)
    ax.set_yticks(range(D)); ax.set_yticklabels(ds["labels"], fontsize=5)
    ax.set_title(f"Fig. B2 | {tag}: edge z-scores (target row <- source column)")
    finish(fig, FD, "FigB2_edge_z")
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(Phi[od], -np.log10(qv + 1e-12), c=np.where(sig, PALETTE[1], "grey"), s=8)
    ax.axhline(1, ls="--", color="k", lw=0.8); ax.set_xlabel("Phi[i, j]"); ax.set_ylabel("-log10 q (BH)")
    ax.set_title(f"Fig. B3 | {tag}: edge volcano plot"); finish(fig, FD, "FigB3_volcano")
    S = np.zeros((D, D), bool); S[od] = sig
    draw_network(ds, np.where(S, Phi, 0), f"Fig. B4 | {tag}: BH-significant contagion edges", FD, "FigB4_significant_network")
    return tab, S

def draw_network(ds, W, title, FD, name, color_by="group"):
    D = ds["D"]
    G = nx.DiGraph(); G.add_nodes_from(range(D))
    for i, j in zip(*np.where(W > 0)):
        if i != j:
            G.add_edge(j, i, weight=W[i, j])
    # lab = ds[color_by]; gc = group_colors(lab)
    # pos = nx.spring_layout(G, seed=0, k=1.2 / np.sqrt(D)) if G.number_of_edges() else nx.circular_layout(G)
    # fig, ax = plt.subplots(figsize=(10, 8))
    # deg = np.array([G.degree(n) for n in G.nodes])
    # nx.draw_networkx_nodes(G, pos, node_color=[gc[lab[n]] for n in G.nodes], node_size=120 + 40 * deg, ax=ax)
    # nx.draw_networkx_labels(G, pos, {n: ds["labels"][n] for n in G.nodes}, font_size=6, ax=ax)
    # if G.number_of_edges():
    #     w = np.array([G[u][v]["weight"] for u, v in G.edges])
    #     nx.draw_networkx_edges(G, pos, width=0.5 + 3 * w / w.max(), arrowsize=10, alpha=0.6, ax=ax,
    #                            connectionstyle="arc3,rad=0.08")
    # for g, c in gc.items():
    #     ax.scatter([], [], color=c, label=g)
    # ax.legend(fontsize=7, loc="lower left"); ax.axis("off"); ax.set_title(title)
    # finish(fig, FD, name)
    # same thresholded graph, drawn with the shared paper-1-style renderer (isolates dropped, grouped layout)
    draw_contagion_graph(ds, W, title, FD, name, threshold=1e-300, color_by=color_by,
                         subtitle=None)
    return G

def var_gfevd(Y, p=2, H=10):
    """VAR(p) by OLS + generalized FEVD (Pesaran-Shin), rows normalised (Diebold-Yilmaz 2012)."""
    T_, D = Y.shape
    X = np.hstack([np.ones((T_ - p, 1))] + [Y[p - l - 1:T_ - l - 1] for l in range(p)])
    Yt = Y[p:]
    B = np.linalg.lstsq(X, Yt, rcond=None)[0]
    E = Yt - X @ B
    S = np.cov(E.T) + 1e-9 * np.eye(D)
    Al = [B[1 + l * D:1 + (l + 1) * D].T for l in range(p)]
    Psi = [np.eye(D)]
    for h in range(1, H):
        Psi.append(sum(Al[l] @ Psi[h - l - 1] for l in range(min(p, h))))
    num = np.zeros((D, D)); den = np.zeros(D)
    sd = np.sqrt(np.diag(S))
    for Ph in Psi:
        num += (Ph @ S) ** 2 / sd[None, :] ** 2
        den += np.diag(Ph @ S @ Ph.T)
    th = num / den[:, None]
    return th / th.sum(1, keepdims=True)

def stage_dy(tag, ds):
    FD, TD = outdirs(tag)
    Y = daily_counts(ds, upto=ds["Tc"]).astype(float)
    Y = (Y - Y.mean(0)) / (Y.std(0) + 1e-9)
    th = var_gfevd(Y)
    D = ds["D"]; od = offdiag(D)
    total = 100 * th[od].sum() / D
    to_, from_ = 100 * (th.sum(0) - np.diag(th)), 100 * (th.sum(1) - np.diag(th))
    pd.DataFrame(dict(node=ds["labels"], to_others=to_, from_others=from_, net=to_ - from_)).round(3).sort_values(
        "net", ascending=False).to_csv(TD / "table_D1_dy_spillover.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 7))
    Th = th.copy(); np.fill_diagonal(Th, np.nan)
    im = ax.imshow(Th, cmap="viridis"); plt.colorbar(im, ax=ax, label="share of forecast-error variance")
    ax.set_xticks(range(D)); ax.set_xticklabels(ds["labels"], rotation=90, fontsize=5)
    ax.set_yticks(range(D)); ax.set_yticklabels(ds["labels"], fontsize=5)
    ax.set_title(f"Fig. D2 | {tag}: Diebold-Yilmaz spillover table (total index {total:.1f}%)")
    finish(fig, FD, "FigD2_dy_spillover")
    return th, to_ - from_

def stage_granger(tag, ds, Sig):
    FD, TD = outdirs(tag)
    Fm, Pm = granger_matrix(ds, lags=7, upto=ds["Tc"])
    D = ds["D"]; od = offdiag(D)
    sig, qv = bh(Pm[od], 0.10)
    G = np.zeros((D, D), bool); G[od] = sig
    Q = P_MAIN[tag]["Phi"].copy(); np.fill_diagonal(Q, 0)
    auc = roc_auc_score(G[od], Q[od]) if 0 < G[od].sum() < od.sum() else np.nan
    jac = (G & Sig).sum() / max((G | Sig).sum(), 1)
    pd.DataFrame([dict(granger_edges=int(G.sum()), hawkes_sig_edges=int(Sig.sum()), both=int((G & Sig).sum()),
                       jaccard=jac, auc_phi_for_granger_edges=auc)]).round(4).to_csv(TD / "table_D5_granger_vs_hawkes.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, M_, tt in [(axes[0], -np.log10(Pm + 1e-12) * od, "Granger -log10 p (train)"),
                       (axes[1], Q, "Hawkes Phi (proposed)")]:
        im = ax.imshow(M_, cmap="viridis"); plt.colorbar(im, ax=ax)
        ax.set_xticks(range(D)); ax.set_xticklabels(ds["labels"], rotation=90, fontsize=5)
        ax.set_yticks(range(D)); ax.set_yticklabels(ds["labels"], fontsize=5); ax.set_title(tt)
    fig.suptitle(f"Fig. D4 | {tag}: Granger vs Hawkes networks (BH edges {G.sum()} vs {Sig.sum()}, Jaccard {jac:.2f})",
                 fontweight="bold")
    finish(fig, FD, "FigD4_granger_vs_hawkes")
    print(f"  [{tag}] D5 Granger edges {G.sum()}, Hawkes-significant {Sig.sum()}, overlap {(G & Sig).sum()}, AUC {auc:.3f}")
    return Fm, G

def stage_hubs(tag, ds, dy_net, Fm):
    FD, TD = outdirs(tag)
    TE, _ = total_effect(P_MAIN[tag]["Phi"]); np.fill_diagonal(TE, 0)
    G = nx.DiGraph()
    for i, j in zip(*np.where(TE > 0)):
        G.add_edge(j, i, weight=TE[i, j])
    pr = nx.pagerank(G.reverse(), weight="weight")              # reverse: authority flows to sources
    Fo = Fm.copy(); np.fill_diagonal(Fo, 0)
    df = pd.DataFrame(dict(node=ds["labels"], etype=ds["etype"], hawkes_out_TE=TE.sum(0),
                           pagerank_source=[pr.get(j, 0) for j in range(ds["D"])],
                           dy_net=dy_net, granger_out_F=Fo.sum(0)))
    for c in ["hawkes_out_TE", "pagerank_source", "dy_net", "granger_out_F"]:
        df[c + "_rank"] = df[c].rank(ascending=False).astype(int)
    df.sort_values("hawkes_out_TE_rank").round(4).to_csv(TD / "table_D6_hub_ranking.csv", index=False)
    cols = ["hawkes_out_TE", "pagerank_source", "dy_net", "granger_out_F"]
    R = df[cols].corr(method="spearman")
    R.round(3).to_csv(TD / "table_D7_rank_agreement.csv")
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(R.values, vmin=-1, vmax=1, cmap="RdBu_r"); plt.colorbar(im, ax=ax)
    ax.set_xticks(range(4)); ax.set_xticklabels(cols, rotation=30, fontsize=8)
    ax.set_yticks(range(4)); ax.set_yticklabels(cols, fontsize=8)
    for a in range(4):
        for b in range(4):
            ax.text(b, a, f"{R.values[a, b]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title(f"Fig. D7 | {tag}: hub-ranking agreement (Spearman)")
    finish(fig, FD, "FigD7_hub_agreement")
    return df

def stage_groups(tag, ds):
    FD, TD = outdirs(tag)
    TE, _ = total_effect(P_MAIN[tag]["Phi"])
    types = list(dict.fromkeys(ds["etype"])); et = np.array(ds["etype"])
    Bk = np.array([[TE[np.ix_(et == a, et == b)].sum() / (et == b).sum() for b in types] for a in types])
    blk = pd.DataFrame(Bk, index=[f"to {t}" for t in types], columns=[f"from {t}" for t in types])
    blk.round(4).to_csv(TD / "table_26_type_block_total_effect.csv")
    out_ = Bk.sum(0) - np.diag(Bk); in_ = Bk.sum(1) - np.diag(Bk)
    sysimp = np.array([TE[:, et == b].sum(0).mean() for b in types])
    g = pd.DataFrame(dict(event_type=types, out_to_other_types=out_, in_from_other_types=in_,
                          net=out_ - in_, systemic_impact=sysimp)).round(4)
    g.to_csv(TD / "table_26_type_net_transmission.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].bar(types, g.net, color=[PALETTE[1] if v > 0 else PALETTE[0] for v in g.net])
    axes[0].axhline(0, color="k", lw=0.6); axes[0].set_ylabel("net transmission (per source node)")
    axes[0].set_title("Fig. 26a | net transmission by event type")
    axes[1].bar(types, g.systemic_impact, color=PALETTE[2])
    axes[1].set_ylabel("expected descendants of one event"); axes[1].set_title("Fig. 26b | systemic impact by event type")
    fig.suptitle(tag, fontweight="bold"); finish(fig, FD, "Fig26_type_transmission")
    return g, blk

def stage_cluster(tag, ds):
    FD, TD = outdirs(tag)
    TE, _ = total_effect(P_MAIN[tag]["Phi"])
    prof = StandardScaler().fit_transform(np.hstack([TE, TE.T]))
    rows, best = [], None
    for k in range(2, min(9, ds["D"] - 1)):
        cl = AgglomerativeClustering(k, linkage="ward").fit_predict(prof)
        sil = silhouette_score(prof, cl)
        rows.append(dict(k=k, silhouette=sil, ARI_etype=adjusted_rand_score(ds["etype"], cl),
                         ARI_tier=adjusted_rand_score(ds["tier"], cl), NMI_etype=normalized_mutual_info_score(ds["etype"], cl)))
        if best is None or sil > best[0]:
            best = (sil, k, cl)
    df = pd.DataFrame(rows); df.round(4).to_csv(TD / "table_27a_clustering.csv", index=False)
    cl = best[2]
    pd.DataFrame(dict(node=ds["labels"], cluster=cl, etype=ds["etype"])).sort_values("cluster").to_csv(
        TD / "table_27a_cluster_members.csv", index=False)
    ct = pd.crosstab(pd.Series(cl, name="cluster"), pd.Series(ds["etype"], name="event type"))
    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.imshow(ct.values, cmap="Blues"); plt.colorbar(im, ax=ax)
    ax.set_xticks(range(ct.shape[1])); ax.set_xticklabels(ct.columns)
    ax.set_yticks(range(ct.shape[0])); ax.set_yticklabels([f"C{c}" for c in ct.index])
    for a in range(ct.shape[0]):
        for b in range(ct.shape[1]):
            ax.text(b, a, ct.values[a, b], ha="center", va="center", fontsize=8)
    ax.set_title(f"Fig. 27b | {tag}: contagion clusters (k={best[1]}, silhouette {best[0]:.2f}) vs event type")
    finish(fig, FD, "Fig27b_clusters_vs_type")
    return df

def stage_top12(tag, ds, edge_tab):
    FD, TD = outdirs(tag)
    t = edge_tab.sort_values("Phi", ascending=False).head(12)
    t.round(4).to_csv(TD / "table_28_top12_links.csv", index=False)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    lab = [f"{a} -> {b}" for a, b in zip(t.source, t.target)]
    ax.barh(lab[::-1], t.Phi.values[::-1], xerr=t.boot_se.values[::-1],
            color=[PALETTE[1] if s else "grey" for s in t.significant.values[::-1]])
    for y, (v, d) in enumerate(zip(t.Phi.values[::-1], t.delay_days.values[::-1])):
        ax.text(v, y, f"  {d:.1f}d", va="center", fontsize=7)
    ax.set_xlabel("Phi (bars: bootstrap SE; red = BH-significant; label = expected delay)")
    ax.set_title(f"Fig. 28 | {tag}: twelve strongest contagion links"); finish(fig, FD, "Fig28_top12_links")

def stage_networks(tag, ds, S):
    FD, TD = outdirs(tag)
    P = P_MAIN[tag]; Q = P["Phi"].copy(); np.fill_diagonal(Q, 0)
    thr = np.percentile(Q[Q > 0], 90)
    G = draw_network(ds, np.where(Q >= thr, Q, 0), f"Fig. N1 | {tag}: contagion network (top 10% of Phi)", FD,
                     "FigN1_network", color_by="tier")
    ind = np.array([G.in_degree(n) for n in range(ds["D"])]); outd = np.array([G.out_degree(n) for n in range(ds["D"])])
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.arange(0, max(ind.max(), outd.max()) + 2) - 0.5
    ax.hist([ind, outd], bins=bins, label=["in-degree", "out-degree"], color=[PALETTE[0], PALETTE[1]])
    ax.set_xlabel("degree"); ax.set_ylabel("nodes"); ax.legend()
    ax.set_title(f"Fig. N3 | {tag}: degree distributions"); finish(fig, FD, "FigN3_degree")
    U = G.to_undirected()
    comms = list(nx.algorithms.community.greedy_modularity_communities(U, weight="weight")) if U.number_of_edges() else []
    rows = [dict(community=c, node=ds["labels"][n], etype=ds["etype"][n], tier=ds["tier"][n])
            for c, cm in enumerate(comms) for n in cm]
    pd.DataFrame(rows).to_csv(TD / "table_N4_communities.csv", index=False)
    mod = nx.algorithms.community.modularity(U, comms, weight="weight") if comms else np.nan
    # N5 channel block matrix (tier x tier)
    tiers = list(dict.fromkeys(ds["tier"])); tr = np.array(ds["tier"])
    Bt = np.array([[Q[np.ix_(tr == a, tr == b)].sum() for b in tiers] for a in tiers])
    pd.DataFrame(Bt, index=[f"to {t}" for t in tiers], columns=[f"from {t}" for t in tiers]).round(4).to_csv(
        TD / "table_N5_channel_block.csv")
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(Bt, cmap="viridis"); plt.colorbar(im, ax=ax, label="sum of Phi")
    ax.set_xticks(range(len(tiers))); ax.set_xticklabels([f"from\n{t}" for t in tiers], fontsize=8)
    ax.set_yticks(range(len(tiers))); ax.set_yticklabels([f"to {t}" for t in tiers], fontsize=8)
    for a in range(len(tiers)):
        for b in range(len(tiers)):
            ax.text(b, a, f"{Bt[a, b]:.2f}", ha="center", va="center", color="w", fontsize=8)
    ax.set_title(f"Fig. N5 | {tag}: contagion channels between actors\n(community modularity {mod:.2f})")
    finish(fig, FD, "FigN5_channel_block")
    # N6 centrality comparison
    Gw = nx.DiGraph()
    for i, j in zip(*np.where(Q > 0)):
        Gw.add_edge(j, i, weight=Q[i, j])
    btw = nx.betweenness_centrality(Gw, weight=None)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(Q.sum(0), [btw.get(j, 0) for j in range(ds["D"])], c=[group_colors(ds["group"])[g] for g in ds["group"]])
    for j in np.argsort(Q.sum(0))[::-1][:5]:
        ax.annotate(ds["labels"][j], (Q.sum(0)[j], btw.get(j, 0)), fontsize=7)
    ax.set_xlabel("out-strength (sum Phi)"); ax.set_ylabel("betweenness (unweighted)")
    ax.set_title(f"Fig. N6 | {tag}: strength vs brokerage"); finish(fig, FD, "FigN6_centrality")
    # ego networks: top source of every event type
    types = list(dict.fromkeys(ds["etype"]))
    fig, axes = plt.subplots(1, len(types), figsize=(4 * len(types), 4))
    for ax, t in zip(np.atleast_1d(axes), types):
        idx = [j for j in range(ds["D"]) if ds["etype"][j] == t]
        h = idx[int(np.argmax(Q.sum(0)[idx]))]
        nb = list(np.argsort(Q[:, h])[::-1][:5])
        E = nx.DiGraph(); E.add_node(h)
        for i in nb:
            E.add_edge(h, i, weight=Q[i, h])
        pos = nx.circular_layout(E); pos[h] = np.array([0, 0])
        nx.draw_networkx(E, pos, ax=ax, labels={n: ds["labels"][n] for n in E.nodes}, font_size=6,
                         node_color=[PALETTE[1] if n == h else PALETTE[0] for n in E.nodes], node_size=200,
                         width=[1 + 4 * E[u][v]["weight"] / max(Q[:, h].max(), 1e-9) for u, v in E.edges])
        ax.set_title(f"{t}: {ds['labels'][h]}", fontsize=8); ax.axis("off")
    fig.suptitle(f"Fig. N-ego | {tag}: top source of each event type and its five main targets", fontweight="bold")
    finish(fig, FD, "FigN_ego_networks")
    return mod

NET = {}
for tag, ds in SUITE.items():
    t0 = time.time()
    edge_tab, S = stage_edge_sig(tag, ds)
    th, dy_net = stage_dy(tag, ds)
    Fm, Gm = stage_granger(tag, ds, S)
    NET[tag] = dict(edges=edge_tab, sig=S, hubs=stage_hubs(tag, ds, dy_net, Fm), groups=stage_groups(tag, ds),
                    clusters=stage_cluster(tag, ds), modularity=stage_networks(tag, ds, S))
    stage_top12(tag, ds, edge_tab)
    print(f"  [{tag}] STEPS 18-25 done in {time.time() - t0:.0f}s")

# =========================================================================================
# B01-B04
# =========================================================================================
def stage_B(tag, ds, C):
    FD, TD = outdirs(tag)
    t = pd.read_csv(TD / "table_B1_edge_significance.csv")
    ix = {l: k for k, l in enumerate(ds["labels"])}
    D = C["D"]; Wsig = np.zeros((D, D)); Z = np.full((D, D), np.nan); Sg = np.zeros((D, D), bool)
    for r in t.itertuples():
        i, j = ix[r.target], ix[r.source]
        Z[i, j] = r.z; Sg[i, j] = bool(r.significant)
        if r.significant:
            Wsig[i, j] = r.Phi
    nsig = int(Sg.sum())
    draw_contagion_graph(ds, Wsig, f"Fig. B1 | {tag}: BH-significant contagion edges (q = 0.10)", FD,
                         "B01_significant_edge_network", threshold=1e-300, edge_cvals=C["P"]["delay"],
                         edge_cname="expected delay (days)",
                         subtitle=f"{nsig} of {len(t)} directed cross-node edges survive Benjamini-Hochberg")
    fig, ax = plt.subplots(figsize=(8.4, 6.2))
    sig = t.significant.values.astype(bool)
    ax.scatter(t.Phi[~sig], -np.log10(t.q_BH[~sig] + 1e-12), s=12, color="#9e9e9e", label="not significant")
    ax.scatter(t.Phi[sig], -np.log10(t.q_BH[sig] + 1e-12), s=24, color=PALETTE[1], label="BH q < 0.10")
    ax.axhline(1, ls="--", color="black", lw=1)
    for r in t.sort_values("z", ascending=False).head(8).itertuples():
        stroke_text(ax, r.Phi, -np.log10(r.q_BH + 1e-12), f"{r.source}->{r.target}", fs=6.5, ha="left")
    ax.set_xlabel(r"$\Phi_{ij}$"); ax.set_ylabel(r"$-\log_{10}$ q (BH)"); ax.legend()
    ax.set_title(f"Fig. B2 | {tag}: edge significance volcano ({nsig} significant)")
    finish(fig, FD, "B02_edge_significance_volcano")
    Zb = type_block(np.nan_to_num(Z), C, agg="mean")
    Fs = type_block(Sg.astype(float), C, agg="mean")
    pd.DataFrame(Fs * 100, index=[f"from {s}" for s in C["secs"]], columns=[f"to {s}" for s in C["secs"]]).round(2).to_csv(
        TD / "table_B3_type_significance_pct.csv")
    heat(Zb, C["secs"], C["secs"], f"Fig. B3 | {tag}: mean bootstrap z of edges by event-type pair\n"
         f"(cell text = mean z; % significant per pair in table_B3)", FD, "B03_sector_significance_heatmap",
         "mean z = Phi / bootstrap SE", cmap="RdBu_r", symmetric=True, xlab="target event type", ylab="source event type")
    top = t.sort_values("Phi", ascending=False).head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 7))
    y = np.arange(len(top))
    ax.errorbar(top.Phi, y, xerr=1.96 * top.boot_se, fmt="none", ecolor="black", capsize=4, lw=1.4)
    ax.scatter(top.Phi, y, s=90, c=[PALETTE[1] if s else "#9e9e9e" for s in top.significant], edgecolors="black", zorder=3)
    ax.axvline(0, color="black", lw=1)
    ax.set_yticks(y); ax.set_yticklabels([f"{a} -> {b}" for a, b in zip(top.source, top.target)], fontsize=8.5)
    ax.set_xlabel(r"$\Phi_{ij}$ with 95% parametric-bootstrap interval (red = BH-significant)")
    ax.set_title(f"Fig. B4 | {tag}: fifteen strongest edges with intervals"); finish(fig, FD, "B04_top_edges_with_intervals")
    return Sg

# =========================================================================================
# D01-D07
# =========================================================================================
def stage_D(tag, ds, C):
    FD, TD = outdirs(tag)
    D = C["D"]
    d1 = pd.read_csv(TD / "table_D1_dy_spillover.csv")
    d1 = d1.reindex(d1.net.abs().sort_values(ascending=False).index).head(16).iloc[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.4), sharey=True)
    ec = dict(zip(ds["labels"], ds["etype"]))
    for ax, col, ttl in zip(axes, ["to_others", "from_others", "net"], ["TO others (%)", "FROM others (%)", "NET (%)"]):
        ax.barh(d1.node, d1[col], color=[C["scol"][ec[n]] for n in d1.node], edgecolor="black", lw=0.7)
        ax.axvline(0, color="black", lw=1); ax.set_title(ttl)
    axes[0].tick_params(axis="y", labelsize=8); legend_side(axes[2], C)
    fig.suptitle(f"Fig. D1 | {tag}: Diebold-Yilmaz directional connectedness (16 nodes with largest |net|, train window)",
                 fontweight="bold")
    finish(fig, FD, "D01_dy_connectedness_bars")
    Y = daily_counts(ds, upto=ds["Tc"]).astype(float); Y = (Y - Y.mean(0)) / (Y.std(0) + 1e-9)
    th = var_gfevd(Y)
    fig = plt.figure(figsize=(12, 11)); ax = fig.add_subplot(111)
    excitation_panel(ax, fig, ds, th * 100, f"Fig. D2 | {tag}: generalized FEVD (share of i's forecast-error variance due to j)",
                     cbar_label="% of forecast-error variance")
    finish(fig, FD, "D02_dy_variance_decomposition")
    Fm, Pm = granger_matrix(ds, lags=7, upto=ds["Tc"])
    sig, _ = bh(Pm[C["off"]], 0.10)
    Gs = np.zeros((D, D), bool); Gs[C["off"]] = sig
    outdeg = Gs.sum(0); o = np.argsort(-outdeg)[:20][::-1]
    bar_h(outdeg[o], C["lab"][o], [C["scol"][C["et"][j]] for j in o],
          f"Fig. D4 | {tag}: Granger out-degree (BH q=0.10 edges, lag 7, train window)", FD, "D04_granger_out_degree",
          "number of nodes Granger-caused", fmt="{:.0f}")
    draw_contagion_graph(ds, np.where(Gs, Fm, 0), f"Fig. D5 | {tag}: Granger-causality network (BH-significant edges)", FD,
                         "D05_granger_network", threshold=1e-300, edge_cname="Granger F statistic",
                         size_vals=Gs.sum(0) - Gs.sum(1), size_name="out - in Granger degree",
                         subtitle=f"{int(Gs.sum())} BH-significant directed edges; width / colour = F statistic")
    h = pd.read_csv(TD / "table_D6_hub_ranking.csv")
    rk = [c for c in h.columns if c.endswith("_rank")]
    hh = h.sort_values("hawkes_out_TE_rank").head(15)
    heat(hh[rk].values.astype(float), [c.replace("_rank", "") for c in rk], hh.node.tolist(),
         f"Fig. D6 | {tag}: hub rank under four definitions (15 top Hawkes hubs; 1 = strongest)", FD,
         "D06_hub_agreement_firms", "rank (1 = top hub)", cmap="viridis_r", fmt="{:.0f}", figsize=(8.6, 8.4))
    hs = h.groupby("etype")[rk].mean().reindex(C["secs"])
    heat(hs.values, [c.replace("_rank", "") for c in rk], hs.index.tolist(),
         f"Fig. D7 | {tag}: mean hub rank of each event type under four definitions", FD, "D07_hub_agreement_sectors",
         "mean rank", cmap="viridis_r", fmt="{:.1f}", figsize=(8, 5.4))

# =========================================================================================
# fig26-28 (event type = paper-1 sector)
# =========================================================================================
def stage_sector(tag, ds, C):
    FD, TD = outdirs(tag)
    t = pd.read_csv(TD / "table_26_type_net_transmission.csv").set_index("event_type").reindex(C["secs"])
    o = np.argsort(t.net.values)
    bar_h(t.net.values[o], t.index[o], [C["scol"][s] for s in t.index[o]],
          f"Fig. 26a | {tag}: event-type net transmission (out to other types - in from other types)", FD,
          "fig26a_sector_net_transmission", "net total effect", fmt="{:+.3f}", symmetric=True)
    o = np.argsort(t.systemic_impact.values)
    bar_h(t.systemic_impact.values[o], t.index[o], [C["scol"][s] for s in t.index[o]],
          f"Fig. 26b | {tag}: event-type systemic impact (descendants of one event, all generations)", FD,
          "fig26b_sector_systemic_impact", "expected descendants per event")
    T_, S_, _ = gauge_fix(C["P"])
    X = StandardScaler().fit_transform(np.hstack([S_, T_]))
    Y = PCA(2, random_state=0).fit(X); Y2 = Y.transform(X)
    fig, ax = plt.subplots(figsize=(10, 8))
    for s in C["secs"]:
        m = C["sidx"][s]
        ax.scatter(Y2[m, 0], Y2[m, 1], s=130, color=C["scol"][s], edgecolors="black", label=s, zorder=3)
        ax.scatter(Y2[m, 0].mean(), Y2[m, 1].mean(), marker="X", s=280, color=C["scol"][s], edgecolors="black", zorder=4)
    for k in range(C["D"]):
        stroke_text(ax, Y2[k, 0], Y2[k, 1] + 0.12, C["lab"][k], fs=6.5)
    ax.set_xlabel(f"PC1 ({100 * Y.explained_variance_ratio_[0]:.1f}%)"); ax.set_ylabel(f"PC2 ({100 * Y.explained_variance_ratio_[1]:.1f}%)")
    ax.legend(title="event type (X = centroid)", fontsize=8)
    ax.set_title(f"Fig. 27a | {tag}: gauge-fixed [source | target] embedding, coloured by event type")
    finish(fig, FD, "fig27a_sector_clustering_embedding")
    TE, _ = total_effect(C["P"]["Phi"]); TEo = TE.copy(); np.fill_diagonal(TEo, 0)
    imp = TE.sum(0); o = np.argsort(imp)[-20:]
    bar_h(imp[o], C["lab"][o], [C["scol"][C["et"][j]] for j in o],
          f"Fig. 28 | {tag}: node systemic impact (expected descendants of one event, all generations, 20 largest)",
          FD, "fig28_constituent_systemic_impact", "column sum of (I - Phi)^-1 - I")

# =========================================================================================
# N01-N06 + S_sector
# =========================================================================================
def stage_N(tag, ds, C):
    FD, TD = outdirs(tag)
    P = C["P"]; Q = P["Phi"].copy(); np.fill_diagonal(Q, 0); D = C["D"]
    TEo, _ = total_effect(P["Phi"]); np.fill_diagonal(TEo, 0)
    net = TEo.sum(0) - TEo.sum(1)
    draw_contagion_graph(ds, Q, f"Fig. N1 | {tag}: node contagion network (top 5% of cross-node Phi, force layout)", FD,
                         "N01_company_network", top_frac=0.05, layout="spring", size_vals=net,
                         edge_cvals=P["delay"], edge_cname="expected delay (days)")
    strength = Q.sum(0) + Q.sum(1); top = np.argsort(-strength)[:12]
    W12 = np.zeros_like(Q); W12[np.ix_(top, top)] = Q[np.ix_(top, top)]
    thr = np.quantile(W12[W12 > 0], 0.5)
    draw_contagion_graph(ds, W12, f"Fig. N3 | {tag}: subgraph of the 12 strongest nodes (edges above the subgraph median)",
                         FD, "N03_top12_subgraph", threshold=thr, layout="spring", size_vals=strength,
                         size_name="in + out strength")
    Gw = nx.DiGraph()
    for i, j in zip(*np.where(Q > 0)):
        Gw.add_edge(int(j), int(i), weight=float(Q[i, j]))
    Gw.add_nodes_from(range(D))
    pr = nx.pagerank(Gw.reverse(), weight="weight")
    btw = nx.betweenness_centrality(Gw, weight=None)
    try:
        eig = nx.eigenvector_centrality_numpy(Gw.reverse(), weight="weight")
    except Exception:
        eig = {n: np.nan for n in range(D)}
    cen = pd.DataFrame(dict(node=C["lab"], etype=C["et"], out_strength=Q.sum(0), in_strength=Q.sum(1), net_TE=net,
                            pagerank_source=[pr[n] for n in range(D)], betweenness=[btw[n] for n in range(D)],
                            eigenvector_source=[eig[n] for n in range(D)]))
    cen.round(5).to_csv(TD / "table_N4_centrality.csv", index=False)
    cc = ["out_strength", "in_strength", "net_TE", "pagerank_source", "betweenness", "eigenvector_source"]
    sub = cen.sort_values("out_strength", ascending=False).head(20)
    R = cen[cc].rank(pct=True).loc[sub.index].values
    heat(R, cc, sub.node.tolist(), f"Fig. N4 | {tag}: centrality percentile of the 20 strongest transmitters", FD,
         "N04_centrality_heatmap", "percentile rank", fmt="{:.2f}", figsize=(9, 9))
    so = np.array([Q[np.ix_(np.setdiff1d(np.arange(D), C["sidx"][s]), C["sidx"][s])].sum() for s in C["secs"]])
    si = np.array([Q[np.ix_(C["sidx"][s], np.setdiff1d(np.arange(D), C["sidx"][s]))].sum() for s in C["secs"]])
    fig, ax = plt.subplots(figsize=(8.4, 7))
    for k, s in enumerate(C["secs"]):
        ax.scatter(so[k], si[k], s=300 + 60 * len(C["sidx"][s]), color=C["scol"][s], edgecolors="black", zorder=3)
        stroke_text(ax, so[k], si[k], s, fs=9)
    lim = [0, max(so.max(), si.max()) * 1.15]
    ax.plot(lim, lim, "k--", lw=1.2, label="out = in"); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("excitation SENT to other event types (sum Phi)"); ax.set_ylabel("excitation RECEIVED from other types")
    ax.legend(); ax.set_title(f"Fig. N5 | {tag}: event types as senders vs receivers (size = number of nodes)")
    finish(fig, FD, "N05_sector_out_vs_in")
    draw_contagion_graph(ds, Q, f"Fig. N6 | {tag}: nodes grouped by event type (top 5% of cross-node Phi)", FD,
                         "N06_company_nodes_by_sector", top_frac=0.05, layout="group", size_vals=Q.sum(0),
                         size_name="out-strength", edge_cvals=P["delay"], edge_cname="expected delay (days)")
    for s in C["secs"]:
        m = np.zeros((D, D), bool); m[C["sidx"][s], :] = True; m[:, C["sidx"][s]] = True
        Ws = np.where(m, Q, 0)
        v = np.sort(Ws[Ws > 0])[::-1]
        if len(v) == 0:
            continue
        draw_contagion_graph(ds, Ws, f"Fig. S-{s} | {tag}: 25 strongest edges into or out of {s} nodes", FD,
                             f"S_sector_{s}", threshold=v[min(24, len(v) - 1)], layout="spring", size_vals=net,
                             edge_cvals=P["delay"], edge_cname="expected delay (days)")

for tag, ds in SUITE.items():
    C = ctx(tag, ds)
    stage_B(tag, ds, C); stage_D(tag, ds, C); stage_sector(tag, ds, C); stage_N(tag, ds, C)
print("--- OUTPUT of this step --- B1-B4, D1-D7, 26-28, N1-N6 + ego saved")

# ############################################################
# STEP 25b: LOW-RANK STRUCTURE OF THE CONTAGION MATRIX
# ############################################################
# ============================================================
# STEP 25b: LOW-RANK ANALYSIS
# ============================================================
from scipy.linalg import subspace_angles

def stage_lowrank(tag, ds):
    FD, TD = outdirs(tag)
    P = P_MAIN[tag]
    L = P["tgt"] @ P["src"].T
    Q = P["Phi"].copy()
    sL = np.linalg.svd(L, compute_uv=False); sQ = np.linalg.svd(Q, compute_uv=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogy(np.arange(1, len(sL) + 1), sL + 1e-12, "o-", ms=3, label="logit L = tgt src^T", color=PALETTE[0])
    ax.semilogy(np.arange(1, len(sQ) + 1), sQ + 1e-12, "s-", ms=3, label="Phi", color=PALETTE[1])
    ax.axvline(ds["dim"], ls="--", color="k", lw=0.8); ax.set_xlabel("singular value index"); ax.legend()
    ax.set_title(f"Fig. LR1 | {tag}: singular spectrum (dashed = d)"); finish(fig, FD, "FigLR1_spectrum")
    eL, eQ = np.cumsum(sL ** 2) / (sL ** 2).sum(), np.cumsum(sQ ** 2) / (sQ ** 2).sum()
    ks = [1, 2, 3, 4, 6, 8, 12, 16]
    ks = [k for k in ks if k <= len(sQ)]
    pd.DataFrame(dict(k=ks, energy_logit=[eL[k - 1] for k in ks], energy_phi=[eQ[k - 1] for k in ks])).round(4).to_csv(
        TD / "table_LR_energy.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(np.arange(1, len(eL) + 1), eL, label="logit", color=PALETTE[0]); ax.plot(np.arange(1, len(eQ) + 1), eQ, label="Phi", color=PALETTE[1])
    ax.set_xlabel("k"); ax.set_ylabel("top-k energy"); ax.legend(); ax.set_title(f"Fig. LR2 | {tag}: top-k spectral energy")
    finish(fig, FD, "FigLR2_energy")
    U, S, Vt = np.linalg.svd(Q)
    err = [np.linalg.norm(Q - (U[:, :k] * S[:k]) @ Vt[:k]) / np.linalg.norm(Q) for k in range(1, len(S) + 1)]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(np.arange(1, len(err) + 1), err, "o-", ms=3, color=PALETTE[2]); ax.set_xlabel("rank k")
    ax.set_ylabel("relative Frobenius error"); ax.set_title(f"Fig. LR3 | {tag}: rank-k reconstruction of Phi")
    finish(fig, FD, "FigLR3_rank_error")
    rows = []
    for k in [1, 2, 4]:
        if k > ds["dim"]:
            continue
        for a in range(len(FITS[tag])):
            for b in range(a + 1, len(FITS[tag])):
                Ua = np.linalg.svd(FITS[tag][a]["Phi"])[0][:, :k]; Ub = np.linalg.svd(FITS[tag][b]["Phi"])[0][:, :k]
                ang = subspace_angles(Ua, Ub)
                rows.append(dict(k=k, seed_a=a, seed_b=b, max_angle_deg=np.degrees(ang.max()),
                                 mean_cos=np.cos(ang).mean()))
    sub = pd.DataFrame(rows)
    sub.groupby("k")[["max_angle_deg", "mean_cos"]].agg(["mean", "std"]).round(3).to_csv(TD / "table_LR_subspace.csv")
    fig, ax = plt.subplots(figsize=(6, 4))
    sub.boxplot(column="mean_cos", by="k", ax=ax); plt.suptitle("")
    ax.set_ylabel("mean cos(principal angle) across seed pairs")
    ax.set_title(f"Fig. LR4 | {tag}: target-subspace recovery across seeds"); finish(fig, FD, "FigLR4_subspace")
    sw = pd.read_csv(TD / "proposed_LL_k_x_dim_runs.csv"); sw = sw[sw.k == CFG["K_THR"]]
    g = sw.groupby("dim")[["val_ll", "test_ll"]].agg(["mean", "std"])
    fig, ax = plt.subplots(figsize=(7, 4))
    for c, col in [("val_ll", PALETTE[0]), ("test_ll", PALETTE[1])]:
        ax.errorbar(g.index, g[(c, "mean")], yerr=g[(c, "std")].fillna(0), marker="o", capsize=3, label=c, color=col)
    ax.set_xscale("log", base=2); ax.set_xlabel("embedding rank d"); ax.set_ylabel("LL / event"); ax.legend()
    ax.set_title(f"Fig. LR5 | {tag}: likelihood vs rank (selected d = {ds['dim']})"); finish(fig, FD, "FigLR5_ll_vs_rank")
    S_ = np.array([per_event_scores(P_, ds, ds["Tc"], ds["T"]) for P_ in FITS[tag]])
    C = np.corrcoef(S_)
    det = pd.DataFrame(dict(stat=["mean pairwise Pearson of per-event scores", "mean per-event sd across seeds",
                                  "mean |score|"],
                            value=[C[np.triu_indices(len(S_), 1)].mean(), S_.std(0).mean(), np.abs(S_).mean()]))
    det.round(4).to_csv(TD / "table_LR_determinism.csv", index=False)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(S_[0], S_[1], s=6, alpha=0.6, color=PALETTE[0])
    lo, hi = S_.min(), S_.max(); ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
    ax.set_xlabel("per-event score, seed 0"); ax.set_ylabel("per-event score, seed 1")
    ax.set_title(f"Fig. LR6 | {tag}: score determinism (r = {C[0, 1]:.3f})"); finish(fig, FD, "FigLR6_determinism")
    print(f"  [{tag}] low-rank: top-{ds['dim']} logit energy {eL[min(ds['dim'], len(eL)) - 1]:.3f}; "
          f"Phi rank-4 error {err[min(3, len(err) - 1)]:.3f}; seed score r = {C[np.triu_indices(len(S_), 1)].mean():.3f}")

for tag, ds in SUITE.items():
    stage_lowrank(tag, ds)

# =========================================================================================
# L6
# =========================================================================================
def stage_L6(tag, ds, C):
    FD, TD = outdirs(tag)
    P = C["P"]; Z = P["tgt"] @ P["src"].T + P["gain"]
    x, y = Z[C["off"]], P["A"][C["off"]]
    xs = np.linspace(x.min(), x.max(), 400)
    fig, ax = plt.subplots(figsize=(8.4, 6.2))
    ax.scatter(x, y, s=14, color=PALETTE[0], alpha=0.5, edgecolors="none", label="off-diagonal edges (seed 0)")
    ax.plot(xs, np.log1p(np.exp(xs)), color=PALETTE[1], lw=3, label=r"$\alpha=\mathrm{softplus}(t_i^\top s_j+\mathrm{gain})$")
    ax.set_xlabel(r"bilinear score $t_i^\top s_j$ + gain"); ax.set_ylabel(r"fitted $\alpha_{ij}$")
    ax.legend(loc="upper left")
    ax.set_title(f"Fig. L6 | {tag}: the rank-{ds['dim']} embedding score deterministically sets the cross-node matrix\n"
                 f"max |alpha - softplus(score)| = {np.abs(y - np.log1p(np.exp(x))).max():.1e}")
    finish(fig, FD, "L6_score_vs_alpha")

for tag, ds in SUITE.items():
    stage_L6(tag, ds, ctx(tag, ds))
print("--- OUTPUT of this step --- low-rank figures LR1-LR6 + L6 and tables saved")

# ############################################################
# STEP 26: EXPLAINABILITY (XAI) OF THE PROPOSED MODEL
# ############################################################
# ============================================================
# STEP 26: XAI
# ============================================================
from sklearn.model_selection import cross_val_score, StratifiedKFold

def contributions(P, ds, idx):
    """c[k, j] = excitation of event k (target m_k) from all past events of source j."""
    pairs = PAIRS.get(ds["name"]) if ds["name"] in PAIRS else make_pairs(ds)
    H0, H1 = feat_from_pairs(ds, pairs, _bank(P))
    Hm = H0 + P["eta"][None, :, None] * H1
    AP = P["A"][:, :, None] * P["pi"]
    mk = ds["marks"][idx]
    return (AP[mk] * Hm[idx]).sum(2)                    # (n, D)

def stage_xai(tag, ds):
    FD, TD = outdirs(tag)
    P = P_MAIN[tag]; D = ds["D"]
    lab, et = ds["labels"], np.array(ds["etype"])
    types = list(dict.fromkeys(ds["etype"]))
    idx = np.where(ds["days"] >= ds["Tc"])[0]
    C = contributions(P, ds, idx)
    bg = base_rate(P, ds, ds["days"][idx])[np.arange(len(idx)), ds["marks"][idx]]
    lam = bg + C.sum(1)
    # XAI-1
    shap = pd.DataFrame(dict(source=lab, etype=et, mean_abs_contribution=np.abs(C).mean(0),
                             share_of_triggering=C.sum(0) / max(C.sum(), 1e-12))).sort_values("mean_abs_contribution", ascending=False)
    shap.round(5).to_csv(TD / "table_xai_shap.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    top = shap.head(15)
    ax.barh(top.source[::-1], top.mean_abs_contribution[::-1], color=[group_colors(ds["group"])[g] for g in
            [ds["group"][lab.index(s)] for s in top.source[::-1]]])
    ax.set_xlabel("mean contribution to test-event intensity"); ax.set_title(f"Fig. XAI-1 | {tag}: source attribution")
    finish(fig, FD, "FigXAI1_source_attribution")
    # XAI-2
    tt = et[ds["marks"][idx]]
    var = pd.DataFrame([dict(target_type=t, n_events=(tt == t).sum(), background_share=(bg[tt == t] / lam[tt == t]).mean(),
                             triggered_share=(C.sum(1)[tt == t] / lam[tt == t]).mean()) for t in types])
    var.round(4).to_csv(TD / "table_xai_variance.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(var.target_type, var.background_share, label="background mu(t)", color="grey")
    ax.bar(var.target_type, var.triggered_share, bottom=var.background_share, label="contagion", color=PALETTE[1])
    ax.set_ylabel("share of intensity at test events"); ax.legend()
    ax.set_title(f"Fig. XAI-2 | {tag}: background vs contagion by target type"); finish(fig, FD, "FigXAI2_variance")
    # XAI-3
    M3 = np.array([[C[tt == a][:, et == b].sum() / max((tt == a).sum(), 1) for b in types] for a in types])
    pd.DataFrame(M3, index=[f"target {t}" for t in types], columns=[f"source {t}" for t in types]).round(5).to_csv(
        TD / "table_xai_sector_effects.csv")
    fig, ax = plt.subplots(figsize=(6.5, 5))
    im = ax.imshow(M3, cmap="viridis"); plt.colorbar(im, ax=ax, label="mean contribution per target event")
    ax.set_xticks(range(len(types))); ax.set_xticklabels([f"src {t}" for t in types], rotation=30)
    ax.set_yticks(range(len(types))); ax.set_yticklabels([f"tgt {t}" for t in types])
    ax.set_title(f"Fig. XAI-3 | {tag}: type-to-type attribution"); finish(fig, FD, "FigXAI3_sector_effects")
    # XAI-5 parent attribution (individual past events) for the 5 most-triggered test events
    rows = []
    o = np.argsort(C.sum(1) / lam)[::-1][:5]
    for r_ in o:
        k = idx[r_]; i = ds["marks"][k]
        past = np.where((ds["days"] < ds["days"][k]) & (ds["days"] >= ds["days"][k] - CFG["KW"]))[0]
        tau = ds["times"][k] - (ds["days"][past] + 1.0)
        ker = sum(P["pi"][i, ds["marks"][past], m] * gpdf_np(np.clip(tau, 0, None), kk, rr) / gcdf_np(CFG["KW"], kk, rr)
                  for m, (kk, rr) in enumerate(_bank(P)))
        c = P["A"][i, ds["marks"][past]] * (1 + P["eta"][ds["marks"][past]] * ds["sizes"][past]) * ker * (tau >= 0)
        for p_ in np.argsort(c)[::-1][:3]:
            rows.append(dict(event_time=round(ds["times"][k], 2), event=lab[i], triggered_share=C.sum(1)[r_] / lam[r_],
                             parent=lab[ds["marks"][past[p_]]], parent_day=ds["days"][past[p_]],
                             parent_probability=c[p_] / lam[r_]))
    ea = pd.DataFrame(rows); ea.round(4).to_csv(TD / "table_xai_event_attribution.csv", index=False)
    if len(ea):
        fig, ax = plt.subplots(figsize=(10, 0.45 * len(ea) + 1.5))
        lab5 = [f"{e} @ {t:.1f}  <-  {p} (day {d})" for e, t, p, d in zip(ea.event, ea.event_time, ea.parent, ea.parent_day)]
        ax.barh(lab5[::-1], ea.parent_probability.values[::-1], color=PALETTE[3])
        ax.set_xlabel("probability that the parent event triggered the target event")
        ax.set_title(f"Fig. XAI-5 | {tag}: parent attribution of the most-triggered test events")
        finish(fig, FD, "FigXAI5_event_attribution")
    # XAI-6 counterfactual
    TE, _ = total_effect(P["Phi"])
    cust = [j for j in range(D) if ds["etype"][j] == "CUST"]
    base_ll = window_ll_np(P, ds, ds["Tc"], ds["T"])
    rows = []
    for j in range(D):
        P2 = dict(P); A2 = P["A"].copy(); A2[:, j] = 0; P2["A"] = A2
        rows.append(dict(source=lab[j], etype=et[j], dLL_test_if_removed=window_ll_np(P2, ds, ds["Tc"], ds["T"]) - base_ll,
                         analytic_CUST_descendants=TE[cust, j].sum(),
                         analytic_all_descendants=TE[:, j].sum() - TE[j, j]))
    cf = pd.DataFrame(rows).sort_values("analytic_CUST_descendants", ascending=False)
    cf.round(5).to_csv(TD / "table_xai_counterfactual.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    t10 = cf.head(12)
    ax.barh(t10.source[::-1], t10.analytic_CUST_descendants[::-1], color=PALETTE[1])
    ax.set_xlabel("expected consumer (CUST) events caused by ONE event at the source (all generations)")
    ax.set_title(f"Fig. XAI-6 | {tag}: counterfactual consumer impact"); finish(fig, FD, "FigXAI6_counterfactual")
    # XAI-7 timing roles
    W = P["Phi"].copy(); np.fill_diagonal(W, 0)
    dl = P["delay"]
    tr = pd.DataFrame(dict(node=lab, etype=et, delay_as_source=(W * dl).sum(0) / (W.sum(0) + 1e-12),
                           delay_as_target=(W * dl).sum(1) / (W.sum(1) + 1e-12), out_strength=W.sum(0)))
    tr["role"] = np.where(tr.delay_as_source < tr.delay_as_target, "fast transmitter", "slow transmitter")
    tr.round(3).to_csv(TD / "table_xai_timing_roles.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    gc = group_colors(ds["group"])
    ax.scatter(tr.delay_as_source, tr.delay_as_target, s=20 + 300 * tr.out_strength / tr.out_strength.max(),
               c=[gc[g] for g in ds["group"]], alpha=0.8)
    lo, hi = dl.min(), dl.max(); ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
    ax.set_xlabel("strength-weighted delay as SOURCE (days)"); ax.set_ylabel("as TARGET (days)")
    ax.set_title(f"Fig. XAI-7 | {tag}: timing roles"); finish(fig, FD, "FigXAI7_timing_roles")
    # XAI-10 kernel usage by actor channel (tier pairs)
    tiers = np.array(ds["tier"])
    rows = []
    for a in dict.fromkeys(ds["tier"]):
        for b in dict.fromkeys(ds["tier"]):
            m = np.outer(tiers == a, tiers == b) & offdiag(D)     # target a <- source b
            if m.sum() == 0:
                continue
            w_ = W[m]; pi_ = P["pi"][m]
            rows.append(dict(channel=f"{b}->{a}", **{f"comp{c}_lag{1 + P['bk'][c] / P['br'][c]:.0f}d":
                                                      (w_[:, None] * pi_).sum(0)[c] / max(w_.sum(), 1e-12) for c in range(len(P["bk"]))},
                             mean_delay=(w_ * P["delay"][m]).sum() / max(w_.sum(), 1e-12), strength=w_.sum()))
    k10 = pd.DataFrame(rows).sort_values("strength", ascending=False)
    k10.round(4).to_csv(TD / "table_xai_kernel_by_channel.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    top = k10.head(10)
    comp_cols = [c for c in k10.columns if c.startswith("comp")]
    bottom = np.zeros(len(top))
    for c_, col in enumerate(comp_cols):
        ax.barh(top.channel, top[col], left=bottom, label=col, color=PALETTE[c_ % len(PALETTE)]); bottom += top[col].values
    ax.legend(fontsize=7); ax.set_xlabel("strength-weighted kernel-component share")
    ax.set_title(f"Fig. XAI-10 | {tag}: which delay each channel uses (top-10 channels)"); finish(fig, FD, "FigXAI10_kernel_by_channel")
    # XAI-11 / XAI-12
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    e_ = pd.Series(P["eta"], index=lab).groupby(et).mean()
    axes[0].bar(e_.index, e_.values, color=PALETTE[3]); axes[0].set_ylabel("mean eta (mark effect)")
    axes[0].set_title("XAI-11: severity (mark) effect by source type")
    if P["gamma"] is not None:
        G_ = pd.DataFrame(P["gamma"], columns=ds["zname"]).groupby(et).mean()
        im = axes[1].imshow(G_.values, cmap="RdBu_r", vmin=-np.abs(G_.values).max(), vmax=np.abs(G_.values).max())
        axes[1].set_xticks(range(G_.shape[1])); axes[1].set_xticklabels(G_.columns, rotation=30, fontsize=8)
        axes[1].set_yticks(range(G_.shape[0])); axes[1].set_yticklabels(G_.index); plt.colorbar(im, ax=axes[1])
        axes[1].set_title("XAI-12: covariate (common-shock) effects gamma")
        G_.round(4).to_csv(TD / "table_xai_covariate_effects.csv")
    fig.suptitle(tag, fontweight="bold"); finish(fig, FD, "FigXAI11_12_marks_covariates")
    # XAI-13 sector separation
    I_, J_ = np.where(offdiag(D))
    X = P["pi"][I_, J_]; y = et[J_]
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    acc = cross_val_score(LogisticRegression(max_iter=2000), X, y, cv=cv).mean()
    rng = np.random.default_rng(0)
    null = [cross_val_score(LogisticRegression(max_iter=2000), X, rng.permutation(y), cv=cv).mean() for _ in range(20)]
    maj = pd.Series(y).value_counts(normalize=True).max()
    pd.DataFrame([dict(task="predict SOURCE type from pi_ij", cv_accuracy=acc, majority=maj,
                       perm_mean=np.mean(null), perm_p=(1 + (np.array(null) >= acc).sum()) / 21)]).round(4).to_csv(
        TD / "table_xai_sector_separation.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(null, bins=10, color="grey", alpha=0.8, label="label-permutation null")
    ax.axvline(acc, color=PALETTE[1], lw=2, label=f"observed CV accuracy {acc:.3f}")
    ax.axvline(maj, color="k", ls="--", lw=1, label=f"majority class {maj:.3f}")
    ax.set_xlabel("5-fold CV accuracy"); ax.legend(fontsize=8)
    ax.set_title(f"Fig. XAI-13 | {tag}: do kernel weights pi identify the source type?")
    finish(fig, FD, "FigXAI13_sector_separation")
    # XAI-14 intensity timeline of the most active consumer node
    if cust:
        jc = cust[int(np.argmax([np.sum(ds["marks"] == j) for j in cust]))]
        q = np.arange(ds["Tc"], ds["T"], 0.25)
        lam_q = intensity_at(P, ds, q)[:, jc]
        bq = base_rate(P, ds, np.floor(q).astype(int))[:, jc]
        fig, ax = plt.subplots(figsize=(11, 3.5))
        ax.fill_between(q, 0, bq, color="grey", alpha=0.6, label="background")
        ax.fill_between(q, bq, lam_q, color=PALETTE[1], alpha=0.6, label="contagion")
        ev = ds["times"][(ds["marks"] == jc) & (ds["days"] >= ds["Tc"])]
        ax.plot(ev, np.zeros_like(ev), "k|", ms=12, label="observed events")
        ax.set_xlabel("day (test window)"); ax.set_ylabel("intensity"); ax.legend(fontsize=8)
        ax.set_title(f"Fig. XAI-14 | {tag}: {lab[jc]} intensity decomposition"); finish(fig, FD, "FigXAI14_timeline")
    # XAI-16 delay variance by source vs target
    Dl = np.where(offdiag(D), P["delay"], np.nan)
    tot = np.nanvar(Dl)
    src_v = np.nanvar(np.nanmean(Dl, 0)); tgt_v = np.nanvar(np.nanmean(Dl, 1))
    pd.DataFrame([dict(total_var=tot, explained_by_source=src_v / tot, explained_by_target=tgt_v / tot,
                       interaction_residual=1 - (src_v + tgt_v) / tot)]).round(4).to_csv(TD / "table_xai_delay_variance.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw=dict(width_ratios=[1.4, 1]))
    im = axes[0].imshow(Dl, cmap="viridis"); plt.colorbar(im, ax=axes[0], label="expected delay (days)")
    axes[0].set_xticks(range(D)); axes[0].set_xticklabels(lab, rotation=90, fontsize=5)
    axes[0].set_yticks(range(D)); axes[0].set_yticklabels(lab, fontsize=5); axes[0].set_title("edge delay matrix (target <- source)")
    sh = np.array([src_v, tgt_v, max(tot - src_v - tgt_v, 0)]) / tot
    axes[1].bar(["source node", "target node", "edge interaction"], sh, color=[PALETTE[0], PALETTE[1], PALETTE[2]])
    axes[1].set_ylabel("share of delay variance"); axes[1].set_title("who sets the delay?")
    fig.suptitle(f"Fig. XAI-16 | {tag}: delay variance decomposition", fontweight="bold")
    finish(fig, FD, "FigXAI16_delay_variance")
    # XAI-18 / 19 cascade from top shortage source
    shorts = [j for j in range(D) if ds["etype"][j] == "SHORT"]
    j0 = shorts[int(np.argmax(TE[:, shorts].sum(0)))]
    cnt, first = mc_cascade(P, j0, horizon=60, n_mc=CFG["N_MC"] // 4, seed=0)
    mc_mean = cnt.mean(0)
    an = TE[:, j0] + (np.arange(D) == j0)
    pd.DataFrame(dict(node=lab, mc_mean_count_60d=mc_mean, analytic_total_effect=an, mean_first_arrival_days=first)).round(4).to_csv(
        TD / "table_xai_cascade.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    by = pd.Series(mc_mean, index=lab).groupby(et).sum()
    axes[0].bar(by.index, by.values, color=PALETTE[0]); axes[0].set_ylabel("expected events within 60 days")
    axes[0].set_title(f"XAI-18: cascade from one {lab[j0]} event")
    axes[1].scatter(an, mc_mean, color=PALETTE[1]); mx = max(an.max(), mc_mean.max())
    axes[1].plot([0, mx], [0, mx], "k--", lw=0.8); axes[1].set_xlabel("analytic (I-Phi)^-1 (infinite horizon)")
    axes[1].set_ylabel("Monte-Carlo, 60-day horizon"); axes[1].set_title("XAI-19: analytic vs simulated")
    fig.suptitle(tag, fontweight="bold"); finish(fig, FD, "FigXAI18_19_cascade")
    print(f"  [{tag}] XAI: triggered share {np.round(var.triggered_share.values, 3).tolist()} for {types}; "
          f"pi->source-type CV acc {acc:.3f} (perm {np.mean(null):.3f}); top consumer-impact source {cf.source.iloc[0]}")

for tag, ds in SUITE.items():
    stage_xai(tag, ds)

# =========================================================================================
# XAI01-XAI20
# =========================================================================================
def live_model(tag, ds):
    """the seed-0 PROPOSED torch model (hypernetwork weights are not part of the numpy export) - refit once, cached."""
    f = CACHE / f"live_{tag}_s0.pt"
    if f.exists():
        return torch.load(f, weights_only=False)
    m = fit_named(ds, PROPOSED, seed=0, pairs=PAIRS[tag])["model"]
    torch.save(m, f)
    return m

def exact_attribution(P, ds, chunk=150):
    """contribution of every past event l to the intensity at every event k (exact for the fitted model).
    Returns spont (N,), total (N,), F[j, i] attributed share of i-events triggered by j-events, best parent and its
    day lag, and the triggered mass split by lag (1 day vs 2+ days)."""
    N, D = len(ds["times"]), ds["D"]
    t, mk, o = ds["times"], ds["marks"], ds["days"] + 1.0
    w_l = 1 + P["eta"][mk] * ds["sizes"]
    AP = P["A"][:, :, None] * P["pi"]
    spont = base_rate(P, ds, ds["days"])[np.arange(N), mk]
    total = spont.copy(); F = np.zeros((D, D)); par = np.full(N, -1); lagmass = np.zeros(2)
    best = np.zeros(N)
    for c0 in range(0, N, chunk):
        k = np.arange(c0, min(N, c0 + chunk))
        tau = t[k][:, None] - o[None, :]
        ok = (tau >= 0) & (tau < CFG["KW"])
        contrib = np.zeros((len(k), N))
        for m, (kk, rr) in enumerate(_bank(P)):
            ph = np.where(ok, gpdf_np(np.clip(tau, 0, None), kk, rr) / gcdf_np(CFG["KW"], kk, rr), 0.0)
            contrib += AP[mk[k]][:, mk, m] * ph
        contrib *= w_l[None, :]
        tot_k = spont[k] + contrib.sum(1); total[k] = tot_k
        share = contrib / tot_k[:, None]
        np.add.at(F, (mk[None, :].repeat(len(k), 0).ravel(), mk[k][:, None].repeat(N, 1).ravel()), share.ravel())
        lag = ds["days"][k][:, None] - ds["days"][None, :]
        lagmass += [contrib[lag == 1].sum(), contrib[lag >= 2].sum()]
        has = contrib.sum(1) > 0
        bp = contrib.argmax(1)
        par[k[has]] = bp[has]; best[k[has]] = (lag[np.arange(len(k)), bp])[has]
    return dict(spont=spont, total=total, F=F, parent=par, parent_lag=np.where(par >= 0, best, np.nan), lagmass=lagmass)

def anova_shares(Sm):
    """exact two-way decomposition of the D x D delay matrix (paper-1): source main effect, target main effect, pair."""
    g = Sm.mean(); r = Sm.mean(1) - g; c = Sm.mean(0) - g
    inter = Sm - g - r[:, None] - c[None, :]
    tot = float(((Sm - g) ** 2).sum()) + 1e-30
    return (c ** 2).sum() * Sm.shape[0] / tot, (r ** 2).sum() * Sm.shape[1] / tot, float((inter ** 2).sum()) / tot, r, c, inter

def stage_xai_parity(tag, ds, C):
    FD, TD = outdirs(tag)
    P = C["P"]; D = C["D"]; off = C["off"]; secs, S = C["secs"], C["S"]
    md = mean_delay_bank(P); M = len(md)
    # ---- XAI-1: hypernetwork Shapley on the expected delay of an edge ----
    m = live_model(tag, ds)
    with torch.no_grad():
        pi_live = m.pi().numpy(); src0, tgt0 = m.src.numpy().copy(), m.tgt.numpy().copy()
        W1, b1 = m.hyper[0].weight.numpy().copy(), m.hyper[0].bias.numpy().copy()
        W2, b2 = m.hyper[2].weight.numpy().copy(), m.hyper[2].bias.numpy().copy()
        lw = m.log_w.numpy().copy() if m.kmode == "resid" else np.zeros(M)
    print(f"  [{tag}] live refit vs cached seed-0: max |d pi| = {np.abs(pi_live - P['pi']).max():.2e}")
    def f_delay(X):
        z = np.tanh(X @ W1.T + b1) @ W2.T + b2 + lw
        p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        return p @ md
    dd = src0.shape[1]
    I_, J_ = np.where(off)
    X = np.hstack([tgt0[I_], src0[J_]])
    chk = np.abs(f_delay(X) - (pi_live[I_, J_] * md).sum(1)).max()
    rng = np.random.default_rng(0)
    phi = np.zeros_like(X); bidx = rng.integers(0, len(X), N_PERM_SHAP)
    for k in range(N_PERM_SHAP):
        cur = np.repeat(X[bidx[k]][None], len(X), 0); prev = f_delay(cur)
        for fi in rng.permutation(X.shape[1]):
            cur[:, fi] = X[:, fi]; new = f_delay(cur); phi[:, fi] += new - prev; prev = new
    phi /= N_PERM_SHAP
    shap = pd.DataFrame(dict(feature=[f"tgt_dim{k}" for k in range(dd)] + [f"src_dim{k}" for k in range(dd)],
                             role=["target"] * dd + ["source"] * dd, mean_abs_shapley_days=np.abs(phi).mean(0)))
    shap.round(6).to_csv(TD / "table_XAI01_shapley_dims.csv", index=False)
    for role, col, sfx in [("target", PALETTE[0], "a"), ("source", PALETTE[1], "b")]:
        sub = shap[shap.role == role].sort_values("mean_abs_shapley_days")
        bar_h(sub.mean_abs_shapley_days.values, sub.feature.values, col,
              f"Fig. XAI-1{sfx} | {tag}: {role}-embedding dimensions as drivers of edge delay\n"
              f"(Monte-Carlo Shapley, {N_PERM_SHAP} permutations; check |f - pi.delay| = {chk:.1e})", FD,
              f"XAI01{sfx}_shapley_{role}_dims", "mean |Shapley value| on the expected delay of an edge (days)", fmt="{:.2e}")
    # ---- XAI-2/3/4: exact ANOVA of the delay matrix over seeds ----
    rows, R_, C_, I_m = [], [], [], []
    for k, p in enumerate(FITS[tag]):
        a_s, a_t, a_i, r, c, inter = anova_shares(p["delay"])
        rows.append(dict(seed=k, source_pct=100 * a_s, target_pct=100 * a_t, pair_specific_pct=100 * a_i,
                         delay_sd_days=np.std(p["delay"][off])))
        R_.append(r); C_.append(c); I_m.append(inter)
    av = pd.DataFrame(rows); av.round(4).to_csv(TD / "table_XAI02_delay_anova.csv", index=False)
    mu_, sd_ = av[["source_pct", "target_pct", "pair_specific_pct"]].mean(), av[["source_pct", "target_pct", "pair_specific_pct"]].std()
    fig, ax = plt.subplots(figsize=(8.4, 5.8))
    ax.bar(range(3), mu_.values, yerr=sd_.values, capsize=6, color=[PALETTE[1], PALETTE[0], PALETTE[2]], edgecolor="black", width=0.6)
    for k, v in enumerate(mu_.values):
        ax.text(k, v + sd_.values[k] + 1, f"{v:.1f}%", ha="center", fontsize=12)
    ax.set_xticks(range(3)); ax.set_xticklabels(["source main effect\n(who sends)", "target main effect\n(who receives)",
                                                 "pair-specific\n(edge-conditioned)"])
    ax.set_ylim(0, max(mu_.values) * 1.3 + 5); ax.set_ylabel("share of edge-delay variance (%)")
    ax.set_title(f"Fig. XAI-2 | {tag}: what explains differences in edge delay? (exact two-way decomposition, "
                 f"{len(FITS[tag])} seeds)\nspread of edge delays across edges: sd = {av.delay_sd_days.mean():.3f} days")
    finish(fig, FD, "XAI02_timing_variance_decomposition")
    r_m, c_m, i_m = np.mean(R_, 0), np.mean(C_, 0), np.mean(I_m, 0)
    for vals, sfx, role in [(np.array([c_m[C["sidx"][s]].mean() for s in secs]), "a", "source"),
                            (np.array([r_m[C["sidx"][s]].mean() for s in secs]), "b", "target")]:
        o = np.argsort(vals)
        bar_h(vals[o], np.array(secs)[o], [C["scol"][secs[k]] for k in o],
              f"Fig. XAI-3{sfx} | {tag}: event-type {role} effect on edge delay (positive = slower edges)", FD,
              f"XAI03{sfx}_sector_{role}_effect", "shift of expected delay vs network mean (days)", fmt="{:+.4f}", symmetric=True)
    heat(type_block(i_m, C), secs, secs, f"Fig. XAI-4 | {tag}: pair-specific delay beyond sender and receiver effects",
         FD, "XAI04_pair_interaction_heatmap", "interaction in expected delay (days)", cmap="RdBu_r", fmt="{:+.3f}",
         symmetric=True, xlab="target event type", ylab="source event type")
    # ---- XAI-5..11: exact event attribution ----
    at = exact_attribution(P, ds)
    trig = at["total"] - at["spont"]
    ms = at["spont"].sum() / at["total"].sum(); m1, m2 = at["lagmass"] / at["total"].sum()
    dec = pd.DataFrame(dict(component=["spontaneous (baseline mu(t))", "triggered, 1-day lag", "triggered, 2+ day lag"],
                            pct_intensity_mass=100 * np.array([ms, m1, m2])))
    dec.round(3).to_csv(TD / "table_XAI05_branching_decomposition.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.4, 6))
    ax.bar(range(3), dec.pct_intensity_mass, color=["#9e9e9e", PALETTE[3], PALETTE[0]], edgecolor="black", width=0.6)
    for k, v in enumerate(dec.pct_intensity_mass):
        ax.text(k, v + 1, f"{v:.1f}%", ha="center", fontsize=12)
    ax.set_xticks(range(3)); ax.set_xticklabels(["spontaneous\n(baseline)", "triggered\n1-day lag", "triggered\n2+ day lag"])
    ax.set_ylim(0, dec.pct_intensity_mass.max() * 1.2); ax.set_ylabel("share of total intensity mass at events (%)")
    ax.set_title(f"Fig. XAI-5 | {tag}: branching decomposition of disruption events (exact, seed-0 model)\n"
                 "same-day triggering is 0 by construction: excitation starts at the next day boundary")
    finish(fig, FD, "XAI05_branching_decomposition")
    tf = 1 - at["spont"] / at["total"]
    sec_tf = np.array([tf[C["et"][ds["marks"]] == s].mean() if (C["et"][ds["marks"]] == s).any() else np.nan for s in secs])
    o = np.argsort(sec_tf)
    bar_h(100 * sec_tf[o], np.array(secs)[o], [C["scol"][secs[k]] for k in o],
          f"Fig. XAI-6 | {tag}: triggered share of disruption events by event type (target type)", FD,
          "XAI06_triggered_share_by_sector", "share of event intensity that is not spontaneous (%)", fmt="{:.1f}%")
    pl = at["parent_lag"][np.isfinite(at["parent_lag"])]
    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    ax.hist(pl[pl <= 30], bins=np.arange(0.5, 31.5), color=PALETTE[0], edgecolor="white")
    ax.axvline(np.median(pl), color=PALETTE[1], lw=2.4, ls="--", label=f"median = {np.median(pl):.0f} days")
    ax.set_xlabel("days between an event and its most likely parent event"); ax.set_ylabel("number of events"); ax.legend()
    ax.set_title(f"Fig. XAI-7 | {tag}: most-likely-parent delay ({len(pl)} events with a parent)")
    finish(fig, FD, "XAI07_parent_delay")
    F = at["F"]; Fo = F.copy(); np.fill_diagonal(Fo, 0)
    Fs = np.array([[F[np.ix_(C["sidx"][a], C["sidx"][b])].sum() for b in secs] for a in secs])
    Fs_pct = 100 * Fs / max(F.sum(), 1e-12)
    pd.DataFrame(Fs_pct, index=[f"from {s}" for s in secs], columns=[f"to {s}" for s in secs]).round(3).to_csv(
        TD / "table_XAI08_attribution_flow_type.csv")
    heat(Fs_pct, secs, secs, f"Fig. XAI-8 | {tag}: where does triggered intensity come from? (% of all triggered mass)",
         FD, "XAI08_attribution_flow_heatmap", "% of total triggered intensity", cmap="magma_r", fmt="{:.1f}",
         xlab="target event type", ylab="source event type")
    # XAI-9 type ring
    G = nx.DiGraph(); G.add_nodes_from(range(S))
    vals = [Fs_pct[a, b] for a in range(S) for b in range(S) if a != b and Fs_pct[a, b] > 0]
    thr = np.quantile(vals, 0.5) if vals else np.inf
    for a in range(S):
        for b in range(S):
            if a != b and Fs_pct[a, b] >= thr:
                G.add_edge(a, b, w=Fs_pct[a, b])
    pos = {k: np.array([np.cos(2 * np.pi * k / S + np.pi / 2), np.sin(2 * np.pi * k / S + np.pi / 2)]) for k in range(S)}
    outv = np.array([Fs_pct[a].sum() - Fs_pct[a, a] for a in range(S)])
    sz = minmax(outv, 1500, 4500)
    fig, ax = plt.subplots(figsize=(10.5, 9.5))
    if G.number_of_edges():
        ew = np.array([G[u][v]["w"] for u, v in G.edges]); cmap = matplotlib.colormaps["plasma"]
        nrm = Normalize(ew.min(), ew.max() + 1e-12)
        nx.draw_networkx_edges(G, pos, ax=ax, edge_color=[cmap(nrm(w)) for w in ew], width=1 + 9 * ew / ew.max(),
                               arrowsize=24, node_size=list(sz), connectionstyle="arc3,rad=0.18")
        sm = ScalarMappable(cmap=cmap, norm=nrm); sm.set_array([])
        fig.colorbar(sm, ax=ax, fraction=0.035).set_label("% of triggered intensity", fontweight="bold")
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=[C["scol"][s] for s in secs], node_size=list(sz), edgecolors="black", linewidths=1.8)
    for k in range(S):
        stroke_text(ax, pos[k][0], pos[k][1], secs[k], fs=11)
    ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.45, 1.45); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(f"Fig. XAI-9 | {tag}: event-type attribution network (arrow = source -> target type, above-median flows;\n"
                 "node size = outgoing attributed mass)")
    finish(fig, FD, "XAI09_attribution_flow_network")
    draw_contagion_graph(ds, Fo.T, f"Fig. XAI-10 | {tag}: node attribution network (top 5% parent -> child links)", FD,
                         "XAI10_firm_attribution_network", top_frac=0.05, layout="spring", size_vals=Fo.sum(1),
                         size_name="intensity attributed to the node's events", edge_cname="attributed intensity share")
    tf_n = np.array([tf[ds["marks"] == i].mean() if (ds["marks"] == i).any() else np.nan for i in range(D)])
    ok = np.isfinite(tf_n)
    fig, ax = plt.subplots(figsize=(9.6, 7.4))
    ax.scatter(C["nj"][ok], 100 * tf_n[ok], c=[C["scol"][C["et"][i]] for i in np.where(ok)[0]], s=140, edgecolors="black", zorder=3)
    for i in sorted(set(np.argsort(-np.nan_to_num(tf_n))[:8].tolist() + np.argsort(-C["nj"])[:5].tolist())):
        stroke_text(ax, C["nj"][i], 100 * tf_n[i] + 0.4, C["lab"][i], fs=7.5)
    ax.set_xlabel("number of events of the node"); ax.set_ylabel("triggered share of its events (%)")
    ax.set_title(f"Fig. XAI-11 | {tag}: event frequency vs triggered share"); legend_side(ax, C)
    finish(fig, FD, "XAI11_firm_triggered_vs_events")
    # ---- XAI-12/13 counterfactual cascade influence ----
    Phis = np.mean([p["Phi"] for p in FITS[tag]], 0)
    rho = np.abs(np.linalg.eigvals(Phis)).max()
    if rho < 1:
        raw = C["nj"] * (np.linalg.inv(np.eye(D) - Phis).sum(0) - 1.0)
        cf = 100 * raw / raw.sum()
        cfd = pd.DataFrame(dict(node=C["lab"], etype=C["et"], events=C["nj"].astype(int), systemic_influence_pct=cf)
                           ).sort_values("systemic_influence_pct", ascending=False)
        cfd.round(3).to_csv(TD / "table_XAI12_counterfactual.csv", index=False)
        d = cfd.head(15).iloc[::-1]
        bar_h(d.systemic_influence_pct.values, d.node.values, [C["scol"][e] for e in d.etype],
              f"Fig. XAI-12 | {tag}: counterfactual cascade influence (events x descendants, rho = {rho:.3f})", FD,
              "XAI12_counterfactual_influence_firms", "share of all downstream triggered events (%)", fmt="{:.1f}%")
        sc = np.array([cf[C["sidx"][s]].sum() for s in secs]); o = np.argsort(sc)
        bar_h(sc[o], np.array(secs)[o], [C["scol"][secs[k]] for k in o],
              f"Fig. XAI-13 | {tag}: counterfactual cascade influence by event type", FD,
              "XAI13_counterfactual_influence_sectors", "share of all downstream triggered events (%)", fmt="{:.1f}%")
        node_vec, node_name = cf, "counterfactual influence (%)"
    else:
        print(f"  [{tag}] rho = {rho:.3f} >= 1: counterfactual figures skipped"); node_vec, node_name = Phis.sum(0), "out-strength"
    delay_m = np.mean([p["delay"] for p in FITS[tag]], 0)
    draw_contagion_graph(ds, Phis, f"Fig. XAI-14 | {tag}: cascade network (width = Phi, colour = expected delay, "
                         f"size = {node_name})", FD, "XAI14_cascade_network", top_frac=0.04, layout="spring",
                         size_vals=node_vec, size_name=node_name, edge_cvals=delay_m, edge_cname="expected delay (days)")
    dv = delay_m[off]; q25, q75 = np.quantile(dv, [0.25, 0.75])
    for which, sfx, cond in [("fast", "a", delay_m <= q25), ("slow", "b", delay_m >= q75)]:
        Wc = np.where(cond & off, Phis, 0); v = np.sort(Wc[Wc > 0])[::-1]
        if len(v) == 0:
            continue
        draw_contagion_graph(ds, Wc, f"Fig. XAI-15{sfx} | {tag}: {which} excitation channels "
                             f"(delay {'<=' if which == 'fast' else '>='} {q25 if which == 'fast' else q75:.2f} days = "
                             f"{'lower' if which == 'fast' else 'upper'} quartile; 26 strongest)", FD,
                             f"XAI15{sfx}_{which}_channels", threshold=v[min(25, len(v) - 1)], layout="spring",
                             size_vals=node_vec, size_name=node_name, edge_cvals=delay_m, edge_cname="expected delay (days)")
    # ---- XAI-16..20 timing roles ----
    def role_profiles(Pp):
        A_ = np.where(off, Pp["Phi"], 0)
        out_p = np.einsum("ij,ijm->jm", A_, Pp["pi"]) / np.maximum(A_.sum(0), 1e-12)[:, None]
        in_p = np.einsum("ij,ijm->im", A_, Pp["pi"]) / np.maximum(A_.sum(1), 1e-12)[:, None]
        return out_p, in_p
    prof = [role_profiles(p) for p in FITS[tag]]
    po, pi_ = np.mean([p[0] for p in prof], 0), np.mean([p[1] for p in prof], 0)
    d_out, d_in = po @ md, pi_ @ md
    pd.DataFrame(dict(node=C["lab"], etype=C["et"], out_delay=d_out, in_delay=d_in,
                      **{f"out_comp{k}_{md[k]:.1f}d": po[:, k] for k in range(M)},
                      **{f"in_comp{k}_{md[k]:.1f}d": pi_[:, k] for k in range(M)})).round(5).to_csv(
        TD / "table_XAI16_timing_roles.csv", index=False)
    fig, ax = plt.subplots(figsize=(9.6, 7.8))
    ax.scatter(d_out, d_in, c=[C["scol"][e] for e in C["et"]], s=minmax(Phis.sum(0), 100, 900), edgecolors="black", zorder=3)
    lim = [min(d_out.min(), d_in.min()), max(d_out.max(), d_in.max())]; pad = 0.05 * (lim[1] - lim[0] + 1e-9)
    ax.plot([lim[0] - pad, lim[1] + pad], [lim[0] - pad, lim[1] + pad], "k--", lw=1.4)
    for k in np.argsort(-np.abs(d_out - d_in))[:12]:
        stroke_text(ax, d_out[k], d_in[k], C["lab"][k], fs=7.5)
    ax.set_xlabel("expected delay of the node's OUTGOING edges (days, Phi-weighted)")
    ax.set_ylabel("expected delay of the node's INCOMING edges (days, Phi-weighted)")
    ax.set_title(f"Fig. XAI-16 | {tag}: nodes in timing space: how fast it sends vs receives (size = out-strength)")
    legend_side(ax, C); finish(fig, FD, "XAI16_firm_timing_roles")
    for prof_n, sfx, role in [(po, "a", "outgoing"), (pi_, "b", "incoming")]:
        ps = np.array([prof_n[C["sidx"][s]].mean(0) for s in secs]); order = np.argsort(ps @ md)
        fig, ax = plt.subplots(figsize=(10.4, 6.4)); left = np.zeros(S)
        cm = matplotlib.colormaps["viridis"]
        for c in range(M):
            v = ps[order, c]
            ax.barh(range(S), v, left=left.copy(), color=cm(c / max(M - 1, 1)), edgecolor="black",
                    label=f"Gamma({P['bk'][c]:g}, {P['br'][c]:.2f}): mean lag {md[c]:.1f} d")
            for k, x in enumerate(v):
                if x >= 0.07:
                    stroke_text(ax, left[k] + x / 2, k, f"{100 * x:.0f}%", fs=9)
            left += v
        ax.set_yticks(range(S)); ax.set_yticklabels(np.array(secs)[order]); ax.set_xlim(0, 1)
        ax.set_xlabel("share of the timing mixture"); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8)
        ax.set_title(f"Fig. XAI-17{sfx} | {tag}: timing mixture of each event type's {role} edges "
                     f"({len(FITS[tag])}-seed mean; fastest at bottom)")
        finish(fig, FD, f"XAI17{sfx}_sector_{'source' if sfx == 'a' else 'target'}_timing_mixture")
    Zf = StandardScaler().fit_transform(np.hstack([po, pi_]))
    pca = PCA(2, random_state=0); Yp = pca.fit_transform(Zf)
    codes = np.array([secs.index(s) for s in C["et"]])
    sil = silhouette_score(Zf, codes) if S > 1 else np.nan
    rs = np.random.default_rng(0)
    null = np.array([silhouette_score(Zf, rs.permutation(codes)) for _ in range(N_PERM_SIL)])
    p_sil = (1 + (null >= sil).sum()) / (N_PERM_SIL + 1)
    Zc = np.array([Zf[C["sidx"][s]].mean(0) for s in secs]); dist = cdist(Zc, Zc)
    pd.DataFrame([dict(silhouette=sil, null_mean=null.mean(), p_value=p_sil, permutations=N_PERM_SIL,
                       pc1_var=pca.explained_variance_ratio_[0], pc2_var=pca.explained_variance_ratio_[1])]).round(5).to_csv(
        TD / "table_XAI19_type_separation.csv", index=False)
    fig, ax = plt.subplots(figsize=(11, 8.6))
    for s in secs:
        mm = C["sidx"][s]
        ax.scatter(Yp[mm, 0], Yp[mm, 1], s=170, color=C["scol"][s], edgecolors="black", zorder=3, label=s)
        ax.scatter(Yp[mm, 0].mean(), Yp[mm, 1].mean(), marker="X", s=300, color=C["scol"][s], edgecolors="black", zorder=4)
    for k in range(D):
        stroke_text(ax, Yp[k, 0], Yp[k, 1] + 0.12, C["lab"][k], fs=6.5)
    ax.set_xlabel(f"PC1 ({100 * pca.explained_variance_ratio_[0]:.1f}%)"); ax.set_ylabel(f"PC2 ({100 * pca.explained_variance_ratio_[1]:.1f}%)")
    ax.legend(title="event type (X = centroid)", fontsize=8)
    ax.set_title(f"Fig. XAI-18 | {tag}: nodes in timing space (sender + receiver mixtures)\n"
                 f"event-type silhouette = {sil:.3f} (permutation p = {p_sil:.3g})")
    finish(fig, FD, "XAI18_timing_space_pca")
    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    ax.hist(null, bins=40, color=PALETTE[0], alpha=0.6, density=True, edgecolor="white", label=f"{N_PERM_SIL} label permutations")
    ax.axvline(sil, color=PALETTE[1], lw=3.2, label=f"observed = {sil:.3f}")
    ax.axvline(null.mean(), color="black", lw=2, ls="--", label=f"null mean = {null.mean():.3f}")
    ax.set_xlabel("silhouette of event-type labels in timing space"); ax.set_ylabel("null density"); ax.legend()
    ax.set_title(f"Fig. XAI-19 | {tag}: do event types separate in timing space beyond chance? (p = {p_sil:.4g})")
    finish(fig, FD, "XAI19_sector_separation_null")
    heat(dist, secs, secs, f"Fig. XAI-20 | {tag}: distance between event-type timing centroids (standardised units)",
         FD, "XAI20_sector_timing_distance", "Euclidean distance", fmt="{:.2f}")
    print(f"  [{tag}] XAI: spontaneous {100 * ms:.1f}% | 1-day {100 * m1:.1f}% | 2+ day {100 * m2:.1f}%; delay ANOVA "
          f"source/target/pair = {mu_.values.round(1).tolist()}%; timing silhouette {sil:.3f} (p={p_sil:.3f})")

for tag, ds in SUITE.items():
    stage_xai_parity(tag, ds, ctx(tag, ds))
print("--- OUTPUT of this step --- XAI tables and figures (incl. XAI01-XAI20) saved")

# ############################################################
# STEP 27: XAI EXPERIMENTS E1-E5 (are the explanations real or artefacts?)
# ############################################################
# ============================================================
# STEP 27: XAI EXPERIMENTS
# ============================================================
def with_A(P, A):
    P2 = dict(P); P2["A"] = A; P2["Phi"] = A * (1 + P["eta"])[None, :]
    return P2

def test_ll(P, ds):
    return window_ll_np(P, ds, ds["Tc"], ds["T"])

def e1_fit(tag, ds, js):
    """PROPOSED refit on re-jittered within-day order (cached; reused below for E1a-E1d)."""
    f = CACHE / f"e1_{tag}_j{js}.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))
    P2 = export(fit_named(rejitter(ds, js), PROPOSED, seed=0)); pickle.dump(P2, open(f, "wb"))
    return P2

def stage_E(tag, ds):
    FD, TD = outdirs(tag)
    P = P_MAIN[tag]; D = ds["D"]; od = offdiag(D)
    base = test_ll(P, ds)
    rng = np.random.default_rng(0)
    # E1
    rows = []
    Q0 = P["Phi"].copy(); np.fill_diagonal(Q0, 0)
    for js in [1, 2, 3]:
        # d2 = rejitter(ds, js)
        # P2 = export(fit_named(d2, PROPOSED, seed=0))
        P2 = e1_fit(tag, ds, js)                       # same fit, now cached for E1a-E1d
        Q = P2["Phi"].copy(); np.fill_diagonal(Q, 0)
        rows.append(dict(jitter_seed=js, test_ll=P2["test_ll"], phi_spearman=stats.spearmanr(Q0[od], Q[od])[0],
                         top10_jaccard=len(top_edges(P["Phi"]) & top_edges(P2["Phi"])) / len(top_edges(P["Phi"]) | top_edges(P2["Phi"]))))
    e1 = pd.DataFrame(rows); e1.round(4).to_csv(TD / "table_E1_within_day_order.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(e1.jitter_seed.astype(str), e1.phi_spearman, color=PALETTE[0], label="Spearman of Phi vs original")
    ax.plot(e1.jitter_seed.astype(str), e1.top10_jaccard, "o-", color=PALETTE[1], label="top-10 edge Jaccard")
    ax.set_ylim(0, 1.05); ax.set_xlabel("re-jitter seed"); ax.legend(fontsize=8)
    ax.set_title(f"Fig. E1 | {tag}: within-day order randomised (test LL {e1.test_ll.mean():.4f} vs {base:.4f})")
    finish(fig, FD, "FigE1_within_day_order")
    # E2
    rows = [dict(variant="original", test_ll=base)]
    rows.append(dict(variant="(a) transpose A (swap roles)", test_ll=test_ll(with_A(P, P["A"].T.copy()), ds)))
    P2b = dict(P); P2b["pi"] = P["pi"].transpose(1, 0, 2).copy()      # kernel of j->i used for i->j
    rows.append(dict(variant="(b) transpose kernel weights pi (swap delay roles)", test_ll=test_ll(P2b, ds)))
    pi2 = P["pi"].copy(); I_, J_ = np.where(od); perm = rng.permutation(len(I_))
    pi2[I_, J_] = P["pi"][I_[perm], J_[perm]]
    P2 = dict(P); P2["pi"] = pi2
    rows.append(dict(variant="(c) permute pi across edges", test_ll=test_ll(P2, ds)))
    P3 = dict(P); P3["eta"] = rng.permutation(P["eta"])
    rows.append(dict(variant="(d) shuffle eta across nodes", test_ll=test_ll(P3, ds)))
    e2 = pd.DataFrame(rows); e2["drop"] = e2.test_ll - base
    e2.round(5).to_csv(TD / "table_E2_role_swap.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.barh(e2.variant[::-1], e2["drop"][::-1], color=PALETTE[0]); ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("change in test LL / event"); ax.set_title(f"Fig. E2 | {tag}: role-swap tests")
    finish(fig, FD, "FigE2_role_swap")
    # E3
    M = P["pi"].shape[2]
    Hn = -(P["pi"] * np.log(P["pi"] + 1e-12)).sum(2) / np.log(M)
    Q = P["Phi"].copy(); np.fill_diagonal(Q, 0)
    rs = stats.spearmanr(Hn[od], Q[od])
    e3 = pd.DataFrame([dict(mean_norm_entropy=Hn[od].mean(), sd=Hn[od].std(), frac_below_0_5=(Hn[od] < 0.5).mean(),
                            spearman_entropy_vs_phi=rs[0], p=rs[1])])
    e3.round(4).to_csv(TD / "table_E3_entropy.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(Hn[od], bins=30, color=PALETTE[0]); axes[0].axvline(1, color="k", ls="--")
    axes[0].set_xlabel("normalised entropy of pi_ij (1 = uniform)"); axes[0].set_title("E3a: kernel-choice entropy")
    axes[1].scatter(Q[od], Hn[od], s=5, alpha=0.5, color=PALETTE[1]); axes[1].set_xlabel("Phi[i, j]")
    axes[1].set_ylabel("normalised entropy"); axes[1].set_title(f"E3b: entropy vs strength (rho={rs[0]:.2f})")
    fig.suptitle(f"Fig. E3 | {tag}", fontweight="bold"); finish(fig, FD, "FigE3_entropy")
    # E4
    order = np.argsort(Q.ravel())[::-1]
    nz = od.ravel()
    order = [f for f in order if nz[f]]
    ks = [0, 1, 2, 5, 10, 20, 40]
    rows = []
    for k in ks:
        A1 = P["A"].copy(); A1.ravel()[order[:k]] = 0
        rnd = []
        for r_ in range(5):
            A2 = P["A"].copy(); A2.ravel()[rng.choice(order, k, replace=False)] = 0
            rnd.append(test_ll(with_A(P, A2), ds))
        rows.append(dict(k=k, top_removed=test_ll(with_A(P, A1), ds), random_removed_mean=np.mean(rnd), random_sd=np.std(rnd)))
    e4 = pd.DataFrame(rows); e4.round(5).to_csv(TD / "table_E4_faithfulness.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(e4.k, e4.top_removed, "o-", label="remove top-k edges", color=PALETTE[1])
    ax.errorbar(e4.k, e4.random_removed_mean, yerr=e4.random_sd, marker="s", label="remove k random edges", color="grey", capsize=3)
    ax.set_xlabel("edges removed k"); ax.set_ylabel("test LL / event"); ax.legend()
    ax.set_title(f"Fig. E4 | {tag}: faithfulness of the edge ranking"); finish(fig, FD, "FigE4_faithfulness")
    # E5
    rows = [dict(variant="full", test_ll=base)]
    A = P["A"]
    rows.append(dict(variant="(a) self-excitation only", test_ll=test_ll(with_A(P, np.diag(np.diag(A))), ds)))
    rows.append(dict(variant="(b) cross-excitation only", test_ll=test_ll(with_A(P, A * od), ds)))
    rows.append(dict(variant="no excitation", test_ll=test_ll(with_A(P, np.zeros_like(A)), ds)))
    tiers = np.array(ds["tier"])
    for a in dict.fromkeys(ds["tier"]):
        for b in dict.fromkeys(ds["tier"]):
            m = np.outer(tiers == a, tiers == b) & od
            if m.sum() and Q[m].sum() > 0.05 * Q.sum():
                rows.append(dict(variant=f"(c) drop channel {b}->{a}", test_ll=test_ll(with_A(P, np.where(m, 0, A)), ds)))
    S = NET[tag]["sig"]
    rows.append(dict(variant="(d) significant cross edges + self only", test_ll=test_ll(with_A(P, np.where(S | ~od, A, 0)), ds)))
    e5 = pd.DataFrame(rows); e5["change"] = e5.test_ll - base
    e5.round(5).to_csv(TD / "table_E5_edge_ablation.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 0.35 * len(e5) + 1.5))
    ax.barh(e5.variant[::-1], e5.change[::-1], color=PALETTE[2]); ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("change in test LL / event"); ax.set_title(f"Fig. E5 | {tag}: edge ablation by structure")
    finish(fig, FD, "FigE5_edge_ablation")
    print(f"  [{tag}] E1 phi Spearman {e1.phi_spearman.mean():.3f}; E2 drops {np.round(e2['drop'].values[1:], 4).tolist()}; "
          f"E4 top-10 removed {e4.top_removed[e4.k == 10].iloc[0] - base:+.4f} vs random {e4.random_removed_mean[e4.k == 10].iloc[0] - base:+.4f}")

for tag, ds in SUITE.items():
    stage_E(tag, ds)

# =========================================================================================
# E1a-E5d
# =========================================================================================
def e1_metrics(P, ds, k):
    T_, S_, _ = gauge_fix(P)
    nmi = lambda X: normalized_mutual_info_score(ds["etype"], KMeans(k, n_init=10, random_state=0).fit_predict(X))
    Q = P["Phi"].copy(); np.fill_diagonal(Q, 0)
    return dict(ll=P["test_ll"], nmi_transmitter=nmi(S_), nmi_receiver=nmi(T_),
                role_asym_r=float(np.corrcoef(pdist(S_), pdist(T_))[0, 1]),
                rho_idx=float(stats.spearmanr(Q.sum(0), np.arange(ds["D"]))[0]))

def strip_panel(items, ylabel, title, FD, name, fmt="{:.3f}"):
    fig, ax = plt.subplots(figsize=(1.9 * len(items) + 3.4, 5.8))
    for k, (lab, vals, col) in enumerate(items):
        vals = np.asarray(vals, float)
        xs = k + (np.linspace(-0.14, 0.14, len(vals)) if len(vals) > 1 else np.zeros(1))
        ax.hlines(vals.mean(), k - 0.32, k + 0.32, color=col, lw=4.5, zorder=2)
        ax.scatter(xs, vals, s=90, color=col, edgecolors="black", zorder=3)
        ax.text(k + 0.36, vals.mean(), fmt.format(vals.mean()), va="center", fontsize=10)
    ax.set_xticks(range(len(items))); ax.set_xticklabels([i[0] for i in items], fontsize=9.5)
    ax.set_xlim(-0.6, len(items) - 0.1); ax.set_ylabel(ylabel); ax.set_title(title)
    finish(fig, FD, name)

def stage_E_parity(tag, ds, C):
    FD, TD = outdirs(tag)
    D, off, secs, S = C["D"], C["off"], C["secs"], C["S"]
    k = len(secs)
    cache = ll_cache(tag, ds, C["P"])
    chk = abs(fast_ll(C["P"], ds, cache) - window_ll_np(C["P"], ds, ds["Tc"], ds["T"]))
    print(f"  [{tag}] fast evaluator check |dLL| = {chk:.2e}")
    assert chk < 1e-6, "fast evaluator disagrees with window_ll_np"
    # ---- E1 within-day order ----
    base = pd.DataFrame([e1_metrics(p, ds, k) for p in FITS[tag]])
    rand = pd.DataFrame([e1_metrics(e1_fit(tag, ds, js), ds, k) for js in range(1, N_E1 + 1)])
    summ = []
    for mcol in base.columns:
        t_, p_ = stats.ttest_ind(base[mcol], rand[mcol], equal_var=False)
        summ.append(dict(metric=mcol, original_mean=base[mcol].mean(), random_order_mean=rand[mcol].mean(), welch_t=t_, welch_p=p_))
    summ = pd.DataFrame(summ); summ.round(5).to_csv(TD / "table_E1_order_summary.csv", index=False)
    pv = summ.set_index("metric").welch_p
    it = lambda c: [(f"original order\n({len(base)} seeds)", base[c], PALETTE[0]),
                    (f"random within-day\norder ({len(rand)} draws)", rand[c], PALETTE[1])]
    strip_panel(it("ll"), "test LL / event", f"Fig. E1a | {tag}: test LL under randomised within-day order (Welch p = {pv['ll']:.3g})",
                FD, "E1a_order_heldout_ll", fmt="{:.4f}")
    strip_panel([("transmitter\noriginal", base.nmi_transmitter, PALETTE[0]), ("transmitter\nrandom", rand.nmi_transmitter, PALETTE[1]),
                 ("receiver\noriginal", base.nmi_receiver, PALETTE[7]), ("receiver\nrandom", rand.nmi_receiver, PALETTE[3])],
                "event-type recovery NMI (KMeans on embedding)",
                f"Fig. E1b | {tag}: event-type recovery under random order (Welch p: transmitter {pv['nmi_transmitter']:.3g}, "
                f"receiver {pv['nmi_receiver']:.3g})", FD, "E1b_order_sector_nmi")
    strip_panel(it("role_asym_r"), "corr. of source vs target geometry",
                f"Fig. E1c | {tag}: transmitter/receiver role asymmetry r (Welch p = {pv['role_asym_r']:.3g})", FD,
                "E1c_order_role_asymmetry")
    strip_panel(it("rho_idx"), "Spearman (out-strength, node index)",
                f"Fig. E1d | {tag}: node-index artefact diagnostic (Welch p = {pv['rho_idx']:.3g})", FD,
                "E1d_order_index_diagnostic", fmt="{:+.3f}")
    # ---- E2 per-node role swap (no refit; kernel weights pi held at the fitted values) ----
    sp = lambda x: np.logaddexp(0, x)
    rs_all, ctrl_all = [], []
    rngE = np.random.default_rng(0)
    for p in FITS[tag]:
        c_p = cache if np.allclose(p["br"], C["P"]["br"]) else ll_cache(tag, ds, p)
        b0 = fast_ll(p, ds, c_p)
        s_self = np.diag(p["A"]) - sp(np.diag(p["tgt"] @ p["src"].T) + p["gain"])
        def A_of(tg, sr):
            return sp(tg @ sr.T + p["gain"]) + np.diag(s_self)
        rs, ct = np.zeros(D), np.zeros(D)
        for j in range(D):
            tg, sr = p["tgt"].copy(), p["src"].copy(); tg[j], sr[j] = p["src"][j], p["tgt"][j]
            rs[j] = fast_ll(with_(p, A=A_of(tg, sr)), ds, c_p) - b0
            r = rngE.choice(np.setdiff1d(np.arange(D), [j]))
            tg, sr = p["tgt"].copy(), p["src"].copy()
            tg[[j, r]], sr[[j, r]] = p["tgt"][[r, j]], p["src"][[r, j]]
            ct[j] = fast_ll(with_(p, A=A_of(tg, sr)), ds, c_p) - b0
        rs_all.append(rs); ctrl_all.append(ct)
    rs_m, rs_s, ct_m = np.mean(rs_all, 0), np.std(rs_all, 0), np.mean(ctrl_all, 0)
    pd.DataFrame(dict(node=C["lab"], etype=C["et"], delta_ll_role_swap=rs_m, sd=rs_s, delta_ll_exchange=ct_m)).round(6).to_csv(
        TD / "table_E2_role_swap_per_node.csv", index=False)
    pick = np.argsort(rs_m); pick = pick if D <= 16 else np.concatenate([pick[:8], pick[-8:]])
    fig, ax = plt.subplots(figsize=(9.4, 0.42 * len(pick) + 1.8))
    y = np.arange(len(pick))
    ax.barh(y, rs_m[pick], xerr=rs_s[pick], color=[C["scol"][C["et"][j]] for j in pick], edgecolor="black", capsize=3)
    for r_, j in enumerate(pick):
        ax.text(rs_m[j], r_, f" {rs_m[j]:+.5f} ", va="center", ha="left" if rs_m[j] >= 0 else "right", fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels(C["lab"][pick], fontsize=9); ax.axvline(0, color="black", lw=1.2)
    if D > 16:
        ax.axhline(7.5, color="#888", ls="--")
    lim = float(np.abs(rs_m[pick]).max() + rs_s[pick].max()) * 1.4 + 1e-9; ax.set_xlim(-lim, lim)
    ax.set_xlabel("change in test LL / event after swapping the node's source and target embeddings")
    ax.set_title(f"Fig. E2a | {tag}: role-swap counterfactual, 8 most harmful + 8 most helpful nodes "
                 f"({len(FITS[tag])}-seed mean +- sd)")
    legend_side(ax, C); finish(fig, FD, "E2a_role_swap_per_node")
    fig, ax = plt.subplots(figsize=(9.2, 7.8))
    ax.scatter(ct_m, rs_m, c=[C["scol"][e] for e in C["et"]], s=130, edgecolors="black", zorder=3)
    lim = [min(ct_m.min(), rs_m.min(), 0), max(ct_m.max(), rs_m.max(), 0)]; pad = 0.05 * (lim[1] - lim[0] + 1e-9)
    ax.plot([lim[0] - pad, lim[1] + pad], [lim[0] - pad, lim[1] + pad], "k--", lw=1.4, label="equal damage")
    ax.axhline(0, color="#777", lw=0.8); ax.axvline(0, color="#777", lw=0.8)
    for j in np.argsort(rs_m)[:8]:
        stroke_text(ax, ct_m[j], rs_m[j], C["lab"][j], fs=7)
    ax.set_xlabel("change in LL: exchange the node's embeddings with a random node (reference)")
    ax.set_ylabel("change in LL: swap the node's source and target roles"); ax.legend(loc="lower right")
    ax.set_title(f"Fig. E2b | {tag}: role-swap damage vs identity-exchange reference"); legend_side(ax, C)
    finish(fig, FD, "E2b_role_swap_vs_exchange")
    sv = np.array([rs_m[C["sidx"][s]].mean() for s in secs]); o = np.argsort(sv)
    bar_h(sv[o], np.array(secs)[o], [C["scol"][secs[k_]] for k_ in o], f"Fig. E2c | {tag}: role-swap counterfactual by event type",
          FD, "E2c_role_swap_by_sector", "mean change in test LL / event", fmt="{:+.5f}", symmetric=True)
    Q = C["P"]["Phi"].copy(); np.fill_diagonal(Q, 0)
    fig, ax = plt.subplots(figsize=(9.8, 8))
    ax.scatter(Q.sum(0), Q.sum(1), s=minmax(np.abs(rs_m), 80, 1500), c=[C["scol"][e] for e in C["et"]], edgecolors="black", zorder=3)
    lim = [min(Q.sum(0).min(), Q.sum(1).min()) * 0.95, max(Q.sum(0).max(), Q.sum(1).max()) * 1.05]
    ax.plot(lim, lim, "k--", lw=1.4)
    for j in np.argsort(rs_m)[:10]:
        stroke_text(ax, Q.sum(0)[j], Q.sum(1)[j], C["lab"][j], fs=7)
    ax.set_xlabel("out-strength (transmitter)"); ax.set_ylabel("in-strength (receiver)")
    ax.set_title(f"Fig. E2d | {tag}: strength roles and role-swap damage (marker size = |change in LL|)")
    legend_side(ax, C); finish(fig, FD, "E2d_role_swap_node_map")
    # ---- E3 kernel entropy ----
    ent = np.mean([entropy_pi(p) for p in FITS[tag]], 0)
    o = type_order(ds); Eo = ent.T[np.ix_(o, o)]
    fig = plt.figure(figsize=(12, 11)); ax = fig.add_subplot(111)
    excitation_panel(ax, fig, ds, ent, f"Fig. E3a | {tag}: normalised entropy of every edge's timing mixture "
                     f"({len(FITS[tag])}-seed mean; 1 = uniform)", vmax=1.0, cbar_label="normalised mixture entropy")
    finish(fig, FD, "E3a_entropy_heatmap_firms")
    e_ = ent[off]
    dev = np.mean([np.abs(p["pi"] - p["pi"][off].mean(0)).max() for p in FITS[tag]])
    fig, ax = plt.subplots(figsize=(9, 5.8))
    ax.hist(e_, bins=40, color=PALETTE[7], edgecolor="black", lw=0.5)
    ax.axvline(1.0, color=PALETTE[1], lw=3, label="uniform mixture (entropy = 1)")
    ax.axvline(e_.mean(), color="black", lw=2.2, ls="--", label=f"mean = {e_.mean():.4f}")
    ax.set_yscale("log")
    ax.text(0.03, 0.95, f"edges with entropy >= 0.95: {100 * (e_ >= 0.95).mean():.1f}%\nedge spread (sd) = {e_.std():.2e}\n"
            f"max |pi_ij - mean pi| = {dev:.3f}", transform=ax.transAxes, va="top", fontsize=10,
            bbox=dict(boxstyle="round", fc="white", ec="black"))
    ax.set_xlabel("normalised mixture entropy of an edge"); ax.set_ylabel("edges (log scale)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.70))
    ax.set_title(f"Fig. E3b | {tag}: how far is each edge's timing kernel from uniform / from the shared kernel?")
    finish(fig, FD, "E3b_entropy_distribution")
    heat(type_block(ent, C), secs, secs, f"Fig. E3c | {tag}: mean mixture entropy by event-type pair", FD,
         "E3c_entropy_sector_matrix", "normalised mixture entropy", fmt="{:.3f}", xlab="target event type", ylab="source event type")
    # ---- E4 faithfulness collapse (no refit) ----
    rows = []
    for si, p in enumerate(FITS[tag]):
        c_p = cache if np.allclose(p["br"], C["P"]["br"]) else ll_cache(tag, ds, p)
        b0 = fast_ll(p, ds, c_p); M_ = p["pi"].shape[2]
        A_off = p["A"] * off
        mech = [("timing", "edge kernels -> uniform mixture", dict(pi=np.full_like(p["pi"], 1.0 / M_))),
                ("timing", "edge kernels -> shared mean kernel", dict(pi=np.broadcast_to(p["pi"][off].mean(0), p["pi"].shape).copy())),
                ("timing", "edge kernels transposed (j->i uses i->j)", dict(pi=p["pi"].transpose(1, 0, 2).copy())),
                ("strength", "cross Phi -> its mean (structure removed)",
                 dict(A=np.where(off, A_off[off].mean(), p["A"]))),
                ("strength", "cross Phi shuffled across edges",
                 dict(A=np.where(off, 0, p["A"]) + _shuffle_off(p["A"], off, si))),
                ("strength", "marks off (eta = 0)", dict(eta=np.zeros_like(p["eta"]))),
                ("background", "covariates off (gamma = 0)", dict(gamma=None if p["gamma"] is None else np.zeros_like(p["gamma"]))),
                ("background", "trailing-rate term off (beta = 0)", dict(beta=None if p.get("beta") is None else np.zeros_like(p["beta"])))]
        for g, nm, kw in mech:
            rows.append(dict(seed=si, group=g, mechanism=nm, delta_ll=fast_ll(with_(p, **kw), ds, c_p) - b0))
    e4 = pd.DataFrame(rows)
    fs = e4.groupby(["group", "mechanism"]).delta_ll.agg(["mean", "std"]).reset_index().rename(
        columns={"mean": "delta_ll_mean", "std": "delta_ll_sd"})
    fs["delta_ll_total_nats"] = fs.delta_ll_mean * len(cache["te"])
    fs.sort_values("delta_ll_mean").round(6).to_csv(TD / "table_E4_faithfulness_collapse.csv", index=False)
    d = fs.sort_values("delta_ll_mean", ascending=False)
    gcol = {"timing": PALETTE[3], "strength": PALETTE[1], "background": PALETTE[0]}
    fig, ax = plt.subplots(figsize=(11, 6.4)); y = np.arange(len(d))
    ax.barh(y, d.delta_ll_mean, xerr=d.delta_ll_sd, color=[gcol[g] for g in d.group], edgecolor="black", capsize=4)
    for r_, (v, tn) in enumerate(zip(d.delta_ll_mean, d.delta_ll_total_nats)):
        ax.text(v, r_, f" {v:+.4f} ({tn:+.1f} nats) ", va="center", ha="left" if v >= 0 else "right", fontsize=8.5)
    ax.set_yticks(y); ax.set_yticklabels(d.mechanism, fontsize=9.5); ax.invert_yaxis(); ax.axvline(0, color="black", lw=1.2)
    lim = float((d.delta_ll_mean.abs() + d.delta_ll_sd.fillna(0)).max()) * 1.7 + 1e-9; ax.set_xlim(-lim, lim * 0.5)
    ax.set_xlabel("change in test LL / event when the learned mechanism is replaced by its degenerate form")
    ax.legend(handles=[Line2D([0], [0], marker="s", ls="", mfc=c, mec="black", ms=10, label=g) for g, c in gcol.items()],
              loc="lower left", title="mechanism")
    ax.set_title(f"Fig. E4 | {tag}: faithfulness collapse ({len(FITS[tag])}-seed mean; no refit)")
    finish(fig, FD, "E4_faithfulness_collapse")
    # ---- E5 edge ablation curves ----
    E = int(off.sum())
    KS = sorted(set([0] + np.unique(np.round(np.logspace(0, np.log10(E), 14)).astype(int)).tolist()))
    curves = {c: [] for c in ["top", "random", "bottom"]}; Gs = []
    blocks = {b: [] for b in ["within-type cross edges removed", "cross-type edges removed", "self-excitation removed",
                              "all cross-node edges removed", "all excitation removed"]}
    same = (C["et"][:, None] == C["et"][None, :])
    Phis = np.mean([p["Phi"] for p in FITS[tag]], 0)
    top15 = np.argsort(-(Phis * off).ravel())[:15]
    single = np.zeros((len(FITS[tag]), 15))
    rngA = np.random.default_rng(0)
    for si, p in enumerate(FITS[tag]):
        c_p = cache if np.allclose(p["br"], C["P"]["br"]) else ll_cache(tag, ds, p)
        b0 = fast_ll(p, ds, c_p)
        flat = np.where(off.ravel())[0]; order = flat[np.argsort(-p["Phi"].ravel()[flat])]
        def rm(idx):
            A2 = p["A"].copy(); A2.ravel()[idx] = 0
            return fast_ll(with_(p, A=A2), ds, c_p) - b0
        Gs.append(-rm(flat))
        curves["top"].append([rm(order[:kk]) for kk in KS])
        curves["bottom"].append([rm(order[::-1][:kk]) for kk in KS])
        curves["random"].append([np.mean([rm(rngA.choice(flat, kk, replace=False)) for _ in range(5)]) for kk in KS])
        blocks["within-type cross edges removed"].append(rm(np.where((same & off).ravel())[0]))
        blocks["cross-type edges removed"].append(rm(np.where((~same).ravel())[0]))
        blocks["self-excitation removed"].append(rm(np.where((~off).ravel())[0]))
        blocks["all cross-node edges removed"].append(rm(flat))
        blocks["all excitation removed"].append(rm(np.arange(D * D)))
        single[si] = [rm(np.array([f])) for f in top15]
    G_m = float(np.mean(Gs)); n_te = len(cache["te"])
    cm_ = {c: np.mean(v, 0) for c, v in curves.items()}; cs_ = {c: np.std(v, 0) for c, v in curves.items()}
    frac = {c: -cm_[c] / G_m if G_m > 0 else np.full(len(KS), np.nan) for c in cm_}
    k50 = next((kk for kk, f in zip(KS, frac["top"]) if f >= 0.5), np.nan) if G_m > 0 else np.nan
    pd.DataFrame(dict(k=KS, **{f"{c}_mean": cm_[c] for c in cm_}, **{f"{c}_sd": cs_[c] for c in cs_},
                      **{f"{c}_frac_gain_lost": frac[c] for c in frac})).round(6).to_csv(TD / "table_E5_ablation_curve.csv", index=False)
    bs = pd.DataFrame([dict(variant=b, delta_ll_mean=np.mean(v), delta_ll_sd=np.std(v), total_nats=np.mean(v) * n_te)
                       for b, v in blocks.items()])
    bs.round(6).to_csv(TD / "table_E5_block_ablation.csv", index=False)
    sg = pd.DataFrame(dict(source=C["lab"][top15 % D], target=C["lab"][top15 // D], Phi_mean=Phis.ravel()[top15],
                           delta_ll_mean=single.mean(0), delta_ll_sd=single.std(0), total_nats=single.mean(0) * n_te))
    sg.round(7).to_csv(TD / "table_E5_single_edge_removal.csv", index=False)
    x = np.array(KS[1:], float)
    fig, ax = plt.subplots(figsize=(9.6, 6.4))
    for c, col, lab_ in [("top", PALETTE[1], "strongest edges removed first"), ("random", PALETTE[0], "random edges removed"),
                         ("bottom", PALETTE[2], "weakest edges removed first")]:
        ax.plot(x, cm_[c][1:], color=col, lw=2.6, marker="o", ms=5, label=lab_)
        ax.fill_between(x, cm_[c][1:] - cs_[c][1:], cm_[c][1:] + cs_[c][1:], color=col, alpha=0.18)
    ax.axhline(-G_m, color="black", ls="--", lw=1.4, label=f"all cross-node edges removed ({-G_m:+.4f})")
    ax.set_xscale("log"); ax.set_xlabel("directed cross-node edges removed, k (log)"); ax.set_ylabel("change in test LL / event")
    ax.legend(loc="lower left"); ax.set_title(f"Fig. E5a | {tag}: counterfactual edge ablation ({E} edges; no refit)")
    finish(fig, FD, "E5a_edge_ablation_curve")
    fig, ax = plt.subplots(figsize=(9.6, 6.4))
    if G_m > 0:
        for c, col, lab_ in [("top", PALETTE[1], "strongest first"), ("random", PALETTE[0], "random"), ("bottom", PALETTE[2], "weakest first")]:
            ax.plot(x, 100 * frac[c][1:], color=col, lw=2.6, marker="o", ms=5, label=lab_)
        ax.axhline(50, color="black", ls=":")
        if np.isfinite(k50):
            ax.axvline(k50, color=PALETTE[1], ls="--"); ax.text(k50, 8, f"  k50 = {k50} edges ({100 * k50 / E:.1f}%)", color=PALETTE[1])
        ax.set_xscale("log"); ax.set_ylabel("share of the cross-node gain lost (%)"); ax.legend(loc="center left")
    else:
        ax.text(0.5, 0.5, f"cross-node edges give no test-LL gain on this fit (G = {G_m:+.5f})\nso a share of G is undefined",
                ha="center", va="center", transform=ax.transAxes, fontsize=12)
    ax.set_xlabel("directed cross-node edges removed, k (log)")
    ax.set_title(f"Fig. E5b | {tag}: how concentrated is the predictive content of the network? (G = {G_m:+.5f} / event)")
    finish(fig, FD, "E5b_edge_ablation_fraction")
    fig, ax = plt.subplots(figsize=(10, 5.6)); y = np.arange(len(bs))
    ax.barh(y, bs.delta_ll_mean, xerr=bs.delta_ll_sd, color=[PALETTE[2], PALETTE[3], PALETTE[4], PALETTE[1], "#9e9e9e"],
            edgecolor="black", capsize=4)
    for r_, (v, tn) in enumerate(zip(bs.delta_ll_mean, bs.total_nats)):
        ax.text(v, r_, f" {v:+.4f} ({tn:+.1f} nats) ", va="center", ha="left" if v >= 0 else "right", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels(bs.variant); ax.invert_yaxis(); ax.axvline(0, color="black", lw=1.2)
    lim = float((bs.delta_ll_mean.abs() + bs.delta_ll_sd).max()) * 1.7 + 1e-9; ax.set_xlim(-lim, lim * 0.5)
    ax.set_xlabel("change in test LL / event")
    ax.set_title(f"Fig. E5c | {tag}: which block of the excitation matrix carries the predictive content?")
    finish(fig, FD, "E5c_edge_block_ablation")
    d = sg.iloc[::-1]
    bar_h(1e3 * d.delta_ll_mean.values, [f"{a} -> {b}" for a, b in zip(d.source, d.target)], PALETTE[1],
          f"Fig. E5d | {tag}: single-edge removal for the 15 strongest edges", FD, "E5d_single_edge_removal",
          "change in test LL / event (x 1e-3)", fmt="{:+.4f}", err=1e3 * d.delta_ll_sd.values, symmetric=True)
    print(f"  [{tag}] E: cross-node gain G = {G_m:+.5f}/event, k50 = {k50}; role-swap mean {rs_m.mean():+.5f}; "
          f"E1 Welch p(ll) = {pv['ll']:.3f}")

def _shuffle_off(A, off, seed):
    """off-diagonal entries of A permuted across edges (diagonal zero) - keeps the value distribution, kills structure."""
    r = np.random.default_rng(100 + seed)
    out = np.zeros_like(A); out[off] = r.permutation(A[off])
    return out
for tag, ds in SUITE.items():
    stage_E_parity(tag, ds, ctx(tag, ds))
print("--- OUTPUT of this step --- XAI experiments E1-E5 (incl. E1a-E5d) saved")

# ############################################################
# STEP 28: INTERVENTIONAL GROUND TRUTH (simulator) + COMMON-SHOCK ABLATION
# ############################################################
# ============================================================
# STEP 28: INTERVENTIONAL GROUND TRUTH
# ============================================================
GT_DIR = outdirs("SC_REGIMES")
INTERVENTIONS = ([("SUP_OUT", s, f"SUP_{n}:SHORT") for s, n in enumerate("AB")] +
                 [("MFG_DOWN", m, f"MFG_{n}:SHORT") for m, n in enumerate("XY")] +
                 [("DC_WIPE", d, f"DC_{n}:SHORT") for d, n in enumerate("XY")] +
                 [("DC_CAPCUT", d, f"DC_{n}:DELAY") for d, n in enumerate("XY")] +
                 [("RET_WIPE", r, f"R{r + 1}:SHORT") for r in range(6)] +
                 [("RET_SURGE", r, f"R{r + 1}:DSURGE") for r in range(6)] +
                 [("RET_OVER", r, f"R{r + 1}:ISURGE") for r in range(6)])
SIM_LABELS = DS_SIM["3PL"]["labels"]
LIDX = {l: i for i, l in enumerate(SIM_LABELS)}

def event_days(rec, k=None, w=None):
    k = k or CFG["K_THR"]; w = w or CFG["W_ROLL"]
    return [node_events(sp, k, w, CFG["SIM_BURN"])[0] for sp in sim_specs(rec)]

def window_counts(evd, t0s, H):
    """(n_shocks, D) event counts in (t0, t0+H] and (n_shocks, D) summed lags."""
    C = np.zeros((len(t0s), len(evd))); L = np.zeros_like(C)
    for s, t0 in enumerate(t0s):
        for i, d in enumerate(evd):
            m = (d > t0) & (d <= t0 + H)
            C[s, i] = m.sum(); L[s, i] = (d[m] - t0).sum()
    return C, L

def ground_truth(regime, extra=None, reps=None, mult=None, only=None):
    """Returns GT mean (D, D), t-stat (D, D), mean lag (D, D), carbon/consumer excess per source (dict)."""
    reps = reps or CFG["INT_REPS"]
    t0s = list(range(CFG["INT_FIRST"], CFG["INT_T"] - CFG["INT_H"], CFG["INT_GAP"]))
    D = len(SIM_LABELS); H = CFG["INT_H"]
    diff = {j: [] for j in range(D)}; lagsum = np.zeros((D, D)); cnt = np.zeros((D, D))
    impact = {}
    for rep in range(reps):
        seed = 300 + rep
        base = simulate(regime, CFG["INT_T"], seed)
        Cb, _ = window_counts(event_days(base), t0s, H)
        for kind, idx, lab in INTERVENTIONS:
            if only is not None and kind not in only:
                continue
            j = LIDX[lab]
            f = dict(kind=kind, idx=idx, t0s=t0s)
            if mult is not None and kind == "RET_SURGE":
                f["mult"] = mult
            rf = simulate(regime, CFG["INT_T"], seed, forced=f)
            Cf, Lf = window_counts(event_days(rf), t0s, H)
            diff[j].append(Cf - Cb)
            lagsum[:, j] += Lf.sum(0); cnt[:, j] += Cf.sum(0)
            ex = impact.setdefault(lab, dict(co2=[], lost=[], churn=[], exp=[]))
            for t0 in t0s:
                sl = slice(t0 + 1, t0 + H + 1)
                ex["co2"].append(rf["dc_co2"][sl].sum() - base["dc_co2"][sl].sum())
                ex["lost"].append(rf["ret_lost"][sl].sum() - base["ret_lost"][sl].sum())
                ex["churn"].append(rf["ret_churn"][sl].sum() - base["ret_churn"][sl].sum())
                ex["exp"].append(rf["dc_exp"][sl].sum() - base["dc_exp"][sl].sum())
    GT = np.full((D, D), np.nan); TS = np.full((D, D), np.nan)
    for j, lst in diff.items():
        if lst:
            X = np.vstack(lst)                                   # (reps * shocks, D)
            GT[:, j] = X.mean(0)
            TS[:, j] = X.mean(0) / (X.std(0, ddof=1) / np.sqrt(len(X)) + 1e-9)
    LAG = np.where(cnt > 0, lagsum / np.maximum(cnt, 1), np.nan)
    return GT, TS, LAG, impact

def gt_cached(regime, tag="", **kw):
    f = CACHE / f"gt_{regime}{tag}.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))
    t0 = time.time(); out = ground_truth(regime, **kw); pickle.dump(out, open(f, "wb"))
    print(f"  GT {regime}{tag}: {len(INTERVENTIONS)} interventions x {kw.get('reps', CFG['INT_REPS'])} reps in {time.time() - t0:.0f}s")
    return out

def recovery(GT, TS, LAG, scores, delays=None):
    D = GT.shape[0]
    cols = sorted({LIDX[l] for _, _, l in INTERVENTIONS})
    M = np.zeros((D, D), bool); M[:, cols] = True; np.fill_diagonal(M, False)
    pos = (TS[M] > 2.5) & (GT[M] > 0)
    rows = []
    for nm, S in scores.items():
        r = dict(method=nm, spearman=stats.spearmanr(GT[M], S[M])[0],
                 auc_positive_edges=roc_auc_score(pos, S[M]) if 0 < pos.sum() < M.sum() else np.nan,
                 n_positive=int(pos.sum()))
        if delays is not None and nm in delays:
            sel = M & (TS > 2.5) & (GT > 0) & ~np.isnan(LAG)
            r["lag_MAE_days"] = np.abs(delays[nm][sel] - LAG[sel]).mean() if sel.any() else np.nan
        rows.append(r)
    return pd.DataFrame(rows)

PAIRS.update({f"SIM_{g}": make_pairs(DS_SIM[g]) for g in ["1PL", "2PL"]})
REG_DS = {g: DS_SIM[g] for g in ["1PL", "2PL", "3PL"]}
for g, d_ in REG_DS.items():
    if "hp" not in d_:
        tune(f"SIM_{g}", d_)

def regime_fit(g, name, seed=0, key=None, **kw):
    tag = f"SIM_{g}"
    if tag in FITS and name == PROPOSED and key is None:
        return FITS[tag][seed]
    return get_fit(tag, REG_DS[g], name, seed, key=key, **kw)

GT = {}; REC_TAB = []
for g in ["1PL", "2PL", "3PL"]:
    GT[g] = gt_cached(g)
    G_, TS_, LAG_, IMP_ = GT[g]
    ds = REG_DS[g]
    Pp = regime_fit(g, PROPOSED)
    Pn = regime_fit(g, PROPOSED, key="PROPOSED_nocov", cov=False)
    TEp, _ = total_effect(Pp["Phi"])
    Fm, _ = granger_matrix(ds, lags=7, upto=ds["Tc"])
    cands = {"PROPOSED Phi": Pp["Phi"], "PROPOSED total effect": TEp,
             "PROPOSED w/o covariates": Pn["Phi"]}
    dl = {"PROPOSED Phi": Pp["delay"], "PROPOSED total effect": Pp["delay"]}
    for nm in ["R3 edge-cond. exp (paper-1)", "R2-D shared delayed", "Dense Hawkes (exp)", "R3-D-LB learnable delays"]:
        Pq = regime_fit(g, nm); cands[nm] = Pq["Phi"]; dl[nm] = Pq["delay"]
    cands["Granger F (train)"] = Fm
    cands["co-jump correlation (train)"] = cojump_correlation(ds)
    r = recovery(G_, TS_, LAG_, cands, dl); r.insert(0, "regime", g)
    REC_TAB.append(r)
REC_TAB = pd.concat(REC_TAB)
REC_TAB.round(4).to_csv(GT_DIR[1] / "table_GT_recovery.csv", index=False)
print("  interventional recovery (Spearman with ground truth):\n",
      REC_TAB.pivot(index="method", columns="regime", values="spearman").round(3).to_string())
REC_TAB[REC_TAB.method.isin(["PROPOSED Phi", "PROPOSED w/o covariates"])].round(4).to_csv(
    GT_DIR[1] / "table_common_shock.csv", index=False)

fig, ax = plt.subplots(figsize=(10, 5))
piv = REC_TAB.pivot(index="method", columns="regime", values="spearman")
piv = piv.loc[piv.mean(1).sort_values().index]
piv.plot.barh(ax=ax, color=PALETTE[:3]); ax.axvline(0, color="k", lw=0.6)
ax.set_xlabel("Spearman correlation with interventional ground truth")
ax.set_title("Fig. GT1 | which method recovers the TRUE contagion network?"); finish(fig, GT_DIR[0], "FigGT1_recovery")

g = "3PL"; G_, TS_, LAG_, _ = GT[g]
Pp = regime_fit(g, PROPOSED); TEp, _ = total_effect(Pp["Phi"])
cols = sorted({LIDX[l] for _, _, l in INTERVENTIONS})
fig, axes = plt.subplots(1, 2, figsize=(15, 7))
for ax, M_, tt in [(axes[0], G_[:, cols], "interventional ground truth (excess events in 30 d)"),
                   (axes[1], TEp[:, cols], "PROPOSED total effect (I - Phi)^-1 - I")]:
    im = ax.imshow(M_, cmap="viridis", aspect="auto"); plt.colorbar(im, ax=ax)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([SIM_LABELS[c] for c in cols], rotation=90, fontsize=6)
    ax.set_yticks(range(len(SIM_LABELS))); ax.set_yticklabels(SIM_LABELS, fontsize=6); ax.set_title(tt, fontsize=9)
fig.suptitle("Fig. GT2 | SIM_3PL: ground truth vs model (target rows, intervened source columns)", fontweight="bold")
finish(fig, GT_DIR[0], "FigGT2_gt_vs_model")

M = np.zeros_like(G_, bool); M[:, cols] = True; np.fill_diagonal(M, False)
sel = M & (TS_ > 2.5) & (G_ > 0) & ~np.isnan(LAG_)
fig, ax = plt.subplots(figsize=(6, 5))
ax.scatter(LAG_[sel], Pp["delay"][sel], s=12 + 40 * G_[sel] / G_[sel].max(), color=PALETTE[1], alpha=0.7)
ax.plot([0, 30], [0, 30], "k--", lw=0.8)
rs = stats.spearmanr(LAG_[sel], Pp["delay"][sel])[0] if sel.sum() > 2 else np.nan
ax.set_xlabel("true mean lag of excess events (days)"); ax.set_ylabel("PROPOSED expected delay (days)")
ax.set_title(f"Fig. GT3 | SIM_3PL: delay recovery (Spearman {rs:.2f}, {sel.sum()} true edges)")
finish(fig, GT_DIR[0], "FigGT3_delay_recovery")
print("--- OUTPUT of this step --- interventional ground truth + recovery tables saved")

# ############################################################
# STEP 29: 1PL vs 2PL vs 3PL - HOW THE LOGISTICS REGIME CHANGES CONTAGION (H3)
# ############################################################
# ============================================================
# STEP 29: REGIME COMPARISON
# ============================================================
TIER_ORD = {"Supplier": 0, "Manufacturer": 1, "DC": 2, "Retailer": 3}

def channel_masks(ds):
    D = ds["D"]
    ent = [l.split(":")[0] for l in ds["labels"]]
    tier = np.array([TIER_ORD[t] for t in ds["tier"]])
    M = {}
    ti, tj = tier[:, None], tier[None, :]                     # target i, source j
    same_ent = np.array([[ent[i] == ent[j] for j in range(D)] for i in range(D)])
    od = offdiag(D)
    M["cross-layer"] = same_ent & od
    M["forward"] = (tj < ti) & ~same_ent
    M["backward"] = (tj > ti) & ~same_ent
    M["lateral"] = (tj == ti) & ~same_ent
    cat = np.array(ds["cat"])
    M["cross-category"] = (((cat[:, None] == "X") & (cat[None, :] == "Y")) | ((cat[:, None] == "Y") & (cat[None, :] == "X")))
    return M

def regime_summary(ds, W, rec=None, TE=None):
    """W: contagion matrix (Phi or GT); returns dict of structural summaries."""
    M = channel_masks(ds)
    Q = np.nan_to_num(W.copy()); np.fill_diagonal(Q, 0); Q = np.clip(Q, 0, None)
    tot = Q.sum() + 1e-12
    out = {f"share_{k}": Q[m].sum() / tot for k, m in M.items()}
    TE_ = TE if TE is not None else Q
    TEo = TE_.copy(); np.fill_diagonal(TEo, 0)
    dc = np.array([t == "DC" for t in ds["tier"]])
    out["DC_hub_share"] = TEo[:, dc].sum() / (TEo.sum() + 1e-12)
    sh = np.array([e == "SHORT" for e in ds["etype"]]); cu = np.array([e == "CUST" for e in ds["etype"]])
    out["SHORT_to_CUST_effect"] = TEo[np.ix_(cu, sh)].sum() / max(sh.sum(), 1)
    if rec is not None:
        dem = rec["ret_dem"][CFG["SIM_BURN"]:].sum(); lost = rec["ret_lost"][CFG["SIM_BURN"]:].sum()
        out.update(fill_rate=1 - lost / dem, stockout_days=int((rec["ret_lost"][CFG["SIM_BURN"]:] > 0).any(1).sum()),
                   mean_DC_age=rec["dc_age"][CFG["SIM_BURN"]:].mean(),
                   co2_per_unit=rec["dc_co2"][CFG["SIM_BURN"]:].sum() / max(rec["dc_ship"][CFG["SIM_BURN"]:].sum(), 1),
                   churn_total=rec["ret_churn"][CFG["SIM_BURN"]:].sum())
    return out

def regime_rep(g, rep):
    f = CACHE / f"regime_{g}_{rep}.pkl"
    if f.exists():
        return pickle.load(open(f, "rb"))
    ds, rec = make_sim_dataset(g, seed=200 + rep)
    ds["dim"] = REG_DS[g]["dim"]; ds["hp"] = REG_DS[g]["hp"]
    P = export(fit_named(ds, PROPOSED, seed=0))
    TE, rho = total_effect(P["Phi"])
    row = dict(regime=g, rep=rep, n_events=len(ds["times"]), test_ll=P["test_ll"], branching=rho,
               **regime_summary(ds, P["Phi"], rec, TE))
    pickle.dump(row, open(f, "wb"))
    return row

t0 = time.time()
RG = pd.DataFrame([regime_rep(g, r) for g in ["1PL", "2PL", "3PL"] for r in range(CFG["SIM_REPS_FIT"])])
RG.round(4).to_csv(GT_DIR[1] / "table_regime_reps.csv", index=False)
METRICS = ["branching", "share_forward", "share_backward", "share_lateral", "share_cross-layer",
           "share_cross-category", "DC_hub_share", "SHORT_to_CUST_effect", "fill_rate", "stockout_days",
           "mean_DC_age", "co2_per_unit"]
rows = []
for mt in METRICS:
    grp = [RG[RG.regime == g][mt].values for g in ["1PL", "2PL", "3PL"]]
    kw = stats.kruskal(*grp) if np.ptp(np.concatenate(grp)) > 0 else None
    pw = {}
    pv = []
    for a, b in [("1PL", "2PL"), ("1PL", "3PL"), ("2PL", "3PL")]:
        pv.append(stats.mannwhitneyu(RG[RG.regime == a][mt], RG[RG.regime == b][mt], alternative="two-sided").pvalue)
    ph = holm(pv)
    rows.append(dict(metric=mt, **{f"mean_{g}": RG[RG.regime == g][mt].mean() for g in ["1PL", "2PL", "3PL"]},
                     **{f"sd_{g}": RG[RG.regime == g][mt].std() for g in ["1PL", "2PL", "3PL"]},
                     kruskal_p=kw.pvalue if kw else 1.0, p_1v2_holm=ph[0], p_1v3_holm=ph[1], p_2v3_holm=ph[2]))
RT = pd.DataFrame(rows); RT.round(4).to_csv(GT_DIR[1] / "table_regime_comparison.csv", index=False)
print(f"  regime comparison ({CFG['SIM_REPS_FIT']} histories per regime, {time.time() - t0:.0f}s):\n",
      RT[["metric", "mean_1PL", "mean_2PL", "mean_3PL", "kruskal_p"]].round(4).to_string(index=False))

# model-free check: the same summaries on the interventional ground truth
gt_rows = []
for g in ["1PL", "2PL", "3PL"]:
    G_ = np.where(np.isnan(GT[g][0]), 0, GT[g][0])
    gt_rows.append(dict(regime=g, **regime_summary(REG_DS[g], G_, TE=np.clip(G_, 0, None))))
GTS = pd.DataFrame(gt_rows); GTS.round(4).to_csv(GT_DIR[1] / "table_regime_groundtruth_channels.csv", index=False)
print("  ground-truth channel shares:\n", GTS.round(3).to_string(index=False))

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, mt in zip(axes.ravel(), ["branching", "share_backward", "share_lateral", "share_cross-category",
                                  "DC_hub_share", "SHORT_to_CUST_effect"]):
    data = [RG[RG.regime == g][mt].values for g in ["1PL", "2PL", "3PL"]]
    ax.boxplot(data, tick_labels=["1PL", "2PL", "3PL"])
    for k_, d_ in enumerate(data):
        ax.scatter(np.full(len(d_), k_ + 1) + np.random.default_rng(k_).uniform(-0.08, 0.08, len(d_)), d_, s=12, color=PALETTE[k_])
    p = RT.set_index("metric").loc[mt, "kruskal_p"]
    ax.set_title(f"{mt} (KW p={p:.3f})", fontsize=9)
fig.suptitle("Fig. PL1 | contagion structure under 1PL / 2PL / 3PL (proposed model, independent histories)", fontweight="bold")
finish(fig, GT_DIR[0], "FigPL1_regime_structure")

fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
for ax, mt in zip(axes, ["fill_rate", "stockout_days", "mean_DC_age", "co2_per_unit"]):
    data = [RG[RG.regime == g][mt].values for g in ["1PL", "2PL", "3PL"]]
    ax.boxplot(data, tick_labels=["1PL", "2PL", "3PL"]); ax.set_title(mt, fontsize=9)
fig.suptitle("Fig. PL2 | operational KPIs by logistics regime", fontweight="bold")
finish(fig, GT_DIR[0], "FigPL2_regime_kpis")
print("--- OUTPUT of this step --- 1PL/2PL/3PL comparison tables and figures saved")

# ############################################################
# STEP 30: CARBON CONSEQUENCES OF DISRUPTION CONTAGION (H4)
# ############################################################
# ============================================================
# STEP 30: CARBON
# ============================================================
def kg_per_co2_event(ds, series_key, upto):
    """mean excess CO2 (x - trailing mean) on event days of a CO2 node, TRAIN window only."""
    x = pd.Series(ds["series"][series_key])
    m = x.rolling(ds["w"], min_periods=ds["w"]).mean().shift(1)
    j = ds["labels"].index(series_key)
    d = ds["days"][(ds["marks"] == j) & (ds["days"] < upto)]
    return float(np.nanmean((x - m).values[d])) if len(d) else 0.0

def carbon_footprint(ds, P):
    TE, _ = total_effect(P["Phi"])
    co2 = [j for j in range(ds["D"]) if ds["etype"][j] == "CO2"]
    kg = np.array([kg_per_co2_event(ds, ds["labels"][c], ds["Tc"]) for c in co2])
    return (TE[co2] * kg[:, None]).sum(0), kg

rows, sens = [], []
for g in ["1PL", "2PL", "3PL"]:
    ds = REG_DS[g]; P = regime_fit(g, PROPOSED)
    CF, kg = carbon_footprint(ds, P)
    if np.allclose(CF, 0):
        print(f"  [{g}] no CO2 exceedance events in the train window -> model carbon footprint is 0 (Spearman undefined)")
    imp = GT[g][3]
    for kind, idx, lab in INTERVENTIONS:
        j = LIDX[lab]
        rows.append(dict(regime=g, source=lab, intervention=kind, model_cf_kg=CF[j],
                         gt_excess_co2_kg=np.mean(imp[lab]["co2"]), gt_se=np.std(imp[lab]["co2"], ddof=1) / np.sqrt(len(imp[lab]["co2"])),
                         gt_excess_lost_units=np.mean(imp[lab]["lost"]), gt_excess_churn=np.mean(imp[lab]["churn"]),
                         gt_excess_express_units=np.mean(imp[lab]["exp"])))
CB = pd.DataFrame(rows); CB.round(3).to_csv(GT_DIR[1] / "table_carbon_footprint.csv", index=False)
agree = CB.groupby("regime").apply(lambda d: pd.Series(dict(
    spearman_model_vs_gt=stats.spearmanr(d.model_cf_kg, d.gt_excess_co2_kg)[0],
    mean_gt_excess_kg=d.gt_excess_co2_kg.mean(), max_gt_source=d.loc[d.gt_excess_co2_kg.idxmax(), "source"],
    spearman_co2_vs_lost=stats.spearmanr(d.gt_excess_co2_kg, d.gt_excess_lost_units)[0])))
agree.round(4).to_csv(GT_DIR[1] / "table_carbon_agreement.csv")
print("  carbon: model vs ground truth\n", agree.round(3).to_string())

# emission-factor sensitivity (3PL): change express CO2 factor, recompute ground truth
_orig = CO2_EXP_UNIT
for fac in [0.5, 2.0]:
    CO2_EXP_UNIT = _orig * fac
    imp_s = gt_cached("3PL", tag=f"_exp{fac}", reps=2)[3]
    v = [np.mean(imp_s[l]["co2"]) for _, _, l in INTERVENTIONS]
    base_v = CB[CB.regime == "3PL"].gt_excess_co2_kg.values
    sens.append(dict(express_factor=fac, spearman_vs_default=stats.spearmanr(v, base_v)[0],
                     mean_excess_kg=np.mean(v), mean_excess_kg_default=base_v.mean()))
CO2_EXP_UNIT = _orig
pd.DataFrame(sens).round(4).to_csv(GT_DIR[1] / "table_carbon_sensitivity.csv", index=False)

fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
for ax, g in zip(axes, ["1PL", "2PL", "3PL"]):
    d = CB[CB.regime == g]
    ax.errorbar(d.model_cf_kg, d.gt_excess_co2_kg, yerr=1.96 * d.gt_se, fmt="o", ms=4, color=PALETTE[0], alpha=0.8)
    for _, r in d.nlargest(3, "gt_excess_co2_kg").iterrows():
        ax.annotate(r.source, (r.model_cf_kg, r.gt_excess_co2_kg), fontsize=7)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("model carbon footprint (kg, TE x kg/event)"); ax.set_ylabel("true excess CO2 in 30 d (kg)")
    ax.set_title(f"{g}: Spearman {agree.loc[g, 'spearman_model_vs_gt']:.2f}")
fig.suptitle("Fig. C1 | carbon footprint of one disruption: model vs interventional truth", fontweight="bold")
finish(fig, GT_DIR[0], "FigC1_carbon_model_vs_gt")

fig, ax = plt.subplots(figsize=(10, 5))
piv = CB.pivot_table(index="intervention", columns="regime", values="gt_excess_co2_kg", aggfunc="mean")
piv.plot.bar(ax=ax, color=PALETTE[:3], rot=20); ax.axhline(0, color="k", lw=0.6)
ax.set_ylabel("mean excess CO2 within 30 days (kg)")
ax.set_title("Fig. C2 | carbon cost of each disruption type by logistics regime (ground truth)")
finish(fig, GT_DIR[0], "FigC2_carbon_by_regime")

# Olist (observational, descriptive)
FD, TD = outdirs("OLIST")
ds = SUITE["OLIST"]; P = P_MAIN["OLIST"]
CFo, kgo = carbon_footprint(ds, P)
TE, _ = total_effect(P["Phi"])
co2 = [j for j in range(ds["D"]) if ds["etype"][j] == "CO2"]
ol = pd.DataFrame(dict(source=ds["labels"], etype=ds["etype"], expected_CO2_events=TE[co2].sum(0), carbon_kg_per_order_excess=CFo))
ol.groupby("etype")[["expected_CO2_events", "carbon_kg_per_order_excess"]].mean().round(5).to_csv(TD / "table_carbon_olist_by_type.csv")
ol.sort_values("expected_CO2_events", ascending=False).round(5).to_csv(TD / "table_carbon_olist.csv", index=False)
print("  Olist: mean expected CO2-node events per source event by type:\n",
      ol.groupby("etype").expected_CO2_events.mean().round(4).to_string())
print("--- OUTPUT of this step --- carbon tables and figures saved")

# ############################################################
# STEP 31: MECHANISM CHECKS - DOSE-RESPONSE, INHIBITION, NATURAL EXPERIMENTS, CONSUMER PLACEBO
# ############################################################
# ============================================================
# STEP 31: MECHANISM CHECKS
# ============================================================
FDO, TDO = outdirs("OLIST")

# ---------- 18a dose-response ----------
ds = SUITE["OLIST"]
cats = ds["cats"]
rows = []
for c in cats:
    jd, jc = ds["labels"].index(f"{c}:DELAY"), ds["labels"].index(f"{c}:CUST")
    dd = ds["days"][ds["marks"] == jd]; sz = ds["sizes"][ds["marks"] == jd]
    cd = ds["days"][ds["marks"] == jc]
    for d0, s0 in zip(dd, sz):
        if d0 + 14 < ds["T"]:
            rows.append(dict(cat=c, day=d0, size=s0, cust_next14=((cd > d0) & (cd <= d0 + 14)).sum(),
                             cust_prev14=((cd > d0 - 14) & (cd <= d0)).sum()))
DR = pd.DataFrame(rows)
DR["tertile"] = pd.qcut(DR["size"].rank(method="first"), 3, labels=["low", "mid", "high"])
DR["excess"] = DR.cust_next14 - DR.cust_prev14
kt = stats.kendalltau(DR["size"], DR["excess"])
eta_delay = np.array([P_MAIN["OLIST"]["eta"][ds["labels"].index(f"{c}:DELAY")] for c in cats])
dr_tab = DR.groupby("tertile", observed=True)[["size", "cust_next14", "cust_prev14", "excess"]].mean()
dr_tab["n"] = DR.groupby("tertile", observed=True).size()
dr_tab.round(4).to_csv(TDO / "table_dose_response_olist.csv")
pd.DataFrame([dict(kendall_tau_size_vs_excess=kt[0], p=kt[1], mean_eta_DELAY=eta_delay.mean(),
                   n_delay_events=len(DR))]).round(4).to_csv(TDO / "table_dose_response_olist_test.csv", index=False)
print(f"  18a Olist dose-response: Kendall tau {kt[0]:.3f} (p={kt[1]:.3f}); mean eta(DELAY) {eta_delay.mean():.3f}")

dose = []
for mult in [2.0, 3.0, 4.0]:
    G_, TS_, LAG_, IMP_ = gt_cached("3PL", tag=f"_surge{mult}", reps=CFG["INT_REPS"], mult=mult, only=["RET_SURGE"])
    for r in range(6):
        lab = f"R{r + 1}:DSURGE"; j = LIDX[lab]
        dose.append(dict(mult=mult, source=lab, own_short=G_[LIDX[f"R{r + 1}:SHORT"], j],
                         own_cust=G_[LIDX[f"R{r + 1}:CUST"], j],
                         upstream_short=np.nansum(G_[[LIDX[l] for l in SIM_LABELS if l.startswith(("DC_", "MFG_", "SUP_")) and l.endswith("SHORT")], j]),
                         lost_units=np.mean(IMP_[lab]["lost"]), churn=np.mean(IMP_[lab]["churn"]), co2_kg=np.mean(IMP_[lab]["co2"])))
DS_ = pd.DataFrame(dose)
dsum = DS_.groupby("mult").mean(numeric_only=True)
dsum.round(4).to_csv(GT_DIR[1] / "table_dose_response_sim.csv")
print("  18a simulator dose-response (mean over retailers):\n", dsum.round(3).to_string())
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
axes[0].bar(dr_tab.index.astype(str), dr_tab.excess, color=PALETTE[0])
axes[0].set_xlabel("carrier-delay severity tertile (mean late days)"); axes[0].set_ylabel("CUST events next 14 d - prev 14 d")
axes[0].set_title(f"Olist (tau={kt[0]:.2f}, p={kt[1]:.2f})")
for c_, col in enumerate(["own_short", "own_cust", "upstream_short"]):
    axes[1].plot(dsum.index, dsum[col], "o-", label=col, color=PALETTE[c_])
axes[1].set_xlabel("demand-surge multiplier"); axes[1].set_ylabel("true excess events within 30 d"); axes[1].legend()
axes[1].set_title("simulator (3PL), interventional")
fig.suptitle("Fig. M1 | dose-response of disruption contagion", fontweight="bold")
finish(fig, GT_DIR[0], "FigM1_dose_response")

# ---------- 18b inhibition (Poisson GLM by IRLS) ----------
def poisson_irls(X, y, iters=50):
    b = np.zeros(X.shape[1]); b[0] = np.log(max(y.mean(), 1e-3))
    for _ in range(iters):
        mu = np.exp(np.clip(X @ b, -20, 20))
        Wt = mu
        H = X.T @ (X * Wt[:, None]) + 1e-6 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - mu))
        b += step
        if np.abs(step).max() < 1e-8:
            break
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    return b, se

dsim = SUITE["SIM_3PL"]
C = daily_counts(dsim, upto=dsim["Tc"])
L = 7
Xs, ys = [], []
for r in range(6):
    jS, jI, jD = [dsim["labels"].index(f"R{r + 1}:{t}") for t in ["SHORT", "ISURGE", "DSURGE"]]
    lagsum = lambda j: np.array([C[t - L:t, j].sum() for t in range(L, len(C))])
    Xs.append(np.column_stack([np.ones(len(C) - L), lagsum(jI), lagsum(jD), lagsum(jS), dsim["Z"][L:dsim["Tc"]]]))
    ys.append(C[L:, jS])
X, y = np.vstack(Xs), np.concatenate(ys)
b, se = poisson_irls(X, y)
names = ["intercept", "own ISURGE (lags 1-7)", "own DSURGE (lags 1-7)", "own SHORT (lags 1-7)"] + list(dsim["zname"])
INH = pd.DataFrame(dict(term=names, coef=b, se=se, z=b / se, p=2 * (1 - stats.norm.cdf(np.abs(b / se))),
                        rate_ratio=np.exp(b)))
INH.round(4).to_csv(GT_DIR[1] / "table_inhibition_glm.csv", index=False)
print("  18b inhibition GLM (target: retailer SHORT):\n", INH.round(4).to_string(index=False))

# ---------- 18c natural experiments ----------
dates = pd.to_datetime(ds["dates"])
Pp, Pc = P_MAIN["OLIST"], get_fit("OLIST", ds, "Poisson + covariates", 0)
EXP = {"PROPOSED": day_expectations(Pp, ds, np.arange(ds["T"])), "Poisson + cov": day_expectations(Pc, ds, np.arange(ds["T"]))}
Y = np.zeros((ds["T"], ds["D"])); np.add.at(Y, (ds["days"], ds["marks"]), 1)
ne_rows = []
fig, axes = plt.subplots(2, 3, figsize=(16, 7), sharex="row")
for r_, (nm, d0, d1) in enumerate([("Black Friday 2017", "2017-11-24", "2017-11-24"),
                                    ("Truckers' strike 2018", "2018-05-21", "2018-05-31")]):
    i0 = int(np.searchsorted(dates, pd.Timestamp(d0))); i1 = int(np.searchsorted(dates, pd.Timestamp(d1)))
    win = np.arange(i0, min(i1 + 31, ds["T"]))
    for c_, et_ in enumerate(["SHORT", "DELAY", "CUST"]):
        cols = [j for j in range(ds["D"]) if ds["etype"][j] == et_]
        obs = Y[win][:, cols].sum()
        ax = axes[r_, c_]
        rel = np.arange(max(i0 - 14, 0), min(i1 + 31, ds["T"]))
        ax.bar(rel - i0, Y[rel][:, cols].sum(1), color="lightgrey", label="observed")
        for k_, (mn, E) in enumerate(EXP.items()):
            lam = E[win][:, cols].sum()
            ne_rows.append(dict(event=nm, window_in=("test" if i0 >= ds["Tc"] else "train"), event_type=et_, model=mn,
                                observed=obs, expected=lam, ratio=obs / max(lam, 1e-9),
                                p_upper=1 - stats.poisson.cdf(obs - 1, lam)))
            ax.plot(rel - i0, E[rel][:, cols].sum(1), lw=1.5, color=PALETTE[k_ + 1], label=mn)
        ax.axvline(0, color="k", ls="--", lw=0.8); ax.set_title(f"{nm}: {et_}", fontsize=9)
        if r_ == 1: ax.set_xlabel("days relative to event start")
axes[0, 0].legend(fontsize=7)
fig.suptitle("Fig. M2 | natural experiments (Olist): observed vs model-expected events", fontweight="bold")
finish(fig, FDO, "FigM2_natural_experiments")
NE = pd.DataFrame(ne_rows); NE.round(4).to_csv(TDO / "table_natural_experiments.csv", index=False)
print("  18c natural experiments:\n", NE.round(3).to_string(index=False))

# ---------- 18d consumer placebo ----------
def move_nodes(ds, nodes, how, rng):
    d2 = dict(ds); t = ds["times"].copy()
    m = np.isin(ds["marks"], nodes)
    t[m] = t[m] - 30 if how == "lead30" else rng.uniform(0, ds["T"], m.sum())
    keep = (t >= 0) & (t < ds["T"])
    o = np.argsort(t[keep], kind="mergesort")
    for k_ in ["marks", "sizes"]:
        d2[k_] = ds[k_][keep][o]
    d2["times"] = t[keep][o]; d2["days"] = np.floor(d2["times"]).astype(int)
    return d2

def cust_link_strength(ds, P):
    s = []
    for j in range(ds["D"]):
        if ds["etype"][j] in ("SHORT", "DELAY"):
            for i in range(ds["D"]):
                if ds["etype"][i] == "CUST" and ds["cat"][i] == ds["cat"][j]:
                    s.append(P["Phi"][i, j])
    return np.mean(s) if s else np.nan

pl_rows = []
for tag in SUITE:
    d_ = SUITE[tag]; rng = np.random.default_rng(3)
    cust = [j for j in range(d_["D"]) if d_["etype"][j] == "CUST"]
    real = cust_link_strength(d_, P_MAIN[tag])
    for how in ["lead30", "random"]:
        vals = []
        for rep in range(3):
            dp = move_nodes(d_, cust, how, rng)
            vals.append(cust_link_strength(dp, export(fit_named(dp, PROPOSED, seed=0))))
        pl_rows.append(dict(dataset=tag, placebo=how, real_strength=real, placebo_mean=np.mean(vals),
                            placebo_max=np.max(vals), real_exceeds_all=real > np.max(vals)))
PL = pd.DataFrame(pl_rows); PL.round(5).to_csv(GT_DIR[1] / "table_consumer_placebo.csv", index=False)
print("  18d consumer placebo:\n", PL.round(4).to_string(index=False))

# ---------- 18e cross-order design ----------
ds_all = make_olist_dataset(cust_mode="all"); ds_all["dim"] = ds["dim"]; ds_all["hp"] = ds["hp"]
P_all = export(fit_named(ds_all, PROPOSED, seed=0))
def delay_to_cust(ds, P):
    return np.mean([P["Phi"][ds["labels"].index(f"{c}:CUST"), ds["labels"].index(f"{c}:DELAY")] for c in ds["cats"]])
XO = pd.DataFrame([dict(cust_definition="low reviews of ON-TIME orders (cross-order)", n_cust_events=int(np.isin(ds["marks"], [j for j in range(ds["D"]) if ds["etype"][j] == "CUST"]).sum()),
                        mean_DELAY_to_CUST_Phi=delay_to_cust(ds, P_MAIN["OLIST"]), test_ll=P_MAIN["OLIST"]["test_ll"]),
                   dict(cust_definition="low reviews of ALL orders", n_cust_events=int(np.isin(ds_all["marks"], [j for j in range(ds_all["D"]) if ds_all["etype"][j] == "CUST"]).sum()),
                        mean_DELAY_to_CUST_Phi=delay_to_cust(ds_all, P_all), test_ll=P_all["test_ll"])])
XO.round(5).to_csv(TDO / "table_cross_order.csv", index=False)
print("  18e cross-order:\n", XO.round(4).to_string(index=False))
print("--- OUTPUT of this step --- mechanism checks saved")

# ############################################################
# STEP 32: SUMMARY OF FINDINGS, LEAKAGE AUDIT, ZIP OF ALL RESULTS
# ############################################################
# ============================================================
# STEP 32: SUMMARY + AUDIT + ZIP
# ============================================================
summ = []
for tag in SUITE:
    FD, TD = outdirs(tag)
    lb = pd.read_csv(TD / "comparison_table.csv")
    prop = lb[lb.model == PROPOSED].iloc[0]
    summ.append(dict(dataset=tag, selected_dim=SUITE[tag]["dim"], proposed_test_ll=prop.test_ll_mean,
                     proposed_sd=prop.test_ll_sd, proposed_rank=int(lb.index[lb.model == PROPOSED][0]) + 1,
                     best_model=lb.model.iloc[0], best_test_ll=lb.test_ll_mean.iloc[0],
                     branching=P_MAIN[tag]["branching"],
                     permutation_p=STATS[tag]["P1"], placebo_p=STATS[tag]["P2"],
                     sig_edges_BH10=int(NET[tag]["sig"].sum())))
SUM = pd.DataFrame(summ)
SUM.round(4).to_csv(ROOT / "results" / "SUMMARY_main.csv", index=False)
print(SUM.round(4).T.to_string())
print("\n  interventional recovery (Spearman):\n", REC_TAB.pivot(index="method", columns="regime", values="spearman").round(3).to_string())

AUDIT = [
    ("time split", "train (0,Tc] = first 70% of days, test (Tc,T]; validation (0.85Tc,Tc] inside train"),
    ("event thresholds", "trailing z-score uses days t-w..t-1 only; no full-sample statistic"),
    ("marks", "normalised by TRAIN-window mean per node; mark known on the onset day only"),
    ("early stopping / dim", "chosen on validation LL; test window evaluated once after training"),
    ("covariates", "calendar dummies only (known in advance); no trend extrapolation"),
    ("same-day ordering", "excitation starts at the next day boundary; within-day jitter cannot create contagion (E1)"),
    ("Granger / DY / co-jump", "estimated on TRAIN days only"),
    ("early warning", "score for day d uses events on days < d only"),
    ("ground truth", "models fitted on observational data; interventions never seen in training"),
    ("Olist reviews", "CUST = low reviews of on-time orders, dated by review creation (known at that date)"),
]
pd.DataFrame(AUDIT, columns=["check", "how it is enforced"]).to_csv(ROOT / "results" / "LEAKAGE_AUDIT.csv", index=False)

zp = ROOT / "supply_chain_contagion_results.zip"
with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
    for p in (ROOT / "results").rglob("*"):
        if p.is_file() and "cache" not in p.parts:
            z.write(p, p.relative_to(ROOT))
nf = sum(1 for p in (ROOT / "results").rglob("*.png"))
nt = sum(1 for p in (ROOT / "results").rglob("*.csv"))
print(f"--- OUTPUT of this step --- {nf} figures (png+pdf) and {nt} tables zipped -> {zp}  "
      f"(total runtime {(time.time() - T_START) / 60:.1f} min)")
