"""Part 2 of 3 (STEPS 9.5a-9.6): comparison models (Poisson floors, neural TPPs, correlation
and Granger baselines), ablation file and leaderboard, tables for every embedding dimension d,
every threshold k x d, and the number of kernel components M.

Needs the state built by analysis.py, so it runs analysis.py first unless that has already been
executed in the same Python session.  Run from the repository root:  python run_ablation.py
"""
import os
_HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
if "CFG" not in globals():
    exec(compile(open(os.path.join(_HERE, "analysis.py"), encoding="utf-8").read(), "analysis.py", "exec"), globals())


# ############################################################
# STEP 9.5a: COMPARISON MODELS - NON-HAWKES BASELINES (Poisson floors, neural TPPs, correlation and Granger networks)
# ############################################################
# ============================================================
# STEP 9.5a: BASELINES
# ============================================================
def fit_poisson_rates(ds, per_mark=True):
    tr = ds["days"] < ds["Tc"]
    if per_mark:
        return np.bincount(ds["marks"][tr], minlength=ds["D"]) / ds["Tc"]
    return np.full(ds["D"], tr.sum() / (ds["D"] * ds["Tc"]))

def window_ll_poisson(mu, ds, a, b):
    sel = (ds["times"] > a) & (ds["times"] <= b)
    return float((np.log(np.clip(mu[ds["marks"][sel]], 1e-12, None)).sum() - (b - a) * mu.sum()) / sel.sum())

def fit_poisson_cov(ds, seed=0):
    """Per-mark Poisson with the covariate (common-shock) baseline only: lambda_i(t)=mu_i exp(gamma_i z)."""
    return fit_hawkes(ds, CFG["R1_BANK"], "none", "shared", False, True, False, seed=seed,
                      self_exc=False, early_stop=True)

# ---- neural TPPs (paper-1 architectures) ----
def tpp_prep(ds):
    tt = torch.tensor(ds["times"], dtype=torch.float32)
    mm = torch.tensor(ds["marks"], dtype=torch.long)
    dur = torch.zeros(len(tt)); dur[1:] = tt[1:] - tt[:-1]
    return tt, mm, dur

def tpp_window_ll(ds, rate, a, b):
    tt = torch.tensor(ds["times"], dtype=torch.float32)
    mm = torch.tensor(ds["marks"], dtype=torch.long)
    tn = torch.cat([tt[1:], torch.tensor([float(ds["T"])])])
    lam = rate.sum(1)
    ov = (torch.clamp(tn, max=b) - torch.clamp(tt, min=a)).clamp(min=0)
    comp = (lam * ov).sum()
    inw = (tn > a) & (tn <= b); inw[-1] = False
    mn = torch.cat([mm[1:], mm[-1:]])
    logl = torch.log(rate.gather(1, mn.view(-1, 1)).squeeze(1).clamp(min=1e-12))
    return (logl[inw].sum() - comp) / int(inw.sum())

class GRUTPP(nn.Module):
    def __init__(self, D, me=16, hid=48):
        super().__init__()
        self.emb = nn.Embedding(D, me); self.gru = nn.GRU(me + 1, hid, batch_first=True)
        self.head = nn.Linear(hid, D)
    def rate(self, mm, dur, tt=None, T=None):
        x = torch.cat([self.emb(mm), dur.view(-1, 1)], 1).unsqueeze(0)
        h, _ = self.gru(x)
        return F.softplus(self.head(h.squeeze(0))) + 1e-6

class NodeTPP(nn.Module):
    def __init__(self, D, me=16, hid=48):
        super().__init__()
        self.emb = nn.Embedding(D, me); self.gru = nn.GRU(me + 1, hid, batch_first=True)
        self.dec = nn.Parameter(torch.tensor(0.3)); self.head = nn.Linear(hid, D)
    def rate(self, mm, dur, tt=None, T=None):
        x = torch.cat([self.emb(mm), dur.view(-1, 1)], 1).unsqueeze(0)
        h, _ = self.gru(x); h = h.squeeze(0)
        g = F.softplus(self.dec) + 1e-2
        return F.softplus(self.head(h * torch.exp(-g * dur).unsqueeze(1))) + 1e-6

class AttnTPP(nn.Module):
    def __init__(self, D, dm=32):
        super().__init__()
        self.emb = nn.Embedding(D, dm); self.dm = dm
        self.q = nn.Linear(dm, dm); self.k = nn.Linear(dm, dm); self.v = nn.Linear(dm, dm)
        self.ff = nn.Sequential(nn.Linear(dm, dm), nn.ReLU(), nn.Linear(dm, dm))
        self.head = nn.Linear(dm, D)
    def rate(self, mm, dur=None, tt=None, T=None):
        N = mm.shape[0]
        pos = (tt / T).unsqueeze(1); dim = torch.arange(self.dm).float()
        ang = pos / (10000 ** (2 * (dim // 2) / self.dm))
        pe = torch.zeros(N, self.dm); pe[:, 0::2] = torch.sin(ang[:, 0::2]); pe[:, 1::2] = torch.cos(ang[:, 1::2])
        x = self.emb(mm) + pe
        Q, K_, V = self.q(x), self.k(x), self.v(x)
        att = (Q @ K_.t() / np.sqrt(self.dm)).masked_fill(torch.tril(torch.ones(N, N)) == 0, -1e9)
        h = torch.softmax(att, -1) @ V
        return F.softplus(self.head(self.ff(h) + h)) + 1e-6

class CNTPP(nn.Module):
    def __init__(self, D, me=16, hid=48, K=4):
        super().__init__()
        self.emb = nn.Embedding(D, me); self.gru = nn.GRU(me + 1, hid, batch_first=True)
        self.gate = nn.Linear(hid, K); self.heads = nn.ModuleList([nn.Linear(hid, D) for _ in range(K)]); self.K = K
    def rate(self, mm, dur, tt=None, T=None):
        x = torch.cat([self.emb(mm), dur.view(-1, 1)], 1).unsqueeze(0)
        h, _ = self.gru(x); h = h.squeeze(0)
        g = torch.softmax(self.gate(h), -1)
        return sum(g[:, k:k + 1] * F.softplus(self.heads[k](h)) for k in range(self.K)) + 1e-6

class HyperHawkesTPP(nn.Module):
    def __init__(self, D, me=16, hid=48, lat=32):
        super().__init__()
        self.emb = nn.Embedding(D, me); self.gru = nn.GRU(me + 1, hid, batch_first=True)
        self.expand = nn.Linear(hid, lat); self.hyper = nn.Sequential(nn.Linear(lat, 64), nn.Tanh(), nn.Linear(64, D))
    def rate(self, mm, dur, tt=None, T=None):
        x = torch.cat([self.emb(mm), dur.view(-1, 1)], 1).unsqueeze(0)
        h, _ = self.gru(x); h = h.squeeze(0)
        return F.softplus(self.hyper(torch.tanh(self.expand(h)))) + 1e-6

TPP_CLASSES = {"GRU-TPP (RMTPP-style)": GRUTPP, "Node-TPP (CT-RNN-style)": NodeTPP,
               "Attn-TPP (THP-style)": AttnTPP, "C-NTPP head (cf. Ding 2023)": CNTPP,
               "Hyper-Hawkes head (cf. Boyd 2025)": HyperHawkesTPP}

def train_tpp(ds, cls, seed=0, epochs=None, lr=None):
    epochs = epochs or CFG["TPP_EPOCHS"]; lr = lr or CFG["TPP_LR"]
    torch.manual_seed(seed)
    m = cls(ds["D"]); tt, mm, dur = tpp_prep(ds)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        loss = -tpp_window_ll(ds, m.rate(mm, dur, tt, float(ds["T"])), 0.0, float(ds["Tc"]))
        loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step()
    with torch.no_grad():
        return float(tpp_window_ll(ds, m.rate(mm, dur, tt, float(ds["T"])), float(ds["Tc"]), float(ds["T"])))

# ---- non-parametric networks (train window only) ----
def daily_counts(ds, upto=None):
    upto = upto or ds["T"]
    C = np.zeros((ds["T"], ds["D"]))
    np.add.at(C, (ds["days"], ds["marks"]), 1.0)
    return C[:upto]

def cojump_correlation(ds):
    C = daily_counts(ds, ds["Tc"])
    R = np.nan_to_num(np.corrcoef(C.T)); np.fill_diagonal(R, 0.0)
    return np.clip(R, 0, None)

def granger_matrix(ds, lags=7, upto=None):
    """Pairwise Granger F-statistics G[i, j] (j -> i) on daily counts, OLS with own lags + source lags.
    Returns F (D, D) and p-values (D, D)."""
    C = daily_counts(ds, upto or ds["Tc"])
    T_, D = C.shape
    Y = C[lags:]
    lagged = np.stack([C[lags - l:T_ - l] for l in range(1, lags + 1)], 2)   # (T', D, L)
    Fm = np.zeros((D, D)); Pm = np.ones((D, D))
    n = Y.shape[0]
    for i in range(D):
        Xr = np.column_stack([np.ones(n), lagged[:, i, :]])
        br, *_ = np.linalg.lstsq(Xr, Y[:, i], rcond=None)
        rss_r = ((Y[:, i] - Xr @ br) ** 2).sum()
        for j in range(D):
            if i == j: continue
            Xu = np.column_stack([Xr, lagged[:, j, :]])
            bu, *_ = np.linalg.lstsq(Xu, Y[:, i], rcond=None)
            rss_u = ((Y[:, i] - Xu @ bu) ** 2).sum()
            df2 = n - Xu.shape[1]
            f = ((rss_r - rss_u) / lags) / max(rss_u / df2, 1e-12)
            Fm[i, j] = f; Pm[i, j] = stats.f.sf(f, lags, df2)
    return Fm, Pm

t0 = time.time()
_g = train_tpp(DS_SIM["3PL"], GRUTPP, epochs=2)
print(f"--- OUTPUT of this step --- baselines defined; GRU-TPP 2-epoch smoke LL={_g:.3f} ({time.time() - t0:.1f}s)")

# ############################################################
# STEP 9.5: ABLATION FILE - all models (Hawkes, Poisson, neural TPP) x kernel bank x seed -> comparison table, leaderboard
# ############################################################
# ============================================================
# STEP 9.5: ABLATIONS AND COMPARISON
# ============================================================
ABL_SEEDS = [0, 1, 2]        # component / input / comparison runs
GRID_SEEDS = [0] if CFG["FAST"] else [0, 1, 2]   # grid sweeps (k x dim, bank x dim, M)

def ds_variant(tag, k=None, w=None):
    d = make_olist_dataset(k=k, w=w) if tag == "OLIST" else \
        make_sim_dataset("3PL", seed=100, k=k, w=w, rec=SIM_REC["3PL"])[0]
    d["dim"] = SUITE[tag]["dim"]; d["hp"] = SUITE[tag]["hp"]     # same validation-selected settings
    return d

BANKS = {"fast-exp": "BANK_FAST", "default-exp": "BANK_EXP", "delayed": "BANK_DELAY",
         "delayed-wide": "BANK_DELAY_WIDE"}

def bank_ablation(tag, ds):
    FD, TD = outdirs(tag)
    f = TD / "bank_dim_ablation.csv"
    if not f.exists():
        rows = []
        for bname, bkey in BANKS.items():
            H = feat_from_pairs(ds, PAIRS[tag], CFG[bkey])
            for dim in CFG["DIM_GRID"]:
                for s in GRID_SEEDS:
                    r = fit_named(ds, PROPOSED, seed=s, bank=CFG[bkey], dim=dim, pairs=PAIRS[tag], H=H)
                    rows.append(dict(bank=bname, dim=dim, seed=s, val_ll=r["val_ll"], test_ll=r["test_ll"]))
        pd.DataFrame(rows).to_csv(f, index=False)
    df = pd.read_csv(f)
    g = df.groupby(["bank", "dim"])["test_ll"].agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, (b, sub) in enumerate(g.groupby("bank")):
        ax.errorbar(sub["dim"], sub["mean"], yerr=sub["std"], marker="o", capsize=3, label=b, color=PALETTE[i])
    ax.set_xscale("log", base=2); ax.set_xlabel("embedding dim d"); ax.set_ylabel("held-out LL / event")
    ax.legend(); ax.set_title(f"Fig. 09 | {tag}: kernel bank x dimension")
    finish(fig, FD, "Fig09_bank_dim_ablation")
    return df


def input_ablation(tag, ds):
    FD, TD = outdirs(tag)
    f = TD / "ablation_hyper_input_runs.csv"
    if not f.exists():
        H = feat_from_pairs(ds, PAIRS[tag], CFG["BANK_DELAY"])
        rows = []
        for mode in ["full", "src", "tgt", "none"]:
            for s in ABL_SEEDS:
                r = fit_named(ds, PROPOSED, seed=s, hyper_input=mode, pairs=PAIRS[tag], H=H)
                rows.append(dict(hyper_input=mode, seed=s, val_ll=r["val_ll"], test_ll=r["test_ll"]))
        pd.DataFrame(rows).to_csv(f, index=False)
    df = pd.read_csv(f)
    df.groupby("hyper_input")[["val_ll", "test_ll"]].agg(["mean", "std"]).round(4).to_csv(TD / "table_abl_input.csv")
    return df

COMPONENT_ABL = {
    "full proposed": {},
    "- marks (eta = 0)": dict(marks=False),
    "- covariates (no common-shock control)": dict(cov=False),
    "- free diagonal": dict(self_exc=False),
    "- delayed bank (exp bank)": dict(bank="BANK_EXP"),
    "- edge conditioning (shared pi)": dict(kmode="shared"),
    "- residual (pure edge-cond. pi, paper-1 style)": dict(kmode="edge"),
    "- trailing-rate baseline": dict(trate=False),
}

def component_ablation(tag, ds):
    FD, TD = outdirs(tag)
    f = TD / "table_component_ablation_runs.csv"
    if not f.exists():
        rows = []
        for nm, ch in COMPONENT_ABL.items():
            bank = CFG[ch.get("bank", "BANK_DELAY")]
            H = feat_from_pairs(ds, PAIRS[tag], bank)
            kw = {k_: v_ for k_, v_ in ch.items() if k_ != "bank"}
            for s in ABL_SEEDS:
                r = fit_named(ds, PROPOSED, seed=s, bank=bank, pairs=PAIRS[tag], H=H, **kw)
                rows.append(dict(variant=nm, seed=s, val_ll=r["val_ll"], test_ll=r["test_ll"],
                                 branching=r["branching"]))
        pd.DataFrame(rows).to_csv(f, index=False)
    df = pd.read_csv(f)
    agg = df.groupby("variant")[["val_ll", "test_ll", "branching"]].agg(["mean", "std"]).round(4)
    agg.to_csv(TD / "table_component_ablation.csv")
    print(f"  [{tag}] component ablation (test LL mean):\n",
          df.groupby("variant")["test_ll"].mean().round(4).to_string())
    return df

def comparison(tag, ds):
    FD, TD = outdirs(tag)
    f = TD / "comparison_table.csv"
    if f.exists():
        return pd.read_csv(f)
    rows = []
    n_tr = (ds["days"] < ds["Tc"]).sum()
    for name in MODEL_SPECS:
        for s in ABL_SEEDS:
            r = fit_named(ds, name, seed=s, pairs=PAIRS[tag])
            k = r["k_params"]
            rows.append(dict(model=name, family="Hawkes", seed=s, test_ll=r["test_ll"], val_ll=r["val_ll"],
                             k_params=k, aic=2 * k - 2 * r["train_ll"], bic=k * np.log(n_tr) - 2 * r["train_ll"],
                             branching=r["branching"]))
    r = fit_poisson_cov(ds)
    rows.append(dict(model="Poisson + covariates", family="Poisson", seed=0, test_ll=r["test_ll"],
                     val_ll=r["val_ll"], k_params=r["k_params"], aic=2 * r["k_params"] - 2 * r["train_ll"],
                     bic=r["k_params"] * np.log(n_tr) - 2 * r["train_ll"], branching=0.0))
    for nm, pm in [("Homogeneous Poisson", False), ("Per-mark Poisson", True)]:
        mu = fit_poisson_rates(ds, pm)
        ll_tr = window_ll_poisson(mu, ds, 0, ds["Tc"]) * n_tr
        kp = ds["D"] if pm else 1
        rows.append(dict(model=nm, family="Poisson", seed=0, test_ll=window_ll_poisson(mu, ds, ds["Tc"], ds["T"]),
                         val_ll=np.nan, k_params=kp, aic=2 * kp - 2 * ll_tr, bic=kp * np.log(n_tr) - 2 * ll_tr,
                         branching=0.0))
    for nm, cls in TPP_CLASSES.items():
        for s in CFG["TPP_SEEDS"]:
            rows.append(dict(model=nm, family="neural TPP", seed=s, test_ll=train_tpp(ds, cls, seed=s), val_ll=np.nan,
                             k_params=sum(p.numel() for p in cls(ds["D"]).parameters()), aic=np.nan, bic=np.nan,
                             branching=np.nan))
    df = pd.DataFrame(rows)
    df.to_csv(TD / "comparison_runs.csv", index=False)
    agg = df.groupby(["model", "family"]).agg(test_ll_mean=("test_ll", "mean"), test_ll_sd=("test_ll", "std"),
                                              val_ll_mean=("val_ll", "mean"), k_params=("k_params", "first"),
                                              aic=("aic", "mean"), bic=("bic", "mean"),
                                              branching=("branching", "mean")).reset_index()
    agg = agg.sort_values("test_ll_mean", ascending=False).reset_index(drop=True)
    agg.round(4).to_csv(f, index=False)
    agg.round(4).to_csv(TD / "leaderboard.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(agg) + 1.5))
    col = [PALETTE[1] if m == PROPOSED else PALETTE[{"Hawkes": 0, "Poisson": 7, "neural TPP": 4}[fm]]
           for m, fm in zip(agg.model, agg.family)]
    ax.barh(agg.model[::-1], agg.test_ll_mean[::-1], xerr=agg.test_ll_sd.fillna(0)[::-1], color=col[::-1])
    ax.set_xlim(agg.test_ll_mean.min() - 0.1, agg.test_ll_mean.max() + 0.05)
    ax.set_xlabel("held-out LL / event (higher is better)")
    ax.set_title(f"Fig. 10 | {tag}: comparison ranking (red = proposed)")
    finish(fig, FD, "Fig10_comparison_ranking")
    print(f"  [{tag}] leaderboard:\n", agg[["model", "test_ll_mean", "test_ll_sd", "bic"]].round(4).to_string(index=False))
    return agg

COMP = {}
for tag, ds in SUITE.items():
    t0 = time.time()
    bank_ablation(tag, ds); input_ablation(tag, ds); component_ablation(tag, ds)
    COMP[tag] = comparison(tag, ds)
    print(f"  [{tag}] STEP 9.5 done in {time.time() - t0:.0f}s")
print("--- OUTPUT of this step --- ablation + comparison tables/figures saved")

# ############################################################
# STEP 9.5b: TABLE FOR EVERY EMBEDDING DIMENSION d (proposed, k = canonical threshold)
# ############################################################
def sweep(tag, ds):                             # first half of the old sweep (runs + by-d table), unchanged lines
    FD, TD = outdirs(tag)
    f = TD / "proposed_LL_k_x_dim_runs.csv"
    if not f.exists():
        rows = []
        for k in CFG["K_GRID"]:
            dk = ds if k == CFG["K_THR"] else ds_variant(tag, k=k)
            pr = make_pairs(dk); H = feat_from_pairs(dk, pr, CFG["BANK_DELAY"])
            for dim in CFG["DIM_GRID"]:
                for s in GRID_SEEDS:
                    r = fit_named(dk, PROPOSED, seed=s, dim=dim, pairs=pr, H=H)
                    rows.append(dict(k=k, dim=dim, seed=s, n_events=len(dk["times"]),
                                     val_ll=r["val_ll"], test_ll=r["test_ll"], branching=r["branching"]))
        pd.DataFrame(rows).to_csv(f, index=False)
    df = pd.read_csv(f)
    bydim = df[df.k == CFG["K_THR"]].groupby("dim")[["val_ll", "test_ll"]].agg(["mean", "std"]).round(4)
    bydim.to_csv(TD / "proposed_LL_by_dim.csv")
    sel = int(df[df.k == CFG["K_THR"]].groupby("dim")["val_ll"].mean().idxmax())
    print(f"  [{tag}] dim selected on VALIDATION at k={CFG['K_THR']}: {sel} (STEP 7 selection used: d={ds['dim']})")
    return df

SWEEP = {}
for tag, ds in SUITE.items():
    SWEEP[tag] = sweep(tag, ds)
    print(pd.read_csv(outdirs(tag)[1] / "proposed_LL_by_dim.csv", header=[0, 1], index_col=0).to_string())
print("--- OUTPUT of this step --- proposed_LL_k_x_dim_runs.csv + proposed_LL_by_dim.csv saved")

# ############################################################
# STEP 9.5c: TABLE FOR EVERY THRESHOLD k x EVERY DIMENSION d (+ Fig08 heat map)
# ############################################################
def sweep_kd(tag, ds, df):                      # second half of the old sweep, unchanged lines
    FD, TD = outdirs(tag)
    mean = df.pivot_table(index="k", columns="dim", values="test_ll", aggfunc="mean")
    sd = df.pivot_table(index="k", columns="dim", values="test_ll", aggfunc="std")
    mean.round(4).to_csv(TD / "proposed_LL_k_x_dim_mean.csv")
    (mean.round(4).astype(str) + " ± " + sd.round(4).astype(str)).to_csv(TD / "proposed_LL_k_x_dim.csv")
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    im = ax.imshow(mean.values, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(mean.columns))); ax.set_xticklabels(mean.columns)
    ax.set_yticks(range(len(mean.index))); ax.set_yticklabels(mean.index)
    for a in range(mean.shape[0]):
        for b in range(mean.shape[1]):
            ax.text(b, a, f"{mean.values[a, b]:.3f}", ha="center", va="center", color="w", fontsize=8)
    ax.set_xlabel("embedding dim d"); ax.set_ylabel("event threshold k")
    plt.colorbar(im, ax=ax, label="held-out LL / event")
    ax.set_title(f"Fig. 08 | {tag}: threshold x dimension (proposed, {len(GRID_SEEDS)} seeds)")
    finish(fig, FD, "Fig08_heatmap_k_dim")
    return df
    return mean

for tag, ds in SUITE.items():
    print(f"  [{tag}] held-out LL / event, k x d:\n", sweep_kd(tag, ds, SWEEP[tag]).round(4).to_string())
print("--- OUTPUT of this step --- proposed_LL_k_x_dim.csv (+ _mean) + Fig08 saved")

# ############################################################
# STEP 9.6: NUMBER OF KERNEL COMPONENTS M, FIXED vs LEARNABLE DELAYS -> table_M_timescales.csv, Fig11
# ############################################################
M_BANKS = {2: [(1, 1.0), (3, 1.0)], 4: [(1, 1.0), (1, 0.25), (3, 1.0), (5, 1.0)],
           6: None, 8: None}

def m_ablation(tag, ds):
    FD, TD = outdirs(tag)
    f = TD / "timescales_M_runs.csv"
    if not f.exists():
        rows = []
        for M, bank in M_BANKS.items():
            bank = bank or (CFG["BANK_DELAY"] if M == 6 else CFG["BANK_DELAY_WIDE"])
            H = feat_from_pairs(ds, PAIRS[tag], bank)
            for lr_ in [False, True]:
                for s in GRID_SEEDS:
                    r = fit_named(ds, PROPOSED, seed=s, bank=bank, learn_rates=lr_, pairs=PAIRS[tag], H=H)
                    lags = 1.0 + np.asarray(r["model"].bk, dtype=float) / r["model"].rates().detach().numpy()
                    rows.append(dict(M=M, rates="learnable" if lr_ else "fixed", seed=s,
                                     val_ll=r["val_ll"], test_ll=r["test_ll"],
                                     mean_lags=";".join(f"{x:.2f}" for x in lags)))
        pd.DataFrame(rows).to_csv(f, index=False)
    df = pd.read_csv(f)
    agg = df.groupby(["M", "rates"])[["val_ll", "test_ll"]].agg(["mean", "std"]).round(4)
    agg.to_csv(TD / "table_M_timescales.csv")
    g = df.groupby(["M", "rates"])["test_ll"].agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, (rt, sub) in enumerate(g.groupby("rates")):
        ax.errorbar(sub["M"], sub["mean"], yerr=sub["std"], marker="o", capsize=3, label=f"{rt} rates", color=PALETTE[i])
    ax.set_xlabel("number of kernel components M"); ax.set_ylabel("held-out LL / event"); ax.legend()
    ax.set_title(f"Fig. 11 | {tag}: kernel components, fixed vs learnable delays")
    finish(fig, FD, "Fig11_learnable_delay_results")
    return df

for tag, ds in SUITE.items():
    m_ablation(tag, ds)
    print(pd.read_csv(outdirs(tag)[1] / "table_M_timescales.csv", header=[0, 1], index_col=[0, 1]).to_string())
print("--- OUTPUT of this step --- table_M_timescales.csv + Fig11 saved")

ABL_DONE = True
