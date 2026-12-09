"""Paper 1 revision: extra analyses asked for by the sponsor review. CPU only, no GPU, about 5-15 min.

Uses only saved predictions.csv files (no CT data is re-read):
  * five-fold CV predictions  work/runs/cv5_msgf_f<k>/eval_subset<s>/predictions.csv  (if present)
  * development fold          work/runs/msgf_f9/eval_subset9/predictions.csv (+ eval_subset8, _plain)
  * optional extra runs from 40_REVISION_GPU.bat (seeds, small-stem ResNet, TTA-only / MC-only scoring)

    python revision_analyses.py            -> work/revision/  (revision_results.json, *.csv, *.png)

Analyses (review item in brackets):
  calibration  [M4] equal-width and equal-mass ECE, Brier, log-loss, calibration slope/intercept with
               scan-bootstrap CIs; on all candidates, on p > 0.01 and on the marks a radiologist would see
               (p >= the 8 FP/scan threshold fixed on each fold's validation subset)
  triage       [M5] AUROC of the uncertainty for errors at p = 0.5 (calibrated p) vs the |p - 0.5| and
               single-pass entropy baselines; triage among displayed marks at 1 and 8 FP/scan, as marks per
               scan; pooled-CV triage figure with per-fold curves; TTA-only vs MC-only if scored
  size         [M6] MAE per nodule, Bland-Altman bias and limits of agreement, errors near 6/8/15 mm,
               quadratic-weighted kappa of size-only categories (predicted vs reference), with CIs
  gate         [M1] Spearman rho between the gate's local-stream weight and nodule size, one point per nodule
  luna25       [M7] sensitivity at annotated locations by malignancy and size with patient-bootstrap CIs
  seeds/arch   [M2, M3] CPM per seed for the key ablations, mean +- SD, minimum detectable difference,
               architecture comparison with Holm-adjusted p-values (incl. 3D ResNet-18 with small stem)
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, roc_auc_score

import config as C
from luna_io import index_scans
from metrics import froc_from_hits, per_scan_hits

# CV_RUN picks which five-fold run is analysed: cv5_msgf (early stopping) or cv5_msgf_last (fixed 30 epochs)
CV_RUN = os.environ.get("REV_CV_RUN", "cv5_msgf")
OUT = os.path.join(C.WORK_DIR, "revision" if CV_RUN == "cv5_msgf" else f"revision_{CV_RUN}")
warnings.filterwarnings("ignore")
FOLDS = {1: ((0, 1), 2), 2: ((2, 3), 4), 3: ((4, 5), 6), 4: ((6, 7), 8), 5: ((8, 9), 0)}
RNG = np.random.RandomState(0)
N_BOOT = 500
EPS = 1e-6


def P(*a):
    return os.path.join(C.RUNS_DIR, *a)


def read(path):
    return pd.read_csv(path) if os.path.exists(path) else None


# ------------------------------------------------------------------------------ data
def load_sets(scan_index):
    """Returns {name: dict(test=df, val=df or None, fold=label)} for every available prediction set."""
    sets = {}
    cv = []
    for k, (tests, val) in FOLDS.items():
        parts = [read(P(f"{CV_RUN}_f{k}", f"eval_subset{s}", "predictions.csv")) for s in tests]
        if any(p is None for p in parts):
            continue
        df = pd.concat(parts, ignore_index=True)
        df["fold"] = k
        sets[f"fold{k}"] = dict(test=df, val=read(P(f"{CV_RUN}_f{k}", f"eval_subset{val}", "predictions.csv")))
        cv.append(k)
    if cv:
        sets["cv_pooled"] = dict(test=pd.concat([sets[f"fold{k}"]["test"] for k in cv], ignore_index=True), val=None)
    dev = read(P(C.FINAL_RUN, "eval_subset9", "predictions.csv"))
    if dev is not None:
        dev["fold"] = 0
        sets["development"] = dict(test=dev, val=read(P(C.FINAL_RUN, "eval_subset8", "predictions.csv")),
                                   plain=read(P(C.FINAL_RUN, "eval_subset9_plain", "predictions.csv")))
    print("prediction sets found:", ", ".join(sets) or "NONE")
    return sets, cv


def fp_threshold(val_df, ann, excl, scan_index, rate):
    """Probability threshold that gives `rate` FPs per scan on a validation subset."""
    uids = sorted(val_df.seriesuid.unique())
    fps = np.sort(np.concatenate([h[1] for h in per_scan_hits(val_df, ann, excl, uids)]))[::-1]
    return float(fps[min(len(fps) - 1, max(0, int(round(rate * len(uids))) - 1))])


def thresholds(sets, name, ann, excl, scan_index, rate):
    """Per-row threshold array: each fold uses the threshold fixed on its own validation subset."""
    s = sets[name]
    df = s["test"]
    if name == "cv_pooled":
        t = np.zeros(len(df))
        for k in df.fold.unique():
            v = sets[f"fold{k}"]["val"]
            t[(df.fold == k).to_numpy()] = fp_threshold(v, ann, excl, scan_index, rate) if v is not None else np.nan
        return t
    v = s.get("val")
    return np.full(len(df), fp_threshold(v, ann, excl, scan_index, rate) if v is not None else np.nan)


# ------------------------------------------------------------------------------ calibration [M4]
def ece(p, y, n_bins=15, equal_mass=False):
    if len(p) == 0:
        return float("nan"), []
    if equal_mass:
        edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    else:
        edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    e, rows = 0.0, []
    for b in range(len(edges) - 1):
        m = idx == b
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
            rows.append(dict(bin=b, lo=float(edges[b]), hi=float(edges[b + 1]), n=int(m.sum()),
                             mean_p=float(p[m].mean()), frac_pos=float(y[m].mean()), n_pos=int(y[m].sum())))
    return float(e), rows


def slope_intercept(p, y):
    if y.min() == y.max():
        return float("nan"), float("nan")
    lg = np.log(np.clip(p, EPS, 1 - EPS) / np.clip(1 - p, EPS, 1))
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(lg[:, None], y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def cal_metrics(p, y):
    pc = np.clip(p, EPS, 1 - EPS)
    s, i = slope_intercept(p, y)
    return dict(n=int(len(p)), n_pos=int(y.sum()), ece_equal_width=ece(p, y)[0], ece_equal_mass=ece(p, y, equal_mass=True)[0],
                brier=float(np.mean((p - y) ** 2)), log_loss=float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc))),
                slope=s, intercept=i, mean_p=float(p.mean()), frac_pos=float(y.mean()))


def boot_by_scan(df, fn, n=N_BOOT):
    groups = [g.index.to_numpy() for _, g in df.groupby("seriesuid")]
    vals = []
    for _ in range(n):
        idx = np.concatenate([groups[j] for j in RNG.randint(0, len(groups), len(groups))])
        vals.append(fn(df.loc[idx]))
    return pd.DataFrame(vals)


def calibration(sets, name, ann, excl, scan_index):
    df = sets[name]["test"].reset_index(drop=True)
    t8 = thresholds(sets, name, ann, excl, scan_index, 8)
    subsets = {"all candidates": np.ones(len(df), bool), "p > 0.01": df.probability.to_numpy() > 0.01,
               "displayed (p >= 8 FP/scan threshold)": df.probability.to_numpy() >= t8}
    out = {}
    for label, m in subsets.items():
        d = df[m].reset_index(drop=True)
        if d.empty:
            continue
        f = lambda x: cal_metrics(x.probability.to_numpy(), x["class"].to_numpy())
        point = f(d)
        b = boot_by_scan(d, f, n=200 if len(d) > 200000 else N_BOOT)
        point["ci95"] = {k: [float(np.nanpercentile(b[k], 2.5)), float(np.nanpercentile(b[k], 97.5))]
                         for k in ("ece_equal_mass", "brier", "log_loss", "slope", "intercept")}
        point["reliability_equal_mass"] = ece(d.probability.to_numpy(), d["class"].to_numpy(), 10, True)[1]
        out[label] = point
    return out


def plot_reliability(cal, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = [k for k in cal if k != "all candidates"]
    fig, axes = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 3.8), dpi=200)
    axes = np.atleast_1d(axes)
    for ax, k in zip(axes, keys):
        rows = cal[k]["reliability_equal_mass"]
        x = [r["mean_p"] for r in rows]
        yv = [r["frac_pos"] for r in rows]
        n = np.array([r["n"] for r in rows], float)
        lo = [max(0, a - 1.96 * np.sqrt(a * (1 - a) / c)) for a, c in zip(yv, n)]
        hi = [min(1, a + 1.96 * np.sqrt(a * (1 - a) / c)) for a, c in zip(yv, n)]
        ax.plot([0, 1], [0, 1], color="#9a9893", lw=1, ls="--")
        ax.errorbar(x, yv, yerr=[np.subtract(yv, lo), np.subtract(hi, yv)], fmt="o", color="#2a78d6", ms=4, capsize=2)
        for xi, yi, ni in zip(x, yv, n):
            ax.annotate(f"{int(ni)}", (xi, yi), textcoords="offset points", xytext=(4, -10), fontsize=6, color="#555")
        c = cal[k]
        ax.set_title(f"{k}\nECE (equal-mass) {c['ece_equal_mass']:.3f}, slope {c['slope']:.2f}", fontsize=8, loc="left")
        ax.set_xlabel("Predicted probability (bin mean)"); ax.set_ylabel("Observed fraction of nodules")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(True, color="#e4e3df")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle(title, fontsize=9, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


# ------------------------------------------------------------------------------ triage [M5]
def bin_entropy(p):
    p = np.clip(p, EPS, 1 - EPS)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def triage_auroc(df, plain=None):
    y, p, u = df["class"].to_numpy(), df.probability.to_numpy(), df.uncertainty.to_numpy()
    err = ((p >= 0.5) != (y == 1)).astype(int)
    r = dict(errors=int(err.sum()), threshold="p = 0.5 on the calibrated probability")
    if 0 < err.sum() < len(err):
        r["auroc_uncertainty"] = float(roc_auc_score(err, u))
        r["auroc_abs_p_minus_half"] = float(roc_auc_score(err, -np.abs(p - 0.5)))
        if plain is not None and len(plain) == len(df):
            m = df[["seriesuid", "coordX", "coordY", "coordZ"]].merge(
                plain[["seriesuid", "coordX", "coordY", "coordZ", "probability"]], how="left",
                on=["seriesuid", "coordX", "coordY", "coordZ"])
            if m.probability.notna().all():
                r["auroc_single_pass_entropy"] = float(roc_auc_score(err, bin_entropy(m.probability.to_numpy())))
    return r, err


def triage_displayed(df, thr, ks=(1, 2, 3)):
    """Among the marks shown at a clinical operating point, refer the k most uncertain marks per scan."""
    d = df[df.probability.to_numpy() >= thr].copy()
    d["thr"] = thr[df.probability.to_numpy() >= thr]
    n_scans = df.seriesuid.nunique()
    out = dict(marks=int(len(d)), marks_per_scan=len(d) / n_scans, fp_marks=int((d["class"] == 0).sum()),
               tp_marks=int((d["class"] == 1).sum()))
    if d.empty or out["fp_marks"] == 0:
        return out
    d["rnd"] = RNG.rand(len(d))
    d["margin"] = -(d.probability - d.thr).abs()
    for k in ks:
        for key, col in (("uncertainty", "uncertainty"), ("closest_to_threshold", "margin"), ("random", "rnd")):
            ref = d.sort_values(col, ascending=False).groupby("seriesuid").head(k)
            out[f"refer{k}_{key}_fp_caught"] = float((ref["class"] == 0).sum() / out["fp_marks"])
            out[f"refer{k}_{key}_tp_referred"] = float((ref["class"] == 1).sum() / max(1, out["tp_marks"]))
        out[f"refer{k}_marks_per_scan"] = float(d.groupby("seriesuid").head(k).shape[0] / n_scans)
    return out


def plot_triage(sets, cv, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.8, 3.6), dpi=200)
    q = np.linspace(0, 0.10, 101)
    pooled_err, pooled_err_b = 0, 0
    curves = []
    for k in cv:
        d = sets[f"fold{k}"]["test"]
        y, p, u = d["class"].to_numpy(), d.probability.to_numpy(), d.uncertainty.to_numpy()
        err = ((p >= 0.5) != (y == 1)).astype(int)
        for score, store in ((u, curves), (-np.abs(p - 0.5), None)):
            c = np.cumsum(err[np.argsort(-score, kind="stable")])
            got = np.array([c[max(0, int(round(f * len(d))) - 1)] for f in q])
            if store is None:
                pooled_err_b = pooled_err_b + got
            else:
                store.append(got / max(1, err.sum()))
                pooled_err = pooled_err + got
                ax.plot(q * 100, got / max(1, err.sum()), color="#9fc0e8", lw=1)
                ax.annotate(f"fold {k}", (q[-1] * 100, got[-1] / max(1, err.sum())), fontsize=6, color="#5f86b8")
    tot = sum(int((((sets[f'fold{k}']['test'].probability >= 0.5) != (sets[f'fold{k}']['test']['class'] == 1))).sum())
              for k in cv)
    ax.plot(q * 100, pooled_err / tot, color="#2a78d6", lw=2.2, label="uncertainty, pooled CV")
    ax.plot(q * 100, pooled_err_b / tot, color="#eb6834", lw=1.8, ls="--", label="|p - 0.5| baseline, pooled")
    ax.plot(q * 100, q, color="#9a9893", lw=1, ls=":", label="random")
    ax.set_xlabel("Most uncertain candidates referred (% of each fold)")
    ax.set_ylabel("Share of errors caught")
    ax.set_ylim(0, 1.02); ax.grid(True, color="#e4e3df"); ax.legend(frameon=False, fontsize=7, loc="lower right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


# ------------------------------------------------------------------------------ size and gate [M6, M1]
CUTS = (6, 8, 15)


def size_cat(d):
    return np.digitize(d, CUTS)          # 0: <6, 1: 6-<8, 2: 8-<15, 3: >=15 mm (solid-nodule size cut-offs)


def per_nodule(df, ann):
    """One row per reference nodule hit by >= 1 candidate: values of the highest-probability matching
    candidate (what the workstation would show), plus the mean over all matching candidates."""
    rows = []
    A = {u: g for u, g in ann.groupby("seriesuid")}
    for u, g in df[df["class"] == 1].groupby("seriesuid"):
        a = A.get(u)
        if a is None:
            continue
        xyz = g[["coordX", "coordY", "coordZ"]].to_numpy()
        for i, r in a.reset_index(drop=True).iterrows():
            m = np.linalg.norm(xyz - r[["coordX", "coordY", "coordZ"]].to_numpy(float), axis=1) <= r.diameter_mm / 2
            if not m.any():
                continue
            h = g[m]
            top = h.loc[h.probability.idxmax()]
            rows.append(dict(seriesuid=u, nodule=i, ref_mm=float(r.diameter_mm), pred_mm=float(top.diameter_pred_mm),
                             pred_mean_mm=float(h.diameter_pred_mm.mean()), n_candidates=int(m.sum()),
                             alpha=float(h.alpha.mean()) if "alpha" in h and h.alpha.notna().any() else np.nan,
                             fold=int(top.fold) if "fold" in top else 0))
    return pd.DataFrame(rows)


def size_stats(nod):
    e = nod.pred_mm - nod.ref_mm
    out = dict(n_nodules=int(len(nod)), mae_per_nodule=float(e.abs().mean()),
               mae_per_nodule_mean_of_candidates=float((nod.pred_mean_mm - nod.ref_mm).abs().mean()),
               bias=float(e.mean()), loa=[float(e.mean() - 1.96 * e.std()), float(e.mean() + 1.96 * e.std())],
               r=float(np.corrcoef(nod.pred_mm, nod.ref_mm)[0, 1]))
    rc, pc = size_cat(nod.ref_mm.to_numpy()), size_cat(nod.pred_mm.to_numpy())
    out["kappa_quadratic"] = float(cohen_kappa_score(rc, pc, labels=[0, 1, 2, 3], weights="quadratic"))
    out["category_agreement"] = float((rc == pc).mean())
    out["confusion"] = pd.crosstab(pd.Series(rc, name="reference"), pd.Series(pc, name="predicted")).to_dict()
    for c in CUTS:
        near = (nod.ref_mm - c).abs() <= 1.5
        if near.any():
            side_ok = ((nod.ref_mm[near] >= c) == (nod.pred_mm[near] >= c)).mean()
            out[f"near_{c}mm"] = dict(n=int(near.sum()), mae=float(e[near].abs().mean()),
                                      same_side_of_cutoff=float(side_ok))
    ks, maes = [], []
    for _ in range(N_BOOT):
        i = RNG.randint(0, len(nod), len(nod))
        b = nod.iloc[i]
        maes.append((b.pred_mm - b.ref_mm).abs().mean())
        ks.append(cohen_kappa_score(size_cat(b.ref_mm.to_numpy()), size_cat(b.pred_mm.to_numpy()), labels=[0, 1, 2, 3],
                                    weights="quadratic"))
    out["mae_ci95"] = [float(np.percentile(maes, 2.5)), float(np.percentile(maes, 97.5))]
    out["kappa_ci95"] = [float(np.nanpercentile(ks, 2.5)), float(np.nanpercentile(ks, 97.5))]
    if nod.alpha.notna().sum() > 5:
        g = nod.dropna(subset=["alpha"])
        rho = spearmanr(g.alpha, g.ref_mm).correlation
        bs = []
        for _ in range(N_BOOT):
            b = g.iloc[RNG.randint(0, len(g), len(g))]
            bs.append(spearmanr(b.alpha, b.ref_mm).correlation)
        out["gate_local_weight_vs_size"] = dict(n_nodules=int(len(g)), spearman_rho=float(rho),
                                                ci95=[float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))],
                                                mean_alpha_lt8=float(g.alpha[g.ref_mm < 8].mean()),
                                                mean_alpha_ge15=float(g.alpha[g.ref_mm >= 15].mean()))
    return out


def plot_bland_altman(nod, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m, e = (nod.pred_mm + nod.ref_mm) / 2, nod.pred_mm - nod.ref_mm
    b, s = e.mean(), e.std()
    fig, ax = plt.subplots(figsize=(4.8, 3.4), dpi=200)
    ax.scatter(m, e, s=6, color="#2a78d6", alpha=0.5, lw=0)
    for v, ls in ((b, "-"), (b - 1.96 * s, "--"), (b + 1.96 * s, "--")):
        ax.axhline(v, color="#52514e", lw=1, ls=ls)
    for c in CUTS:
        ax.axvline(c, color="#eb6834", lw=0.8, ls=":")
    ax.set_xlabel("Mean of predicted and reference diameter (mm)"); ax.set_ylabel("Predicted - reference (mm)")
    ax.set_title(f"{title}: bias {b:+.2f} mm, LoA {b - 1.96 * s:+.2f} to {b + 1.96 * s:+.2f} mm", fontsize=8, loc="left")
    ax.grid(True, color="#e4e3df")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


# ------------------------------------------------------------------------------ LUNA25 [M7]
def luna25():
    from luna25_common import L25_DIR
    p = os.path.join(L25_DIR, "external", "predictions.csv")
    m = os.path.join(L25_DIR, "external", "metrics.json")
    if not (os.path.exists(p) and os.path.exists(m)):
        return None
    d = pd.read_csv(p, dtype={"patient": str})
    thr = json.load(open(m))["thresholds_from_luna16_validation"]
    size_col = next((c for c in ("diameter_mm", "Diameter_mm", "diameter", "ref_diameter_mm")
                     if c in d and d[c].notna().mean() > 0.9), None)      # an empty column does not count
    sizes = d[size_col] if size_col else d.diameter_pred_mm
    bins = pd.cut(sizes, [0, 6, 8, 15, 1000], right=False, labels=["<6", "6-8", "8-15", ">=15"])
    pats = d.patient.to_numpy()
    upats = np.unique(pats)
    pidx = {u: np.where(pats == u)[0] for u in upats}
    res = {"size_from": size_col or "predicted diameter (no reference size in LUNA25 metadata)", "points": {}}
    groups = {"all": np.ones(len(d), bool), "malignant": (d.label == 1).to_numpy(), "benign": (d.label == 0).to_numpy(),
              **{f"size {b}": (bins == b).to_numpy() for b in bins.cat.categories}}
    boots = [np.concatenate([pidx[u] for u in upats[RNG.randint(0, len(upats), len(upats))]]) for _ in range(N_BOOT)]
    for r, t in thr.items():
        hit = (d.nodule_prob >= t).to_numpy()
        row = {}
        for g, m_ in groups.items():
            if not m_.any():
                continue
            vals = [hit[i][m_[i]].mean() for i in boots if m_[i].any()]
            row[g] = dict(n=int(m_.sum()), sens=float(hit[m_].mean()),
                          ci95=[float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))])
        dm = [hit[i][groups["malignant"][i]].mean() - hit[i][groups["benign"][i]].mean() for i in boots]
        row["malignant_minus_benign"] = dict(diff=row["malignant"]["sens"] - row["benign"]["sens"],
                                             ci95=[float(np.percentile(dm, 2.5)), float(np.percentile(dm, 97.5))])
        res["points"][r] = row
    return res


# ------------------------------------------------------------------------------ seeds and architectures [M2, M3]
def cpm_of(run, ev, ann, excl, scan_index, subset=9):
    p = P(run, ev, "predictions.csv")
    if not os.path.exists(p):
        return None
    uids = sorted(u for u, (_, s) in scan_index.items() if s == subset)
    return per_scan_hits(pd.read_csv(p), ann, excl, uids)


def paired(ha, hb, n=2000):
    cpm = lambda h: froc_from_hits(h)[0].mean()
    rng, k = np.random.RandomState(1), len(ha)
    d = np.array([cpm([hb[j] for j in i]) - cpm([ha[j] for j in i]) for i in (rng.randint(0, k, k) for _ in range(n))])
    return dict(delta=float(cpm(hb) - cpm(ha)), ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                se=float(d.std()), p=float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))))


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj.tolist()


def seeds_and_arch(ann, excl, scan_index):
    cpm = lambda h: float(froc_from_hits(h)[0].mean())
    out = {"ablations": {}, "architectures": {}}
    variants = ["abl_full", "abl_nocontext", "abl_concat", "abl_bce"]
    hits = {}
    for v in variants:
        per = {}
        for s, run in enumerate([v, f"{v}_s1", f"{v}_s2"]):
            h = cpm_of(run, "eval_subset9_plain", ann, excl, scan_index)
            if h is not None:
                hits[(v, s)] = h
                per[s] = cpm(h)
        if per:
            out["ablations"][v] = dict(cpm_per_seed=per, mean=float(np.mean(list(per.values()))),
                                       sd=float(np.std(list(per.values()), ddof=1)) if len(per) > 1 else None)
    for v in variants[1:]:
        ds = [paired(hits[("abl_full", s)], hits[(v, s)]) for s in range(3) if ("abl_full", s) in hits and (v, s) in hits]
        if ds:
            out["ablations"][v]["delta_vs_full_per_seed"] = [d["delta"] for d in ds]
            out["ablations"][v]["p_per_seed"] = [d["p"] for d in ds]
            out["ablations"][v]["mean_delta"] = float(np.mean([d["delta"] for d in ds]))
            # minimum detectable difference (two-sided alpha 0.05, power 0.8) for ONE paired comparison
            out["ablations"][v]["min_detectable_delta"] = float(2.8 * np.mean([d["se"] for d in ds]))
    ref = cpm_of(C.FINAL_RUN, "eval_subset9", ann, excl, scan_index)
    comps = [("Plain 3D CNN", "base_cnn3d"), ("2.5D ResNet-18 (small-input stem)", "base_resnet25d"),
             ("3D ResNet-18, standard stem", "base_r3d18"), ("3D ResNet-18, small-input stem", "base_r3d18s")]
    rows = []
    for label, run in comps:
        h = cpm_of(run, "eval_subset9", ann, excl, scan_index)
        if h is None or ref is None:
            continue
        d = paired(h, ref)                       # MSGF-Net minus baseline
        rows.append(dict(model=label, cpm=cpm(h), msgf_minus_baseline=d["delta"], ci95=d["ci95"], p=d["p"]))
    if rows:
        for r, a in zip(rows, holm([r["p"] for r in rows])):
            r["p_holm"] = a
        out["architectures"] = dict(msgf_cpm=cpm(ref), rows=rows,
                                    note=f"Holm adjustment over {len(rows)} comparisons on the development fold")
    tta_mc = {}
    for tag in ("eval_subset9", "eval_subset9_ttaonly", "eval_subset9_mconly"):
        d = read(P(C.FINAL_RUN, tag, "predictions.csv"))
        if d is not None:
            r, _ = triage_auroc(d)
            tta_mc[tag] = dict(cpm=cpm(cpm_of(C.FINAL_RUN, tag, ann, excl, scan_index)), **r)
    out["tta_vs_mc"] = tta_mc
    return out


# ------------------------------------------------------------------------------ finder on other subsets [M3, vi]
def finder_other_subsets(ann, excl, scan_index):
    from candidate_gen import FINDER_VERSION
    from metrics import cpm_with_ci
    preds, nods, uids, per = [], [], [], {}
    for s in range(9):
        for tag in ("_fast", ""):
            d = os.path.join(C.WORK_DIR, "end_to_end", f"{FINDER_VERSION}_subset{s}{tag}")
            if os.path.exists(os.path.join(d, "metrics.json")):
                m = json.load(open(os.path.join(d, "metrics.json")))
                per[s] = dict(cpm=m["end_to_end"]["cpm"], recall=m["candidate_recall"], model=m.get("model_run"),
                              recall_by_size=m["candidate_recall_by_size_mm"])
                preds.append(pd.read_csv(os.path.join(d, "predictions.csv")))
                n = pd.read_csv(os.path.join(d, "per_nodule.csv"))
                nods.append(n)
                uids += sorted(u for u, (_, ss) in scan_index.items() if ss == s)
                break
    if not per:
        return None
    m, _ = cpm_with_ci(pd.concat(preds, ignore_index=True), ann, excl, uids)
    n = pd.concat(nods, ignore_index=True)
    hit = n.candidate_hit.astype(str).str.lower().isin(["true", "1"])
    bins = pd.cut(n.diameter_mm, [0, 6, 10, 20, 100], right=False, labels=["3-6", "6-10", "10-20", ">=20"])
    return dict(per_subset=per, pooled_subsets=sorted(per), pooled_cpm=m["cpm"], pooled_cpm_ci95=m["cpm_ci95"],
                pooled_sensitivity_at_fp=m["sensitivity_at_fp"], pooled_recall=float(hit.mean()),
                pooled_recall_by_size={str(b): [int(hit[bins == b].sum()), int((bins == b).sum())] for b in bins.cat.categories},
                n_scans=len(uids), n_nodules=int(len(n)))


# ------------------------------------------------------------------------------ main
def safe(label, fn, *a):
    """Run one analysis; if it fails (e.g. an older code copy), report it and carry on with the rest."""
    try:
        return fn(*a)
    except Exception as e:                      # noqa: BLE001
        import traceback
        print(f"!! {label} skipped: {type(e).__name__}: {e}")
        traceback.print_exc()
        return {"skipped": f"{type(e).__name__}: {e}"}


def main():
    os.makedirs(OUT, exist_ok=True)
    ann = pd.read_csv(C.ANNOTATIONS_CSV)
    excl = pd.read_csv(C.EXCLUDED_CSV) if C.EXCLUDED_CSV and os.path.exists(C.EXCLUDED_CSV) else None
    scan_index = index_scans()
    sets, cv = load_sets(scan_index)
    res = {"sets": list(sets)}

    for name in [n for n in ("cv_pooled", "development") if n in sets]:
        print(f"\n== {name}: calibration")
        cal = safe("calibration", calibration, sets, name, ann, excl, scan_index)
        res[f"calibration_{name}"] = cal
        if "skipped" not in cal:
            safe("reliability plot", plot_reliability, cal, os.path.join(OUT, f"reliability_{name}.png"),
                 "Five-fold CV, pooled" if name == "cv_pooled" else "Development fold, subset 9")
        print(f"== {name}: triage")
        df = sets[name]["test"].reset_index(drop=True)
        res[f"triage_auroc_{name}"] = safe("triage AUROC", lambda: triage_auroc(df, sets[name].get("plain"))[0])
        res[f"triage_displayed_{name}"] = safe("triage at operating points", lambda: {
            f"{rate} FP/scan": triage_displayed(df, thresholds(sets, name, ann, excl, scan_index, rate)) for rate in (1, 8)})
        print(f"== {name}: size and gate (per nodule)")
        nod = per_nodule(df, ann)
        nod.to_csv(os.path.join(OUT, f"per_nodule_{name}.csv"), index=False)
        res[f"size_{name}"] = safe("size", size_stats, nod)
        safe("Bland-Altman plot", plot_bland_altman, nod, os.path.join(OUT, f"bland_altman_{name}.png"),
             "Five-fold CV" if name == "cv_pooled" else "Development fold")
    if cv:
        res["triage_auroc_per_fold"] = {f"fold{k}": triage_auroc(sets[f"fold{k}"]["test"])[0] for k in cv}
        safe("triage plot", plot_triage, sets, cv, os.path.join(OUT, "triage_cv.png"))
    print("\n== LUNA25 subgroups")
    res["luna25"] = safe("LUNA25", luna25)
    print("== finder on subsets it was not tuned on")
    res["finder_other_subsets"] = safe("finder", finder_other_subsets, ann, excl, scan_index)
    print("== seeds, architectures, TTA vs MC")
    r = safe("seeds/architectures", seeds_and_arch, ann, excl, scan_index)
    res.update(r if "skipped" not in r else {"seeds_and_arch": r})

    json.dump(res, open(os.path.join(OUT, "revision_results.json"), "w"), indent=1, default=float)
    print("\nDONE ->", OUT)
    print("Send the whole folder  work\\revision  (it is small).")


if __name__ == "__main__":
    main()
