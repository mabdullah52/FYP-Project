"""Paper 3 - "When does predictive uncertainty help pulmonary-nodule CAD?"  CPU only, saved predictions only.

    python paper3_uncertainty.py        -> work/paper3/  (paper3_results.json, *.csv, *.png)

Prediction sets (each is used if its predictions.csv exists, otherwise skipped):
  cv_fold1..5   work/runs/cv5_msgf_f<k>/eval_subset<s>/predictions.csv     MSGF-Net, TTA x MC, five folds
  dev_*         work/runs/<run>/eval_subset9[...]/predictions.csv           development subset 9:
                msgf_f9 (TTA+MC), msgf_f9 _ttaonly, msgf_f9 _mconly, base_cnn3d, base_r3d18, base_resnet25d
  luna25        work/luna25/external/predictions.csv                       annotated LUNA25 nodules
  corrupt_*     work/robustness/pred_<condition>.csv                       subset 9 with noise / missing slices

Questions and analyses
  Q1  Does u detect errors?             AUROC and AURC (risk-coverage) of u, |p-0.5|, single-pass entropy
  Q2  Does u add anything beyond p?     (a) AUROC of u inside strata of |p-0.5| (conditional AUROC)
                                        (b) scan-grouped 5-fold logistic regression: error ~ f(p) vs f(p) + log u,
                                            out-of-fold AUROC difference with a scan-bootstrap CI, likelihood-ratio test
  Q3  Which sampling source?            TTA only / MC only / both, and four network architectures
  Q4  Does u flag domain shift?         LUNA25 vs LUNA16 nodules (AUROC of u vs of p for telling them apart);
                                        misses on LUNA25 at the LUNA16 8 FP/scan threshold (u vs |p - t|)
  Q5  Does u flag corrupted scans?      scan-level mean u (all candidates, top-20 candidates) clean vs corrupted,
                                        and error detection under each corruption
  Q6  Checkpoint dependence             per-fold median u, selected epoch and AUROCs
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import config as C

warnings.filterwarnings("ignore")
# P3_CV_RUN picks the five-fold run: cv5_msgf (early stopping) or cv5_msgf_last (fixed 30 epochs)
CV_RUN = os.environ.get("P3_CV_RUN", "cv5_msgf")
OUT = os.path.join(C.WORK_DIR, "paper3" if CV_RUN == "cv5_msgf" else f"paper3_{CV_RUN}")
FOLDS = {1: (0, 1), 2: (2, 3), 3: (4, 5), 4: (6, 7), 5: (8, 9)}
EPOCHS = ({1: 20, 2: 8, 3: 13, 4: 10, 5: 23} if CV_RUN == "cv5_msgf"   # epochs selected by early stopping (cv5 logs)
          else {k: 30 for k in range(1, 6)})                          # fixed length: final epoch
RNG = np.random.RandomState(0)
EPS = 1e-6
N_BOOT = 300


def P(*a):
    return os.path.join(C.RUNS_DIR, *a)


def read(p):
    return pd.read_csv(p) if os.path.exists(p) else None


def ent(p):
    p = np.clip(p, EPS, 1 - EPS)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


# ------------------------------------------------------------------ load
def load():
    sets = {}
    for k, subs in FOLDS.items():
        parts = [read(P(f"{CV_RUN}_f{k}", f"eval_subset{s}", "predictions.csv")) for s in subs]
        if all(x is not None for x in parts):
            sets[f"cv_fold{k}"] = pd.concat(parts, ignore_index=True)
    if sets:
        sets["cv_pooled"] = pd.concat([v.assign(fold=k) for k, v in sets.items()], ignore_index=True)
    dev = {"dev_msgf_tta_mc": ("msgf_f9", "eval_subset9"), "dev_msgf_tta_only": ("msgf_f9", "eval_subset9_ttaonly"),
           "dev_msgf_mc_only": ("msgf_f9", "eval_subset9_mconly"), "dev_cnn3d": ("base_cnn3d", "eval_subset9"),
           "dev_resnet3d18": ("base_r3d18", "eval_subset9"), "dev_resnet25d": ("base_resnet25d", "eval_subset9"),
           "dev_msgf_single_pass": ("msgf_f9", "eval_subset9_plain")}
    for name, (run, ev) in dev.items():
        d = read(P(run, ev, "predictions.csv"))
        if d is not None:
            sets[name] = d
    print("prediction sets:", ", ".join(sets) or "NONE")
    return sets


# ------------------------------------------------------------------ Q1 / Q2
def aurc(err, score):
    """Area under the risk-coverage curve when the most suspicious (highest score) are rejected first."""
    o = np.argsort(score, kind="stable")                  # keep the least suspicious first
    e = err[o]
    risk = np.cumsum(e) / np.arange(1, len(e) + 1)
    return float(risk.mean())


def oracle_aurc(err):
    return aurc(err, err.astype(float))


def error_detection(d, plain=None):
    y, p, u = d["class"].to_numpy(), d.probability.to_numpy(), d.uncertainty.to_numpy()
    err = ((p >= 0.5) != (y == 1)).astype(int)
    out = dict(n=int(len(d)), errors=int(err.sum()), fp=int(((p >= 0.5) & (y == 0)).sum()),
               fn=int(((p < 0.5) & (y == 1)).sum()), median_u=float(np.median(u)))
    if not 0 < err.sum() < len(err):
        return out, err
    scores = {"uncertainty": u, "abs_p_minus_half": -np.abs(p - 0.5), "entropy_of_mean_p": ent(p)}
    # Bhatia-Davis: samples in [0, 1] with mean m have SD <= sqrt(m (1 - m)), so u is tied to the mean by
    # construction. The normalised uncertainty u / sqrt(m (1 - m)) is the part of u that the mean does not fix.
    m_raw = d["probability_raw"].to_numpy() if "probability_raw" in d else p
    bound = np.sqrt(np.clip(m_raw * (1 - m_raw), 1e-12, None))
    scores["normalised_uncertainty"] = u / bound
    out["share_u_at_bound_ge_0.5"] = float(np.mean(u / bound >= 0.5))
    if plain is not None:
        m = d[["seriesuid", "coordX", "coordY", "coordZ"]].merge(
            plain[["seriesuid", "coordX", "coordY", "coordZ", "probability"]].rename(columns={"probability": "p1"}),
            how="left", on=["seriesuid", "coordX", "coordY", "coordZ"])
        if m.p1.notna().all():
            scores["single_pass_entropy"] = ent(m.p1.to_numpy())
    for k, s in scores.items():
        out[f"auroc_{k}"] = float(roc_auc_score(err, s))
        out[f"aurc_{k}"] = aurc(err, s)
    out["aurc_random"] = float(err.mean())
    out["aurc_oracle"] = oracle_aurc(err)
    return out, err


def conditional_auroc(d, err, n_strata=10):
    """AUROC of u for errors inside strata of equal |p - 0.5| (does u rank errors once p is fixed?)."""
    p, u = d.probability.to_numpy(), d.uncertainty.to_numpy()
    m = np.abs(p - 0.5)
    sel = m < 0.45                          # only the region where errors exist at all
    q = np.unique(np.quantile(m[sel], np.linspace(0, 1, n_strata + 1)))
    rows, num, den = [], 0.0, 0.0
    for a, b in zip(q[:-1], q[1:]):
        s = sel & (m >= a) & (m <= b)
        e = err[s]
        if 0 < e.sum() < len(e):
            auc = roc_auc_score(e, u[s])
            w = e.sum() * (len(e) - e.sum())
            rows.append(dict(lo=float(a), hi=float(b), n=int(s.sum()), errors=int(e.sum()), auroc_u=float(auc)))
            num, den = num + auc * w, den + w
    return dict(strata=rows, weighted_auroc_u=float(num / den) if den else None)


def incremental_value(d, err, k=5):
    """Scan-grouped CV logistic regression: error ~ f(p)  vs  error ~ f(p) + log u."""
    p, u = d.probability.to_numpy(), d.uncertainty.to_numpy()
    sel = np.abs(p - 0.5) < 0.45
    X0 = np.c_[np.abs(p - 0.5), logit(p), logit(p) ** 2][sel]
    X1 = np.c_[X0, np.log(np.clip(u[sel], 1e-8, None))]
    y, scans = err[sel], d.seriesuid.to_numpy()[sel]
    if y.sum() < 10:
        return None
    us = np.unique(scans)
    RNG.shuffle(us)
    fold_of = {s: i % k for i, s in enumerate(us)}
    f = np.array([fold_of[s] for s in scans])
    o0, o1 = np.zeros(len(y)), np.zeros(len(y))
    for i in range(k):
        tr, te = f != i, f == i
        if y[tr].min() == y[tr].max():
            continue
        m0 = LogisticRegression(max_iter=2000).fit(X0[tr], y[tr]); o0[te] = m0.predict_proba(X0[te])[:, 1]
        m1 = LogisticRegression(max_iter=2000).fit(X1[tr], y[tr]); o1[te] = m1.predict_proba(X1[te])[:, 1]
    a0, a1 = roc_auc_score(y, o0), roc_auc_score(y, o1)
    # scan bootstrap of the out-of-fold AUROC difference
    idx = {s: np.where(scans == s)[0] for s in us}
    diffs = []
    for _ in range(N_BOOT):
        b = np.concatenate([idx[s] for s in us[RNG.randint(0, len(us), len(us))]])
        if 0 < y[b].sum() < len(b):
            diffs.append(roc_auc_score(y[b], o1[b]) - roc_auc_score(y[b], o0[b]))
    # in-sample likelihood-ratio test
    m0 = LogisticRegression(C=1e6, max_iter=4000).fit(X0, y)
    m1 = LogisticRegression(C=1e6, max_iter=4000).fit(X1, y)
    ll = lambda m, X: float(np.sum(y * np.log(np.clip(m.predict_proba(X)[:, 1], EPS, 1)) +
                                   (1 - y) * np.log(np.clip(1 - m.predict_proba(X)[:, 1], EPS, 1))))
    lr = 2 * (ll(m1, X1) - ll(m0, X0))
    return dict(n=int(len(y)), errors=int(y.sum()), oof_auroc_p_only=float(a0), oof_auroc_p_plus_u=float(a1),
                delta=float(a1 - a0), delta_ci95=[float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
                lr_stat=float(lr), lr_p=float(chi2.sf(max(lr, 0), 1)), coef_log_u=float(m1.coef_[0, -1]))


def risk_coverage_plot(d, err, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p, u = d.probability.to_numpy(), d.uncertainty.to_numpy()
    fig, ax = plt.subplots(figsize=(4.8, 3.6), dpi=200)
    n = len(err)
    for lab, s, st in (("uncertainty $u$", u, dict(color="#2a78d6", lw=2)),
                       ("$|p-0.5|$", -np.abs(p - 0.5), dict(color="#eb6834", lw=1.8, ls="--"))):
        o = np.argsort(-s, kind="stable")                 # refer the most suspicious first
        caught = np.cumsum(err[o]) / max(1, err.sum())
        k = np.unique(np.r_[np.linspace(1, n, 400).astype(int), np.logspace(0, np.log10(n), 400).astype(int)]) - 1
        ax.plot((k + 1) / n * 100, caught[k] * 100, label=lab, **st)
    ax.plot([0.01, 100], [0.01, 100], color="#9a9893", lw=1, ls=":", label="random")
    ax.set_xscale("log"); ax.set_xlim(0.01, 100); ax.set_ylim(0, 101)
    ax.set_xlabel("Candidates referred (%)"); ax.set_ylabel("Errors caught (%)")
    ax.set_title(title, fontsize=8, loc="left"); ax.grid(True, color="#e4e3df"); ax.legend(frameon=False, fontsize=7)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def u_vs_p_plot(d, err, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p, u = d.probability.to_numpy(), d.uncertainty.to_numpy()
    fig, ax = plt.subplots(figsize=(4.8, 3.6), dpi=200)
    sel = p > 1e-3
    ax.hexbin(p[sel], np.clip(u[sel], 1e-5, None), gridsize=60, bins="log", yscale="log", cmap="Greys", mincnt=1)
    e = sel & (err == 1)
    ax.scatter(p[e], np.clip(u[e], 1e-5, None), s=4, color="#eb6834", label="errors at p = 0.5", lw=0)
    ax.axvline(0.5, color="#2a78d6", lw=1, ls="--")
    ax.set_xlabel("Calibrated probability $p$"); ax.set_ylabel("Uncertainty $u$ (log)")
    ax.set_title(title, fontsize=8, loc="left"); ax.legend(frameon=False, fontsize=7, loc="lower center")
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


# ------------------------------------------------------------------ Q4 domain shift
def domain_shift(sets):
    from luna25_common import L25_DIR
    d25 = read(os.path.join(L25_DIR, "external", "predictions.csv"))
    m = os.path.join(L25_DIR, "external", "metrics.json")
    ref = sets.get("dev_msgf_tta_mc")
    if d25 is None or ref is None:
        return None
    pos16 = ref[ref["class"] == 1]
    u16, p16 = pos16.uncertainty.to_numpy(), pos16.probability.to_numpy()
    u25, p25 = d25.uncertainty.to_numpy(), d25.nodule_prob.to_numpy()
    lab = np.r_[np.zeros(len(u16)), np.ones(len(u25))]
    out = dict(n_luna16_nodule_candidates=int(len(u16)), n_luna25_nodules=int(len(u25)),
               median_u_luna16=float(np.median(u16)), median_u_luna25=float(np.median(u25)),
               auroc_u_luna25_vs_luna16=float(roc_auc_score(lab, np.r_[u16, u25])),
               auroc_low_p_luna25_vs_luna16=float(roc_auc_score(lab, -np.r_[p16, p25])),
               note="LUNA16 side: positive candidates of development subset 9 (TTA+MC); LUNA25: annotated nodules")
    if os.path.exists(m):
        thr = json.load(open(m))["thresholds_from_luna16_validation"]
        for r in ("1", "8"):
            t = thr[r]
            miss = (p25 < t).astype(int)
            if 0 < miss.sum() < len(miss):
                out[f"misses_at_{r}fp"] = dict(n_missed=int(miss.sum()), auroc_u=float(roc_auc_score(miss, u25)),
                                             auroc_distance_to_threshold=float(roc_auc_score(miss, -np.abs(p25 - t))),
                                             auroc_low_p=float(roc_auc_score(miss, -p25)))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.8, 3.2), dpi=200)
    bins = np.logspace(-5, 0, 50)
    ax.hist(np.clip(u16, 1e-5, 1), bins=bins, density=True, alpha=0.6, color="#2a78d6", label="LUNA16 nodules (dev.)")
    ax.hist(np.clip(u25, 1e-5, 1), bins=bins, density=True, alpha=0.6, color="#eb6834", label="LUNA25 nodules")
    ax.set_xscale("log"); ax.set_xlabel("Uncertainty $u$"); ax.set_ylabel("Density"); ax.legend(frameon=False, fontsize=7)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "domain_shift_u.png")); plt.close(fig)
    return out


# ------------------------------------------------------------------ Q5 corruption
def corruption():
    rdir = os.path.join(C.WORK_DIR, "robustness")
    conds = ["clean", "noise25", "noise50", "noise100", "slices2", "slices3", "noise50+slices2"]
    data = {}
    for c in conds:
        d = read(os.path.join(rdir, f"pred_{c}.csv"))
        if d is not None:
            data[c] = d.drop_duplicates(["seriesuid", "coordX", "coordY", "coordZ"])
    if "clean" not in data:
        return None

    def scan_stats(d):
        g = d.groupby("seriesuid")
        top = d.sort_values("probability", ascending=False).groupby("seriesuid").head(20).groupby("seriesuid")
        return pd.DataFrame({"mean_u": g.uncertainty.mean(), "top20_u": top.uncertainty.mean(),
                             "mean_p": g.probability.mean(), "top20_p": top.probability.mean()})

    base = scan_stats(data["clean"])
    out = {}
    for c, d in data.items():
        r, err = error_detection(d)
        row = dict(error_detection=r)
        if c != "clean":
            s = scan_stats(d).reindex(base.index).dropna()
            b = base.reindex(s.index)
            lab = np.r_[np.zeros(len(b)), np.ones(len(s))]
            for col in ("mean_u", "top20_u", "mean_p", "top20_p"):
                row[f"auroc_corrupted_vs_clean_{col}"] = float(roc_auc_score(lab, np.r_[b[col], s[col]]))
            row["paired_increase_mean_u"] = float((s.mean_u - b.mean_u).mean())
            row["share_scans_u_up"] = float((s.mean_u > b.mean_u).mean())
        out[c] = row
    return out


# ------------------------------------------------------------------ main
def main():
    os.makedirs(OUT, exist_ok=True)
    sets = load()
    res = {"sets": list(sets)}
    plain = sets.get("dev_msgf_single_pass")
    rows = []
    for name, d in sets.items():
        if name == "dev_msgf_single_pass" or "uncertainty" not in d:
            continue
        print("==", name)
        r, err = error_detection(d, plain if name.startswith("dev_msgf") else None)
        r["conditional"] = conditional_auroc(d, err)
        r["incremental"] = incremental_value(d, err)
        res[name] = r
        rows.append(dict(set=name, errors=r["errors"], median_u=r["median_u"],
                         auroc_u=r.get("auroc_uncertainty"), auroc_abs=r.get("auroc_abs_p_minus_half"),
                         aurc_u=r.get("aurc_uncertainty"), aurc_abs=r.get("aurc_abs_p_minus_half"),
                         aurc_random=r.get("aurc_random"), aurc_oracle=r.get("aurc_oracle"),
                         auroc_norm_u=r.get("auroc_normalised_uncertainty"),
                         cond_auroc_u=r["conditional"]["weighted_auroc_u"],
                         incr_delta=(r["incremental"] or {}).get("delta"),
                         incr_lr_p=(r["incremental"] or {}).get("lr_p")))
        if name in ("cv_pooled", "dev_msgf_tta_mc"):
            risk_coverage_plot(d, err, os.path.join(OUT, f"risk_coverage_{name}.png"), name)
            u_vs_p_plot(d, err, os.path.join(OUT, f"u_vs_p_{name}.png"), name)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "error_detection_table.csv"), index=False)
    res["checkpoint"] = {f"fold{k}": dict(epoch=EPOCHS[k], median_u=res[f"cv_fold{k}"]["median_u"],
                                          auroc_u=res[f"cv_fold{k}"].get("auroc_uncertainty"),
                                          auroc_abs=res[f"cv_fold{k}"].get("auroc_abs_p_minus_half"))
                         for k in FOLDS if f"cv_fold{k}" in res}
    print("== domain shift (LUNA25)")
    try:
        res["domain_shift"] = domain_shift(sets)
    except Exception as e:                       # noqa: BLE001
        res["domain_shift"] = {"skipped": repr(e)}
    print("== corrupted scans")
    try:
        res["corruption"] = corruption()
    except Exception as e:                       # noqa: BLE001
        res["corruption"] = {"skipped": repr(e)}
    json.dump(res, open(os.path.join(OUT, "paper3_results.json"), "w"), indent=1, default=float)
    print("\nDONE ->", OUT, "\nSend the whole folder work\\paper3")


if __name__ == "__main__":
    main()
