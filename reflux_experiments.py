#!/usr/bin/env python3
"""
Is one person's voice (the study owner, who has acid reflux) more affected by drinks than the others'?

Runs on results/features.csv made by drink_pipeline.py (filtered audio features only, no accelerometer).
Every experiment is run separately for each person, then compared.

E1  Cross-day "Nothing vs. Water"   Train on one day's clips, test on another day's, per person. The only
                                    comparison where all three people recorded the same two classes on more
                                    than one day, so a model can't win by recognising the session.
E2  Shift vs. own baseline          How far each drink moves the voice from that person's own "Nothing"
                                    clips (mean |Cohen's d|, corrected with a label-shuffle null), compared
                                    against a day-to-day "noise floor" (Nothing on day A vs. Nothing on day B).
E3  Same-day shifts and direction   E2 again, but only against Nothing recorded the same day; plus whether
                                    water pushes each feature the same direction on two different days.
E4  Within-person classification    Repeated stratified CV per person, with a permutation test. Most
                                    confounded (each class is one recording block), shown for completeness.

Usage:  python3 reflux_experiments.py --me "iPhone 15"              # all experiments
        python3 reflux_experiments.py --me "iPhone 15" --exp E4     # one experiment; summary is rebuilt
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import LeaveOneGroupOut, RepeatedStratifiedKFold, permutation_test_score
from sklearn.pipeline import make_pipeline

SEED = 42
rng = np.random.default_rng(SEED)

# Chosen before looking at results: features tied to hoarseness / throat clearing / mucus,
# which is how reflux is expected to show in the voice.
VOICE_QUALITY = ["hnr_mean", "hnr_std", "f0_jitter_st", "f0_std_st", "voiced_ratio",
                 "hf_ratio_mean", "hf_ratio_p90", "flatness_mean", "spectral_tilt_db_oct",
                 "centroid_mean", "band_80_300", "band_4000_8000"]
DRINKS = ["Clear+cold", "Clear+hot", "Milky+cold", "Milky+hot", "Carbonated"]


def model(n=100):
    # single-threaded forests; parallelism happens across permutations instead
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestClassifier(n_estimators=n, class_weight="balanced",
                                                random_state=SEED, n_jobs=1))


def cohens_d(a, b):
    """Per-feature d (b minus a), pooled SD."""
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * np.nanvar(a, 0, ddof=1) + (nb - 1) * np.nanvar(b, 0, ddof=1)) / (na + nb - 2))
    return (np.nanmean(b, 0) - np.nanmean(a, 0)) / np.where(sp > 0, sp, np.nan)


def shift(a, b, n_perm=2000):
    """Mean |d| across features minus its average under label shuffling (same group sizes).
    Returns (raw, corrected, p). corrected > 0 = a shift beyond small-sample noise."""
    raw = np.nanmean(np.abs(cohens_d(a, b)))
    both = np.vstack([a, b])
    null = np.empty(n_perm)
    for i in range(n_perm):
        p = rng.permutation(len(both))
        null[i] = np.nanmean(np.abs(cohens_d(both[p[:len(a)]], both[p[len(a):]])))
    return raw, raw - null.mean(), (np.sum(null >= raw) + 1) / (n_perm + 1)


# ------------------------------------------------------------------------------------------
def e1_cross_day(df, people, feats, log):
    log("## E1. Cross-day Nothing vs. Water (train on some days, test on a held-out day)\n")
    log("Labels are shuffled within each day 200 times for the p-value; chance balanced accuracy = 0.50.\n")
    log("| Person | Days used | Clips (Nothing / Water) | Balanced accuracy | p (permutation) |")
    log("|---|---|---|---|---|")
    out = {}
    for p in people:
        g = df[(df["person"] == p) & df["label"].isin(["Nothing", "Clear+cold"])]
        both = [d for d, gd in g.groupby("day") if gd["label"].nunique() == 2]
        g = g[g["day"].isin(both)].reset_index(drop=True)
        X = g[feats].to_numpy(float)
        y = (g["label"] == "Clear+cold").astype(int).to_numpy()
        days = g["day"].to_numpy()

        def run(yy):
            pred = np.empty_like(yy)
            for tr, te in LeaveOneGroupOut().split(X, yy, days):
                pred[te] = model().fit(X[tr], yy[tr]).predict(X[te])
            return balanced_accuracy_score(yy, pred)

        obs = run(y)
        shuffled = []
        for _ in range(200):
            yy = y.copy()
            for d in both:
                m = days == d
                yy[m] = rng.permutation(yy[m])
            shuffled.append(yy)
        null = np.array(Parallel(n_jobs=-1)(delayed(run)(yy) for yy in shuffled))
        pv = (np.sum(null >= obs) + 1) / 201
        out[p] = dict(bal_acc=obs, p=pv, days=both)
        log(f"| {p} | {', '.join(both)} | {(y == 0).sum()} / {(y == 1).sum()} | {obs:.2f} | {pv:.3f} |")
    return out


def e2_shifts(df, people, feats, vq, log, outdir):
    log("## E2. How far each drink moves the voice from the person's own 'Nothing' clips (all days)\n")
    log("Value = mean |Cohen's d| across features **minus** what shuffled labels give with the same "
        "group sizes (0 = no more than noise); p from 2000 shuffles. The **noise floor** row is Nothing "
        "on one day vs. Nothing on another: a real drink effect should beat it.\n")
    rows = []
    for p in people:
        g = df[df["person"] == p]
        base = g[g["label"] == "Nothing"]
        comps = []
        nd = base.groupby("day").size()
        nd = nd[nd >= 2].sort_values(ascending=False)
        if len(nd) >= 2:
            d1, d2 = nd.index[:2]
            comps.append((f"Noise floor: Nothing {d1} vs {d2}", base[base.day == d1], base[base.day == d2]))
        for d in DRINKS:
            if (g["label"] == d).sum() >= 3:
                comps.append((d, base, g[g["label"] == d]))
        for name, a, b in comps:
            r_vq = shift(a[vq].to_numpy(float), b[vq].to_numpy(float))
            r_all = shift(a[feats].to_numpy(float), b[feats].to_numpy(float))
            rows.append(dict(person=p, comparison=name, n=f"{len(a)} vs {len(b)}",
                             vq_raw=r_vq[0], vq_corr=r_vq[1], vq_p=r_vq[2],
                             all_raw=r_all[0], all_corr=r_all[1], all_p=r_all[2]))
    t = pd.DataFrame(rows)
    t.to_csv(outdir / "E2_effect_sizes.csv", index=False)
    log("| Person | Comparison | n | Voice-quality features: corrected shift (p) | All 61 features: corrected shift (p) |")
    log("|---|---|---|---|---|")
    for r in t.itertuples():
        log(f"| {r.person} | {r.comparison} | {r.n} | {r.vq_corr:+.2f} ({r.vq_p:.3f}) | {r.all_corr:+.2f} ({r.all_p:.3f}) |")

    # heatmap of signed d, voice-quality set
    drink_rows = [(p, d) for p in people for d in DRINKS if ((df.person == p) & (df.label == d)).sum() >= 3]
    M = np.array([cohens_d(df[(df.person == p) & (df.label == "Nothing")][vq].to_numpy(float),
                           df[(df.person == p) & (df.label == d)][vq].to_numpy(float)) for p, d in drink_rows])
    fig, ax = plt.subplots(figsize=(11, 0.45 * len(drink_rows) + 2.2))
    im = ax.imshow(M, cmap="RdBu_r", vmin=-3, vmax=3, aspect="auto")
    ax.set_xticks(range(len(vq)), VOICE_QUALITY, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(drink_rows)), [f"{p.split(' (')[0]}: {d}" for p, d in drink_rows], fontsize=8)
    for i in range(1, len(drink_rows)):
        if drink_rows[i][0] != drink_rows[i - 1][0]:
            ax.axhline(i - 0.5, color="k", lw=1)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=6.5,
                        color="white" if abs(M[i, j]) > 1.8 else "black")
    fig.colorbar(im, ax=ax, label="Cohen's d vs. own 'Nothing' (red = higher after drink)")
    ax.set_title("Voice-quality feature shifts after each drink, per person")
    fig.tight_layout()
    fig.savefig(outdir / "E2_feature_shift_heatmap.png", dpi=150)
    plt.close(fig)

    # bar chart
    fig, ax = plt.subplots(figsize=(9, 4.5))
    comps = ["Noise floor"] + DRINKS
    w = 0.8 / len(people)
    colors = ["#c0392b", "#7f8c8d", "#2c3e50"]
    for k, p in enumerate(people):
        tp = t[t.person == p]
        vals = [tp[tp.comparison.str.startswith(c)].vq_corr.mean() if tp.comparison.str.startswith(c).any()
                else np.nan for c in comps]
        ax.bar(np.arange(len(comps)) + (k - (len(people) - 1) / 2) * w, vals, w, label=p, color=colors[k % 3])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(comps)), comps)
    ax.set_ylabel("Corrected mean |d|, voice-quality features")
    ax.set_title("Shift from own baseline, per person (missing bar = no clips of that drink)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / "E2_shift_by_person.png", dpi=150)
    plt.close(fig)
    return t.to_dict("records")


def e3_same_day(df, people, feats, vq, log, outdir):
    log("## E3. Same-day shifts (drink vs. Nothing recorded that same day) and direction consistency\n")
    log("| Person | Day | Drink | n (Nothing vs drink) | Voice-quality corrected shift (p) | All features corrected shift (p) |")
    log("|---|---|---|---|---|---|")
    rows = []
    for p in people:
        g = df[df.person == p]
        for day, gd in g.groupby("day"):
            base = gd[gd.label == "Nothing"]
            if len(base) < 2:
                continue
            for d in DRINKS:
                dd = gd[gd.label == d]
                if len(dd) < 2:
                    continue
                r = shift(base[vq].to_numpy(float), dd[vq].to_numpy(float))
                a = shift(base[feats].to_numpy(float), dd[feats].to_numpy(float))
                rows.append(dict(person=p, day=day, drink=d, vq_corr=r[1], vq_p=r[2], all_corr=a[1], all_p=a[2]))
                log(f"| {p} | {day} | {d} | {len(base)} vs {len(dd)} | {r[1]:+.2f} ({r[2]:.3f}) | {a[1]:+.2f} ({a[2]:.3f}) |")
    pd.DataFrame(rows).to_csv(outdir / "E3_same_day_shifts.csv", index=False)

    log("\n**Does water push the voice the same way on two different days?** Correlation between the "
        "per-feature d vectors (Nothing → Water) from the two days with the most water clips. "
        "1 = identical direction, 0 = unrelated.\n")
    log("| Person | Days | r, all features | r, voice-quality features |")
    log("|---|---|---|---|")
    dirs = {}
    for p in people:
        g = df[df.person == p]
        ok = [d for d, gd in g.groupby("day")
              if (gd.label == "Nothing").sum() >= 2 and (gd.label == "Clear+cold").sum() >= 2]
        if len(ok) < 2:
            continue
        ok = sorted(ok, key=lambda d: -((g.day == d) & (g.label == "Clear+cold")).sum())[:2]

        def dv(day, cols):
            h = g[g.day == day]
            return cohens_d(h[h.label == "Nothing"][cols].to_numpy(float), h[h.label == "Clear+cold"][cols].to_numpy(float))
        rs = []
        for cols in (feats, vq):
            a, b = dv(ok[0], cols), dv(ok[1], cols)
            m = np.isfinite(a) & np.isfinite(b)
            rs.append(np.corrcoef(a[m], b[m])[0, 1])
        dirs[p] = dict(days=ok, r_all=rs[0], r_vq=rs[1],
                       per_feature={f: [float(x), float(y)] for f, x, y in zip(VOICE_QUALITY, dv(ok[0], vq), dv(ok[1], vq))})
        log(f"| {p} | {ok[0]}, {ok[1]} | {rs[0]:+.2f} | {rs[1]:+.2f} |")
    for p, v in dirs.items():
        cons = [f for f, (x, y) in v["per_feature"].items() if np.sign(x) == np.sign(y) and min(abs(x), abs(y)) >= 0.8]
        log(f"\n{p}: voice-quality features that moved the same way with |d| ≥ 0.8 on both days: "
            f"{', '.join(cons) or 'none'}.")
    return dict(same_day=rows, water_direction=dirs)


def e4_within(df, people, feats, log):
    log("## E4. Within-person classification (repeated 5-fold CV ×2, 50-shuffle permutation test)\n")
    log("Caution: each class was recorded as one back-to-back block, so this can be solved by recognising "
        "the block (time, warm-up, cumulative drinking), not the drink. The minimum possible p is 0.02.\n")
    log("| Person | Task | Classes | n | Balanced accuracy | Chance | p |")
    log("|---|---|---|---|---|---|---|")
    out = {}
    common = ["Nothing", "Clear+cold", "Milky+cold"]
    for p in people:
        g = df[df["person"] == p]
        for task, cls in [("All own classes", sorted(g["label"].unique())), ("3 shared classes", common),
                          ("Nothing vs. any drink", None)]:
            if cls is None:
                h, y = g, np.where(g["label"] == "Nothing", "Nothing", "Drink")
            else:
                h = g[g["label"].isin(cls)]
                y = h["label"].to_numpy()
            if pd.Series(y).value_counts().min() < 5:
                continue
            cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED)
            s, _, pv = permutation_test_score(model(100), h[feats].to_numpy(float), y, cv=cv,
                                              scoring="balanced_accuracy", n_permutations=50,
                                              random_state=SEED, n_jobs=-1)
            nc = len(set(y))
            out.setdefault(p, {})[task] = dict(bal_acc=s, p=pv, n=len(y))
            log(f"| {p} | {task} | {nc} | {len(y)} | {s:.2f} | {1 / nc:.2f} | {pv:.3f} |")
    return out


def main():
    ap = argparse.ArgumentParser()
    here = Path(__file__).resolve().parent
    ap.add_argument("--features", type=Path, default=here / "results" / "features.csv")
    ap.add_argument("--out", type=Path, default=here / "results" / "reflux")
    ap.add_argument("--me", default="iPhone 15", help="start of the study owner's speaker/phone name")
    ap.add_argument("--exp", default="E1,E2,E3,E4", help="comma-separated experiments to run")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    exps = [e.strip().upper() for e in args.exp.split(",")]

    df = pd.read_csv(args.features)
    df["day"] = df["folder"].str.extract(r"(\d{4}-\d{2}-\d{2})_\d{2}-\d{2}-\d{2}")[0]
    feats = [c for c in df.columns if c.startswith("filt__")]
    vq = [f"filt__{c}" for c in VOICE_QUALITY]
    names = {s: (f"You ({s})" if s.startswith(args.me) else s) for s in df["speaker"].unique()}
    df["person"] = df["speaker"].map(names)
    people = sorted(df["person"].unique(), key=lambda p: (not p.startswith("You"), p))

    runners = {"E1": lambda log: e1_cross_day(df, people, feats, log),
               "E2": lambda log: e2_shifts(df, people, feats, vq, log, args.out),
               "E3": lambda log: e3_same_day(df, people, feats, vq, log, args.out),
               "E4": lambda log: e4_within(df, people, feats, log)}
    for e in exps:
        lines = []

        def log(s="", lines=lines):
            print(s, flush=True)
            lines.append(s)
        res = runners[e](log)
        (args.out / f"{e}.md").write_text("\n".join(lines) + "\n")
        (args.out / f"{e}.json").write_text(json.dumps(res, indent=2, default=float))

    head = ["# Is the study owner's voice more affected by drinks?\n",
            "Filtered audio features only (no accelerometer). Each person is analysed on their own data.\n",
            "Clips per person, day and class:\n",
            pd.crosstab([df["person"], df["day"]], df["label"]).to_markdown() + "\n"]
    parts = [(args.out / f"{e}.md").read_text() for e in ["E1", "E2", "E3", "E4"] if (args.out / f"{e}.md").exists()]
    (args.out / "reflux_summary.md").write_text("\n".join(head + parts))
    print(f"\nWritten to {args.out}")


if __name__ == "__main__":
    main()
