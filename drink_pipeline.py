#!/usr/bin/env python3
"""
What are we drinking?  Voice-based drink classification pipeline.
Group 6: Megan Wells, Morgan Roach, Zoe Moccia

Stages
  1. Load      Find every Sensor Logger recording folder, decode Microphone.mp4 to 16 kHz mono,
               read the label from StudyMetadata.json (fallback: folder name) and the speaker
               (phone) from Metadata.csv.
  2. Filter    Time- and frequency-domain preprocessing (DC removal, zero-phase Butterworth
               band-pass 80-7000 Hz, energy-based silence trimming, RMS loudness normalisation).
  3. Features  One feature vector per recording: time-domain, spectral, MFCC, pitch/voice
               quality, plus (optionally) accelerometer features from the proposal.
  4. Split     Stratified 80/20 train/test with a fixed seed. Hyper-parameters are tuned with
               5-fold stratified CV on the training set only; the test set is scored once.
  5. Models    Majority-class baseline, Decision Tree, Random Forest.
  6. Report    Metrics, confusion matrices, feature importances, a filtering ablation,
               and speaker-confound checks (leave-one-speaker-out, speaker-ID test).

Usage
  python drink_pipeline.py                         # data = parent folder of this script
  python drink_pipeline.py --data /path/to/Drink_Data --out results
"""
import argparse
import json
import re
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal
from scipy.fft import dct

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay, f1_score)
from sklearn.model_selection import (GridSearchCV, LeaveOneGroupOut, RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_val_score, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

FS = 16000          # audio sample rate (Sensor Logger records 16 kHz AAC)
SEED = 42
TEST_SIZE = 0.20
BAND = (80, 7000)   # band-pass edges in Hz (speech band; Nyquist is 8 kHz)
FRAME, HOP = 400, 160   # 25 ms frames, 10 ms hop

CLASSES = ["Nothing", "Clear+cold", "Clear+hot", "Milky+cold", "Milky+hot", "Carbonated"]
META_TO_CLASS = {
    "Nothing": "Nothing",
    "Clear + cold (water, juice)": "Clear+cold",
    "Clear + hot (tea)": "Clear+hot",
    "Milky + cold": "Milky+cold",
    "Milky + hot": "Milky+hot",
    "Carbonated": "Carbonated",
}
NAME_PATTERNS = [(r"no_?liquid|nothing", "Nothing"), (r"water|juice", "Clear+cold"),
                 (r"tea|broth", "Clear+hot"), (r"iced_?coff", "Milky+cold"),
                 (r"hot_?coff|cocoa|chocolate", "Milky+hot"),
                 (r"carbon|soda|seltzer|sparkl", "Carbonated")]


# --------------------------------------------------------------------------------------
# 1. Loading
# --------------------------------------------------------------------------------------
def find_recordings(root: Path):
    return sorted(p for p in root.iterdir() if p.is_dir() and (p / "Microphone.mp4").exists())


def read_label(rec: Path):
    """Return (label, source, folder-name hint). The in-app answer wins over the folder name."""
    meta = None
    try:
        for q in json.loads((rec / "StudyMetadata.json").read_text()):
            if "drink" in str(q.get("title", "")).lower():
                meta = META_TO_CLASS.get(q.get("value"))
    except Exception:
        pass
    name = re.sub(r"-?\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}$", "", rec.name).lower()
    hint = next((c for pat, c in NAME_PATTERNS if name and re.search(pat, name)), None)
    if meta:
        return meta, "app", hint
    if hint:
        return hint, "folder name", hint
    return None, "missing", hint


def read_speaker(rec: Path):
    try:
        m = pd.read_csv(rec / "Metadata.csv").iloc[0]
        return f"{m['device name']} ({str(m['device id'])[:4]})"
    except Exception:
        return "unknown"


def load_audio(path: Path):
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1",
                          "-ar", str(FS), "-"], capture_output=True, check=True)
    return np.frombuffer(out.stdout, dtype=np.float32).astype(np.float64)


# --------------------------------------------------------------------------------------
# 2. Filtering / preprocessing
# --------------------------------------------------------------------------------------
def frames(x, n=FRAME, hop=HOP):
    if len(x) < n:
        x = np.pad(x, (0, n - len(x)))
    return np.lib.stride_tricks.sliding_window_view(x, n)[::hop]


def activity_mask(x, n=FRAME, hop=HOP):
    """Energy-based voice activity: frames >12 dB above the noise floor (and within 45 dB of the peak)."""
    db = 10 * np.log10(np.mean(frames(x, n, hop) ** 2, axis=1) + 1e-12)
    thr = max(np.percentile(db, 10) + 12, db.max() - 45)
    act = db > thr
    if act.sum() < 5:
        act = db >= np.median(db)
    return act, db


BP_SOS = signal.butter(4, BAND, btype="bandpass", fs=FS, output="sos")


def preprocess(x, filtered=True):
    """filtered=False returns the raw (DC-removed) clip, used for the ablation."""
    x = x - np.mean(x)
    if not filtered:
        return x
    # Frequency domain: zero-phase band-pass removes handling rumble, breath pops, mains hum (<80 Hz)
    # and the codec's noisy top band (>7 kHz) without shifting the timing of consonant bursts.
    x = signal.sosfiltfilt(BP_SOS, x)
    # Time domain: trim leading/trailing silence so 'how long before you started talking'
    # does not leak into the features.
    act, _ = activity_mask(x)
    idx = np.flatnonzero(act)
    pad = 10  # 100 ms
    start = max(idx[0] - pad, 0) * HOP
    stop = min((idx[-1] + pad) * HOP + FRAME, len(x))
    x = x[start:stop]
    # Time domain: RMS normalisation removes mouth-to-phone distance / talking loudness.
    return x / (np.sqrt(np.mean(x ** 2)) + 1e-12) * 0.1


# --------------------------------------------------------------------------------------
# 3. Features
# --------------------------------------------------------------------------------------
def mel_filterbank(nfilt=26, nfft=512, fs=FS, fmin=0.0, fmax=None):
    fmax = fmax or fs / 2
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    imel = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = imel(np.linspace(mel(fmin), mel(fmax), nfilt + 2))
    bins = np.floor((nfft + 1) * pts / fs).astype(int)
    fb = np.zeros((nfilt, nfft // 2 + 1))
    for i in range(1, nfilt + 1):
        l, c, r = bins[i - 1], bins[i], bins[i + 1]
        if c > l:
            fb[i - 1, l:c] = (np.arange(l, c) - l) / (c - l)
        if r > c:
            fb[i - 1, c:r] = (r - np.arange(c, r)) / (r - c)
    return fb


MEL_FB = mel_filterbank()


def audio_features(x):
    f = {}
    rms = np.sqrt(np.mean(x ** 2)) + 1e-12
    fr = frames(x)
    act, db = activity_mask(x)
    idx = np.flatnonzero(act)
    span = act[idx[0]: idx[-1] + 1]

    # ---- time domain ----
    f["duration_s"] = len(x) / FS
    f["speech_span_s"] = len(span) * HOP / FS
    f["active_fraction"] = span.mean()                       # 1 - pause fraction
    env = np.convolve(db, np.ones(5) / 5, mode="same")
    peaks, _ = signal.find_peaks(env, prominence=6, distance=8)
    f["syllable_rate"] = len(peaks) / (f["speech_span_s"] + 1e-9)   # speaking-rate proxy
    f["env_db_std"] = db[act].std()
    f["env_db_range"] = np.percentile(db[act], 95) - np.percentile(db[act], 5)
    f["amp_std"] = (np.abs(x) / rms).std()                  # proposal: std of magnitude (scale-free)
    f["crest_factor"] = np.abs(x).max() / rms
    zcr = np.mean(np.abs(np.diff(np.sign(fr), axis=1)) > 0, axis=1)
    f["zcr_mean"], f["zcr_std"] = zcr[act].mean(), zcr[act].std()

    # ---- frequency domain ----
    win, nfft = np.hanning(FRAME), 512
    S = np.abs(np.fft.rfft(fr * win, nfft)) ** 2
    freqs = np.fft.rfftfreq(nfft, 1 / FS)
    Sa = S[act]
    tot = Sa.sum(1) + 1e-12
    cent = (Sa * freqs).sum(1) / tot
    bw = np.sqrt((Sa * (freqs - cent[:, None]) ** 2).sum(1) / tot)
    roll = freqs[np.argmax(np.cumsum(Sa, 1) / tot[:, None] >= 0.85, axis=1)]
    flat = np.exp(np.mean(np.log(Sa + 1e-12), 1)) / (np.mean(Sa, 1) + 1e-12)
    hf = Sa[:, freqs >= 4000].sum(1) / tot                     # sibilant 'sharpness'
    Sn = Sa / tot[:, None]
    flux = np.sqrt((np.diff(Sn, axis=0) ** 2).sum(1))
    for name, v in [("centroid", cent), ("bandwidth", bw), ("rolloff85", roll),
                    ("flatness", flat), ("hf_ratio", hf), ("flux", flux)]:
        f[f"{name}_mean"], f[f"{name}_std"] = v.mean(), v.std()
    f["hf_ratio_p90"] = np.percentile(hf, 90)                  # how sharp the /s/ /t/ /k/ peaks get
    ltas = Sa.mean(0)
    ref = ltas[freqs >= 80].sum()
    for lo, hi in [(80, 300), (300, 1000), (1000, 2000), (2000, 4000), (4000, 8001)]:
        f[f"band_{lo}_{min(hi, 8000)}"] = ltas[(freqs >= lo) & (freqs < hi)].sum() / ref
    m = (freqs >= 80) & (freqs <= 7000)
    f["dominant_freq"] = freqs[m][np.argmax(ltas[m])]          # proposal: dominant frequency
    f["spectral_tilt_db_oct"] = np.polyfit(np.log2(freqs[m]), 10 * np.log10(ltas[m] + 1e-20), 1)[0]

    # ---- MFCCs (pre-emphasised, coefficient 0 = loudness dropped) ----
    pe = np.append(x[0], x[1:] - 0.97 * x[:-1])
    P = np.abs(np.fft.rfft(frames(pe)[act] * win, nfft)) ** 2
    mf = dct(np.log(P @ MEL_FB.T + 1e-10), type=2, norm="ortho", axis=1)[:, 1:13]
    for i in range(mf.shape[1]):
        f[f"mfcc{i + 1}_mean"], f[f"mfcc{i + 1}_std"] = mf[:, i].mean(), mf[:, i].std()

    # ---- pitch & voice quality (normalised autocorrelation, 40 ms frames) ----
    n2 = 640
    fr2 = frames(x, n2)
    act2, _ = activity_mask(x, n2)
    w2 = np.hanning(n2)
    r = np.fft.irfft(np.abs(np.fft.rfft(fr2 * w2, 2 * n2)) ** 2)[:, :n2]
    rw = np.fft.irfft(np.abs(np.fft.rfft(w2, 2 * n2)) ** 2)[:n2]
    rn = (r / (r[:, :1] + 1e-12)) / (rw / rw[0])
    lo, hi = FS // 400, FS // 70                              # 70-400 Hz pitch range
    seg = rn[:, lo:hi]
    k = np.argmax(seg, 1)
    peak = np.clip(seg[np.arange(len(seg)), k], 1e-4, 0.999)
    voiced = act2 & (peak > 0.5)
    f["voiced_ratio"] = voiced.sum() / max(act2.sum(), 1)
    if voiced.sum() >= 3:
        f0 = FS / (k[voiced] + lo)
        st = 12 * np.log2(f0 / np.median(f0))
        f["f0_median"] = np.median(f0)
        f["f0_std_st"] = st.std()
        f["f0_range_st"] = np.percentile(st, 90) - np.percentile(st, 10)
        f["f0_jitter_st"] = np.median(np.abs(np.diff(st)))
        hnr = 10 * np.log10(peak[voiced] / (1 - peak[voiced]))
        f["hnr_mean"], f["hnr_std"] = hnr.mean(), hnr.std()
    else:
        for c in ["f0_median", "f0_std_st", "f0_range_st", "f0_jitter_st", "hnr_mean", "hnr_std"]:
            f[c] = np.nan
    return f


def accel_features(rec: Path):
    """Accelerometer features named in the proposal. Sampled at ~100 Hz, so it cannot see the voice
    itself (F0 is 85-255 Hz, Nyquist here is 50 Hz); it mostly captures how the phone was held."""
    try:
        d = pd.read_csv(rec / "Accelerometer.csv")
        mag = np.sqrt(d["x"] ** 2 + d["y"] ** 2 + d["z"] ** 2).to_numpy()
        fs = 1 / np.median(np.diff(d["seconds_elapsed"]))
        fq, p = signal.welch(signal.detrend(mag), fs=fs, nperseg=min(256, len(mag)))
        return {"acc_mag_mean": mag.mean(), "acc_mag_std": mag.std(),
                "acc_dom_freq": fq[1:][np.argmax(p[1:])],
                "acc_hf_ratio": p[fq > 5].sum() / (p[1:].sum() + 1e-12)}
    except Exception:
        return {"acc_mag_mean": np.nan, "acc_mag_std": np.nan, "acc_dom_freq": np.nan, "acc_hf_ratio": np.nan}


def build_dataset(root: Path, out: Path):
    rows, audit, demo = [], [], None
    recs = find_recordings(root)
    print(f"Found {len(recs)} recordings in {root}")
    for i, rec in enumerate(recs, 1):
        label, src, hint = read_label(rec)
        spk = read_speaker(rec)
        audit.append({"folder": rec.name, "label": label, "label_source": src,
                      "folder_name_hint": hint, "speaker": spk,
                      "conflict": bool(hint and label and hint != label)})
        if label is None:
            continue
        try:
            x = load_audio(rec / "Microphone.mp4")
        except Exception as e:
            print(f"  ! could not decode {rec.name}: {e}")
            continue
        raw = {f"raw__{k}": v for k, v in audio_features(preprocess(x, False)).items()}
        filt = {f"filt__{k}": v for k, v in audio_features(preprocess(x, True)).items()}
        rows.append({"folder": rec.name, "label": label, "speaker": spk, **raw, **filt,
                     **accel_features(rec)})
        if demo is None and label == "Nothing":
            demo = (rec.name, x)
        if i % 20 == 0:
            print(f"  processed {i}/{len(recs)}")
    pd.DataFrame(audit).to_csv(out / "labels_audit.csv", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(out / "features.csv", index=False)
    return df, pd.DataFrame(audit), demo


# --------------------------------------------------------------------------------------
# Model helpers
# --------------------------------------------------------------------------------------
class DropCols(BaseEstimator, TransformerMixin):
    def __init__(self, cols=("speaker",)):
        self.cols = cols

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.drop(columns=list(self.cols)).to_numpy(dtype=float)


class SpeakerNorm(BaseEstimator, TransformerMixin):
    """Subtract each speaker's mean feature vector (learned from training rows only), divide by the
    global std. Mimics a deployment where each user first records a few baseline clips."""

    def fit(self, X, y=None):
        F = X.drop(columns="speaker").astype(float)
        self.g_mean_ = F.mean()
        self.g_std_ = F.std().replace(0, 1).fillna(1)
        self.s_mean_ = F.groupby(X["speaker"]).mean()
        return self

    def transform(self, X):
        F = X.drop(columns="speaker").astype(float).copy()
        for s, ix in F.groupby(X["speaker"]).groups.items():
            mu = self.s_mean_.loc[s] if s in self.s_mean_.index else self.g_mean_
            F.loc[ix] = F.loc[ix] - mu.fillna(self.g_mean_)
        return (F / self.g_std_).to_numpy(dtype=float)


def make_pipe(clf, speaker_norm=False):
    return Pipeline([("prep", SpeakerNorm() if speaker_norm else DropCols()),
                     ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                     ("clf", clf)])


def rf(**kw):
    return RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED,
                                  n_jobs=-1, **kw)


def plot_cm(y_true, y_pred, labels, title, path):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred, labels=labels), display_labels=labels
                           ).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title, fontsize=11)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# 4-6. Split, train, evaluate
# --------------------------------------------------------------------------------------
def run_task(task, df, y, groups, feat_sets, out, log):
    labels = [c for c in (CLASSES if task == "6class" else ["Nothing", "Drank something"]) if c in set(y)]
    idx = np.arange(len(df))
    tr, te = train_test_split(idx, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    ytr, yte = y[tr], y[te]
    log(f"\n## Task: {task}  (train n={len(tr)}, test n={len(te)})\n")
    log("Class counts (train / test): " + ", ".join(
        f"{c} {np.sum(ytr == c)}/{np.sum(yte == c)}" for c in labels) + "\n")

    main_cols = feat_sets["Audio, filtered (main)"]
    X = df[main_cols + ["speaker"]]
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    models = {
        "Baseline (majority class)": (DummyClassifier(strategy="most_frequent"), {}),
        "Decision tree": (DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
                          {"clf__max_depth": [2, 3, 4, 6, None], "clf__min_samples_leaf": [1, 3, 6],
                           "clf__criterion": ["gini", "entropy"]}),
        "Random forest": (rf(), {"clf__max_depth": [None, 6], "clf__min_samples_leaf": [1, 3],
                                 "clf__max_features": ["sqrt", 0.3]}),
    }
    log("| Model | CV macro-F1 (train) | Test accuracy | Test balanced acc. | Test macro-F1 | Best params |")
    log("|---|---|---|---|---|---|")
    fitted, results = {}, {}
    for name, (clf, grid) in models.items():
        pipe = make_pipe(clf)
        if grid:
            gs = GridSearchCV(pipe, grid, cv=cv, scoring="f1_macro", n_jobs=-1).fit(X.iloc[tr], ytr)
            best, cvs, params = gs.best_estimator_, gs.best_score_, {k[5:]: v for k, v in gs.best_params_.items()}
        else:
            cvs = cross_val_score(pipe, X.iloc[tr], ytr, cv=cv, scoring="f1_macro").mean()
            best, params = pipe.fit(X.iloc[tr], ytr), {}
        pred = best.predict(X.iloc[te])
        r = dict(cv_f1=cvs, acc=accuracy_score(yte, pred), bal_acc=balanced_accuracy_score(yte, pred),
                 f1=f1_score(yte, pred, average="macro"), params=params)
        results[name], fitted[name] = r, best
        log(f"| {name} | {cvs:.2f} | {r['acc']:.2f} | {r['bal_acc']:.2f} | {r['f1']:.2f} | "
            f"{', '.join(f'{k}={v}' for k, v in params.items()) or '-'} |")
        if name != "Baseline (majority class)":
            slug = name.split()[0].lower()
            plot_cm(yte, pred, labels, f"{name} - {task} (test set)\nacc {r['acc']:.2f}, macro-F1 {r['f1']:.2f}",
                    out / f"confusion_{task}_{slug}.png")
            with open(out / f"classification_report_{task}_{slug}.txt", "w") as fh:
                fh.write(classification_report(yte, pred, labels=labels, zero_division=0))

    # Decision tree picture (readable rules)
    dt = fitted["Decision tree"].named_steps["clf"]
    names = [c.replace("filt__", "") for c in main_cols]
    fig, ax = plt.subplots(figsize=(min(4 + 3 * dt.get_n_leaves() ** 0.8, 40), 2.6 * min(dt.get_depth(), 5) + 2))
    plot_tree(dt, feature_names=names, class_names=list(dt.classes_), filled=True, max_depth=4,
              fontsize=7, ax=ax, impurity=False, proportion=True)
    fig.savefig(out / f"decision_tree_{task}.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    (out / f"decision_tree_{task}.txt").write_text(export_text(dt, feature_names=names))

    # Feature importance (random forest)
    rfm = fitted["Random forest"]
    mdi = pd.Series(rfm.named_steps["clf"].feature_importances_, index=names).sort_values(ascending=False)
    pi = permutation_importance(rfm, X.iloc[te], yte, scoring="f1_macro", n_repeats=30, random_state=SEED, n_jobs=-1)
    perm = pd.Series(pi.importances_mean, index=list(X.columns)).drop("speaker")
    perm.index = [c.replace("filt__", "") for c in perm.index]
    pd.DataFrame({"rf_impurity_importance": mdi, "test_permutation_importance": perm}
                 ).sort_values("rf_impurity_importance", ascending=False).to_csv(out / f"feature_importance_{task}.csv")
    top = mdi.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top.index, top.values, color="#3b6ea5")
    ax.set_xlabel("Random-forest impurity importance")
    ax.set_title(f"Top 15 features - {task}")
    fig.tight_layout()
    fig.savefig(out / f"feature_importance_{task}.png", dpi=150)
    plt.close(fig)
    log(f"\nTop RF features: {', '.join(mdi.head(8).index)}\n")

    # Filtering / feature-set ablation, same split, same RF settings
    log("### Ablation: does filtering help? (random forest, default settings, same split)\n")
    log("| Feature set | # features | Repeated 5x3 CV macro-F1 (train) | Test macro-F1 |")
    log("|---|---|---|---|")
    rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    abl = {}
    for name, cols in feat_sets.items():
        sn = "speaker-normalised" in name
        Xa = df[cols + ["speaker"]]
        s = cross_val_score(make_pipe(rf(), sn), Xa.iloc[tr], ytr, cv=rcv, scoring="f1_macro", n_jobs=1)
        p = make_pipe(rf(), sn).fit(Xa.iloc[tr], ytr).predict(Xa.iloc[te])
        abl[name] = dict(cv=s.mean(), cv_sd=s.std(), test=f1_score(yte, p, average="macro"))
        log(f"| {name} | {len(cols)} | {s.mean():.2f} ± {s.std():.2f} | {abl[name]['test']:.2f} |")

    # Speaker confound: leave-one-speaker-out
    log("\n### Leave-one-speaker-out (train on 2 phones, test on the 3rd; RF on filtered audio)\n")
    log("| Held-out speaker | n | Classes it has that training lacks | Accuracy | Macro-F1 |")
    log("|---|---|---|---|---|")
    loso = {}
    for trg, teg in LeaveOneGroupOut().split(X, y, groups):
        p = make_pipe(rf()).fit(X.iloc[trg], y[trg]).predict(X.iloc[teg])
        spk = groups[teg][0]
        missing = sorted(set(y[teg]) - set(y[trg]))
        loso[spk] = dict(acc=accuracy_score(y[teg], p), f1=f1_score(y[teg], p, average="macro"))
        log(f"| {spk} | {len(teg)} | {', '.join(missing) or '-'} | {loso[spk]['acc']:.2f} | {loso[spk]['f1']:.2f} |")
    return dict(results=results, ablation=abl, loso=loso, split=dict(train=len(tr), test=len(te)))


def filter_demo_plot(demo, out):
    name, x = demo
    raw = x - x.mean()
    filt = preprocess(x, True)
    fig, axs = plt.subplots(3, 2, figsize=(12, 9))
    t = np.arange(len(raw)) / FS
    axs[0, 0].plot(t, raw, lw=0.4, color="#555"); axs[0, 0].set_title("Raw waveform")
    axs[1, 0].plot(np.arange(len(filt)) / FS, filt, lw=0.4, color="#3b6ea5")
    axs[1, 0].set_title("Band-passed, silence-trimmed, RMS-normalised")
    for ax, sig, ttl in [(axs[0, 1], raw, "Raw spectrogram"), (axs[1, 1], filt, "Filtered spectrogram")]:
        f, tt, S = signal.spectrogram(sig, fs=FS, nperseg=512, noverlap=384)
        ax.pcolormesh(tt, f, 10 * np.log10(S + 1e-14), shading="auto", cmap="magma")
        ax.set_ylabel("Hz"); ax.set_title(ttl)
    w, h = signal.sosfreqz(BP_SOS, worN=4096, fs=FS)
    axs[2, 0].semilogx(w[1:], 20 * np.log10(np.abs(h[1:]) + 1e-12)); axs[2, 0].set_ylim(-60, 5)
    axs[2, 0].set_title(f"Band-pass response ({BAND[0]}-{BAND[1]} Hz, 4th-order Butterworth, zero-phase)")
    axs[2, 0].set_xlabel("Hz"); axs[2, 0].grid(alpha=.3)
    for sig, lab in [(raw, "raw"), (filt, "filtered")]:
        f, p = signal.welch(sig, fs=FS, nperseg=1024)
        axs[2, 1].semilogy(f, p / p.max(), label=lab, lw=1)
    axs[2, 1].set_title("Long-term spectrum"); axs[2, 1].set_xlabel("Hz"); axs[2, 1].legend()
    for ax in axs[:2, 0]:
        ax.set_xlabel("s")
    fig.suptitle(f"Preprocessing example: {name}", fontsize=12)
    fig.tight_layout()
    fig.savefig(out / "filtering_example.png", dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    lines = []

    def log(s=""):
        print(s)
        lines.append(s)

    df, audit, demo = build_dataset(args.data, args.out)
    log("# What are we drinking? - pipeline results\n")
    log(f"Recordings used: {len(df)} (skipped {int(audit['label'].isna().sum())} with no label)\n")
    conf = audit[audit["conflict"]]
    if len(conf):
        log("**Label conflicts (app answer used; please double-check):** " + "; ".join(
            f"{r.folder}: app={r.label}, folder name suggests {r.folder_name_hint}" for r in conf.itertuples()) + "\n")
    log("Recordings per class and speaker (phone):\n")
    log(pd.crosstab(df["label"], df["speaker"], margins=True).reindex(CLASSES + ["All"]).dropna(how="all")
        .fillna(0).astype(int).to_markdown() + "\n")
    if demo:
        filter_demo_plot(demo, args.out)

    raw_cols = [c for c in df.columns if c.startswith("raw__")]
    filt_cols = [c for c in df.columns if c.startswith("filt__")]
    acc_cols = [c for c in df.columns if c.startswith("acc_")]
    feat_sets = {
        "Audio, no filtering": raw_cols,
        "Audio, filtered (main)": filt_cols,
        "Audio, filtered + accelerometer": filt_cols + acc_cols,
        "Accelerometer only": acc_cols,
        "Audio, filtered, speaker-normalised": filt_cols,
    }
    groups = df["speaker"].to_numpy()

    # Speaker-ID sanity check
    sid = cross_val_score(make_pipe(rf()), df[filt_cols + ["speaker"]], groups,
                          cv=StratifiedKFold(5, shuffle=True, random_state=SEED), scoring="balanced_accuracy")
    log(f"Speaker-ID check: a random forest on the same audio features identifies *which phone/person* "
        f"with balanced accuracy {sid.mean():.2f} (chance {1 / len(set(groups)):.2f}).\n")

    summary = {}
    y6 = df["label"].to_numpy()
    summary["6class"] = run_task("6class", df, y6, groups, feat_sets, args.out, log)
    yb = np.where(y6 == "Nothing", "Nothing", "Drank something")
    summary["binary"] = run_task("binary", df, yb, groups, feat_sets, args.out, log)

    (args.out / "summary.md").write_text("\n".join(lines))
    (args.out / "metrics.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nAll outputs written to {args.out}")


if __name__ == "__main__":
    main()
