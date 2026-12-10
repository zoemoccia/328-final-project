# What are we drinking? Pipeline

`drink_pipeline.py` classifies what someone just drank from a recording of them reading the tongue twister. It works on the Sensor Logger folders in `Drink_Data/`.

## Run it

```bash
pip install numpy scipy scikit-learn pandas matplotlib tabulate   # ffmpeg must also be installed
python3 pipeline/drink_pipeline.py            # reads ../ , writes pipeline/results/
```

Add new recordings to `Drink_Data/` and re-run. Any folder containing `Microphone.mp4` is picked up.

## Stages

| Stage | What happens |
|---|---|
| 1. Load | `Microphone.mp4` is decoded to 16 kHz mono. The label comes from the in-app "What did you drink?" answer (`StudyMetadata.json`). If that's missing, the folder name is used instead. The speaker is taken from the phone in `Metadata.csv`. `labels_audit.csv` lists every file and flags conflicts. |
| 2. Filter | See below. |
| 3. Features | 61 audio features per clip. **Time-domain:** speech duration, pause fraction, syllable rate, loudness-envelope variability, std of magnitude (from the proposal), crest factor, zero-crossing rate. **Frequency-domain:** spectral centroid, bandwidth, roll-off, flatness, flux, band-energy ratios, spectral tilt, dominant frequency (from the proposal), and the high-frequency (>4 kHz) energy ratio. That last one measures the sharpness of /s/, /t/ and /k/, which the proposal hypothesises gets lost when the throat isn't clear. **MFCC 1–12:** mean and std. **Voice quality:** F0 median/variability, a jitter proxy, harmonics-to-noise ratio, voiced ratio. **Optional:** 4 accelerometer features (std of magnitude, dominant frequency, and others). |
| 4. Split | Stratified 80/20 train/test split with seed 42. Hyper-parameters are tuned with 5-fold stratified CV on the training set only, and the test set is scored once. |
| 5. Models | Majority-class baseline, a decision tree (depth, leaf size and criterion tuned) and a random forest (300 trees; depth, leaf size and max_features tuned). Both use balanced class weights because the classes are uneven. |
| 6. Report | Writes `summary.md`, `metrics.json`, confusion matrices, a decision-tree diagram and its rules as text, feature importances, a filtering ablation and speaker-confound checks. Two tasks are run: the 6-class task and a binary "Nothing vs. drank something" task (the water-reminder use case). |

## Filtering, and why

**Frequency domain: a 4th-order Butterworth band-pass from 80 to 7000 Hz, applied forward and backward (zero-phase).**
- Below 80 Hz there is no voice, only handling thumps, breath pops on the mic, HVAC/mains hum and table bumps. These differ between sessions and rooms, so the model could learn them instead of the voice.
- Above 7 kHz, the 16 kHz AAC codec makes noisy, compressed content (see `filtering_example.png`).
- The filter is zero-phase so the timing of consonant bursts doesn't shift. Timing matters for the syllable-rate and sharpness features.

**Time domain:**
- *DC removal.*
- *Energy-based silence trimming.* How long someone waited before talking is not a property of their voice.
- *RMS normalisation.* This removes the effect of how far the phone was from the mouth.
- *Pre-emphasis (0.97), applied only for the MFCCs.* It flattens the natural roll-off of speech. The tilt and high-frequency features are measured without it, so they reflect the real spectral balance.

**What we chose not to filter:**
- **No noise reduction (spectral subtraction or Wiener filtering).** These remove exactly the breathy, wet, high-frequency detail we are trying to measure.
- **No filtering of the accelerometer for voice.** It samples at about 100 Hz, so its Nyquist limit is 50 Hz. The voice fundamental is about 85–255 Hz, so the accelerometer cannot capture voice vibration. It mostly records how the phone was held. It is kept as an optional, separately tested feature group, as the proposal planned.

**Ablation (see `summary.md`):** without filtering, CV scores come out slightly higher. We still treat the filtered version as the main model because the raw clips contain session cues: room noise, mic distance, and when the speaker started talking. Our data shows the classifier picks up who and where very easily (next section). The unfiltered gain is most likely those cues, not the drink.

## Results on the current 124 clips, and an important caveat

| Task | Baseline macro-F1 | Decision tree | Random forest |
|---|---|---|---|
| 6-class (test n=25) | 0.06 | 0.49 | **0.79** (acc 0.76) |
| Nothing vs. drank (test n=25) | 0.43 | 0.67 | **0.80** (acc 0.88) |

**These numbers are almost certainly optimistic.**
1. **Speaker confound.** The same features identify which phone/person made a recording with 100% balanced accuracy, and the drinks are not spread evenly across people. All Carbonated clips come from one phone, and Clear+hot and Milky+hot are missing from that phone. **Leave-one-speaker-out** accuracy on the 6-class task falls to about 0.15, which is chance level. So far, the model does not generalise to a new person.
2. **Session leakage.** Each drink was mostly recorded in one back-to-back burst (for example, five iced-coffee clips within three minutes). A random split puts clips from the same session in both train and test, so the model can match the session rather than the drink.
3. **Accelerometer alone scores 0.65 CV macro-F1 on the binary task.** The phone's motion can't hear the drink, so this is a further sign that session and handling cues are leaking in.

**To get an honest estimate:**
- Have every person record every class.
- Spread each class across several days, and alternate drinks within a session.
- Report leave-one-speaker-out, or at least a split grouped by session.

The `SpeakerNorm` option already in the code supports per-user calibration: each user first records a few baseline clips.

## Is the study owner's voice more affected? (`reflux_experiments.py`)

`python3 pipeline/reflux_experiments.py --me "iPhone 15"` runs four experiments, each person separately. Results go to `results/reflux/` (`reflux_summary.md` plus plots). Use `--exp E1,E3` to run only some of them.

- **E1: cross-day Nothing vs. Water.** Train on one day, test on another.
- **E2: shift from own baseline.** How far each drink moves the voice from that person's own "Nothing" clips, compared with a day-to-day noise floor.
- **E3: same-day shifts.** Like E2, but only against Nothing clips from the same day, plus whether water moves each feature in the same direction on both days.
- **E4: within-person classification.** Repeated CV with a permutation test.

**Label to check:** `keepnoliquid-2026-12-01_21-52-50` has the folder name "no liquid", but in the app it was tagged "Clear + cold". The app answer is used. Also, `keepwater-2026-12-01_21-53-23` had no app answer, so it was labelled from its folder name (water).
