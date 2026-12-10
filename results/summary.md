# What are we drinking? - pipeline results

Recordings used: 124 (skipped 0 with no label)

**Label conflicts (app answer used; please double-check):** keepnoliquid-2026-12-01_21-52-50: app=Clear+cold, folder name suggests Nothing

Recordings per class and speaker (phone):

| label      |   iPhone 15 (890c) |   iPhone 16 (8ffa) |   iPhone 16 Pro (23ba) |   All |
|:-----------|-------------------:|-------------------:|-----------------------:|------:|
| Nothing    |                 10 |                  5 |                     16 |    31 |
| Clear+cold |                 10 |                 12 |                      8 |    30 |
| Clear+hot  |                  5 |                  0 |                     11 |    16 |
| Milky+cold |                  5 |                 13 |                      8 |    26 |
| Milky+hot  |                  5 |                  0 |                      6 |    11 |
| Carbonated |                  0 |                 10 |                      0 |    10 |
| All        |                 35 |                 40 |                     49 |   124 |

Speaker-ID check: a random forest on the same audio features identifies *which phone/person* with balanced accuracy 1.00 (chance 0.33).


## Task: 6class  (train n=99, test n=25)

Class counts (train / test): Nothing 24/7, Clear+cold 24/6, Clear+hot 13/3, Milky+cold 21/5, Milky+hot 9/2, Carbonated 8/2

| Model | CV macro-F1 (train) | Test accuracy | Test balanced acc. | Test macro-F1 | Best params |
|---|---|---|---|---|---|
| Baseline (majority class) | 0.06 | 0.24 | 0.17 | 0.06 | - |
| Decision tree | 0.44 | 0.40 | 0.47 | 0.49 | criterion=gini, max_depth=None, min_samples_leaf=3 |
| Random forest | 0.60 | 0.76 | 0.80 | 0.79 | max_depth=6, max_features=sqrt, min_samples_leaf=1 |

Top RF features: flatness_mean, flatness_std, band_300_1000, mfcc1_std, band_2000_4000, mfcc1_mean, f0_median, f0_std_st

### Ablation: does filtering help? (random forest, default settings, same split)

| Feature set | # features | Repeated 5x3 CV macro-F1 (train) | Test macro-F1 |
|---|---|---|---|
| Audio, no filtering | 61 | 0.68 ± 0.12 | 0.80 |
| Audio, filtered (main) | 61 | 0.62 ± 0.10 | 0.79 |
| Audio, filtered + accelerometer | 65 | 0.64 ± 0.09 | 0.74 |
| Accelerometer only | 4 | 0.38 ± 0.11 | 0.43 |
| Audio, filtered, speaker-normalised | 61 | 0.49 ± 0.08 | 0.67 |

### Leave-one-speaker-out (train on 2 phones, test on the 3rd; RF on filtered audio)

| Held-out speaker | n | Classes it has that training lacks | Accuracy | Macro-F1 |
|---|---|---|---|---|
| iPhone 15 (890c) | 35 | - | 0.14 | 0.07 |
| iPhone 16 (8ffa) | 40 | Carbonated | 0.17 | 0.10 |
| iPhone 16 Pro (23ba) | 49 | - | 0.16 | 0.06 |

## Task: binary  (train n=99, test n=25)

Class counts (train / test): Nothing 25/6, Drank something 74/19

| Model | CV macro-F1 (train) | Test accuracy | Test balanced acc. | Test macro-F1 | Best params |
|---|---|---|---|---|---|
| Baseline (majority class) | 0.43 | 0.76 | 0.50 | 0.43 | - |
| Decision tree | 0.72 | 0.76 | 0.67 | 0.67 | criterion=gini, max_depth=4, min_samples_leaf=1 |
| Random forest | 0.72 | 0.88 | 0.75 | 0.80 | max_depth=None, max_features=0.3, min_samples_leaf=3 |

Top RF features: mfcc6_std, voiced_ratio, duration_s, flatness_std, mfcc1_std, flatness_mean, hnr_std, f0_range_st

### Ablation: does filtering help? (random forest, default settings, same split)

| Feature set | # features | Repeated 5x3 CV macro-F1 (train) | Test macro-F1 |
|---|---|---|---|
| Audio, no filtering | 61 | 0.61 ± 0.11 | 0.88 |
| Audio, filtered (main) | 61 | 0.56 ± 0.15 | 0.70 |
| Audio, filtered + accelerometer | 65 | 0.57 ± 0.13 | 0.70 |
| Accelerometer only | 4 | 0.65 ± 0.11 | 0.71 |
| Audio, filtered, speaker-normalised | 61 | 0.55 ± 0.12 | 0.58 |

### Leave-one-speaker-out (train on 2 phones, test on the 3rd; RF on filtered audio)

| Held-out speaker | n | Classes it has that training lacks | Accuracy | Macro-F1 |
|---|---|---|---|---|
| iPhone 15 (890c) | 35 | - | 0.71 | 0.42 |
| iPhone 16 (8ffa) | 40 | - | 0.85 | 0.46 |
| iPhone 16 Pro (23ba) | 49 | - | 0.67 | 0.40 |