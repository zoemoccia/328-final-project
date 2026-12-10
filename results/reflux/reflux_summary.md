# Is the study owner's voice more affected by drinks?

Filtered audio features only (no accelerometer). Each person is analysed on their own data.

Clips per person, day and class:

|                                          |   Carbonated |   Clear+cold |   Clear+hot |   Milky+cold |   Milky+hot |   Nothing |
|:-----------------------------------------|-------------:|-------------:|------------:|-------------:|------------:|----------:|
| ('You (iPhone 15 (890c))', '2026-12-02') |            0 |            5 |           5 |            5 |           5 |         5 |
| ('You (iPhone 15 (890c))', '2026-12-06') |            0 |            5 |           0 |            0 |           0 |         5 |
| ('iPhone 16 (8ffa)', '2026-12-01')       |            0 |            5 |           0 |            3 |           0 |         2 |
| ('iPhone 16 (8ffa)', '2026-12-06')       |            0 |            7 |           0 |           10 |           0 |         3 |
| ('iPhone 16 (8ffa)', '2026-12-07')       |           10 |            0 |           0 |            0 |           0 |         0 |
| ('iPhone 16 Pro (23ba)', '2026-11-24')   |            0 |            2 |           0 |            0 |           0 |         2 |
| ('iPhone 16 Pro (23ba)', '2026-11-27')   |            0 |            1 |           0 |            1 |           1 |         2 |
| ('iPhone 16 Pro (23ba)', '2026-11-28')   |            0 |            0 |           0 |            5 |           5 |         5 |
| ('iPhone 16 Pro (23ba)', '2026-11-29')   |            0 |            0 |           0 |            2 |           0 |         2 |
| ('iPhone 16 Pro (23ba)', '2026-12-01')   |            0 |            5 |           0 |            0 |           0 |         5 |
| ('iPhone 16 Pro (23ba)', '2026-12-07')   |            0 |            0 |          11 |            0 |           0 |         0 |

## E1. Cross-day Nothing vs. Water (train on some days, test on a held-out day)

Labels are shuffled within each day 200 times for the p-value; chance balanced accuracy = 0.50.

| Person | Days used | Clips (Nothing / Water) | Balanced accuracy | p (permutation) |
|---|---|---|---|---|
| You (iPhone 15 (890c)) | 2026-12-02, 2026-12-06 | 10 / 10 | 0.55 | 0.358 |
| iPhone 16 (8ffa) | 2026-12-01, 2026-12-06 | 5 / 12 | 0.52 | 0.189 |
| iPhone 16 Pro (23ba) | 2026-11-24, 2026-11-27, 2026-12-01 | 9 / 8 | 0.58 | 0.204 |

## E2. How far each drink moves the voice from the person's own 'Nothing' clips (all days)

Value = mean |Cohen's d| across features **minus** what shuffled labels give with the same group sizes (0 = no more than noise); p from 2000 shuffles. The **noise floor** row is Nothing on one day vs. Nothing on another: a real drink effect should beat it.

| Person | Comparison | n | Voice-quality features: corrected shift (p) | All 61 features: corrected shift (p) |
|---|---|---|---|---|
| You (iPhone 15 (890c)) | Noise floor: Nothing 2026-12-02 vs 2026-12-06 | 5 vs 5 | +0.36 (0.058) | +0.39 (0.016) |
| You (iPhone 15 (890c)) | Clear+cold | 10 vs 10 | +0.49 (0.000) | +0.34 (0.001) |
| You (iPhone 15 (890c)) | Clear+hot | 10 vs 5 | +0.75 (0.001) | +0.56 (0.002) |
| You (iPhone 15 (890c)) | Milky+cold | 10 vs 5 | +0.86 (0.001) | +0.71 (0.000) |
| You (iPhone 15 (890c)) | Milky+hot | 10 vs 5 | +0.87 (0.001) | +0.47 (0.000) |
| iPhone 16 (8ffa) | Noise floor: Nothing 2026-12-06 vs 2026-12-01 | 3 vs 2 | +1.55 (0.098) | +1.25 (0.093) |
| iPhone 16 (8ffa) | Clear+cold | 5 vs 12 | +0.05 (0.341) | -0.01 (0.496) |
| iPhone 16 (8ffa) | Milky+cold | 5 vs 13 | +0.33 (0.029) | +0.48 (0.001) |
| iPhone 16 (8ffa) | Carbonated | 5 vs 10 | +0.97 (0.001) | +0.82 (0.000) |
| iPhone 16 Pro (23ba) | Noise floor: Nothing 2026-11-28 vs 2026-12-01 | 5 vs 5 | +1.20 (0.003) | +1.19 (0.004) |
| iPhone 16 Pro (23ba) | Clear+cold | 16 vs 8 | +0.14 (0.125) | +0.06 (0.230) |
| iPhone 16 Pro (23ba) | Clear+hot | 16 vs 11 | +0.42 (0.001) | +0.31 (0.002) |
| iPhone 16 Pro (23ba) | Milky+cold | 16 vs 8 | +0.13 (0.142) | +0.05 (0.256) |
| iPhone 16 Pro (23ba) | Milky+hot | 16 vs 6 | +0.18 (0.085) | +0.17 (0.054) |

## E3. Same-day shifts (drink vs. Nothing recorded that same day) and direction consistency

| Person | Day | Drink | n (Nothing vs drink) | Voice-quality corrected shift (p) | All features corrected shift (p) |
|---|---|---|---|---|---|
| You (iPhone 15 (890c)) | 2026-12-02 | Clear+cold | 5 vs 5 | +0.61 (0.016) | +0.67 (0.002) |
| You (iPhone 15 (890c)) | 2026-12-02 | Clear+hot | 5 vs 5 | +0.39 (0.041) | +0.36 (0.010) |
| You (iPhone 15 (890c)) | 2026-12-02 | Milky+cold | 5 vs 5 | +0.69 (0.003) | +0.77 (0.006) |
| You (iPhone 15 (890c)) | 2026-12-02 | Milky+hot | 5 vs 5 | +0.60 (0.009) | +0.45 (0.011) |
| You (iPhone 15 (890c)) | 2026-12-06 | Clear+cold | 5 vs 5 | +0.64 (0.007) | +0.44 (0.006) |
| iPhone 16 (8ffa) | 2026-12-01 | Clear+cold | 2 vs 5 | -0.31 (0.811) | -0.10 (0.715) |
| iPhone 16 (8ffa) | 2026-12-01 | Milky+cold | 2 vs 3 | +0.91 (0.093) | +0.74 (0.108) |
| iPhone 16 (8ffa) | 2026-12-06 | Clear+cold | 3 vs 7 | +0.33 (0.065) | +0.11 (0.212) |
| iPhone 16 (8ffa) | 2026-12-06 | Milky+cold | 3 vs 10 | +0.53 (0.041) | +0.89 (0.004) |
| iPhone 16 Pro (23ba) | 2026-11-24 | Clear+cold | 2 vs 2 | -0.15 (0.662) | -0.30 (0.656) |
| iPhone 16 Pro (23ba) | 2026-11-28 | Milky+cold | 5 vs 5 | +1.22 (0.000) | +0.79 (0.001) |
| iPhone 16 Pro (23ba) | 2026-11-28 | Milky+hot | 5 vs 5 | +0.52 (0.013) | +0.61 (0.007) |
| iPhone 16 Pro (23ba) | 2026-11-29 | Milky+cold | 2 vs 2 | +0.94 (0.345) | +0.62 (0.324) |
| iPhone 16 Pro (23ba) | 2026-12-01 | Clear+cold | 5 vs 5 | +0.29 (0.043) | +0.32 (0.030) |

**Does water push the voice the same way on two different days?** Correlation between the per-feature d vectors (Nothing → Water) from the two days with the most water clips. 1 = identical direction, 0 = unrelated.

| Person | Days | r, all features | r, voice-quality features |
|---|---|---|---|
| You (iPhone 15 (890c)) | 2026-12-02, 2026-12-06 | +0.03 | +0.22 |
| iPhone 16 (8ffa) | 2026-12-06, 2026-12-01 | +0.12 | +0.04 |
| iPhone 16 Pro (23ba) | 2026-12-01, 2026-11-24 | +0.12 | -0.07 |

You (iPhone 15 (890c)): voice-quality features that moved the same way with |d| ≥ 0.8 on both days: hnr_mean, hnr_std, voiced_ratio.

iPhone 16 (8ffa): voice-quality features that moved the same way with |d| ≥ 0.8 on both days: hnr_mean.

iPhone 16 Pro (23ba): voice-quality features that moved the same way with |d| ≥ 0.8 on both days: f0_jitter_st, voiced_ratio, flatness_mean, band_4000_8000.

## E4. Within-person classification (repeated 5-fold CV ×2, 50-shuffle permutation test)

Caution: each class was recorded as one back-to-back block, so this can be solved by recognising the block (time, warm-up, cumulative drinking), not the drink. The minimum possible p is 0.02.

| Person | Task | Classes | n | Balanced accuracy | Chance | p |
|---|---|---|---|---|---|---|
| You (iPhone 15 (890c)) | All own classes | 5 | 35 | 0.68 | 0.20 | 0.020 |
| You (iPhone 15 (890c)) | 3 shared classes | 3 | 25 | 0.80 | 0.33 | 0.020 |
| You (iPhone 15 (890c)) | Nothing vs. any drink | 2 | 35 | 0.78 | 0.50 | 0.020 |
| iPhone 16 (8ffa) | All own classes | 4 | 40 | 0.65 | 0.25 | 0.020 |
| iPhone 16 (8ffa) | 3 shared classes | 3 | 30 | 0.67 | 0.33 | 0.020 |
| iPhone 16 (8ffa) | Nothing vs. any drink | 2 | 40 | 0.50 | 0.50 | 0.843 |
| iPhone 16 Pro (23ba) | All own classes | 5 | 49 | 0.65 | 0.20 | 0.020 |
| iPhone 16 Pro (23ba) | 3 shared classes | 3 | 32 | 0.53 | 0.33 | 0.039 |
| iPhone 16 Pro (23ba) | Nothing vs. any drink | 2 | 49 | 0.69 | 0.50 | 0.020 |
