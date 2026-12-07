# Forecasting hunger where monitoring has gone dark

Course project for Global Issues and AI (FITE GIA).

In 2025 FEWS NET, the main famine early-warning system, went offline for months after its funding stopped. In the data used here, no country has a FEWS NET assessment between October 2024 and October 2025. This project tests one question: when the ground assessments stop, how well can free satellite rainfall and market-price data forecast food crises four months ahead?

It covers 633 admin-1 regions in 38 countries, every country FEWS NET monitors that the data allows.

**Short answer:** not well enough to replace an assessment. While monitoring works, the model trails simply repeating the last assessment. Once monitoring has gone dark, it is still behind on average, but it foresees 62 of 489 new crises that a year-old assessment misses. At best it can tell analysts which regions to check first.

## Show it

| What | How |
| --- | --- |
| Dashboard (world map, both scenarios) | Open `dashboard/index.html` in a browser. Nothing to install. |
| Slides | `forecasting-hunger.pptx` |
| Check every number | `python3 src/verify.py` (exits with an error if any check fails) |

The switch at the top of the dashboard moves between "monitoring working" and "monitoring gone dark" (newest usable assessment at least 12 months old).

## Cost

All inputs are free public data, and the model is untuned gradient-boosted trees from scikit-learn: no GPU, no paid API, no field teams. Rebuilding needs Python with pandas, scikit-learn and openpyxl, and about 2.6 GB of disk for the raw downloads.

## Results while monitoring works

Like-for-like: only cases with an earlier assessment to repeat. A region's first-ever assessment (260 cases, mostly countries FEWS NET added in 2026) has none. On all 5,181 cases the tool gets 89% right with an average error of 14 points.

| Method | Correct crisis calls | New crises foreseen | Average error | Cases |
| --- | --- | --- | --- | --- |
| Assume nothing changes <!-- paired.persistence --> | 90% | 0 of 283 | 10 points | 4921 |
| This tool <!-- paired.full --> | 89% | 14 of 283 | 14 points | 4921 |
| No ground data: rainfall and prices <!-- paired.satellite --> | 79% | 17 of 283 | 21 points | 4921 |
| FEWS NET analysts' projection <!-- paired.fews --> | 93% | 176 of 251 | 7 points | 4486 |

The tool's average error is 3.8 points higher than repeating the last assessment (95% range 3.0 to 4.6). Food crises persist, so that baseline is strong, and FEWS NET analysts beat both. Rainfall and prices alone are 11.6 points worse than repeating the last assessment (10.1 to 13.2).

## Results once monitoring has gone dark

| Method | Correct crisis calls | New crises foreseen | Average error | Cases |
| --- | --- | --- | --- | --- |
| Repeat the year-old assessment <!-- dark_paired.persistence_dark --> | 83% | 0 of 489 | 16 points | 4619 |
| This tool in the dark <!-- dark_paired.dark --> | 81% | 62 of 489 | 19 points | 4619 |

- The tool's error is 3.2 points higher than the year-old assessment (2.2 to 4.3).
- It foresees 62 of 489 new crises and 216 of 284 recoveries; the year-old assessment foresees none of either.
- When it calls a crisis it is right 88% of the time, against 76%. It finds only 43% of crises already under way, against 65%.

The 95% ranges come from a paired bootstrap over assessment dates (`mae_diff_ci` in `results/metrics.json`). These results were first computed on all cases, which gave the baseline fewer cases than the model; the like-for-like tables were added after that run. The all-case numbers are in `metrics.json` under `all` and `dark`.

## Payout trigger test

Slide 18 of lecture 12 asks for a famine payout trigger where "false alarms do not bankrupt it". `src/train_model.py` tests the simplest one: pay a region one flat payout, 4 months ahead, when its forecast share in IPC 3+ is at least 30% or 50%. A real crisis is 50% or more of the region in IPC 3+ at the assessment; a new crisis is one in a region that was not in crisis at the previous assessment. All rules are scored on the same 4,184 test cases (23 countries, 12 assessment dates, Feb 2022 to Oct 2026), where every source has a forecast. Thresholds were fixed before the results were seen. Results are in `results/payout.json`.

| Pay when forecast is at least | Payouts | Wasted (no crisis) | Crises paid | New crises paid |
| --- | --- | --- | --- | --- |
| 50%: repeat the last assessment <!-- payout.persistence@0.5 --> | 1216 | 175 | 1041 of 1268 | 0 of 227 |
| 50%: this tool <!-- payout.full@0.5 --> | 986 | 89 | 897 of 1268 | 13 of 227 |
| 50%: FEWS NET analysts' projection <!-- payout.fews@0.5 --> | 1235 | 127 | 1108 of 1268 | 165 of 227 |
| 50%: repeat a year-old assessment (dark) <!-- payout.persistence_dark@0.5 --> | 1058 | 250 | 808 of 1268 | 54 of 227 |
| 50%: this tool in the dark <!-- payout.dark@0.5 --> | 606 | 70 | 536 of 1268 | 16 of 227 |
| 30%: repeat the last assessment <!-- payout.persistence@0.3 --> | 1412 | 305 | 1107 of 1268 | 66 of 227 |
| 30%: this tool <!-- payout.full@0.3 --> | 1406 | 296 | 1110 of 1268 | 92 of 227 |
| 30%: FEWS NET analysts' projection <!-- payout.fews@0.3 --> | 1462 | 280 | 1182 of 1268 | 190 of 227 |
| 30%: repeat a year-old assessment (dark) <!-- payout.persistence_dark@0.3 --> | 1281 | 367 | 914 of 1268 | 82 of 227 |
| 30%: this tool in the dark <!-- payout.dark@0.3 --> | 1103 | 276 | 827 of 1268 | 72 of 227 |

FEWS NET analysts make the best trigger: at 50% they pay the most crises and the most new crises. This tool wastes fewer payouts than repeating the last assessment (89 against 175) but pays fewer crises (897 against 1041). Repeating the last assessment cannot pay a new crisis at 50%. In the dark, the tool is the cautious option: 70 wasted payouts against 250 for the year-old assessment, but 536 crises paid against 808.

Limits: one flat payout per region (the data has shares of area, not numbers of people), no money amounts, and a payout to a region where aid then prevented the crisis counts as wasted.

## Early alert for regions getting worse

The forecasts above do not beat repeating the last assessment, because most regions stay where they are. An agency mainly needs to know which regions are about to get worse. The early alert answers that: at each assessment date it lists the 20 regions, not in crisis at the last assessment, most likely to be in crisis 4 months later.

- **Model:** the same kind of trees, trained to predict the change from the last assessment, from rainfall, prices, the last assessment, its age and trend, and the month. Walk-forward, like the rest: trained only on outcomes known at the cutoff.
- **Scored on** 3,221 test cases (35 countries, 12 assessment dates) where every method has a value; 251 of them slid into crisis.
- **Rules fixed before the results were seen:** 20 alerts per date, compared with the 20 regions closest to the line (highest share at the last assessment), the 20 highest in FEWS NET's projection, and random picks. Where scores tie at the cut-off, the count is the average over random tie-breaks, so some counts have decimals.

| Alerts chosen by <!-- alerts --> | Real slides among 240 alerts |
| --- | --- |
| This tool <!-- alerts.model --> | 91 (38%) |
| Closest to the line <!-- alerts.closest --> | 79 (33%) |
| FEWS NET analysts' projection <!-- alerts.fews --> | 148 (62%) |
| Random picks <!-- alerts.random --> | 19 (8%) |

The tool catches 11.7 more real slides than the closest-to-the-line rule over the test period (95% range 5.0 to 18.5, bootstrap over dates). This is the first test where it beats the simple baseline. FEWS NET analysts still catch far more, so the alert is most useful where their assessments are missing. Results are in `metrics.json` under `alerts`.

## Earlier 3-country experiments

Before the world version, the model was tested on Ethiopia, Somalia and South Sudan (39 regions, 479 test cases) with two extra inputs. Neither helped, and neither is used for the world model. The results are frozen in `results/three_countries_*` and can be rebuilt from commit 93b27f6.

| Method | Correct crisis calls | New crises foreseen | Average error | Cases |
| --- | --- | --- | --- | --- |
| Assume nothing changes <!-- three_all.persistence --> | 86% | 0 of 40 | 13 points | 479 |
| This tool <!-- three_all.full --> | 82% | 7 of 40 | 18 points | 479 |
| This tool plus conflict data <!-- three_all.full_conf --> | 81% | 6 of 40 | 18 points | 479 |
| This tool plus TimesFM forecasts <!-- three_all.full_tfm --> | 82% | 6 of 40 | 18 points | 479 |
| FEWS NET analysts' projection <!-- three_all.fews --> | 88% | 16 of 30 | 12 points | 440 |
| Repeat the year-old assessment <!-- three_dark.persistence_dark --> | 69% | 0 of 98 | 26 points | 479 |
| This tool in the dark <!-- three_dark.dark --> | 67% | 31 of 98 | 26 points | 479 |
| In the dark, plus conflict <!-- three_dark.dark_conf --> | 67% | 31 of 98 | 27 points | 479 |
| In the dark, plus TimesFM <!-- three_dark.dark_tfm --> | 66% | 26 of 98 | 27 points | 479 |

- **Conflict data (UCDP)** changed the dark-scenario error by +0.8 points (95% range +0.2 to +1.5).
- **Google's TimesFM 2.5** forecast each region's rainfall better than repeating the last value (average error 25.1 against 35.7 points of rainfall as % of normal), but its rainfall and price forecasts did not improve the crisis forecast: +0.1 points while monitoring works (−0.5 to +0.7) and +0.9 points in the dark (−0.1 to +1.8). For 188 of the 479 cases its price forecast used the national series. TimesFM's pretraining data was not checked for overlap with these series.

In that test the tool tied the year-old assessment in the dark (difference 0 points, −5 to +5); across 38 countries it is 3.2 points behind.

## Method

- **Unit:** one admin-1 region at one FEWS NET assessment date.
- **Target:** the share of the region's FEWS NET units in IPC phase 3 or worse. "In crisis" means 50% or more.
- **Inputs, as known four months before the target date:** CHIRPS rainfall as % of normal (1 and 3 months, driest spell in the past year, 6-month average); WFP cereal price change over 3 and 12 months (the national median where a region has no market); the last FEWS NET assessment and its age (in the dark scenario, the newest one at least 12 months before the cutoff); country and month.
- **Model:** gradient-boosted trees (scikit-learn), untuned. Variants and comparisons were fixed before the results were seen, and all are reported.
- **Test:** walk-forward over every assessment from February 2022 to October 2026. For each date the model is retrained only on outcomes known at the cutoff; the dark model only on outcomes known 12 months before it.
- **Region matching:** regions are keyed by OCHA admin-1 code (p-code). A FEWS NET unit goes to the right-most part of its name that exactly matches an OCHA admin-1 name (in any language the OCHA table lists), or else to the parent of an exactly matching admin-2 name, after lower-casing, removing accents and dropping words such as "region" and "province". Nothing is matched by similarity. 96.3% of FEWS NET unit-assessments matched. Below 90%: Syria 57%, Yemen 72%, Burkina Faso 87% (pre-2025 region names), Burundi 87%, Angola 88%. Lesotho is left out because HDX has no OCHA region table for it. Per-country details are in `results/coverage.json`.

`src/verify.py` is an independent audit. It recomputes region crisis shares straight from each country's raw FEWS NET file with a simpler matching rule (27 countries; the others have too few regions that rule can match), checks `results/coverage.json` against the data, confirms no input is dated after the forecast cutoff, recomputes every metric and payout from `results/predictions.csv`, and checks each tagged row of the tables above.

## Rebuild from the raw data

```bash
bash src/download.sh          # about 2.6 GB into data/raw/world/ (not in git)
python3 src/build_dataset.py  # data/processed/, results/coverage.json
python3 src/train_model.py    # results/, dashboard/data.js
python3 src/verify.py
```

The download uses the HDX links in `data/world_countries.csv` as of 24 November 2026. FEWS NET serves live data, so a fresh download can differ slightly from the 24 November 2026 snapshot used for the results.

```
dashboard/   index.html + data.js, opens straight from the file (no server)
src/         download.sh, build_dataset.py, train_model.py, verify.py
data/        world_countries.csv, processed/ (model inputs), raw/ (downloads, not in git)
results/     metrics, predictions, payout test, coverage, frozen 3-country results
```

## How this differs from existing systems

- **FEWS NET and IPC** rely on field teams and analysts. This tool is designed for the case where they are offline.
- **WFP HungerMap LIVE** uses WFP's own phone surveys. This tool uses only data nobody has to collect on the ground.
- **Balashankar et al. (2023, Science Advances)** showed that news text predicts food insecurity. This project did not get news data working.

## Not done

- News (GDELT) features: the download was rate-limited and the code was removed.
- AlphaEarth satellite embeddings (Google DeepMind): not added; they need an Earth Engine sign-in.
- Regions are admin-1 only. FEWS NET units are finer, so local detail is averaged away.
- Renamed regions (Burkina Faso's 2025 regions, Ethiopia's regions split from SNNPR) are not linked across the change; history under old names drops out.
- The map places regions at the OCHA region centre point and does not draw region outlines.
- The model settings were not tuned.

## Data sources

All downloaded 24 November 2026 unless noted.

- FEWS NET Data Warehouse, IPC classifications for 39 countries: `https://fdw.fews.net/api/ipcphase.csv?country_code=XX`.
- WFP subnational rainfall indicators on HDX (from CHIRPS), `<iso3>-rainfall-subnational`, 39 countries.
- WFP food prices on HDX, `wfp-food-prices-for-<country>`, 36 countries (none found for Côte d'Ivoire, Syria and Venezuela).
- OCHA administrative boundaries (COD-AB) tables on HDX, `cod-ab-<iso3>`, 38 countries.
- Natural Earth 1:110m country outlines, v5.1.2 (public domain).
- 3-country experiments only: UCDP GED 26.1 and Candidate Events 26.0.1–26.0.9 (downloaded 17 November 2026); geoBoundaries ADM1 outlines (17 November 2026); TimesFM 2.5 weights, `google/timesfm-2.5-200m-pytorch` (Apache-2.0, 23 November 2026).

## Prompt log addition

| #   | Date        | Prompt                                                         | What it was for                                 |
| --- | ----------- | -------------------------------------------------------------- | ----------------------------------------------- |
| 6   | 10 Nov 2026 | Pasted the init file, then: "do this proejct create prototype" | Building the data pipeline, model and dashboard |
| 7   | 17 Nov 2026 | "fix this", then a pasted comparison with existing systems     | Conflict data, the gone-dark test, new dashboard |
