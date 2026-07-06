# poker44-dartline

Poker44 (Bittensor netuid 126) bot-detection miner — model line **v30**
(previously v29e).

## Model
6 tree learners (2x LightGBM + 2x XGBoost + HistGradientBoosting + ExtraTrees,
seed family 401) trained with human x20 and recent-date x6 sample weighting,
combined by an OOF-AP-weighted mean, served as **raw probabilities**
(rank-faithful; no fixed positive fraction). Hand-level engines were evaluated
and dropped at holdout blend selection. No neural sequence model, no isotonic
calibration.

## Training data (released/public only)
- Public benchmark releases (api.poker44.net `/api/v1/benchmark/chunks`, all
  sourceDates 2026-05-26 ... 2026-07-06 including the v2.2 expanded release,
  groundTruth labels), with within-group subset augmentation and
  per-date-per-label pooled 80-105-hand chunks for live-size coverage.
- The canonical subnet repo's released human hands corpus (32k real human
  hands), chunked into session blocks at both size ranges.
- All hands sanitized via `prepare_hand_for_miner` (train == serve view).
- **No validator-private data.**

Trained weights are withheld (`models/` gitignored), reproducible via
`train_model.py` (BLEND_W=0.0) on the public data above.

## Serve
```
pm2 start ecosystem.config.js
```
Env: `POKER44_BUMP_MODEL=<repo>/models/model_v30.joblib`, `POKER44_HEAD=raw`,
axon port 8100.
