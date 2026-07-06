"""v30 hybrid trainer: per-hand token-ngram engine + human/recency-weighted
weighted-mean tree stack, blend fit by DIRECT validator-reward optimization on
a 2026-07-05/06 holdout, then full retrain with the chosen hyperparameters.

Stage 1 (TWIN=1): train both engines on dates <= 2026-07-04 (+corpus), pick
  blend_w + placement on the 07-05/06 holdout by reward = .75*AP+.25*rec@FPR5.
Stage 2 (default): retrain on ALL dates (+corpus) with the selected hypers
  (passed via BLEND_W env), save models/bump_model_v30.joblib.
Run:
  PYTHONPATH=. TWIN=1 .venv/bin/python train_v30.py       # selection pass
  PYTHONPATH=. BLEND_W=<w> PLACE=<c,s> .venv/bin/python train_v30.py
"""
import sys, os, glob, gzip, json, time, warnings, hashlib
import numpy as np, joblib
sys.path.insert(0, "."); warnings.filterwarnings("ignore")
import training.build_dataset as bd
from poker44_ml.features import chunk_features as base_cf
try:
    from poker44_bump.model_v30 import HandNgramScorer, V30Hybrid, hand_tokens
except ImportError:  # hybrid path unused at BLEND_W=0.0; module not vendored here
    HandNgramScorer = V30Hybrid = hand_tokens = None
from sklearn.metrics import average_precision_score, roc_curve
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from scipy import sparse
import lightgbm as lgb

TWIN = os.getenv("TWIN") == "1"
SEED = int(os.getenv("SEED_OVERRIDE", "401"))
HUMAN_W = float(os.getenv("HUMAN_W", "20"))
RECENCY_W = float(os.getenv("RECENCY_W", "6"))
RECENT = {"2026-06-29", "2026-06-30", "2026-07-01", "2026-07-02", "2026-07-03",
          "2026-07-04", "2026-07-05", "2026-07-06"}
HOLDOUT = {"2026-07-05", "2026-07-06"}
MIN_DF = 30
RNG = np.random.default_rng(SEED)
CORPUS = "/root/Poker44-subnet/hands_generator/human_hands/poker_hands_combined.json.gz"
TAG = "v30-twin" if TWIN else "v30"
OUT = os.getenv("OUT") or ("models/twin_v30.joblib" if TWIN else "models/bump_model_v30.joblib")

def recall_at_fpr(y, s, max_fpr=0.05):
    fpr, tpr, _ = roc_curve(y, s); ok = fpr <= max_fpr + 1e-12
    return float(tpr[ok].max()) if ok.any() else 0.0
def reward(y, s): return 0.75 * average_precision_score(y, s) + 0.25 * recall_at_fpr(y, s)

t0 = time.time()
exs = bd.load_benchmark_examples(bd.resolve_benchmark_paths("data"))
hold_ex = [e for e in exs if e["source_date"] in HOLDOUT]
if TWIN:
    exs = [e for e in exs if e["source_date"] not in HOLDOUT]

# ---------- per-hand dataset ----------
hands, hy, hw = [], [], []
for e in exs:
    lab = int(e["label"]); rec = RECENCY_W if e["source_date"] in RECENT else 1.0
    for h in e["chunk"]:
        hands.append(h); hy.append(lab)
        hw.append(rec * (HUMAN_W / 4.0 if lab == 0 else 1.0))
with gzip.open(CORPUS, "rt") as f:
    corpus = json.load(f)
corp_hands = bd.miner_visible_chunk(corpus[:24000])
for h in corp_hands:
    hands.append(h); hy.append(0); hw.append(HUMAN_W / 8.0)
hy = np.asarray(hy, dtype=np.float32); hw = np.asarray(hw, dtype=np.float64)
print(f"[{TAG}] per-hand dataset: {len(hands)} hands (bots={int(hy.sum())}) ({time.time()-t0:.0f}s)", flush=True)

cnt = {}
docs = [hand_tokens(h) for h in hands]
for d in docs:
    for k in d: cnt[k] = cnt.get(k, 0) + 1
vocab = {k: i for i, k in enumerate(sorted(k for k, c in cnt.items() if c >= MIN_DF))}
rows, cols, vals = [], [], []
for i, d in enumerate(docs):
    for k, v in d.items():
        j = vocab.get(k)
        if j is not None:
            rows.append(i); cols.append(j); vals.append(float(v))
X_h = sparse.csr_matrix((vals, (rows, cols)), shape=(len(hands), len(vocab)), dtype=np.float32)
print(f"[{TAG}] vocab={len(vocab)} nnz={X_h.nnz} ({time.time()-t0:.0f}s)", flush=True)

hl = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=63,
                        min_child_samples=30, colsample_bytree=0.6, subsample=0.8,
                        reg_lambda=2.0, random_state=SEED, n_jobs=8, verbose=-1)
hl.fit(X_h, hy, sample_weight=hw)
lr = LogisticRegression(C=0.5, max_iter=3000, solver="liblinear")
lr.fit(X_h, hy, sample_weight=hw)
hg = HandNgramScorer(vocab, hl, lr, lgb_weight=0.6)
ap_hand = average_precision_score(hy[:40000], hg.hand_probs(hands[:40000]))
print(f"[{TAG}] hand-level train AP (first 40k) = {ap_hand:.4f} ({time.time()-t0:.0f}s)", flush=True)

# ---------- chunk-level stack (v29c recipe + human/recency weights) ----------
chunks, ys, groups, cw = [], [], [], []
by_dl = {}
AUG = 3
for e in exs:
    gid = f"bench:{e['source_date']}"; ch = e["chunk"]; lab = int(e["label"])
    rec = RECENCY_W if e["source_date"] in RECENT else 1.0
    w = rec * (HUMAN_W if lab == 0 else 1.0)
    chunks.append(ch); ys.append(lab); groups.append(gid); cw.append(w)
    by_dl.setdefault((e["source_date"], lab), []).extend(ch)
    n = len(ch)
    for k in range(AUG):
        m = int(n * (0.7 + 0.1 * (k % 3)))
        idx = RNG.choice(n, size=max(20, m), replace=False)
        chunks.append([ch[i] for i in sorted(idx)]); ys.append(lab); groups.append(gid); cw.append(w)
for (d, lab), hp in sorted(by_dl.items()):
    hp = list(hp); RNG.shuffle(hp); pos = 0
    rec = RECENCY_W if d in RECENT else 1.0
    w = rec * (HUMAN_W if lab == 0 else 1.0)
    while pos + 80 <= len(hp):
        s = int(RNG.integers(80, 106)); s = min(s, len(hp) - pos)
        chunks.append(hp[pos:pos + s]); ys.append(lab); groups.append(f"bench:{d}"); cw.append(w)
        pos += s
pos, n_cs = 0, 0
while pos + 30 <= len(corpus) and n_cs < 700:
    if RNG.random() < 0.25 and pos + 80 <= len(corpus):
        s = int(RNG.integers(80, 106))
    else:
        s = int(RNG.integers(30, 41)); n_cs += 1
    chunks.append(bd.miner_visible_chunk(corpus[pos:pos + s])); ys.append(0)
    groups.append(f"corpus:{pos // 1200}"); cw.append(HUMAN_W / 2.0); pos += s
y = np.array(ys, dtype=np.float32); groups = np.array(groups); cw = np.array(cw)
N = len(chunks)
print(f"[{TAG}] chunk dataset: {N} (bots={int(y.sum())}) ({time.time()-t0:.0f}s)", flush=True)

names = list(joblib.load("models/bump_model_v10.joblib").feature_names)
X = np.asarray([[float(d.get(n, 0.0)) for n in names] for d in (base_cf(c) for c in chunks)])
print(f"[{TAG}] featurized ({time.time()-t0:.0f}s)", flush=True)

def make_trees():
    from xgboost import XGBClassifier
    return [
        lgb.LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=20,
                           subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED, n_jobs=8, verbose=-1),
        lgb.LGBMClassifier(n_estimators=500, learning_rate=0.02, num_leaves=63, min_child_samples=30,
                           subsample=0.7, colsample_bytree=0.7, reg_lambda=2.0, random_state=SEED + 1, n_jobs=8, verbose=-1),
        XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.03, subsample=0.8,
                      colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist",
                      random_state=SEED + 2, n_jobs=8, eval_metric="logloss"),
        XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.7,
                      colsample_bytree=0.6, reg_lambda=5.0, tree_method="hist",
                      random_state=SEED + 3, n_jobs=8, eval_metric="logloss"),
        HistGradientBoostingClassifier(max_depth=4, learning_rate=0.03, max_iter=600,
                                       l2_regularization=1.0, random_state=SEED + 4),
        ExtraTreesClassifier(n_estimators=800, min_samples_leaf=3, max_features=0.3,
                             random_state=SEED + 5, n_jobs=8),
    ]

gids = sorted(set(groups)); RNG.shuffle(gids)
folds = [set(gids[i::5]) for i in range(5)]
NM = len(make_trees())
OOF = np.full((N, NM), np.nan)
for fi, grp in enumerate(folds):
    te = [i for i in range(N) if groups[i] in grp]
    tr = [i for i in range(N) if groups[i] not in grp]
    for j, est in enumerate(make_trees()):
        try:
            est.fit(X[tr], y[tr], sample_weight=cw[tr])
        except TypeError:
            est.fit(X[tr], y[tr])
        OOF[te, j] = np.clip(est.predict_proba(X[te])[:, 1], 0, 1)
    print(f"  [{TAG}] fold {fi+1}/5 ({time.time()-t0:.0f}s)", flush=True)
per_ap = [average_precision_score(y, OOF[:, j]) for j in range(NM)]
tw = np.clip(np.asarray(per_ap) - 0.5, 0.01, None) ** 2
oof_stack = np.clip(OOF, 0, 1) @ (tw / tw.sum())
print(f"[{TAG}] stack OOF AP={average_precision_score(y, oof_stack):.4f} members={[round(a,3) for a in per_ap]}", flush=True)

trees = make_trees()
for est in trees:
    try:
        est.fit(X, y, sample_weight=cw)
    except TypeError:
        est.fit(X, y)

# ---------- blend selection ----------
if TWIN:
    hb = [e["chunk"] for e in hold_ex if e["label"] == 1]
    hh = [e["chunk"] for e in hold_ex if e["label"] == 0]
    yy = np.r_[np.ones(len(hb)), np.zeros(len(hh))]
    tmp = V30Hybrid(hg, trees, names, tw, blend_w=0.0)
    sg = np.r_[tmp.hgram.chunk_scores(hb), tmp.hgram.chunk_scores(hh)]
    st = np.r_[tmp._stack_scores(hb), tmp._stack_scores(hh)]
    print(f"[{TAG}] holdout engines: hgram reward={reward(yy, sg):.4f} stack reward={reward(yy, st):.4f}", flush=True)
    best = (-1, None)
    for w in np.arange(0.0, 1.01, 0.05):
        r = reward(yy, w * sg + (1 - w) * st)
        if r > best[0]: best = (r, float(w))
    print(f"[{TAG}] BEST blend_w={best[1]:.2f} holdout reward={best[0]:.4f}", flush=True)
    joblib.dump({"blend_w": best[1], "holdout_reward": best[0]}, "models/v30_hypers.joblib")
    joblib.dump(V30Hybrid(hg, trees, names, tw, blend_w=best[1]), OUT)
    print(f"[{TAG}] saved {OUT}", flush=True)
    sys.exit(0)

BLEND_W = float(os.getenv("BLEND_W", "0.5"))
oof_blend_proxy = oof_stack  # placement fit on stack OOF (rank-neutral cosmetics)
c = float(np.median(oof_blend_proxy)); s = float(np.std(oof_blend_proxy) * 2.0) or 0.1
model = V30Hybrid(hg, trees, names, tw, blend_w=BLEND_W, place_center=None, place_scale=None,
                  metadata={
    "model_name": "poker44-bump-v30", "model_version": "v30-handngram-hybrid-rawhead",
    "serving_head": "raw blended probability (hand-ngram mean + weighted-mean tree stack)",
    "oof_ap": round(float(average_precision_score(y, oof_stack)), 4),
    "hand_level_train_ap": round(float(ap_hand), 4),
    "blend_w": BLEND_W, "human_weight": HUMAN_W, "recency_weight": RECENCY_W,
    "seed": SEED, "n_train_chunks": N, "n_train_hands": len(hands), "vocab": len(vocab),
    "training_data_statement": ("Trained on RELEASED public data only: public benchmark releases "
        "(all sourceDates through 2026-07-06 incl. v2.2, groundTruth labels; hand-level n-gram engine "
        "trained on the released hands with chunk-label propagation; chunk-level stack with within-group "
        "augmentation and pooled 80-105-hand chunks; human x{}, recent-date x{} sample weighting) + the "
        "canonical repo's released 32k-hand human corpus. Sanitized via prepare_hand_for_miner. "
        "No validator-private data.".format(int(HUMAN_W), int(RECENCY_W))),
    "training_data_sources": ["released_training_benchmark", "subnet_repo_human_hands_corpus"],
    "data_attestation": "No validator-private data used; released benchmark + released repo corpus only."})
joblib.dump(model, OUT)
print(f"[{TAG}] saved {OUT} (blend_w={BLEND_W})", flush=True)

# gates: latency + live capture
live = []
for f in sorted(glob.glob("live_capture/archive/capture_pes03*.jsonl*"))[:1]:
    op = gzip.open if f.endswith(".gz") else open
    with op(f, "rt") as fh:
        seen = set()
        for l in fh:
            try: rec = json.loads(l)
            except Exception: continue
            k = hashlib.md5(json.dumps(rec["chunk"], sort_keys=True).encode()).hexdigest()
            if k in seen: continue
            seen.add(k); live.append(rec["chunk"])
mm = joblib.load(OUT)
t1 = time.time(); r = mm.predict_raw(live[:100]); lat = (time.time() - t1) / 100 * 1000
raw = np.concatenate([r, mm.predict_raw(live[100:200])])
print(f"[{TAG}] latency {lat:.1f} ms/chunk | LIVE raw std={raw.std():.4f} range[{raw.min():.3f},{raw.max():.3f}] "
      f"uniq={len(np.unique(np.round(raw, 8)))}/{len(raw)}", flush=True)
print(f"[{TAG}] DONE ({time.time()-t0:.0f}s)", flush=True)
