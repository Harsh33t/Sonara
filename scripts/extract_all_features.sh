#!/usr/bin/env bash
# Extract prosody and silence features for every split and condition Phase 3 needs.
#
#   bash scripts/extract_all_features.sh
#
# Twelve combinations: the ASVspoof train and validation splits under clean and codec
# (the scorer trains on codec, for the reason the artifact model does), the ASVspoof eval
# split under all four conditions, and In-the-Wild under all four for the cross-dataset
# column. Roughly 40 minutes total with the yin backend; it was over a day with pyin.
#
# Safe to re-run: each step overwrites its own parquet and nothing else.
set -e
WORKERS="--workers 20"

for split in train validation; do
  for cond in clean codec; do
    echo "=== asvspoof $split $cond ==="
    uv run python scripts/extract_features.py --split "$split" --condition "$cond" $WORKERS
  done
done

for cond in clean codec codec_unseen codec_unseen_b; do
  echo "=== asvspoof test $cond ==="
  uv run python scripts/extract_features.py --split test --condition "$cond" $WORKERS
done

# In-the-Wild keeps its own degradation caches; sharing a root would interleave two
# corpora in directories keyed only by (variant, utt_id).
for cond in clean codec codec_unseen codec_unseen_b; do
  echo "=== in_the_wild test $cond ==="
  uv run python scripts/extract_features.py --split test --condition "$cond" $WORKERS \
    --manifest data/processed/in_the_wild/manifest.csv --corpus in_the_wild \
    --cache-root data/cache/in_the_wild
done

echo "=== ALL EXTRACTION DONE ==="
