set -e
A="--workers 20"
for split in train validation; do
  for cond in clean codec; do
    echo "=== asvspoof $split $cond ==="
    uv run python scripts/extract_features.py --split $split --condition $cond $A
  done
done
for cond in clean codec codec_unseen codec_unseen_b; do
  echo "=== asvspoof test $cond ==="
  uv run python scripts/extract_features.py --split test --condition $cond $A
done
for cond in clean codec codec_unseen codec_unseen_b; do
  echo "=== in_the_wild test $cond ==="
  uv run python scripts/extract_features.py --split test --condition $cond $A \
    --manifest data/processed/in_the_wild/manifest.csv --corpus in_the_wild \
    --cache-root data/cache/in_the_wild
done
echo "=== ALL EXTRACTION DONE ==="
