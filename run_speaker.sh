set -e
for cond in clean codec codec_unseen; do
  echo "=== in_the_wild $cond ==="
  uv run python scripts/eval_speaker_consistency.py --condition $cond
done
echo "=== SPEAKER EVAL DONE ==="
