set -e
until grep -q "SPEAKER EVAL DONE" /d/kavach/speaker_eval.log 2>/dev/null; do sleep 20; done
for split_arg in validation test; do
  echo "=== asvspoof2019 $split_arg codec_unseen ==="
  uv run python scripts/eval_speaker_consistency.py --condition codec_unseen \
    --corpus asvspoof2019 --split-name $split_arg
done
echo "=== ASV SPEAKER DONE ==="
