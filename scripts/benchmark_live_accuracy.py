import numpy as np

from kavach.audio.impairments import (
    apply_automatic_gain_control,
    apply_handset_acoustic_filter,
    apply_spectral_noise_suppression,
)
from kavach.audio.io import load_audio
from kavach.data.asvspoof import Manifest
from kavach.serving.app import STATE, _load
from kavach.serving.engine import StreamingSession

_load()
manifest = Manifest.load("data/processed/asvspoof2019/manifest.csv")
bonafide_samples = [u for u in manifest.for_split("validation") if u.is_bonafide][:50]
spoof_samples = [u for u in manifest.for_split("validation") if not u.is_bonafide][:50]

print(
    f"Benchmarking {len(bonafide_samples)} Human Bonafide & {len(spoof_samples)} Spoof clips under Live Streaming Engine..."
)


def evaluate_set(samples, is_spoof, apply_phone_dsp=False):
    correct = 0
    total = len(samples)
    scores = []
    bands = []
    for utt in samples:
        audio, sr = load_audio(utt.path, target_sr=16000)
        if apply_phone_dsp:
            audio = apply_handset_acoustic_filter(audio, sr)
            audio = apply_spectral_noise_suppression(audio, sr, suppression_db=15.0)
            audio = apply_automatic_gain_control(audio, sr)

        s = StreamingSession(
            STATE["model"],
            STATE["extractor"],
            STATE["calibrator"],
            prosody_scorer=STATE.get("prosody_scorer"),
            window_s=2.0,
            hop_s=0.5,
            dwell=1,
        )
        res = s.push(audio)
        tail = s.flush()
        last = res[-1] if res else tail
        if last is None:
            # Short audio
            score = 0.0
            band = "NO ACTION"
        else:
            score = last.peak
            band = last.band

        scores.append(score)
        bands.append(band)

        # Predicted spoof if peak >= 0.70 or band in ["ELEVATED", "RECOMMEND VERIFICATION"]
        pred_spoof = (score >= 0.70) or (band in ["ELEVATED", "RECOMMEND VERIFICATION"])
        if pred_spoof == is_spoof:
            correct += 1

    return correct, total, np.mean(scores), scores, bands


# 1. Clean Human Voices
cor_bf_clean, tot_bf, mean_bf_clean, _, _ = evaluate_set(
    bonafide_samples, is_spoof=False, apply_phone_dsp=False
)
# 2. Phone DSP Human Voices
cor_bf_phone, _, mean_bf_phone, _, _ = evaluate_set(
    bonafide_samples, is_spoof=False, apply_phone_dsp=True
)

# 3. Clean AI Spoof Voices
cor_sp_clean, tot_sp, mean_sp_clean, _, _ = evaluate_set(
    spoof_samples, is_spoof=True, apply_phone_dsp=False
)
# 4. Phone DSP AI Spoof Voices
cor_sp_phone, _, mean_sp_phone, _, _ = evaluate_set(
    spoof_samples, is_spoof=True, apply_phone_dsp=True
)

print("\n================ BENCHMARK RESULTS ================")
print(
    f"Human Voice Accuracy (Clean)      : {cor_bf_clean}/{tot_bf} ({cor_bf_clean / tot_bf:.1%}) | Mean Risk: {mean_bf_clean:.4f}"
)
print(
    f"Human Voice Accuracy (Phone DSP)  : {cor_bf_phone}/{tot_bf} ({cor_bf_phone / tot_bf:.1%}) | Mean Risk: {mean_bf_phone:.4f}"
)
print(
    f"AI Spoof Detection (Clean)        : {cor_sp_clean}/{tot_sp} ({cor_sp_clean / tot_sp:.1%}) | Mean Risk: {mean_sp_clean:.4f}"
)
print(
    f"AI Spoof Detection (Phone DSP)    : {cor_sp_phone}/{tot_sp} ({cor_sp_phone / tot_sp:.1%}) | Mean Risk: {mean_sp_phone:.4f}"
)
print(
    f"Overall Accuracy Across All Clips : {(cor_bf_phone + cor_sp_phone) / (tot_bf + tot_sp):.1%}"
)
print("====================================================")
