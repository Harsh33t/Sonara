import numpy as np

from kavach.audio.impairments import (
    apply_automatic_gain_control,
    apply_handset_acoustic_filter,
    apply_spectral_noise_suppression,
)
from kavach.audio.io import load_audio
from kavach.data.asvspoof import Manifest
from kavach.serving.app import _load, _session

_load()
session = _session()

print("=== TEST 1: PURE SILENCE (3 seconds) ===")
silence = np.zeros(16000 * 3, dtype=np.float32)
s = _session()
res = s.push(silence)
t = s.flush()
last = res[-1] if res else t
print(
    f"Silence: instant={last.instant if last else 0}, smoothed={last.smoothed if last else 0}, peak={last.peak if last else 0}, band={last.band if last else 'NONE'}"
)

print("\n=== TEST 2: AMBIENT ROOM NOISE (Gaussian noise, -40dB, 3 seconds) ===")
noise = (np.random.randn(16000 * 3) * 0.01).astype(np.float32)
s = _session()
res = s.push(noise)
t = s.flush()
last = res[-1] if res else t
print(
    f"Room noise: instant={last.instant if last else 0}, smoothed={last.smoothed if last else 0}, peak={last.peak if last else 0}, band={last.band if last else 'NONE'}"
)

print("\n=== TEST 3: REAL HUMAN SPEECH WITH PHONE DSP (ANS + AGC + Handset EQ) ===")
manifest = Manifest.load("data/processed/asvspoof2019/manifest.csv")
bonafide_samples = [u for u in manifest.for_split("validation") if u.is_bonafide][:5]
for utt in bonafide_samples:
    audio, sr = load_audio(utt.path, target_sr=16000)
    # Apply full phone mic pipeline
    phone_audio = apply_handset_acoustic_filter(audio, sr)
    phone_audio = apply_spectral_noise_suppression(phone_audio, sr, suppression_db=15.0)
    phone_audio = apply_automatic_gain_control(phone_audio, sr)

    s = _session()
    res = s.push(phone_audio)
    t = s.flush()
    last = res[-1] if res else t
    print(
        f"Bonafide {utt.utt_id}: instant={last.instant:.4f}, smoothed={last.smoothed:.4f}, peak={last.peak:.4f}, band={last.band}"
    )

print("\n=== TEST 4: SPOOF SPEECH WITH PHONE DSP (ANS + AGC + Handset EQ) ===")
spoof_samples = [u for u in manifest.for_split("validation") if not u.is_bonafide][:5]
for utt in spoof_samples:
    audio, sr = load_audio(utt.path, target_sr=16000)
    # Apply full phone mic pipeline
    phone_audio = apply_handset_acoustic_filter(audio, sr)
    phone_audio = apply_spectral_noise_suppression(phone_audio, sr, suppression_db=15.0)
    phone_audio = apply_automatic_gain_control(phone_audio, sr)

    s = _session()
    res = s.push(phone_audio)
    t = s.flush()
    last = res[-1] if res else t
    print(
        f"Spoof {utt.utt_id} ({utt.system_id}): instant={last.instant:.4f}, smoothed={last.smoothed:.4f}, peak={last.peak:.4f}, band={last.band}"
    )
