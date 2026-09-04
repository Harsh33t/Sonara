from pathlib import Path

import numpy as np
import pandas as pd
import torch

from kavach.audio.impairments import (
    apply_automatic_gain_control,
    apply_handset_acoustic_filter,
    apply_spectral_noise_suppression,
)
from kavach.audio.io import load_audio
from kavach.data.asvspoof import Manifest
from kavach.eval.metrics import compute_eer
from kavach.features.ssl import FrozenSslExtractor, SslConfig
from kavach.fusion.calibrate import ScoreFusion, expected_calibration_error
from kavach.signals.prosody import extract_prosody
from kavach.signals.scorer import SignalScorer
from kavach.training.loop import load_checkpoint
from kavach.utils.paths import data_dir, models_dir

manifest = Manifest.load(data_dir() / "processed" / "asvspoof2019" / "manifest.csv").for_split(
    "validation"
)
frame = manifest.frame[manifest.frame["duration_s"] >= 2.0].sample(n=1000, random_state=1234)

print(f"Fitting Telephony-Robust Multi-Modal Calibrator on {len(frame)} validation clips...")

model, payload = load_checkpoint(Path("models_store/modern_phone/best.pt"))
extractor = FrozenSslExtractor(
    SslConfig(model_name=payload["ssl_model"], layer=payload["ssl_layer"])
)
device = next(model.parameters()).device

prosody_scorer = SignalScorer.load("models_store/signals/prosody.joblib")

records = []
for i, (_, row) in enumerate(frame.iterrows()):
    audio, sr = load_audio(row["path"], target_sr=16000)
    # Apply phone DSP to half the dataset so it learns phone channel statistics
    if i % 2 == 0:
        audio = apply_handset_acoustic_filter(audio, sr)
        audio = apply_spectral_noise_suppression(audio, sr, suppression_db=12.0)
        audio = apply_automatic_gain_control(audio, sr)

    # Take 2.0s slice
    slice_len = int(2.0 * sr)
    if len(audio) > slice_len:
        audio = audio[:slice_len]

    # 1. Artifact logit
    waveform = (
        torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)).unsqueeze(0).to(device)
    )
    with torch.no_grad():
        feat = extractor(waveform).float()
        logit = float(model.score(feat).float().cpu().numpy()[0])

    # 2. Prosody score
    try:
        p_feats = extract_prosody(audio, sr)
        p_score = float(prosody_scorer.predict_proba(pd.DataFrame([p_feats]))[0])
    except Exception:  # noqa: BLE001
        p_score = np.nan

    records.append(
        {
            "utt_id": row["utt_id"],
            "artifact": logit,
            "prosody": p_score,
            "label": int(row["label"]),
        }
    )

df = pd.DataFrame(records)
print(f"Scored {len(df)} samples across Clean & Telephony DSP conditions.")

# Fit ScoreFusion with presence_signals=[]
fusion = ScoreFusion(["artifact", "prosody"], presence_signals=[]).fit(
    df[["artifact", "prosody", "label"]]
)
probs = fusion.predict_proba(df[["artifact", "prosody"]])
labels = df["label"].to_numpy()

eer = float(compute_eer(probs[labels == 1], probs[labels == 0])[0])
ece = float(expected_calibration_error(probs, labels))

print(f"Robust Multi-Modal Fused EER: {eer:.2%}")
print(f"Robust Multi-Modal Fused ECE: {ece:.4f}")

out_path = models_dir() / "calibrators" / "chunk_fused_telephony.joblib"
fusion.save(out_path)
print(f"Saved robust fused calibrator to: {out_path}")
