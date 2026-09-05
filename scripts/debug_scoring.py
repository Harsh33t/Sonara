from kavach.audio.io import load_audio
from kavach.data.asvspoof import Manifest
from kavach.serving.app import STATE, _load, _session

_load()
print("Meta:", STATE.get("meta"))

manifest = Manifest.load("data/processed/asvspoof2019/manifest.csv")
bonafide_samples = [u for u in manifest.for_split("validation") if u.is_bonafide][:6]
spoof_samples = [u for u in manifest.for_split("validation") if not u.is_bonafide][:6]

print("\n=== BONAFIDE (REAL HUMAN) SAMPLES ===")
for utt in bonafide_samples:
    audio, sr = load_audio(utt.path, target_sr=16000)
    session = _session()
    results = session.push(audio)
    tail = session.flush()
    res = results[-1] if results else tail
    if res:
        print(
            f"{utt.utt_id} (dur={utt.duration_s:.1f}s): instant_risk={res.instant:.4f}, smoothed={res.smoothed:.4f}, peak={res.peak:.4f}, band={res.band}"
        )
    else:
        print(f"{utt.utt_id} (dur={utt.duration_s:.1f}s): NO CHUNK (<4s)")

print("\n=== SPOOF (AI SYNTHETIC) SAMPLES ===")
for utt in spoof_samples:
    audio, sr = load_audio(utt.path, target_sr=16000)
    session = _session()
    results = session.push(audio)
    tail = session.flush()
    res = results[-1] if results else tail
    if res:
        print(
            f"{utt.utt_id} (system={utt.system_id}, dur={utt.duration_s:.1f}s): instant_risk={res.instant:.4f}, smoothed={res.smoothed:.4f}, peak={res.peak:.4f}, band={res.band}"
        )
    else:
        print(f"{utt.utt_id} (system={utt.system_id}, dur={utt.duration_s:.1f}s): NO CHUNK (<4s)")
