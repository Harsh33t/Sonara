#!/usr/bin/env python3
"""Clone a voice in Indian languages with AI4Bharat's IndicF5.

    .venv-f5/Scripts/python.exe scripts/generate_spoofs_indic.py --per-language 20

**Runs in .venv-f5.** Needs `HF_TOKEN` for the gated repo and `HF_HOME` pointed at the
project cache.

Why this exists: every number Kavach reports was measured on English. SIH PS 26104 is an
Indian problem, and a detector trained on English ASVspoof has no right to be assumed
language-independent. This produces the spoof side of that question.

**IndicF5's own HuggingFace wrapper does not load on this machine, and this bypasses it
rather than fighting it.** Their `INF5Model.__init__` wraps the model in `torch.compile`,
which needs Triton - not installed and not supported on Windows - and builds on CUDA inside
transformers' meta-device init, which fails whatever combination of `low_cpu_mem_usage`,
`_fast_init` and `device_map` you try. Underneath, the checkpoint is an ordinary F5-TTS
DiT, and f5_tts already works here.

The one obstacle is key naming, and it is caused by the same `torch.compile` that breaks
the loader: compiled modules are wrapped in an `OptimizedModule`, so saved keys carry
`_orig_mod.` in the middle - `ema_model._orig_mod.transformer...`. f5_tts strips
`ema_model.` and expects `transformer...`, so the artefact is removed here and the bundled
vocoder weights are dropped, since f5_tts loads stock vocos anyway. The conversion is
cached, so it happens once.

**The sentences are Hindi only, deliberately.** IndicF5 covers eleven languages, but text
in a language nobody on this project can proofread would produce audio whose faults could
not be told from the model's. Adding a language means adding sentences a native speaker has
checked, not adding a language code.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from generate_spoofs import resample_to
from generate_spoofs_f5 import concatenate

SPOOF_SYSTEM = "IndicF5"
PEAK_CEILING = 0.89
REPO = "ai4bharat/IndicF5"

# The register the system exists to catch, in the language it will be spoken in.
SENTENCES: dict[str, list[str]] = {
    "hi": [
        "नमस्ते, मैं बहुत मुश्किल में हूँ और मुझे तुरंत पैसों की ज़रूरत है।",
        "कृपया पचास हज़ार रुपये उस खाते में भेज दीजिए जो मैं अभी बताता हूँ।",
        "यह बात किसी को मत बताइए, मैं घर आकर सब कुछ समझा दूँगा।",
        "मेरा फ़ोन खो गया है, मैं दोस्त के नंबर से बात कर रहा हूँ।",
        "बैंक से बोल रहा हूँ, कृपया अभी आया हुआ ओटीपी बता दीजिए।",
        "अभी भुगतान की पुष्टि कर दीजिए, जाँच करने का समय नहीं है।",
    ],
}


def converted_checkpoint(cache_dir: Path) -> tuple[Path, Path]:
    """Download IndicF5 and rewrite its keys into what f5_tts expects. Cached."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file, save_file

    vocab = Path(hf_hub_download(REPO, filename="checkpoints/vocab.txt"))
    fixed = cache_dir / "indicf5_f5tts.safetensors"
    if fixed.exists():
        return fixed, vocab

    cache_dir.mkdir(parents=True, exist_ok=True)
    raw = load_file(hf_hub_download(REPO, filename="model.safetensors"))
    converted = {
        key.replace("._orig_mod.", "."): value
        for key, value in raw.items()
        if not key.startswith("vocoder.")
    }
    save_file(converted, str(fixed))
    print(f"converted {len(converted)} tensors -> {fixed.name}")
    return fixed, vocab


def main() -> int:
    parser = argparse.ArgumentParser(description="Clone a voice in Indian languages")
    parser.add_argument("--samples", default="data/samples/avi")
    parser.add_argument(
        "--reference",
        nargs="+",
        default=["avi_01.wav", "avi_02.wav"],
        help="conditioning clips; avi_03 stays a genuine trial",
    )
    parser.add_argument("--out-dir", default="data/samples/avi_clone_indic")
    parser.add_argument("--cache-dir", default="models_store/indicf5")
    parser.add_argument("--languages", nargs="+", default=["hi"])
    parser.add_argument("--per-language", type=int, default=6)
    parser.add_argument("--reference-rate", type=int, default=24000)
    parser.add_argument("--target-rate", type=int, default=16000)
    args = parser.parse_args()

    samples = Path(args.samples)
    references = [str(samples / n) for n in args.reference]
    missing = [p for p in references if not Path(p).exists()]
    if missing:
        raise SystemExit(f"reference clips not found: {missing}")
    unknown = [lang for lang in args.languages if lang not in SENTENCES]
    if unknown:
        raise SystemExit(
            f"no proofread sentences for {unknown}; add them to SENTENCES rather than "
            "generating text nobody on the project can check"
        )

    out_dir = Path(args.out_dir)
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    import torch
    from f5_tts.infer.utils_infer import (
        hop_length,
        infer_process,
        load_checkpoint,
        load_vocoder,
        n_fft,
        n_mel_channels,
        preprocess_ref_audio_text,
        target_sample_rate,
        win_length,
    )
    from f5_tts.model import CFM, DiT
    from f5_tts.model.utils import get_tokenizer

    checkpoint, vocab = converted_checkpoint(Path(args.cache_dir))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device     : {device}")
    # Built here rather than through f5_tts's `load_model`, for one reason: that helper
    # passes dtype=None to load_checkpoint, which then picks **float16** on any CUDA device
    # of compute capability 7 or above. IndicF5's weights do not survive it - the model
    # produces NaN, the vocoder emits full-scale noise, and `sf.write` clamps that to a
    # perfectly valid wav file containing nothing but saturation. Measured: float16 gives
    # rms NaN and peak NaN with all-finite False, float32 gives rms -22.2 dB and peak
    # 0.618, which matches real speech. It fails *silently*, so an eval run against those
    # files would have produced a confident, meaningless number.
    vocab_char_map, vocab_size = get_tokenizer(str(vocab), "custom")
    model = CFM(
        transformer=DiT(
            dim=1024,
            depth=22,
            heads=16,
            ff_mult=2,
            text_dim=512,
            conv_layers=4,
            text_num_embeds=vocab_size,
            mel_dim=n_mel_channels,
        ),
        mel_spec_kwargs={
            "n_fft": n_fft,
            "hop_length": hop_length,
            "win_length": win_length,
            "n_mel_channels": n_mel_channels,
            "target_sample_rate": target_sample_rate,
            "mel_spec_type": "vocos",
        },
        odeint_kwargs={"method": "euler"},
        vocab_char_map=vocab_char_map,
    ).to(device)
    model = load_checkpoint(model, str(checkpoint), device, dtype=torch.float32, use_ema=True)
    vocoder = load_vocoder(vocoder_name="vocos", is_local=False, device=device)

    reference = concatenate(references, args.reference_rate, out_dir / "_reference.wav")
    # Empty ref_text makes IndicF5 transcribe the reference itself, as the English path
    # does. The reference is English and the target is Hindi: this is cross-lingual
    # cloning, which is what a real attacker on an Indian line would need.
    ref_audio, ref_text = preprocess_ref_audio_text(
        str(reference), "", show_info=lambda *a, **k: None
    )
    print(f"reference  : {', '.join(Path(p).name for p in references)}\n")

    records, started = [], time.perf_counter()
    for lang in args.languages:
        pool = SENTENCES[lang]
        for index in range(args.per_language):
            line = pool[index % len(pool)]
            utt_id = f"INDIC_{lang.upper()}_{index:03d}"
            dest = audio_dir / f"{utt_id}.wav"
            if not dest.exists():
                wave, rate, _ = infer_process(
                    ref_audio,
                    ref_text,
                    line,
                    model,
                    vocoder,
                    mel_spec_type="vocos",
                    show_info=lambda *a, **k: None,
                )
                audio = resample_to(np.asarray(wave, dtype=np.float32), rate, args.target_rate)
                # A silent NaN is how this went wrong once. Never write one again.
                if not np.isfinite(audio).all():
                    raise SystemExit(
                        f"{utt_id}: synthesis produced non-finite samples. This is the "
                        "float16 failure - check the model was loaded in float32."
                    )
                peak = float(np.abs(audio).max())
                if peak > PEAK_CEILING:
                    audio = audio * (PEAK_CEILING / peak)
                sf.write(dest, audio, args.target_rate)
            else:
                audio = sf.read(dest, dtype="float32")[0]
                peak = float(np.abs(audio).max())

            records.append(
                {
                    "utt_id": utt_id,
                    "speaker_id": "avi",
                    "label": 0,
                    "system_id": SPOOF_SYSTEM,
                    "language": lang,
                    "path": str(dest),
                    "text": line,
                    "raw_peak": round(peak, 4),
                    "duration_s": round(len(audio) / args.target_rate, 4),
                }
            )
            print(f"  {utt_id}  {len(audio) / args.target_rate:5.2f}s")

    meta = out_dir / "generated.csv"
    with meta.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    total = time.perf_counter() - started
    print(f"\n{len(records)} clones in {total:.0f}s -> {meta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
