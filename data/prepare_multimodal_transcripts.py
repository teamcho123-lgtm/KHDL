"""Generate multilingual ASR transcripts (Vietnamese + English) for bilingual emotion/stress manifests.

Uses `openai/whisper-small` (or configurable Whisper checkpoint) in batched inference mode
strictly WITHOUT label conditioning (Zero Data Leakage) to attach `transcript` to every entry
in train.json, valid.json, and test.json while preserving the exact speaker-disjoint splits.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import soundfile as sf
import torch
import torchaudio
from tqdm import tqdm
from transformers import WhisperForConditionalGeneration, WhisperProcessor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _load_mono_16k(wav_path: Path, sample_rate: int = 16000) -> torch.Tensor:
    audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    sig = torch.from_numpy(mono.copy())
    if sr != sample_rate:
        sig = torchaudio.functional.resample(sig, orig_freq=sr, new_freq=sample_rate)
    return sig


@torch.inference_mode()
def transcribe_split(
    manifest: Dict[str, dict],
    processor: WhisperProcessor,
    asr_model: WhisperForConditionalGeneration,
    device: torch.device,
    batch_size: int = 16,
    max_new_tokens: int = 64,
    split_name: str = "split",
) -> Dict[str, dict]:
    """Transcribe all items in a manifest split grouped by language for clean Whisper prompting."""
    # Group by language so each batch uses a single forced decoder prompt (vi or en)
    by_lang: Dict[str, List[tuple[str, dict]]] = {}
    for utt_id, entry in manifest.items():
        lang = str(entry.get("language", "vi")).lower()
        by_lang.setdefault(lang, []).append((utt_id, entry))

    out_manifest: Dict[str, dict] = {}
    use_amp = device.type == "cuda"

    for lang, pairs in by_lang.items():
        whisper_lang = "vietnamese" if lang == "vi" else "english"
        pbar = tqdm(
            range(0, len(pairs), batch_size),
            desc=f"ASR [{split_name}/{lang}]",
        )
        for start in pbar:
            chunk = pairs[start : start + batch_size]
            wav_arrays = []
            for _, entry in chunk:
                wav_path = Path(entry["wav"])
                if not wav_path.is_absolute():
                    wav_path = PROJECT_ROOT / wav_path
                sig = _load_mono_16k(wav_path, 16000)
                # Cap at 30s (Whisper native window)
                if sig.numel() > 16000 * 30:
                    sig = sig[: 16000 * 30]
                wav_arrays.append(sig.numpy())

            inputs = processor(
                wav_arrays,
                sampling_rate=16000,
                return_tensors="pt",
            )
            input_features = inputs.input_features.to(device)
            if use_amp:
                input_features = input_features.half()

            gen_kwargs = {
                "language": whisper_lang,
                "task": "transcribe",
                "num_beams": 1,
                "do_sample": False,
                "max_new_tokens": max_new_tokens,
            }
            try:
                predicted_ids = asr_model.generate(input_features, **gen_kwargs)
            except TypeError:
                # Fallback for older/alternate transformers generate signatures
                forced_ids = processor.get_decoder_prompt_ids(language=whisper_lang, task="transcribe")
                predicted_ids = asr_model.generate(
                    input_features,
                    forced_decoder_ids=forced_ids,
                    num_beams=1,
                    max_new_tokens=max_new_tokens,
                )

            texts = processor.batch_decode(predicted_ids, skip_special_tokens=True)
            for (utt_id, entry), text in zip(chunk, texts):
                clean_text = " ".join(str(text).strip().split())
                out_manifest[utt_id] = {
                    **entry,
                    "transcript": clean_text,
                }

    return out_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in_dir", default="data/manifests_emotion_bilingual")
    parser.add_argument("--out_dir", default="data/manifests_multimodal_bilingual")
    parser.add_argument("--whisper_hub", default="openai/whisper-small")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max_items", type=int, default=None, help="Optional cap per split for smoke test")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[MultimodalASR] Loading {args.whisper_hub} on {device}...")
    processor = WhisperProcessor.from_pretrained(args.whisper_hub)
    asr_model = WhisperForConditionalGeneration.from_pretrained(
        args.whisper_hub,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
    ).to(device)
    asr_model.eval()

    splits = {}
    for split_name in ("train", "valid", "test"):
        in_path = in_dir / f"{split_name}.json"
        with in_path.open("r", encoding="utf-8") as f:
            manifest = json.load(f)
        if args.max_items is not None:
            manifest = dict(list(manifest.items())[: args.max_items])

        out_manifest = transcribe_split(
            manifest,
            processor=processor,
            asr_model=asr_model,
            device=device,
            batch_size=args.batch_size,
            split_name=split_name,
        )
        splits[split_name] = out_manifest

        out_path = out_dir / f"{split_name}.json"
        tmp_path = out_dir / f".{split_name}.json.tmp"
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump(out_manifest, f, indent=2, ensure_ascii=False)
        os.replace(tmp_path, out_path)
        non_empty = sum(1 for v in out_manifest.values() if v.get("transcript"))
        print(
            f"[MultimodalASR] Saved {len(out_manifest)} items -> {out_path} "
            f"(non_empty_transcript={non_empty}/{len(out_manifest)})"
        )

    # Verify speaker-disjoint integrity preserved
    spk_tr = {v["speaker_id"] for v in splits["train"].values()}
    spk_va = {v["speaker_id"] for v in splits["valid"].values()}
    spk_te = {v["speaker_id"] for v in splits["test"].values()}
    assert spk_tr.isdisjoint(spk_va) and spk_tr.isdisjoint(spk_te) and spk_va.isdisjoint(spk_te)
    print(f"[MultimodalASR] Done in {time.time() - t0:.1f}s (Zero Speaker Leakage verified).")


if __name__ == "__main__":
    main()
