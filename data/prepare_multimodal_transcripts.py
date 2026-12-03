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
                "task": "transcribe",
                "num_beams": 1,
                "do_sample": False,
                "no_repeat_ngram_size": 3,
                "max_new_tokens": max_new_tokens,
            }
            # PhoWhisper fine-tuned checkpoints are Vietnamese-specific; multilingual Whisper accepts language=
            is_monolingual_vi = "phowhisper" in str(getattr(asr_model.config, "_name_or_path", "")).lower()
            if not is_monolingual_vi:
                gen_kwargs["language"] = whisper_lang

            try:
                predicted_ids = asr_model.generate(input_features, **gen_kwargs)
            except TypeError:
                # Fallback for older/alternate transformers generate signatures
                forced_ids = (
                    None
                    if is_monolingual_vi
                    else processor.get_decoder_prompt_ids(language=whisper_lang, task="transcribe")
                )
                predicted_ids = asr_model.generate(
                    input_features,
                    forced_decoder_ids=forced_ids,
                    num_beams=1,
                    no_repeat_ngram_size=3,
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


def _load_asr_pair(hub_name: str, device: torch.device):
    processor = WhisperProcessor.from_pretrained(hub_name)
    model = WhisperForConditionalGeneration.from_pretrained(
        hub_name,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
    ).to(device)
    model.eval()
    return processor, model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in_dir", default="data/manifests_emotion_bilingual")
    parser.add_argument("--out_dir", default="data/manifests_multimodal_bilingual")
    parser.add_argument("--whisper_hub", default="openai/whisper-small")
    parser.add_argument(
        "--vi_whisper_hub",
        default=None,
        help="Optional dedicated higher-accuracy ASR model for Vietnamese splits (e.g. vinai/PhoWhisper-medium or openai/whisper-large-v3-turbo)",
    )
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max_items", type=int, default=None, help="Optional cap per split for smoke test")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_splits = {}
    for split_name in ("train", "valid", "test"):
        in_path = in_dir / f"{split_name}.json"
        with in_path.open("r", encoding="utf-8") as f:
            manifest = json.load(f)
        if args.max_items is not None:
            manifest = dict(list(manifest.items())[: args.max_items])
        raw_splits[split_name] = manifest

    splits: Dict[str, Dict[str, dict]] = {s: {} for s in ("train", "valid", "test")}

    if args.vi_whisper_hub and args.vi_whisper_hub != args.whisper_hub:
        print(f"[MultimodalASR] Loading dedicated VI ASR ({args.vi_whisper_hub}) on {device}...")
        vi_proc, vi_model = _load_asr_pair(args.vi_whisper_hub, device)
        for split_name, manifest in raw_splits.items():
            vi_sub = {k: v for k, v in manifest.items() if str(v.get("language", "vi")).lower() == "vi"}
            if vi_sub:
                splits[split_name].update(
                    transcribe_split(vi_sub, vi_proc, vi_model, device, args.batch_size, split_name=f"{split_name}-vi")
                )
        del vi_proc, vi_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        print(f"[MultimodalASR] Loading EN/fallback ASR ({args.whisper_hub}) on {device}...")
        en_proc, en_model = _load_asr_pair(args.whisper_hub, device)
        for split_name, manifest in raw_splits.items():
            other_sub = {k: v for k, v in manifest.items() if str(v.get("language", "vi")).lower() != "vi"}
            if other_sub:
                splits[split_name].update(
                    transcribe_split(other_sub, en_proc, en_model, device, args.batch_size, split_name=f"{split_name}-en")
                )
        del en_proc, en_model
    else:
        print(f"[MultimodalASR] Loading {args.whisper_hub} on {device}...")
        processor, asr_model = _load_asr_pair(args.whisper_hub, device)
        for split_name, manifest in raw_splits.items():
            splits[split_name] = transcribe_split(
                manifest,
                processor=processor,
                asr_model=asr_model,
                device=device,
                batch_size=args.batch_size,
                split_name=split_name,
            )

    for split_name in ("train", "valid", "test"):
        # Preserve original manifest key ordering
        ordered = {k: splits[split_name][k] for k in raw_splits[split_name] if k in splits[split_name]}
        splits[split_name] = ordered
        out_path = out_dir / f"{split_name}.json"
        tmp_path = out_dir / f".{split_name}.json.tmp"
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump(ordered, f, indent=2, ensure_ascii=False)
        os.replace(tmp_path, out_path)
        non_empty = sum(1 for v in ordered.values() if v.get("transcript"))
        print(
            f"[MultimodalASR] Saved {len(ordered)} items -> {out_path} "
            f"(non_empty_transcript={non_empty}/{len(ordered)})"
        )

    # Verify speaker-disjoint integrity preserved
    spk_tr = {v["speaker_id"] for v in splits["train"].values()}
    spk_va = {v["speaker_id"] for v in splits["valid"].values()}
    spk_te = {v["speaker_id"] for v in splits["test"].values()}
    assert spk_tr.isdisjoint(spk_va) and spk_tr.isdisjoint(spk_te) and spk_va.isdisjoint(spk_te)
    print(f"[MultimodalASR] Done in {time.time() - t0:.1f}s (Zero Speaker Leakage verified).")


if __name__ == "__main__":
    main()
