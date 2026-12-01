"""Data Manifest Preparation Script for ViSEC (Vietnamese Speech Emotion Corpus).

Reads Dennis290/ViSEC parquet (auto-downloads from Hugging Face Hub if absent),
writes 16 kHz mono WAV files, extracts 5D acoustic physical features via Praat
Parselmouth, maps emotions to binary stress/arousal proxy classes (normal vs stress),
and partitions speakers into strictly speaker-disjoint train/valid/test manifests.
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from tqdm import tqdm

# Ensure src can be imported
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.acoustic_extractor import AcousticExtractor


DEFAULT_REPO_ID = "Dennis290/ViSEC"
DEFAULT_PARQUET_REL = "data/train-00000-of-00001.parquet"


def ensure_visec_parquet(raw_dir: str) -> str:
    """Return local path to ViSEC parquet, downloading from Hugging Face if needed."""
    parquet_path = Path(raw_dir) / DEFAULT_PARQUET_REL
    if parquet_path.is_file():
        return str(parquet_path)

    from huggingface_hub import hf_hub_download

    os.makedirs(raw_dir, exist_ok=True)
    print(f"[ViSEC] Downloading {DEFAULT_REPO_ID}/{DEFAULT_PARQUET_REL} -> {raw_dir}...")
    downloaded = hf_hub_download(
        repo_id=DEFAULT_REPO_ID,
        filename=DEFAULT_PARQUET_REL,
        repo_type="dataset",
        local_dir=raw_dir,
    )
    return str(downloaded)


def map_visec_emotion(emotion: str, include_all: bool = False) -> str:
    """Map ViSEC 4-class emotion label to binary stress/arousal proxy label."""
    label = str(emotion).strip().lower()
    if include_all:
        mapping = {
            "neutral": "normal",
            "happy": "normal",
            "angry": "stress",
            "sad": "stress",
        }
    else:
        # High-contrast Vietnamese benchmark: neutral (1507) vs angry (1466)
        mapping = {
            "neutral": "normal",
            "angry": "stress",
        }
    return mapping.get(label, "")


def split_speakers_disjoint(
    speaker_counts: Dict[str, int],
    train_ratio: float = 0.70,
    valid_ratio: float = 0.15,
    seed: int = 1986,
):
    """Deterministically partition speakers into utterance-balanced train/valid/test splits with zero overlap."""
    rng = random.Random(seed)
    items = list(speaker_counts.items())
    rng.shuffle(items)
    # Sort descending by utterance count so high-volume speakers are placed first cleanly
    items.sort(key=lambda kv: kv[1], reverse=True)

    total_utts = sum(speaker_counts.values())
    targets = {
        "train": total_utts * train_ratio,
        "valid": total_utts * valid_ratio,
        "test": total_utts * (1.0 - train_ratio - valid_ratio),
    }
    current = {"train": 0, "valid": 0, "test": 0}
    splits = {"train": set(), "valid": set(), "test": set()}

    for spk, cnt in items:
        # Pick the split with the largest relative deficit below its target share
        best_split = max(
            ("train", "valid", "test"),
            key=lambda s: (targets[s] - current[s]) / max(targets[s], 1.0),
        )
        splits[best_split].add(spk)
        current[best_split] += cnt

    train_spk, valid_spk, test_spk = splits["train"], splits["valid"], splits["test"]
    assert train_spk.isdisjoint(valid_spk), "Speaker leakage between train and valid!"
    assert train_spk.isdisjoint(test_spk), "Speaker leakage between train and test!"
    assert valid_spk.isdisjoint(test_spk), "Speaker leakage between valid and test!"
    return train_spk, valid_spk, test_spk


def prepare_visec_manifests(
    raw_dir: str = "data/raw/ViSEC",
    output_dir: str = "data/manifests_visec",
    include_all: bool = False,
    seed: int = 1986,
):
    """Extract WAVs + Praat features from ViSEC and build speaker-disjoint JSON manifests."""
    parquet_path = ensure_visec_parquet(raw_dir)
    wav_dir = Path(raw_dir) / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    extractor = AcousticExtractor()

    # Read metadata first to compute deterministic utterance-balanced speaker-disjoint split
    meta_table = pq.read_table(parquet_path, columns=["speaker_id", "emotion"])
    meta_rows = meta_table.to_pylist()
    speaker_counts: Dict[str, int] = {}
    for r in meta_rows:
        if map_visec_emotion(r["emotion"], include_all=include_all):
            spk = f"visec_spk_{int(r['speaker_id']):03d}"
            speaker_counts[spk] = speaker_counts.get(spk, 0) + 1
    train_spk, valid_spk, test_spk = split_speakers_disjoint(
        speaker_counts, train_ratio=0.70, valid_ratio=0.15, seed=seed
    )
    print(
        f"[ViSEC] Speaker-disjoint split: "
        f"{len(train_spk)} train / {len(valid_spk)} valid / {len(test_spk)} test speakers"
    )

    manifest_train: Dict[str, dict] = {}
    manifest_valid: Dict[str, dict] = {}
    manifest_test: Dict[str, dict] = {}

    pf = pq.ParquetFile(parquet_path)
    total_rows = pf.metadata.num_rows
    skipped_emotion = 0
    skipped_quality = 0
    row_idx = 0

    with tqdm(total=total_rows, desc="Processing ViSEC") as pbar:
        for batch in pf.iter_batches(batch_size=128):
            for row in batch.to_pylist():
                idx = row_idx
                row_idx += 1
                pbar.update(1)

                emotion_raw = str(row["emotion"]).strip().lower()
                stress_label = map_visec_emotion(emotion_raw, include_all=include_all)
                if not stress_label:
                    skipped_emotion += 1
                    continue

                spk_num = int(row["speaker_id"])
                speaker_id = f"visec_spk_{spk_num:03d}"
                utt_id = f"visec_{spk_num:03d}_{emotion_raw}_{idx:05d}"
                wav_path = wav_dir / f"{utt_id}.wav"

                audio_obj = row["path"]
                if not wav_path.is_file():
                    audio_bytes = audio_obj.get("bytes") if isinstance(audio_obj, dict) else None
                    if not audio_bytes:
                        skipped_quality += 1
                        continue
                    with open(wav_path, "wb") as wf:
                        wf.write(audio_bytes)

                try:
                    info = sf.info(str(wav_path))
                    duration = float(info.duration)
                    if duration < 0.5:
                        skipped_quality += 1
                        continue
                    phys_vec = extractor.get_feature_vector(str(wav_path)).tolist()
                except Exception:
                    skipped_quality += 1
                    continue

                if not all(np.isfinite(v) for v in phys_vec) or phys_vec[0] <= 0:
                    skipped_quality += 1
                    continue

                entry = {
                    "wav": os.path.relpath(os.path.abspath(str(wav_path)), project_root).replace("\\", "/"),
                    "duration": round(duration, 2),
                    "speaker_id": speaker_id,
                    "emotion_label": emotion_raw,
                    "accent": str(row.get("accent", "unknown")),
                    "gender": str(row.get("gender", "unknown")),
                    "acoustic_phys": phys_vec,
                    "stress_label": stress_label,
                }

                if speaker_id in test_spk:
                    manifest_test[utt_id] = entry
                elif speaker_id in valid_spk:
                    manifest_valid[utt_id] = entry
                else:
                    manifest_train[utt_id] = entry

    for name, data in [
        ("train.json", manifest_train),
        ("valid.json", manifest_valid),
        ("test.json", manifest_test),
    ]:
        out_path = os.path.join(output_dir, name)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        normal_cnt = sum(1 for v in data.values() if v["stress_label"] == "normal")
        stress_cnt = sum(1 for v in data.values() if v["stress_label"] == "stress")
        print(
            f"[ViSEC] Saved {len(data)} items to {out_path} "
            f"(normal={normal_cnt}, stress={stress_cnt})"
        )

    print(
        f"[ViSEC] Done! Total usable: {len(manifest_train) + len(manifest_valid) + len(manifest_test)}, "
        f"filtered_emotion={skipped_emotion}, skipped_quality={skipped_quality}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare SpeechBrain manifests from ViSEC")
    parser.add_argument("--raw_dir", default="data/raw/ViSEC")
    parser.add_argument("--out_dir", default="data/manifests_visec")
    parser.add_argument("--all_emotions", action="store_true")
    parser.add_argument("--seed", type=int, default=1986)
    args = parser.parse_args()
    prepare_visec_manifests(
        raw_dir=args.raw_dir,
        output_dir=args.out_dir,
        include_all=args.all_emotions,
        seed=args.seed,
    )
