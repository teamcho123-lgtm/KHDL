"""Prepare speaker-disjoint bilingual (Vietnamese ViSEC + English RAVDESS) 4-class emotion manifests.

Canonical 4 emotion classes (matching the dashboard schema):
  - neu: ViSEC 'neutral' + RAVDESS '01' (neutral) & '02' (calm)
  - ang: ViSEC 'angry'   + RAVDESS '05' (angry)
  - hap: ViSEC 'happy'   + RAVDESS '03' (happy)
  - sad: ViSEC 'sad'     + RAVDESS '04' (sad)

Speaker-disjoint partitioning is enforced independently on ViSEC (147 speakers)
and RAVDESS (24 actors: 01-16 train, 17-20 valid, 21-24 test) before merging,
guaranteeing strictly zero speaker leakage across train/valid/test splits.
"""

import argparse
import glob
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Dict

import numpy as np
import soundfile as sf
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.prepare_visec_manifest import prepare_visec_manifests
from src.acoustic_extractor import AcousticExtractor


VISEC_TO_CANON = {
    "neutral": "neu",
    "angry": "ang",
    "happy": "hap",
    "sad": "sad",
}

RAVDESS_TO_CANON = {
    "01": "neu",  # neutral
    "02": "neu",  # calm -> neutral
    "03": "hap",  # happy
    "04": "sad",  # sad
    "05": "ang",  # angry
}

RAVDESS_VALID_SPEAKERS = {"ravdess_Actor_17", "ravdess_Actor_18", "ravdess_Actor_19", "ravdess_Actor_20"}
RAVDESS_TEST_SPEAKERS = {"ravdess_Actor_21", "ravdess_Actor_22", "ravdess_Actor_23", "ravdess_Actor_24"}


def _collect_ravdess_splits(ravdess_dir: str) -> Dict[str, Dict[str, dict]]:
    """Extract 4-class RAVDESS entries with strict speaker-disjoint split."""
    splits: Dict[str, Dict[str, dict]] = {"train": {}, "valid": {}, "test": {}}
    wav_files = sorted(glob.glob(os.path.join(ravdess_dir, "**", "*.wav"), recursive=True))
    wav_files = [w for w in wav_files if "test_samples" not in w]

    if not wav_files:
        print(f"[BilingualManifest] Warning: No RAVDESS wavs found in {ravdess_dir}. Skipping RAVDESS.")
        return splits

    extractor = AcousticExtractor()
    skipped = 0
    for wav_path in tqdm(wav_files, desc="Processing RAVDESS (4-class)"):
        base = os.path.splitext(os.path.basename(wav_path))[0]
        parts = base.split("-")
        if len(parts) != 7:
            continue
        emo_code = parts[2]
        if emo_code not in RAVDESS_TO_CANON:
            continue

        actor_code = f"ravdess_Actor_{parts[6]}"
        canon_emo = RAVDESS_TO_CANON[emo_code]
        utt_id = f"ravdess_{base}"

        try:
            info = sf.info(wav_path)
            duration = float(info.duration)
            if duration < 0.5:
                skipped += 1
                continue
            phys_vec = extractor.get_feature_vector(wav_path).tolist()
        except Exception:
            skipped += 1
            continue

        if not all(np.isfinite(v) for v in phys_vec) or phys_vec[0] <= 0:
            skipped += 1
            continue

        entry = {
            "wav": os.path.relpath(os.path.abspath(wav_path), str(PROJECT_ROOT)).replace("\\", "/"),
            "duration": round(duration, 2),
            "speaker_id": actor_code,
            "emotion_label": canon_emo,
            "stress_label": "stress" if canon_emo in ("ang", "sad") else "normal",
            "language": "en",
            "dataset": "ravdess",
            "acoustic_phys": phys_vec,
        }

        if actor_code in RAVDESS_TEST_SPEAKERS:
            splits["test"][utt_id] = entry
        elif actor_code in RAVDESS_VALID_SPEAKERS:
            splits["valid"][utt_id] = entry
        else:
            splits["train"][utt_id] = entry

    print(
        f"[BilingualManifest] RAVDESS collected: "
        f"train={len(splits['train'])}, valid={len(splits['valid'])}, test={len(splits['test'])} (skipped={skipped})"
    )
    return splits


def prepare_bilingual_manifests(
    visec_raw_dir: str = "data/raw/ViSEC",
    visec_manifest_dir: str = "data/manifests_visec_emotion",
    ravdess_raw_dir: str = "data/raw/RAVDESS",
    out_dir: str = "data/manifests_emotion_bilingual",
    seed: int = 1986,
    skip_ravdess: bool = False,
):
    os.makedirs(out_dir, exist_ok=True)

    # 1. Ensure 4-class ViSEC manifests exist
    visec_train_path = Path(visec_manifest_dir) / "train.json"
    if not visec_train_path.is_file():
        print("[BilingualManifest] Building 4-class ViSEC manifests first...")
        prepare_visec_manifests(
            raw_dir=visec_raw_dir,
            output_dir=visec_manifest_dir,
            include_all=True,
            seed=seed,
        )

    merged: Dict[str, Dict[str, dict]] = {"train": {}, "valid": {}, "test": {}}
    for split_name in ("train", "valid", "test"):
        with open(Path(visec_manifest_dir) / f"{split_name}.json", "r", encoding="utf-8") as f:
            visec_split = json.load(f)
        for utt_id, item in visec_split.items():
            canon_emo = VISEC_TO_CANON.get(str(item.get("emotion_label", "")).lower())
            if not canon_emo:
                continue
            merged[split_name][utt_id] = {
                "wav": item["wav"].replace("\\", "/"),
                "duration": item["duration"],
                "speaker_id": item["speaker_id"],
                "emotion_label": canon_emo,
                "stress_label": "stress" if canon_emo in ("ang", "sad") else "normal",
                "language": "vi",
                "dataset": "visec",
                "acoustic_phys": item["acoustic_phys"],
            }

    # 2. Merge RAVDESS English 4-class entries if available
    if not skip_ravdess:
        ravdess_splits = _collect_ravdess_splits(ravdess_raw_dir)
        for split_name in ("train", "valid", "test"):
            merged[split_name].update(ravdess_splits[split_name])

    # 3. Strict Zero Speaker Leakage Verification
    spk_sets = {
        s: {v["speaker_id"] for v in merged[s].values()} for s in ("train", "valid", "test")
    }
    assert spk_sets["train"].isdisjoint(spk_sets["valid"]), "Speaker leakage: train vs valid!"
    assert spk_sets["train"].isdisjoint(spk_sets["test"]), "Speaker leakage: train vs test!"
    assert spk_sets["valid"].isdisjoint(spk_sets["test"]), "Speaker leakage: valid vs test!"

    print(
        f"[ZeroLeakage] Verified speaker-disjoint bilingual splits: "
        f"{len(spk_sets['train'])} train / {len(spk_sets['valid'])} valid / {len(spk_sets['test'])} test speakers"
    )

    for split_name in ("train", "valid", "test"):
        out_path = Path(out_dir) / f"{split_name}.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(merged[split_name], f, indent=2, ensure_ascii=False)
        emo_cnt = Counter(v["emotion_label"] for v in merged[split_name].values())
        lang_cnt = Counter(v["language"] for v in merged[split_name].values())
        print(
            f"[BilingualManifest] Saved {len(merged[split_name]):4d} items -> {out_path} "
            f"| emotions={dict(emo_cnt)} | langs={dict(lang_cnt)}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visec_raw_dir", default="data/raw/ViSEC")
    parser.add_argument("--visec_manifest_dir", default="data/manifests_visec_emotion")
    parser.add_argument("--ravdess_raw_dir", default="data/raw/RAVDESS")
    parser.add_argument("--out_dir", default="data/manifests_emotion_bilingual")
    parser.add_argument("--seed", type=int, default=1986)
    parser.add_argument("--skip_ravdess", action="store_true")
    args = parser.parse_args()

    prepare_bilingual_manifests(
        visec_raw_dir=args.visec_raw_dir,
        visec_manifest_dir=args.visec_manifest_dir,
        ravdess_raw_dir=args.ravdess_raw_dir,
        out_dir=args.out_dir,
        seed=args.seed,
        skip_ravdess=args.skip_ravdess,
    )
