"""Train and evaluate the Vietnamese 4-class Speech Emotion Classifier on ViSEC.

Pipeline:
1. Verify speaker-disjoint train/valid/test manifests (zero speaker leakage).
2. Extract & cache 1543-dim features (1536-dim Wav2Vec2-Vietnamese masked mean+std +
   5D Praat acoustic features + 2D log-RMS energy stats).
3. Fit standardization (mean/std) strictly on the train split.
4. Train EmotionMLPHead with inverse-frequency class weights & label smoothing,
   selecting the best checkpoint by validation Macro F1.
5. Evaluate on the held-out speaker-disjoint test split and export:
   - results/emotion_visec_wav2vec2/<seed>/emotion_classifier.pt
   - results/emotion_visec_wav2vec2/<seed>/test_metrics.json
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torchaudio
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from speechbrain.integrations.huggingface.wav2vec2 import Wav2Vec2
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.emotion_model import (
    EMOTION_LABELS,
    RAW_TO_SHORT_EMOTION,
    EmotionMLPHead,
    compute_energy_features,
    masked_mean_std_pool,
)


def load_manifest(path: str) -> Dict[str, dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def verify_speaker_disjoint(train_m: dict, valid_m: dict, test_m: dict):
    train_s = {v["speaker_id"] for v in train_m.values()}
    valid_s = {v["speaker_id"] for v in valid_m.values()}
    test_s = {v["speaker_id"] for v in test_m.values()}
    assert train_s.isdisjoint(valid_s), "Speaker leakage between train and valid!"
    assert train_s.isdisjoint(test_s), "Speaker leakage between train and test!"
    assert valid_s.isdisjoint(test_s), "Speaker leakage between valid and test!"
    print(
        f"[ZeroLeakage] Verified speaker-disjoint splits: "
        f"{len(train_s)} train / {len(valid_s)} valid / {len(test_s)} test speakers."
    )


def extract_split_features(
    manifest: Dict[str, dict],
    wav2vec2: Wav2Vec2,
    device: torch.device,
    sample_rate: int = 16000,
    batch_size: int = 16,
    split_name: str = "split",
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract 1543-dim features (1536 Wav2Vec2 mean+std + 5 acoustic + 2 energy) for a split."""
    label_to_idx = {lab: idx for idx, lab in enumerate(EMOTION_LABELS)}

    # Sort by duration for minimal padding overhead inside batches
    items = sorted(manifest.items(), key=lambda kv: float(kv[1].get("duration", 0.0)))
    all_X: List[np.ndarray] = []
    all_y: List[int] = []

    wav2vec2.eval()
    with torch.inference_mode():
        for start in tqdm(range(0, len(items), batch_size), desc=f"Extracting {split_name}"):
            batch_items = items[start : start + batch_size]
            sigs: List[torch.Tensor] = []
            aux_feats: List[np.ndarray] = []
            batch_labels: List[int] = []

            for _, entry in batch_items:
                short_lab = RAW_TO_SHORT_EMOTION.get(str(entry.get("emotion_label", "")).lower())
                if short_lab not in label_to_idx:
                    continue
                wav_path = Path(entry["wav"])
                if not wav_path.is_absolute():
                    wav_path = PROJECT_ROOT / wav_path
                audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
                mono = audio.mean(axis=1)
                sig = torch.from_numpy(mono.copy())
                if sr != sample_rate:
                    sig = torchaudio.functional.resample(sig, orig_freq=sr, new_freq=sample_rate)
                # Cap individual utterance at 15s for memory safety during extraction
                max_len = sample_rate * 15
                if sig.numel() > max_len:
                    sig = sig[:max_len]
                if sig.numel() < int(0.3 * sample_rate):
                    continue

                ac_vec = np.asarray(entry["acoustic_phys"], dtype=np.float32).flatten()[:5]
                if ac_vec.size != 5 or not np.isfinite(ac_vec).all():
                    continue
                energy_vec = compute_energy_features(sig, sample_rate=sample_rate)

                sigs.append(sig)
                aux_feats.append(np.concatenate([ac_vec, energy_vec], axis=0))
                batch_labels.append(label_to_idx[short_lab])

            if not sigs:
                continue

            max_t = max(s.numel() for s in sigs)
            padded = torch.zeros((len(sigs), max_t), dtype=torch.float32)
            wav_lens = torch.zeros(len(sigs), dtype=torch.float32)
            for idx_s, s in enumerate(sigs):
                padded[idx_s, : s.numel()] = s
                wav_lens[idx_s] = float(s.numel()) / float(max_t)

            padded = padded.to(device)
            wav_lens = wav_lens.to(device)
            feats = wav2vec2(padded, wav_lens)
            pooled = masked_mean_std_pool(feats, wav_lens).cpu().numpy().astype(np.float32)
            aux_arr = np.stack(aux_feats, axis=0).astype(np.float32)
            fused = np.concatenate([pooled, aux_arr], axis=1)

            all_X.append(fused)
            all_y.extend(batch_labels)

    X = np.concatenate(all_X, axis=0).astype(np.float32)
    y = np.asarray(all_y, dtype=np.int64)
    return X, y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest_dir", default="data/manifests_visec_emotion")
    parser.add_argument("--output_dir", default="results/emotion_visec_wav2vec2/1986")
    parser.add_argument("--wav2vec2_hub", default="nguyenvulebinh/wav2vec2-base-vietnamese-250h")
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=1986)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--extract_batch_size", type=int, default=16)
    parser.add_argument("--train_batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=0.15)
    parser.add_argument("--dropout", type=float, default=0.55)
    parser.add_argument("--force_extract", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "features_cache.npz"

    manifest_dir = Path(args.manifest_dir)
    train_m = load_manifest(str(manifest_dir / "train.json"))
    valid_m = load_manifest(str(manifest_dir / "valid.json"))
    test_m = load_manifest(str(manifest_dir / "test.json"))
    verify_speaker_disjoint(train_m, valid_m, test_m)

    if cache_path.is_file() and not args.force_extract:
        print(f"[EmotionTrain] Loading cached features from {cache_path}")
        with np.load(cache_path, allow_pickle=False) as d:
            X_train, y_train = d["X_train"], d["y_train"]
            X_valid, y_valid = d["X_valid"], d["y_valid"]
            X_test, y_test = d["X_test"], d["y_test"]
    else:
        # Reuse already-downloaded Vietnamese Wav2Vec2 cache if present to avoid re-downloading
        local_w2v_cache = PROJECT_ROOT / "results" / "stress_wav2vec2_visec" / "1986" / "save" / "wav2vec2"
        save_path = str(local_w2v_cache if local_w2v_cache.is_dir() else (out_dir / "wav2vec2_cache"))
        os.makedirs(save_path, exist_ok=True)

        print(f"[EmotionTrain] Loading {args.wav2vec2_hub} on {device} (cache={save_path})...")
        wav2vec2 = Wav2Vec2(
            source=args.wav2vec2_hub,
            save_path=save_path,
            output_norm=True,
            freeze=True,
            freeze_feature_extractor=True,
        ).to(device)
        wav2vec2.eval()

        X_train, y_train = extract_split_features(
            train_m, wav2vec2, device, batch_size=args.extract_batch_size, split_name="train"
        )
        X_valid, y_valid = extract_split_features(
            valid_m, wav2vec2, device, batch_size=args.extract_batch_size, split_name="valid"
        )
        X_test, y_test = extract_split_features(
            test_m, wav2vec2, device, batch_size=args.extract_batch_size, split_name="test"
        )
        np.savez(
            cache_path,
            X_train=X_train,
            y_train=y_train,
            X_valid=X_valid,
            y_valid=y_valid,
            X_test=X_test,
            y_test=y_test,
        )
        print(f"[EmotionTrain] Cached extracted features to {cache_path}")

    print(
        f"[EmotionTrain] Dataset shapes: train={X_train.shape}, valid={X_valid.shape}, test={X_test.shape}"
    )

    # Fit feature standardization strictly on train split (zero data leakage)
    feat_mean = X_train.mean(axis=0).astype(np.float32)
    feat_std = X_train.std(axis=0).astype(np.float32)
    feat_std[feat_std < 1e-6] = 1.0

    X_train_n = (X_train - feat_mean) / feat_std
    X_valid_n = (X_valid - feat_mean) / feat_std
    X_test_n = (X_test - feat_mean) / feat_std

    # Inverse-frequency class weights for balanced 4-class optimization
    counts = np.bincount(y_train, minlength=len(EMOTION_LABELS)).astype(np.float32)
    class_weights = (counts.sum() / (len(EMOTION_LABELS) * np.maximum(counts, 1.0)))
    print(f"[EmotionTrain] Train class counts {EMOTION_LABELS}: {counts.astype(int).tolist()}")
    print(f"[EmotionTrain] Class weights: {np.round(class_weights, 3).tolist()}")

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train_n), torch.from_numpy(y_train)),
        batch_size=args.train_batch_size,
        shuffle=True,
    )
    X_val_t = torch.from_numpy(X_valid_n).to(device)
    X_test_t = torch.from_numpy(X_test_n).to(device)

    head = EmotionMLPHead(
        input_dim=X_train.shape[1], num_classes=len(EMOTION_LABELS), dropout=args.dropout
    ).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device),
        label_smoothing=0.05,
    )
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    best_val_f1 = -1.0
    best_state = None
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        head.train()
        total_loss = 0.0
        n_batches = 0
        for bx, by in train_loader:
            bx = bx.to(device)
            by = by.to(device)
            optimizer.zero_grad()
            logits = head(bx)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), max_norm=2.0)
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1
        scheduler.step()

        head.eval()
        with torch.inference_mode():
            val_logits = head(X_val_t)
            val_preds = val_logits.argmax(dim=-1).cpu().numpy()
        val_acc = float(accuracy_score(y_valid, val_preds))
        val_f1 = float(f1_score(y_valid, val_preds, average="macro", zero_division=0))

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch:02d}/{args.epochs} | train_loss={total_loss/max(n_batches,1):.4f} "
                f"| valid_acc={val_acc*100:.2f}% | valid_macro_f1={val_f1*100:.2f}%"
            )

    assert best_state is not None
    head.load_state_dict(best_state)
    head.eval()
    with torch.inference_mode():
        test_logits = head(X_test_t)
        test_preds = test_logits.argmax(dim=-1).cpu().numpy()

    test_acc = float(accuracy_score(y_test, test_preds))
    test_f1 = float(f1_score(y_test, test_preds, average="macro", zero_division=0))
    cm = confusion_matrix(y_test, test_preds).tolist()
    report_dict = classification_report(
        y_test, test_preds, target_names=EMOTION_LABELS, output_dict=True, zero_division=0
    )

    ckpt_path = out_dir / "emotion_classifier.pt"
    tmp_ckpt = out_dir / ".emotion_classifier.pt.tmp"
    torch.save(
        {
            "model_name": "visec_vietnamese_wav2vec2",
            "wav2vec2_hub": args.wav2vec2_hub,
            "labels": EMOTION_LABELS,
            "input_dim": int(X_train.shape[1]),
            "dropout": float(args.dropout),
            "feat_mean": feat_mean,
            "feat_std": feat_std,
            "head_state_dict": best_state,
            "best_epoch": best_epoch,
            "valid_macro_f1": round(best_val_f1, 4),
            "test_accuracy": round(test_acc, 4),
            "test_macro_f1": round(test_f1, 4),
        },
        tmp_ckpt,
    )
    os.replace(tmp_ckpt, ckpt_path)

    metrics = {
        "model_name": "visec_vietnamese_wav2vec2",
        "wav2vec2_hub": args.wav2vec2_hub,
        "labels": EMOTION_LABELS,
        "best_epoch": best_epoch,
        "valid_macro_f1": round(best_val_f1, 4),
        "test_accuracy": round(test_acc, 4),
        "test_macro_f1": round(test_f1, 4),
        "confusion_matrix": cm,
        "classification_report": report_dict,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    metrics_path = out_dir / "test_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 65)
    print("📊 KẾT QUẢ MÔ HÌNH CẢM XÚC TIẾNG VIỆT 4 LỚP (ViSEC TEST SET)")
    print("=" * 65)
    print(f"   - Best Epoch:      {best_epoch} (Valid Macro F1: {best_val_f1*100:.2f}%)")
    print(f"   - Test Accuracy:   {test_acc*100:.2f}%")
    print(f"   - Test Macro F1:   {test_f1*100:.2f}%")
    print(f"   - Confusion Matrix ({EMOTION_LABELS}): {cm}")
    print(classification_report(y_test, test_preds, target_names=EMOTION_LABELS, zero_division=0))
    print(f"Saved checkpoint: {ckpt_path}")
    print(f"Saved metrics:    {metrics_path}")


if __name__ == "__main__":
    main()
