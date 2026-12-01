"""End-to-end GPU Fine-tuning for Bilingual 4-Class Speech Emotion Recognition (ViSEC + RAVDESS).

Unfreezes the Wav2Vec2 Transformer (`freeze=False`, keeping CNN feature extractor frozen)
and jointly trains Wav2Vec2 + EmotionMLPHead with masked mean+std temporal pooling and
7D normalized acoustic+energy features (5D Praat + 2D log-RMS).

Designed for Google Colab T4 GPU (16 GB VRAM):
  - Mixed precision (torch.amp.autocast float16 on CUDA)
  - Differential learning rates (wav2vec2=2e-5 with linear warmup, head=5e-4)
  - Gradient accumulation & clipping for stable large effective batch size
  - Inverse-frequency class weights + label smoothing (0.05)
  - Best checkpoint selected strictly by speaker-disjoint Validation Macro F1
  - Final evaluation breaks down Overall, Vietnamese (ViSEC), and English (RAVDESS) metrics.
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torchaudio
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from speechbrain.integrations.huggingface.wav2vec2 import Wav2Vec2
from torch.utils.data import DataLoader, Dataset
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


class BilingualEmotionDataset(Dataset):
    """On-the-fly 16 kHz mono waveform + 7D auxiliary feature dataset."""

    def __init__(
        self,
        manifest: Dict[str, dict],
        sample_rate: int = 16000,
        max_seconds: float = 8.0,
        aux_mean: Optional[np.ndarray] = None,
        aux_std: Optional[np.ndarray] = None,
        max_items: Optional[int] = None,
    ):
        self.sample_rate = int(sample_rate)
        self.max_samples = int(max_seconds * sample_rate)
        self.aux_mean = aux_mean
        self.aux_std = aux_std
        label_to_idx = {lab: idx for idx, lab in enumerate(EMOTION_LABELS)}

        self.items: List[dict] = []
        for utt_id, entry in manifest.items():
            short_lab = RAW_TO_SHORT_EMOTION.get(str(entry.get("emotion_label", "")).lower())
            if short_lab not in label_to_idx:
                continue
            ac = np.asarray(entry["acoustic_phys"], dtype=np.float32).flatten()[:5]
            if ac.size != 5 or not np.isfinite(ac).all():
                continue
            wav_path = Path(entry["wav"])
            if not wav_path.is_absolute():
                wav_path = PROJECT_ROOT / wav_path
            self.items.append(
                {
                    "id": utt_id,
                    "wav_path": str(wav_path),
                    "acoustic": ac,
                    "label": label_to_idx[short_lab],
                    "language": str(entry.get("language", "vi")),
                }
            )
            if max_items is not None and len(self.items) >= max_items:
                break

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        item = self.items[idx]
        audio, sr = sf.read(item["wav_path"], dtype="float32", always_2d=True)
        mono = audio.mean(axis=1)
        sig = torch.from_numpy(mono.copy())
        if sr != self.sample_rate:
            sig = torchaudio.functional.resample(sig, orig_freq=sr, new_freq=self.sample_rate)
        if sig.numel() > self.max_samples:
            # Center crop for long recordings
            offset = (sig.numel() - self.max_samples) // 2
            sig = sig[offset : offset + self.max_samples]
        if sig.numel() < int(0.25 * self.sample_rate):
            pad_len = int(0.25 * self.sample_rate) - sig.numel()
            sig = torch.nn.functional.pad(sig, (0, pad_len))

        energy = compute_energy_features(sig, sample_rate=self.sample_rate)
        aux = np.concatenate([item["acoustic"], energy], axis=0).astype(np.float32)
        if self.aux_mean is not None and self.aux_std is not None:
            aux = (aux - self.aux_mean) / self.aux_std

        return sig, torch.from_numpy(aux), item["label"], item["language"]


def collate_emotion_batch(batch):
    sigs, auxs, labels, langs = zip(*batch)
    max_t = max(s.numel() for s in sigs)
    padded = torch.zeros((len(sigs), max_t), dtype=torch.float32)
    wav_lens = torch.zeros(len(sigs), dtype=torch.float32)
    for i, s in enumerate(sigs):
        padded[i, : s.numel()] = s
        wav_lens[i] = float(s.numel()) / float(max_t)
    aux_t = torch.stack(auxs, dim=0)
    labels_t = torch.tensor(labels, dtype=torch.long)
    return padded, wav_lens, aux_t, labels_t, list(langs)


def fit_aux_stats(dataset: BilingualEmotionDataset) -> Tuple[np.ndarray, np.ndarray]:
    """Compute mean/std of 7D [5D acoustic + 2D energy] strictly on train split."""
    aux_list = []
    for i in tqdm(range(len(dataset)), desc="Computing train aux stats"):
        _, aux_t, _, _ = dataset[i]
        aux_list.append(aux_t.numpy())
    arr = np.stack(aux_list, axis=0).astype(np.float32)
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    std[std < 1e-6] = 1.0
    return mean, std


@torch.inference_mode()
def evaluate_split(
    wav2vec2: Wav2Vec2,
    head: EmotionMLPHead,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
):
    wav2vec2.eval()
    head.eval()
    total_loss = 0.0
    n_batches = 0
    all_preds: List[int] = []
    all_targets: List[int] = []
    all_langs: List[str] = []

    for wavs, wav_lens, aux, labels, langs in loader:
        wavs = wavs.to(device, non_blocking=True)
        wav_lens = wav_lens.to(device, non_blocking=True)
        aux = aux.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            feats = wav2vec2(wavs, wav_lens)
            pooled = masked_mean_std_pool(feats, wav_lens)
            fused = torch.cat((pooled, aux), dim=-1)
            logits = head(fused)
            loss = criterion(logits, labels)

        total_loss += float(loss.item())
        n_batches += 1
        all_preds.extend(logits.argmax(dim=-1).cpu().tolist())
        all_targets.extend(labels.cpu().tolist())
        all_langs.extend(langs)

    avg_loss = total_loss / max(n_batches, 1)
    acc = float(accuracy_score(all_targets, all_preds))
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
    return avg_loss, acc, macro_f1, all_preds, all_targets, all_langs


def summarize_subset(targets: List[int], preds: List[int]) -> Dict[str, object]:
    if not targets:
        return {"count": 0}
    return {
        "count": len(targets),
        "accuracy": round(float(accuracy_score(targets, preds)), 4),
        "macro_f1": round(float(f1_score(targets, preds, average="macro", zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(
            targets, preds, labels=list(range(len(EMOTION_LABELS)))
        ).tolist(),
        "classification_report": classification_report(
            targets,
            preds,
            labels=list(range(len(EMOTION_LABELS))),
            target_names=EMOTION_LABELS,
            output_dict=True,
            zero_division=0,
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest_dir", default="data/manifests_emotion_bilingual")
    parser.add_argument("--output_dir", default="results/emotion_bilingual_gpu/1986")
    parser.add_argument(
        "--wav2vec2_hub",
        default="nguyenvulebinh/wav2vec2-base-vietnamese-250h",
        help="HuggingFace Wav2Vec2 checkpoint (e.g. nguyenvulebinh/wav2vec2-base-vietnamese-250h or facebook/wav2vec2-large-xlsr-53)",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=1986)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--max_seconds", type=float, default=8.0)
    parser.add_argument("--lr_wav2vec2", type=float, default=2e-5)
    parser.add_argument("--lr_head", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.35)
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--max_items", type=int, default=None, help="Optional cap per split for quick smoke tests")
    args = parser.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = (device.type == "cuda") and (not args.no_amp)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_dir = Path(args.manifest_dir)
    train_m = load_manifest(str(manifest_dir / "train.json"))
    valid_m = load_manifest(str(manifest_dir / "valid.json"))
    test_m = load_manifest(str(manifest_dir / "test.json"))
    verify_speaker_disjoint(train_m, valid_m, test_m)

    # 1. Fit 7D auxiliary stats strictly on train split (zero data leakage)
    raw_train_ds = BilingualEmotionDataset(
        train_m, max_seconds=args.max_seconds, max_items=args.max_items
    )
    aux_mean, aux_std = fit_aux_stats(raw_train_ds)
    raw_train_ds.aux_mean = aux_mean
    raw_train_ds.aux_std = aux_std

    valid_ds = BilingualEmotionDataset(
        valid_m,
        max_seconds=args.max_seconds,
        aux_mean=aux_mean,
        aux_std=aux_std,
        max_items=args.max_items,
    )
    test_ds = BilingualEmotionDataset(
        test_m,
        max_seconds=args.max_seconds,
        aux_mean=aux_mean,
        aux_std=aux_std,
        max_items=args.max_items,
    )

    train_loader = DataLoader(
        raw_train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_emotion_batch,
        pin_memory=(device.type == "cuda"),
    )
    valid_loader = DataLoader(
        valid_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_emotion_batch,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_emotion_batch,
        pin_memory=(device.type == "cuda"),
    )

    # 2. Build unfrozen Wav2Vec2 + EmotionMLPHead
    w2v_cache = str(out_dir / "wav2vec2_cache")
    os.makedirs(w2v_cache, exist_ok=True)
    print(f"[EmotionGPU] Loading unfrozen {args.wav2vec2_hub} on {device} (amp={use_amp})...")
    wav2vec2 = Wav2Vec2(
        source=args.wav2vec2_hub,
        save_path=w2v_cache,
        output_norm=True,
        freeze=False,
        freeze_feature_extractor=True,
    ).to(device)

    hidden_size = int(wav2vec2.model.config.hidden_size)
    input_dim = hidden_size * 2 + 7
    head = EmotionMLPHead(
        input_dim=input_dim, num_classes=len(EMOTION_LABELS), dropout=args.dropout
    ).to(device)
    print(f"[EmotionGPU] Architecture: hidden={hidden_size}, pooled={hidden_size*2}, aux=7 -> input_dim={input_dim}")

    # 3. Class-weighted CrossEntropyLoss + differential AdamW + warmup cosine schedule
    train_labels = [item["label"] for item in raw_train_ds.items]
    counts = np.bincount(train_labels, minlength=len(EMOTION_LABELS)).astype(np.float32)
    class_weights = counts.sum() / (len(EMOTION_LABELS) * np.maximum(counts, 1.0))
    print(f"[EmotionGPU] Train counts {EMOTION_LABELS}: {counts.astype(int).tolist()}")
    print(f"[EmotionGPU] Class weights: {np.round(class_weights, 3).tolist()}")

    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device),
        label_smoothing=0.05,
    )

    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in wav2vec2.parameters() if p.requires_grad], "lr": args.lr_wav2vec2},
            {"params": head.parameters(), "lr": args.lr_head},
        ],
        weight_decay=args.weight_decay,
    )

    total_opt_steps = max(1, math.ceil(len(train_loader) / max(args.grad_accum, 1)) * args.epochs)
    warmup_steps = max(1, int(0.10 * total_opt_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_f1 = -1.0
    best_epoch = 0
    best_w2v_state = None
    best_head_state = None
    history = []

    for epoch in range(1, args.epochs + 1):
        wav2vec2.train()
        head.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{args.epochs} [Train]")
        for step_idx, (wavs, wav_lens, aux, labels, _) in enumerate(pbar, start=1):
            wavs = wavs.to(device, non_blocking=True)
            wav_lens = wav_lens.to(device, non_blocking=True)
            aux = aux.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                feats = wav2vec2(wavs, wav_lens)
                pooled = masked_mean_std_pool(feats, wav_lens)
                fused = torch.cat((pooled, aux), dim=-1)
                logits = head(fused)
                loss = criterion(logits, labels) / float(args.grad_accum)

            scaler.scale(loss).backward()
            running_loss += float(loss.item()) * float(args.grad_accum)
            n_batches += 1

            if step_idx % args.grad_accum == 0 or step_idx == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    list(wav2vec2.parameters()) + list(head.parameters()), max_norm=1.0
                )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            pbar.set_postfix(loss=f"{running_loss/n_batches:.4f}", lr_w2v=f"{optimizer.param_groups[0]['lr']:.1e}")

        train_loss = running_loss / max(n_batches, 1)
        val_loss, val_acc, val_f1, _, _, _ = evaluate_split(
            wav2vec2, head, valid_loader, criterion, device, use_amp
        )
        log_line = (
            f"epoch: {epoch:02d}/{args.epochs} | train_loss: {train_loss:.4f} "
            f"| valid_loss: {val_loss:.4f} | valid_acc: {val_acc*100:.2f}% | valid_macro_f1: {val_f1*100:.2f}%"
        )
        print(log_line)
        history.append(log_line)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_w2v_state = {k: v.detach().cpu().clone() for k, v in wav2vec2.state_dict().items()}
            best_head_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    # Save train_log.txt
    with (out_dir / "train_log.txt").open("w", encoding="utf-8") as f:
        f.write("\n".join(history) + "\n")

    # 4. Reload best checkpoint and evaluate on held-out speaker-disjoint test set
    assert best_w2v_state is not None and best_head_state is not None
    wav2vec2.load_state_dict(best_w2v_state)
    head.load_state_dict(best_head_state)

    test_loss, test_acc, test_f1, test_preds, test_targets, test_langs = evaluate_split(
        wav2vec2, head, test_loader, criterion, device, use_amp
    )

    vi_idx = [i for i, l in enumerate(test_langs) if l == "vi"]
    en_idx = [i for i, l in enumerate(test_langs) if l == "en"]
    vi_summary = summarize_subset([test_targets[i] for i in vi_idx], [test_preds[i] for i in vi_idx])
    en_summary = summarize_subset([test_targets[i] for i in en_idx], [test_preds[i] for i in en_idx])
    overall_summary = summarize_subset(test_targets, test_preds)

    # Save checkpoint atomically (stores fine-tuned wav2vec2 + head weights in one clean .pt file)
    ckpt_path = out_dir / "emotion_classifier.pt"
    tmp_ckpt = out_dir / ".emotion_classifier.pt.tmp"
    torch.save(
        {
            "model_name": "bilingual_visec_ravdess_gpu",
            "wav2vec2_hub": args.wav2vec2_hub,
            "labels": EMOTION_LABELS,
            "input_dim": input_dim,
            "dropout": float(args.dropout),
            "norm_mode": "aux_only",
            "aux_mean": aux_mean,
            "aux_std": aux_std,
            "wav2vec2_state_dict": best_w2v_state,
            "head_state_dict": best_head_state,
            "best_epoch": best_epoch,
            "valid_macro_f1": round(best_val_f1, 4),
            "test_accuracy": round(test_acc, 4),
            "test_macro_f1": round(test_f1, 4),
        },
        tmp_ckpt,
    )
    os.replace(tmp_ckpt, ckpt_path)

    metrics = {
        "model_name": "bilingual_visec_ravdess_gpu",
        "wav2vec2_hub": args.wav2vec2_hub,
        "labels": EMOTION_LABELS,
        "best_epoch": best_epoch,
        "valid_macro_f1": round(best_val_f1, 4),
        "test_loss": round(test_loss, 4),
        "test_accuracy": round(test_acc, 4),
        "test_macro_f1": round(test_f1, 4),
        "overall": overall_summary,
        "vietnamese_visec": vi_summary,
        "english_ravdess": en_summary,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    metrics_path = out_dir / "test_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("📊 KẾT QUẢ MÔ HÌNH CẢM XÚC 4 LỚP SONG NGỮ GPU (ViSEC + RAVDESS TEST)")
    print("=" * 70)
    print(f"   - Best Epoch:         {best_epoch} (Valid Macro F1: {best_val_f1*100:.2f}%)")
    print(f"   - Overall Test Acc:   {test_acc*100:.2f}% | Macro F1: {test_f1*100:.2f}%")
    if vi_summary.get("count"):
        print(f"   - ViSEC Tiếng Việt:   Acc={vi_summary['accuracy']*100:.2f}% | Macro F1={vi_summary['macro_f1']*100:.2f}% (n={vi_summary['count']})")
    if en_summary.get("count"):
        print(f"   - RAVDESS Tiếng Anh:  Acc={en_summary['accuracy']*100:.2f}% | Macro F1={en_summary['macro_f1']*100:.2f}% (n={en_summary['count']})")
    print(f"   - Confusion Matrix ({EMOTION_LABELS}): {overall_summary['confusion_matrix']}")
    print(
        classification_report(
            test_targets,
            test_preds,
            labels=list(range(len(EMOTION_LABELS))),
            target_names=EMOTION_LABELS,
            zero_division=0,
        )
    )
    print(f"Saved fine-tuned checkpoint: {ckpt_path}")
    print(f"Saved evaluation metrics:    {metrics_path}")


if __name__ == "__main__":
    main()
