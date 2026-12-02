"""PA1 End-to-End GPU Trainer for Bilingual Speech Emotion (4-class) & Stress (2-class).

Architecture upgrades over baseline:
  1. WeightedLayerSum across all Transformer hidden states (captures prosodic/emotional
     cues in middle layers instead of relying solely on the top ASR layer).
  2. Masked AttentiveStatisticsPooling (focuses on emotionally salient frames, ignores silence).
  3. On-the-fly AudioAugmentor (random gain, Gaussian noise, time shift, hidden-state SpecAugment)
     to prevent speaker overfitting observed after epoch 4.
  4. Native support for multilingual/prosodic SSL backbones:
       - facebook/wav2vec2-large-xlsr-53 (315M, 53 languages incl. Vietnamese & English)
       - microsoft/wavlm-base-plus       (95M, strong prosody/SER, fast CPU inference)
       - nguyenvulebinh/wav2vec2-base-vietnamese-250h
  5. Trains BOTH `--task emotion` (4 classes: neu/ang/hap/sad) and `--task stress`
     (2 classes: normal [neu+hap] vs stress [ang+sad]) on the full 6,133-sample speaker-disjoint
     bilingual ViSEC + RAVDESS dataset.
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
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audio_backbone import (
    AudioAugmentor,
    HFWeightedAttentiveModel,
    compute_energy_features,
)

EMOTION_LABELS = ["neu", "ang", "hap", "sad"]
STRESS_LABELS = ["normal", "stress"]
RAW_TO_SHORT_EMO = {
    "neutral": "neu",
    "neu": "neu",
    "angry": "ang",
    "ang": "ang",
    "happy": "hap",
    "hap": "hap",
    "sad": "sad",
}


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


class PA1BilingualDataset(Dataset):
    """On-the-fly 16 kHz mono waveform + 7D auxiliary feature dataset with train augmentation."""

    def __init__(
        self,
        manifest: Dict[str, dict],
        task: str = "emotion",
        sample_rate: int = 16000,
        max_seconds: float = 7.0,
        aux_mean: Optional[np.ndarray] = None,
        aux_std: Optional[np.ndarray] = None,
        augmentor: Optional[AudioAugmentor] = None,
        max_items: Optional[int] = None,
    ):
        self.task = task
        self.labels = EMOTION_LABELS if task == "emotion" else STRESS_LABELS
        label_to_idx = {lab: idx for idx, lab in enumerate(self.labels)}

        self.sample_rate = int(sample_rate)
        self.max_samples = int(max_seconds * sample_rate)
        self.aux_mean = aux_mean
        self.aux_std = aux_std
        self.augmentor = augmentor

        self.items: List[dict] = []
        for utt_id, entry in manifest.items():
            short_emo = RAW_TO_SHORT_EMO.get(str(entry.get("emotion_label", "")).lower())
            if task == "emotion":
                if short_emo not in label_to_idx:
                    continue
                target_idx = label_to_idx[short_emo]
            else:
                st = entry.get("stress_label")
                if st not in label_to_idx:
                    if short_emo in ("neu", "hap"):
                        st = "normal"
                    elif short_emo in ("ang", "sad"):
                        st = "stress"
                    else:
                        continue
                target_idx = label_to_idx[st]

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
                    "label": target_idx,
                    "language": str(entry.get("language", "vi")),
                    "emotion": short_emo or "unknown",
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
            if self.augmentor is not None:
                offset = int(torch.randint(0, sig.numel() - self.max_samples + 1, (1,)).item())
            else:
                offset = (sig.numel() - self.max_samples) // 2
            sig = sig[offset : offset + self.max_samples]
        if sig.numel() < int(0.25 * self.sample_rate):
            sig = torch.nn.functional.pad(sig, (0, int(0.25 * self.sample_rate) - sig.numel()))

        if self.augmentor is not None:
            sig = self.augmentor.augment_waveform(sig, sample_rate=self.sample_rate)

        energy = compute_energy_features(sig, sample_rate=self.sample_rate)
        aux = np.concatenate([item["acoustic"], energy], axis=0).astype(np.float32)
        if self.aux_mean is not None and self.aux_std is not None:
            aux = (aux - self.aux_mean) / self.aux_std

        return sig, torch.from_numpy(aux), item["label"], item["language"], item["emotion"]


def collate_pa1_batch(batch):
    sigs, auxs, labels, langs, emos = zip(*batch)
    max_t = max(s.numel() for s in sigs)
    padded = torch.zeros((len(sigs), max_t), dtype=torch.float32)
    wav_lens = torch.zeros(len(sigs), dtype=torch.float32)
    for i, s in enumerate(sigs):
        padded[i, : s.numel()] = s
        wav_lens[i] = float(s.numel()) / float(max_t)
    return padded, wav_lens, torch.stack(auxs, dim=0), torch.tensor(labels, dtype=torch.long), list(langs), list(emos)


def fit_aux_stats(dataset: PA1BilingualDataset) -> Tuple[np.ndarray, np.ndarray]:
    """Fit 7D auxiliary feature standardization strictly on unaugmented train split."""
    prev_aug = dataset.augmentor
    dataset.augmentor = None
    try:
        aux_list = [dataset[i][1].numpy() for i in tqdm(range(len(dataset)), desc="Computing train aux stats")]
    finally:
        dataset.augmentor = prev_aug
    arr = np.stack(aux_list, axis=0).astype(np.float32)
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    std[std < 1e-6] = 1.0
    return mean, std


@torch.inference_mode()
def evaluate_split(
    model: HFWeightedAttentiveModel,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
):
    model.eval()
    total_loss = 0.0
    n_batches = 0
    all_preds: List[int] = []
    all_targets: List[int] = []
    all_langs: List[str] = []
    all_emos: List[str] = []

    for wavs, wav_lens, aux, labels, langs, emos in loader:
        wavs = wavs.to(device, non_blocking=True)
        wav_lens = wav_lens.to(device, non_blocking=True)
        aux = aux.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(wavs, wav_lens, aux, augmentor=None)
            loss = criterion(logits, labels)

        total_loss += float(loss.item())
        n_batches += 1
        all_preds.extend(logits.argmax(dim=-1).cpu().tolist())
        all_targets.extend(labels.cpu().tolist())
        all_langs.extend(langs)
        all_emos.extend(emos)

    avg_loss = total_loss / max(n_batches, 1)
    acc = float(accuracy_score(all_targets, all_preds))
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
    return avg_loss, acc, macro_f1, all_preds, all_targets, all_langs, all_emos


def summarize_subset(targets: List[int], preds: List[int], labels: List[str]) -> Dict[str, object]:
    if not targets:
        return {"count": 0}
    idx_labels = list(range(len(labels)))
    return {
        "count": len(targets),
        "accuracy": round(float(accuracy_score(targets, preds)), 4),
        "macro_f1": round(float(f1_score(targets, preds, average="macro", zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(targets, preds, labels=idx_labels).tolist(),
        "classification_report": classification_report(
            targets, preds, labels=idx_labels, target_names=labels, output_dict=True, zero_division=0
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["emotion", "stress"], required=True)
    parser.add_argument("--manifest_dir", default="data/manifests_emotion_bilingual")
    parser.add_argument("--output_dir", default=None)
    parser.add_argument(
        "--wav2vec2_hub",
        default="facebook/wav2vec2-large-xlsr-53",
        help="Backbone: facebook/wav2vec2-large-xlsr-53, microsoft/wavlm-base-plus, or nguyenvulebinh/wav2vec2-base-vietnamese-250h",
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=1986)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--max_seconds", type=float, default=7.0)
    parser.add_argument("--lr_encoder", type=float, default=1.5e-5)
    parser.add_argument("--lr_head", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=2e-2)
    parser.add_argument("--dropout", type=float, default=0.40)
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--no_aug", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--max_items", type=int, default=None)
    parser.add_argument("--offline_dummy_config", action="store_true", help="Internal smoke-test flag using tiny random encoder")
    args = parser.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = (device.type == "cuda") and (not args.no_amp)

    default_out = (
        "results/emotion_bilingual_pa1_gpu/1986"
        if args.task == "emotion"
        else "results/stress_bilingual_pa1_gpu/1986"
    )
    out_dir = Path(args.output_dir or default_out)
    out_dir.mkdir(parents=True, exist_ok=True)

    labels_list = EMOTION_LABELS if args.task == "emotion" else STRESS_LABELS
    ckpt_filename = "emotion_classifier.pt" if args.task == "emotion" else "stress_classifier.pt"
    model_name = (
        "bilingual_emotion_pa1_gpu" if args.task == "emotion" else "bilingual_stress_pa1_gpu"
    )

    manifest_dir = Path(args.manifest_dir)
    train_m = load_manifest(str(manifest_dir / "train.json"))
    valid_m = load_manifest(str(manifest_dir / "valid.json"))
    test_m = load_manifest(str(manifest_dir / "test.json"))
    verify_speaker_disjoint(train_m, valid_m, test_m)

    augmentor = None if args.no_aug else AudioAugmentor()
    train_ds = PA1BilingualDataset(
        train_m,
        task=args.task,
        max_seconds=args.max_seconds,
        augmentor=augmentor,
        max_items=args.max_items,
    )
    aux_mean, aux_std = fit_aux_stats(train_ds)
    train_ds.aux_mean = aux_mean
    train_ds.aux_std = aux_std

    valid_ds = PA1BilingualDataset(
        valid_m,
        task=args.task,
        max_seconds=args.max_seconds,
        aux_mean=aux_mean,
        aux_std=aux_std,
        augmentor=None,
        max_items=args.max_items,
    )
    test_ds = PA1BilingualDataset(
        test_m,
        task=args.task,
        max_seconds=args.max_seconds,
        aux_mean=aux_mean,
        aux_std=aux_std,
        augmentor=None,
        max_items=args.max_items,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_pa1_batch,
        pin_memory=(device.type == "cuda"),
    )
    valid_loader = DataLoader(
        valid_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_pa1_batch,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_pa1_batch,
        pin_memory=(device.type == "cuda"),
    )

    use_grad_ckpt = args.gradient_checkpointing or ("large" in args.wav2vec2_hub.lower())
    print(
        f"[PA1-{args.task.upper()}] Building HFWeightedAttentiveModel({args.wav2vec2_hub}) on {device} "
        f"(amp={use_amp}, grad_ckpt={use_grad_ckpt}, aug={augmentor is not None})..."
    )

    if args.offline_dummy_config:
        tiny_cfg = {
            "model_type": "wav2vec2",
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "intermediate_size": 64,
            "conv_dim": [16, 16, 16, 16, 16, 16, 16],
        }
        model = HFWeightedAttentiveModel(
            hub_name=args.wav2vec2_hub,
            num_classes=len(labels_list),
            aux_dim=7,
            dropout=args.dropout,
            freeze_feature_extractor=True,
            gradient_checkpointing=False,
            from_pretrained=False,
            encoder_config=tiny_cfg,
        ).to(device)
    else:
        model = HFWeightedAttentiveModel(
            hub_name=args.wav2vec2_hub,
            num_classes=len(labels_list),
            aux_dim=7,
            dropout=args.dropout,
            freeze_feature_extractor=True,
            gradient_checkpointing=use_grad_ckpt,
            cache_dir=str(out_dir / "hf_cache"),
            from_pretrained=True,
        ).to(device)

    print(
        f"[PA1-{args.task.upper()}] hidden={model.hidden_size}, layers={model.num_hidden_layers}, "
        f"head_input={model.input_dim}, classes={labels_list}"
    )

    # Class-weighted CrossEntropyLoss with label smoothing
    train_targets = [it["label"] for it in train_ds.items]
    counts = np.bincount(train_targets, minlength=len(labels_list)).astype(np.float32)
    class_weights = counts.sum() / (len(labels_list) * np.maximum(counts, 1.0))
    print(f"[PA1-{args.task.upper()}] Train counts {labels_list}: {counts.astype(int).tolist()}")
    print(f"[PA1-{args.task.upper()}] Class weights: {np.round(class_weights, 3).tolist()}")

    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device),
        label_smoothing=0.05,
    )

    encoder_params = [p for p in model.encoder.parameters() if p.requires_grad]
    head_params = (
        list(model.layer_sum.parameters())
        + list(model.pool.parameters())
        + list(model.head.parameters())
    )
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_params, "lr": args.lr_encoder},
            {"params": head_params, "lr": args.lr_head},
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
    best_state = None
    bad_epochs = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_batches = 0

        pbar = tqdm(train_loader, desc=f"[{args.task.upper()}] Epoch {epoch:02d}/{args.epochs}")
        for step_idx, (wavs, wav_lens, aux, labels, _, _) in enumerate(pbar, start=1):
            wavs = wavs.to(device, non_blocking=True)
            wav_lens = wav_lens.to(device, non_blocking=True)
            aux = aux.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(wavs, wav_lens, aux, augmentor=augmentor)
                loss = criterion(logits, labels) / float(args.grad_accum)

            scaler.scale(loss).backward()
            running_loss += float(loss.item()) * float(args.grad_accum)
            n_batches += 1

            if step_idx % args.grad_accum == 0 or step_idx == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            pbar.set_postfix(
                loss=f"{running_loss/n_batches:.4f}",
                lr_enc=f"{optimizer.param_groups[0]['lr']:.1e}",
            )

        train_loss = running_loss / max(n_batches, 1)
        val_loss, val_acc, val_f1, _, _, _, _ = evaluate_split(
            model, valid_loader, criterion, device, use_amp
        )
        log_line = (
            f"epoch: {epoch:02d}/{args.epochs} | train_loss: {train_loss:.4f} "
            f"| valid_loss: {val_loss:.4f} | valid_acc: {val_acc*100:.2f}% | valid_macro_f1: {val_f1*100:.2f}%"
        )
        print(log_line)
        history.append(log_line)

        if val_f1 > best_val_f1 + 1e-4:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"[EarlyStop] No valid Macro F1 improvement for {args.patience} epochs. Stopping.")
                break

    with (out_dir / "train_log.txt").open("w", encoding="utf-8") as f:
        f.write("\n".join(history) + "\n")

    assert best_state is not None
    model.load_state_dict(best_state)

    test_loss, test_acc, test_f1, test_preds, test_targets, test_langs, test_emos = evaluate_split(
        model, test_loader, criterion, device, use_amp
    )

    vi_idx = [i for i, l in enumerate(test_langs) if l == "vi"]
    en_idx = [i for i, l in enumerate(test_langs) if l == "en"]
    overall_summary = summarize_subset(test_targets, test_preds, labels_list)
    vi_summary = summarize_subset([test_targets[i] for i in vi_idx], [test_preds[i] for i in vi_idx], labels_list)
    en_summary = summarize_subset([test_targets[i] for i in en_idx], [test_preds[i] for i in en_idx], labels_list)

    # Save learned layer weights for interpretability
    learned_layer_weights = torch.softmax(model.layer_sum.layer_weights.detach().cpu(), dim=0).tolist()

    # Save self-contained checkpoint (embeds encoder_config for 100% offline local inference)
    ckpt_path = out_dir / ckpt_filename
    tmp_ckpt = out_dir / f".{ckpt_filename}.tmp"
    torch.save(
        {
            "arch": "hf_weighted_attentive",
            "task": args.task,
            "model_name": model_name,
            "wav2vec2_hub": args.wav2vec2_hub,
            "encoder_config": model.encoder.config.to_dict(),
            "labels": labels_list,
            "aux_dim": 7,
            "dropout": float(args.dropout),
            "norm_mode": "aux_only",
            "aux_mean": aux_mean,
            "aux_std": aux_std,
            "model_state_dict": best_state,
            "best_epoch": best_epoch,
            "valid_macro_f1": round(best_val_f1, 4),
            "test_accuracy": round(test_acc, 4),
            "test_macro_f1": round(test_f1, 4),
        },
        tmp_ckpt,
    )
    os.replace(tmp_ckpt, ckpt_path)

    metrics = {
        "arch": "hf_weighted_attentive",
        "task": args.task,
        "model_name": model_name,
        "wav2vec2_hub": args.wav2vec2_hub,
        "labels": labels_list,
        "best_epoch": best_epoch,
        "valid_macro_f1": round(best_val_f1, 4),
        "test_loss": round(test_loss, 4),
        "test_accuracy": round(test_acc, 4),
        "test_macro_f1": round(test_f1, 4),
        "overall": overall_summary,
        "vietnamese_visec": vi_summary,
        "english_ravdess": en_summary,
        "learned_layer_weights": [round(w, 4) for w in learned_layer_weights],
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    metrics_path = out_dir / "test_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 72)
    print(f"📊 KẾT QUẢ PA1 [{args.task.upper()}] ({args.wav2vec2_hub})")
    print("=" * 72)
    print(f"   - Best Epoch:         {best_epoch} (Valid Macro F1: {best_val_f1*100:.2f}%)")
    print(f"   - Overall Test Acc:   {test_acc*100:.2f}% | Macro F1: {test_f1*100:.2f}%")
    if vi_summary.get("count"):
        print(f"   - ViSEC Tiếng Việt:   Acc={vi_summary['accuracy']*100:.2f}% | Macro F1={vi_summary['macro_f1']*100:.2f}% (n={vi_summary['count']})")
    if en_summary.get("count"):
        print(f"   - RAVDESS Tiếng Anh:  Acc={en_summary['accuracy']*100:.2f}% | Macro F1={en_summary['macro_f1']*100:.2f}% (n={en_summary['count']})")
    print(f"   - Confusion Matrix ({labels_list}): {overall_summary['confusion_matrix']}")
    print(
        classification_report(
            test_targets,
            test_preds,
            labels=list(range(len(labels_list))),
            target_names=labels_list,
            zero_division=0,
        )
    )
    print(f"Saved checkpoint: {ckpt_path}")
    print(f"Saved metrics:    {metrics_path}")


if __name__ == "__main__":
    main()
