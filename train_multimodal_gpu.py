"""2-Stage GPU Fine-tuning for Multimodal Speech Emotion (4-class) & Stress (2-class).

Architecture:
  - Audio Tower: Whisper-Small (or Whisper-Medium) Encoder + WeightedLayerSum + Masked
    AttentiveStatisticsPooling over true non-padded speech span.
  - Text Tower:  XLM-RoBERTa-Base over Whisper ASR transcript (VI + EN).
  - Aux Tower:   7D normalized [5D Praat glottal physics + 2D log-RMS energy].
  - Fusion:      GatedMultimodalFusion trained with Text Modality Dropout (p=0.25).
  - Multi-Task:  Joint 4-class Emotion + 2-class Stress with probability Consistency Loss.

Training schedule (designed for Google Colab T4 16 GB VRAM):
  - Stage 1 (warmup_epochs=2): Freeze Whisper & XLM-R encoders, train fusion & heads only.
  - Stage 2 (remaining epochs): Unfreeze top 6 Whisper encoder layers (lr=1.5e-5) and
    top 4 XLM-RoBERTa layers (lr=2e-5) with AMP fp16, AudioAugmentor & SpecAugment.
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
from transformers import AutoTokenizer, WhisperFeatureExtractor

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audio_backbone import AudioAugmentor, compute_energy_features
from src.multimodal_model import (
    EMOTION_LABELS,
    STRESS_LABELS,
    WHISPER_CHUNK_SAMPLES,
    MultimodalEmotionStressNet,
)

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
    tr = {v["speaker_id"] for v in train_m.values()}
    va = {v["speaker_id"] for v in valid_m.values()}
    te = {v["speaker_id"] for v in test_m.values()}
    assert tr.isdisjoint(va), "Speaker leakage between train and valid!"
    assert tr.isdisjoint(te), "Speaker leakage between train and test!"
    assert va.isdisjoint(te), "Speaker leakage between valid and test!"
    print(f"[ZeroLeakage] Verified speaker-disjoint splits: {len(tr)} train / {len(va)} valid / {len(te)} test speakers.")


class MultimodalSpeechDataset(Dataset):
    """Dataset returning raw mono waveform (for Whisper mel), transcript text, 7D aux, and dual labels."""

    def __init__(
        self,
        manifest: Dict[str, dict],
        sample_rate: int = 16000,
        max_seconds: float = 12.0,
        aux_mean: Optional[np.ndarray] = None,
        aux_std: Optional[np.ndarray] = None,
        augmentor: Optional[AudioAugmentor] = None,
        max_items: Optional[int] = None,
    ):
        self.sample_rate = int(sample_rate)
        self.max_samples = min(int(max_seconds * sample_rate), WHISPER_CHUNK_SAMPLES)
        self.aux_mean = aux_mean
        self.aux_std = aux_std
        self.augmentor = augmentor

        emo_to_idx = {lab: i for i, lab in enumerate(EMOTION_LABELS)}
        stress_to_idx = {lab: i for i, lab in enumerate(STRESS_LABELS)}

        self.items: List[dict] = []
        for utt_id, entry in manifest.items():
            short_emo = RAW_TO_SHORT_EMO.get(str(entry.get("emotion_label", "")).lower())
            if short_emo not in emo_to_idx:
                continue
            st = entry.get("stress_label")
            if st not in stress_to_idx:
                st = "stress" if short_emo in ("ang", "sad") else "normal"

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
                    "transcript": str(entry.get("transcript", "")).strip(),
                    "emo_label": emo_to_idx[short_emo],
                    "stress_label": stress_to_idx[st],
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

        rel_len = max(0.01, min(1.0, float(sig.numel()) / float(WHISPER_CHUNK_SAMPLES)))
        return (
            sig.numpy(),
            rel_len,
            item["transcript"],
            torch.from_numpy(aux),
            item["emo_label"],
            item["stress_label"],
            item["language"],
        )


def make_collate_fn(feature_extractor: WhisperFeatureExtractor, tokenizer, max_text_len: int = 96):
    def _collate(batch):
        wav_arrays, rel_lens, texts, auxs, emo_labs, stress_labs, langs = zip(*batch)

        mel = feature_extractor(
            list(wav_arrays),
            sampling_rate=16000,
            return_tensors="pt",
        ).input_features

        has_text = torch.tensor(
            [[1.0 if (t and len(t.strip()) > 0) else 0.0] for t in texts],
            dtype=torch.float32,
        )
        safe_texts = [t if (t and len(t.strip()) > 0) else " " for t in texts]

        if tokenizer is not None:
            tok = tokenizer(
                safe_texts,
                padding=True,
                truncation=True,
                max_length=max_text_len,
                return_tensors="pt",
            )
            input_ids = tok["input_ids"]
            attention_mask = tok["attention_mask"]
        else:
            # Offline dummy tokenizer fallback for unit smoke tests
            input_ids = torch.ones((len(safe_texts), 8), dtype=torch.long)
            attention_mask = torch.ones((len(safe_texts), 8), dtype=torch.long)

        return (
            mel,
            torch.tensor(rel_lens, dtype=torch.float32),
            input_ids,
            attention_mask,
            has_text,
            torch.stack(auxs, dim=0),
            torch.tensor(emo_labs, dtype=torch.long),
            torch.tensor(stress_labs, dtype=torch.long),
            list(langs),
        )

    return _collate


def fit_aux_stats(dataset: MultimodalSpeechDataset) -> Tuple[np.ndarray, np.ndarray]:
    prev_aug = dataset.augmentor
    dataset.augmentor = None
    try:
        auxs = [dataset[i][3].numpy() for i in tqdm(range(len(dataset)), desc="Computing train aux stats")]
    finally:
        dataset.augmentor = prev_aug
    arr = np.stack(auxs, axis=0).astype(np.float32)
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    std[std < 1e-6] = 1.0
    return mean, std


def set_encoder_trainable_layers(
    net: MultimodalEmotionStressNet,
    unfreeze_audio_top: int,
    unfreeze_text_top: int,
):
    """Freeze lower layers and selectively unfreeze top Transformer blocks for stable fine-tuning."""
    # 1. Whisper Audio Encoder
    for p in net.audio_encoder.parameters():
        p.requires_grad = False
    if unfreeze_audio_top > 0:
        layers = getattr(net.audio_encoder, "layers", [])
        for layer in layers[-unfreeze_audio_top:]:
            for p in layer.parameters():
                p.requires_grad = True
        if hasattr(net.audio_encoder, "layer_norm"):
            for p in net.audio_encoder.layer_norm.parameters():
                p.requires_grad = True

    # 2. XLM-RoBERTa Text Encoder
    for p in net.text_encoder.parameters():
        p.requires_grad = False
    if unfreeze_text_top > 0:
        enc = getattr(net.text_encoder, "encoder", None)
        t_layers = getattr(enc, "layer", []) if enc is not None else []
        for layer in t_layers[-unfreeze_text_top:]:
            for p in layer.parameters():
                p.requires_grad = True


def compute_multitask_loss(
    emo_logits: torch.Tensor,
    stress_logits: torch.Tensor,
    emo_targets: torch.Tensor,
    stress_targets: torch.Tensor,
    emo_criterion: nn.Module,
    stress_criterion: nn.Module,
) -> torch.Tensor:
    loss_emo = emo_criterion(emo_logits, emo_targets)
    loss_stress = stress_criterion(stress_logits, stress_targets)

    # Consistency loss: P(stress) should align with P(ang) + P(sad)
    emo_probs = torch.softmax(emo_logits.float(), dim=-1)
    stress_probs = torch.softmax(stress_logits.float(), dim=-1)
    # EMOTION_LABELS = ["neu", "ang", "hap", "sad"] -> ang=1, sad=3; STRESS_LABELS = ["normal", "stress"] -> stress=1
    implied_stress = (emo_probs[:, 1] + emo_probs[:, 3]).clamp(0.0, 1.0)
    loss_cons = nn.functional.mse_loss(stress_probs[:, 1], implied_stress)
    return loss_emo + 0.8 * loss_stress + 0.2 * loss_cons


@torch.inference_mode()
def evaluate_split(
    net: MultimodalEmotionStressNet,
    loader: DataLoader,
    emo_criterion: nn.Module,
    stress_criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
):
    net.eval()
    total_loss = 0.0
    n_batches = 0
    emo_preds, emo_targets = [], []
    stress_preds, stress_targets = [], []
    all_langs = []

    for mel, rel_lens, input_ids, attn_mask, has_text, aux, y_emo, y_stress, langs in loader:
        mel = mel.to(device, non_blocking=True)
        rel_lens = rel_lens.to(device, non_blocking=True)
        input_ids = input_ids.to(device, non_blocking=True)
        attn_mask = attn_mask.to(device, non_blocking=True)
        has_text = has_text.to(device, non_blocking=True)
        aux = aux.to(device, non_blocking=True)
        y_emo = y_emo.to(device, non_blocking=True)
        y_stress = y_stress.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            emo_logits, stress_logits = net(
                mel, rel_lens, input_ids, attn_mask, has_text, aux,
                augmentor=None, text_dropout_prob=0.0,
            )
            loss = compute_multitask_loss(
                emo_logits, stress_logits, y_emo, y_stress, emo_criterion, stress_criterion
            )

        total_loss += float(loss.item())
        n_batches += 1
        emo_preds.extend(emo_logits.argmax(dim=-1).cpu().tolist())
        emo_targets.extend(y_emo.cpu().tolist())
        stress_preds.extend(stress_logits.argmax(dim=-1).cpu().tolist())
        stress_targets.extend(y_stress.cpu().tolist())
        all_langs.extend(langs)

    return {
        "loss": total_loss / max(n_batches, 1),
        "emo_acc": float(accuracy_score(emo_targets, emo_preds)),
        "emo_f1": float(f1_score(emo_targets, emo_preds, average="macro", zero_division=0)),
        "stress_acc": float(accuracy_score(stress_targets, stress_preds)),
        "stress_f1": float(f1_score(stress_targets, stress_preds, average="macro", zero_division=0)),
        "emo_preds": emo_preds,
        "emo_targets": emo_targets,
        "stress_preds": stress_preds,
        "stress_targets": stress_targets,
        "langs": all_langs,
    }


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
    parser.add_argument("--manifest_dir", default="data/manifests_multimodal_bilingual")
    parser.add_argument("--output_dir", default="results/multimodal_bilingual_gpu/1986")
    parser.add_argument("--whisper_hub", default="openai/whisper-small")
    parser.add_argument("--text_hub", default="FacebookAI/xlm-roberta-base")
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=1986)
    parser.add_argument("--warmup_epochs", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--unfreeze_audio_top", type=int, default=6)
    parser.add_argument("--unfreeze_text_top", type=int, default=4)
    parser.add_argument("--lr_audio", type=float, default=1.5e-5)
    parser.add_argument("--lr_text", type=float, default=2.0e-5)
    parser.add_argument("--lr_head", type=float, default=5.0e-4)
    parser.add_argument("--weight_decay", type=float, default=2e-2)
    parser.add_argument("--dropout", type=float, default=0.35)
    parser.add_argument("--text_dropout", type=float, default=0.25)
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--no_aug", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--max_items", type=int, default=None)
    parser.add_argument("--offline_dummy_config", action="store_true")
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

    augmentor = None if args.no_aug else AudioAugmentor()
    train_ds = MultimodalSpeechDataset(train_m, augmentor=augmentor, max_items=args.max_items)
    aux_mean, aux_std = fit_aux_stats(train_ds)
    train_ds.aux_mean = aux_mean
    train_ds.aux_std = aux_std

    valid_ds = MultimodalSpeechDataset(
        valid_m, aux_mean=aux_mean, aux_std=aux_std, augmentor=None, max_items=args.max_items
    )
    test_ds = MultimodalSpeechDataset(
        test_m, aux_mean=aux_mean, aux_std=aux_std, augmentor=None, max_items=args.max_items
    )

    if args.offline_dummy_config:
        feature_extractor = WhisperFeatureExtractor(feature_size=80, sampling_rate=16000, chunk_length=30)
        tokenizer = None
        w_tiny = {
            "d_model": 32,
            "encoder_layers": 2,
            "encoder_attention_heads": 2,
            "encoder_ffn_dim": 64,
            "decoder_layers": 2,
            "decoder_attention_heads": 2,
            "decoder_ffn_dim": 64,
            "num_mel_bins": 80,
        }
        t_tiny = {
            "model_type": "xlm-roberta",
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "intermediate_size": 64,
            "vocab_size": 256,
        }
        net = MultimodalEmotionStressNet(
            whisper_hub=args.whisper_hub,
            text_hub=args.text_hub,
            aux_dim=7,
            proj_dim=64,
            dropout=args.dropout,
            from_pretrained=False,
            whisper_encoder_config=w_tiny,
            text_config=t_tiny,
            gradient_checkpointing=False,
        ).to(device)
    else:
        cache_dir = str(out_dir / "hf_cache")
        os.makedirs(cache_dir, exist_ok=True)
        feature_extractor = WhisperFeatureExtractor.from_pretrained(args.whisper_hub, cache_dir=cache_dir)
        tokenizer = AutoTokenizer.from_pretrained(args.text_hub, cache_dir=cache_dir)
        use_gc = args.gradient_checkpointing or ("medium" in args.whisper_hub.lower()) or ("large" in args.whisper_hub.lower())
        print(
            f"[MultimodalGPU] Building ({args.whisper_hub} + {args.text_hub}) on {device} "
            f"(amp={use_amp}, grad_ckpt={use_gc}, text_drop={args.text_dropout})..."
        )
        net = MultimodalEmotionStressNet(
            whisper_hub=args.whisper_hub,
            text_hub=args.text_hub,
            aux_dim=7,
            proj_dim=256,
            dropout=args.dropout,
            from_pretrained=True,
            gradient_checkpointing=use_gc,
            cache_dir=cache_dir,
        ).to(device)

    collate_fn = make_collate_fn(feature_extractor, tokenizer)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=(device.type == "cuda"),
    )
    valid_loader = DataLoader(
        valid_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=(device.type == "cuda"),
    )

    # Balanced class weights for both Emotion (4) and Stress (2)
    emo_counts = np.bincount([it["emo_label"] for it in train_ds.items], minlength=len(EMOTION_LABELS)).astype(np.float32)
    emo_weights = emo_counts.sum() / (len(EMOTION_LABELS) * np.maximum(emo_counts, 1.0))
    stress_counts = np.bincount([it["stress_label"] for it in train_ds.items], minlength=len(STRESS_LABELS)).astype(np.float32)
    stress_weights = stress_counts.sum() / (len(STRESS_LABELS) * np.maximum(stress_counts, 1.0))
    print(f"[MultimodalGPU] Emotion counts {EMOTION_LABELS}: {emo_counts.astype(int).tolist()} -> w={np.round(emo_weights, 3).tolist()}")
    print(f"[MultimodalGPU] Stress  counts {STRESS_LABELS}: {stress_counts.astype(int).tolist()} -> w={np.round(stress_weights, 3).tolist()}")

    emo_criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(emo_weights, dtype=torch.float32, device=device),
        label_smoothing=0.05,
    )
    stress_criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(stress_weights, dtype=torch.float32, device=device),
        label_smoothing=0.05,
    )

    def _build_optimizer_and_scheduler(stage_epochs: int, unfreeze_a: int, unfreeze_t: int):
        set_encoder_trainable_layers(net, unfreeze_audio_top=unfreeze_a, unfreeze_text_top=unfreeze_t)
        head_params = (
            list(net.audio_layer_sum.parameters())
            + list(net.audio_pool.parameters())
            + list(net.fusion.parameters())
            + list(net.emotion_head.parameters())
            + list(net.stress_head.parameters())
        )
        groups = [{"params": head_params, "lr": args.lr_head}]
        a_params = [p for p in net.audio_encoder.parameters() if p.requires_grad]
        t_params = [p for p in net.text_encoder.parameters() if p.requires_grad]
        if a_params:
            groups.append({"params": a_params, "lr": args.lr_audio})
        if t_params:
            groups.append({"params": t_params, "lr": args.lr_text})

        opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
        total_steps = max(1, math.ceil(len(train_loader) / max(args.grad_accum, 1)) * max(1, stage_epochs))
        warm_steps = max(1, int(0.10 * total_steps))

        def lr_fn(step: int) -> float:
            if step < warm_steps:
                return float(step + 1) / float(warm_steps)
            prog = float(step - warm_steps) / float(max(1, total_steps - warm_steps))
            return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_fn)
        return opt, sched

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best_combined = -1.0
    best_epoch = 0
    best_state = None
    bad_epochs = 0
    history = []

    warmup_ep = min(args.warmup_epochs, args.epochs)
    finetune_ep = max(0, args.epochs - warmup_ep)

    # Start Stage 1 (frozen encoders, train fusion + heads)
    optimizer, scheduler = _build_optimizer_and_scheduler(
        stage_epochs=max(1, warmup_ep), unfreeze_a=0, unfreeze_t=0
    )

    for epoch in range(1, args.epochs + 1):
        if epoch == warmup_ep + 1 and finetune_ep > 0:
            print(
                f"\n[Stage 2] Unfreezing top {args.unfreeze_audio_top} Whisper encoder layers "
                f"and top {args.unfreeze_text_top} XLM-RoBERTa layers..."
            )
            optimizer, scheduler = _build_optimizer_and_scheduler(
                stage_epochs=finetune_ep,
                unfreeze_a=args.unfreeze_audio_top,
                unfreeze_t=args.unfreeze_text_top,
            )
            bad_epochs = 0

        net.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_batches = 0
        stage_tag = "S1-Warmup" if epoch <= warmup_ep else "S2-FineTune"

        pbar = tqdm(train_loader, desc=f"[{stage_tag}] Epoch {epoch:02d}/{args.epochs}")
        for step_idx, (mel, rel_lens, input_ids, attn_mask, has_text, aux, y_emo, y_stress, _) in enumerate(pbar, start=1):
            mel = mel.to(device, non_blocking=True)
            rel_lens = rel_lens.to(device, non_blocking=True)
            input_ids = input_ids.to(device, non_blocking=True)
            attn_mask = attn_mask.to(device, non_blocking=True)
            has_text = has_text.to(device, non_blocking=True)
            aux = aux.to(device, non_blocking=True)
            y_emo = y_emo.to(device, non_blocking=True)
            y_stress = y_stress.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                emo_logits, stress_logits = net(
                    mel, rel_lens, input_ids, attn_mask, has_text, aux,
                    augmentor=augmentor,
                    text_dropout_prob=args.text_dropout,
                )
                loss = compute_multitask_loss(
                    emo_logits, stress_logits, y_emo, y_stress, emo_criterion, stress_criterion
                ) / float(args.grad_accum)

            scaler.scale(loss).backward()
            running_loss += float(loss.item()) * float(args.grad_accum)
            n_batches += 1

            if step_idx % args.grad_accum == 0 or step_idx == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in net.parameters() if p.requires_grad], max_norm=1.0
                )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            pbar.set_postfix(loss=f"{running_loss/n_batches:.4f}")

        train_loss = running_loss / max(n_batches, 1)
        val = evaluate_split(net, valid_loader, emo_criterion, stress_criterion, device, use_amp)
        combined_f1 = 0.60 * val["emo_f1"] + 0.40 * val["stress_f1"]

        log_line = (
            f"epoch: {epoch:02d}/{args.epochs} [{stage_tag}] | train_loss: {train_loss:.4f} | "
            f"val_loss: {val['loss']:.4f} | val_emo_acc: {val['emo_acc']*100:.2f}% "
            f"(F1: {val['emo_f1']*100:.2f}%) | val_stress_acc: {val['stress_acc']*100:.2f}% "
            f"(F1: {val['stress_f1']*100:.2f}%)"
        )
        print(log_line)
        history.append(log_line)

        if combined_f1 > best_combined + 1e-4:
            best_combined = combined_f1
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            bad_epochs = 0
        elif epoch > warmup_ep:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"[EarlyStop] No combined Valid F1 improvement for {args.patience} epochs.")
                break

    with (out_dir / "train_log.txt").open("w", encoding="utf-8") as f:
        f.write("\n".join(history) + "\n")

    assert best_state is not None
    net.load_state_dict(best_state)
    test = evaluate_split(net, test_loader, emo_criterion, stress_criterion, device, use_amp)

    vi_idx = [i for i, l in enumerate(test["langs"]) if l == "vi"]
    en_idx = [i for i, l in enumerate(test["langs"]) if l == "en"]

    emo_overall = summarize_subset(test["emo_targets"], test["emo_preds"], EMOTION_LABELS)
    emo_vi = summarize_subset([test["emo_targets"][i] for i in vi_idx], [test["emo_preds"][i] for i in vi_idx], EMOTION_LABELS)
    emo_en = summarize_subset([test["emo_targets"][i] for i in en_idx], [test["emo_preds"][i] for i in en_idx], EMOTION_LABELS)

    stress_overall = summarize_subset(test["stress_targets"], test["stress_preds"], STRESS_LABELS)
    stress_vi = summarize_subset([test["stress_targets"][i] for i in vi_idx], [test["stress_preds"][i] for i in vi_idx], STRESS_LABELS)
    stress_en = summarize_subset([test["stress_targets"][i] for i in en_idx], [test["stress_preds"][i] for i in en_idx], STRESS_LABELS)

    learned_weights = torch.softmax(net.audio_layer_sum.layer_weights.detach().cpu(), dim=0).tolist()

    # Save unified self-contained multimodal checkpoint
    ckpt_path = out_dir / "multimodal_classifier.pt"
    tmp_ckpt = out_dir / ".multimodal_classifier.pt.tmp"
    torch.save(
        {
            "arch": "multimodal_whisper_xlmr",
            "model_name": "multimodal_whisper_xlmr_gpu",
            "whisper_hub": args.whisper_hub,
            "text_hub": args.text_hub,
            "whisper_encoder_config": net.audio_encoder.config.to_dict(),
            "text_config": net.text_encoder.config.to_dict(),
            "emotion_labels": EMOTION_LABELS,
            "stress_labels": STRESS_LABELS,
            "aux_dim": 7,
            "proj_dim": net.proj_dim,
            "dropout": float(args.dropout),
            "aux_mean": aux_mean,
            "aux_std": aux_std,
            "model_state_dict": best_state,
            "best_epoch": best_epoch,
            "valid_combined_f1": round(best_combined, 4),
            "test_emotion_accuracy": round(test["emo_acc"], 4),
            "test_emotion_macro_f1": round(test["emo_f1"], 4),
            "test_stress_accuracy": round(test["stress_acc"], 4),
            "test_stress_macro_f1": round(test["stress_f1"], 4),
        },
        tmp_ckpt,
    )
    os.replace(tmp_ckpt, ckpt_path)

    metrics = {
        "model_name": "multimodal_whisper_xlmr_gpu",
        "whisper_hub": args.whisper_hub,
        "text_hub": args.text_hub,
        "best_epoch": best_epoch,
        "valid_combined_f1": round(best_combined, 4),
        "emotion": {
            "overall": emo_overall,
            "vietnamese_visec": emo_vi,
            "english_ravdess": emo_en,
        },
        "stress": {
            "overall": stress_overall,
            "vietnamese_visec": stress_vi,
            "english_ravdess": stress_en,
        },
        "learned_whisper_layer_weights": [round(w, 4) for w in learned_weights],
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    metrics_path = out_dir / "test_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 72)
    print(f"📊 KẾT QUẢ MULTIMODAL AUDIO + TEXT GPU ({args.whisper_hub} + {args.text_hub})")
    print("=" * 72)
    print(f"   - Best Epoch: {best_epoch} (Valid Combined F1: {best_combined*100:.2f}%)")
    print(f"   - [EMOTION 4 LỚP] Overall: Acc={test['emo_acc']*100:.2f}% | Macro F1={test['emo_f1']*100:.2f}%")
    if emo_vi.get("count"):
        print(f"     • ViSEC VI (n={emo_vi['count']}): Acc={emo_vi['accuracy']*100:.2f}% | Macro F1={emo_vi['macro_f1']*100:.2f}%")
    if emo_en.get("count"):
        print(f"     • RAVDESS  (n={emo_en['count']}): Acc={emo_en['accuracy']*100:.2f}% | Macro F1={emo_en['macro_f1']*100:.2f}%")
    print(f"   - [STRESS  2 LỚP] Overall: Acc={test['stress_acc']*100:.2f}% | Macro F1={test['stress_f1']*100:.2f}%")
    if stress_vi.get("count"):
        print(f"     • ViSEC VI (n={stress_vi['count']}): Acc={stress_vi['accuracy']*100:.2f}% | Macro F1={stress_vi['macro_f1']*100:.2f}%")
    if stress_en.get("count"):
        print(f"     • RAVDESS  (n={stress_en['count']}): Acc={stress_en['accuracy']*100:.2f}% | Macro F1={stress_en['macro_f1']*100:.2f}%")
    print(f"Saved checkpoint: {ckpt_path}")
    print(f"Saved metrics:    {metrics_path}")


if __name__ == "__main__":
    main()
