"""Stage 2 Anti-Overfitting GPU Trainer for Multimodal Speech Emotion (4-class) & Stress (2-class).

Key Stage-2 upgrades solving speaker overfitting and ViSEC neutral recall collapse:
  1. Tempered Class Weights (`weight_power=0.35` + `neu_boost=1.15`) + Focal Label-Smoothing Loss
     (`gamma=1.5`, `smoothing=0.10`) so easy anger utterances do not drown out hard neutral boundaries.
  2. Conservative Unfreezing (`top 4` Whisper, `top 3` XLM-R) with Layer-wise LR Decay (`llrd=0.80`).
  3. On-the-fly Vocal-Tract Speed Perturbation (0.92x..1.08x) + SpecAugment + Text Modality Dropout.
  4. Zero-overhead Post-Encoder R-Drop (symmetric KL across dual fusion dropout passes) + Manifold Mixup.
  5. `val_loss`-guarded checkpoint ranking + Top-K Stochastic Weight Averaging (SWA) + automatic
     Validation Temperature & Logit-Adjustment calibration embedded directly into `.pt` checkpoint.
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
import torch.nn.functional as F
import torchaudio
from scipy.optimize import minimize
from scipy.special import expit, logit, log_softmax, softmax
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, log_loss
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

SPEED_RATES = (14720, 15360, 16640, 17280)  # 0.92x, 0.96x, 1.04x, 1.08x of 16 kHz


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


class FocalLabelSmoothingLoss(nn.Module):
    """Focal + Label-Smoothed Cross-Entropy computed in fp32 for stable AMP training."""

    def __init__(
        self,
        weight: Optional[torch.Tensor] = None,
        gamma: float = 1.5,
        smoothing: float = 0.10,
    ):
        super().__init__()
        if weight is not None:
            self.register_buffer("weight", weight.float())
        else:
            self.weight = None
        self.gamma = float(gamma)
        self.smoothing = float(smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f = logits.float()
        num_classes = logits_f.size(-1)
        log_probs = F.log_softmax(logits_f, dim=-1)
        probs = torch.exp(log_probs)

        with torch.no_grad():
            smooth_targets = torch.full_like(log_probs, self.smoothing / float(num_classes))
            smooth_targets.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing + (self.smoothing / float(num_classes)))

        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1).clamp(min=1e-6, max=1.0)
        focal_factor = (1.0 - pt) ** self.gamma if self.gamma > 0.0 else torch.ones_like(pt)

        per_sample = -(smooth_targets * log_probs).sum(dim=-1) * focal_factor
        if self.weight is not None:
            sample_w = self.weight.gather(0, targets)
            per_sample = per_sample * sample_w
        return per_sample.mean()


def symmetric_kl_loss(logits_p: torch.Tensor, logits_q: torch.Tensor) -> torch.Tensor:
    """Symmetric KL divergence between two stochastic dropout passes (R-Drop)."""
    lp = F.log_softmax(logits_p.float(), dim=-1)
    lq = F.log_softmax(logits_q.float(), dim=-1)
    p = torch.exp(lp)
    q = torch.exp(lq)
    kl_pq = F.kl_div(lq, p, reduction="batchmean")
    kl_qp = F.kl_div(lp, q, reduction="batchmean")
    return 0.5 * (kl_pq + kl_qp)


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
        speed_perturb: bool = False,
        max_items: Optional[int] = None,
    ):
        self.sample_rate = int(sample_rate)
        self.max_samples = min(int(max_seconds * sample_rate), WHISPER_CHUNK_SAMPLES)
        self.aux_mean = aux_mean
        self.aux_std = aux_std
        self.augmentor = augmentor
        self.speed_perturb = bool(speed_perturb)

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

        # Mild speed perturbation during training prevents speaker vocal-tract memorization
        if self.augmentor is not None and self.speed_perturb and torch.rand(1).item() < 0.50:
            fake_sr = SPEED_RATES[int(torch.randint(0, len(SPEED_RATES), (1,)).item())]
            sig = torchaudio.functional.resample(sig, orig_freq=fake_sr, new_freq=self.sample_rate)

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
    prev_sp = dataset.speed_perturb
    dataset.augmentor = None
    dataset.speed_perturb = False
    try:
        auxs = [dataset[i][3].numpy() for i in tqdm(range(len(dataset)), desc="Computing train aux stats")]
    finally:
        dataset.augmentor = prev_aug
        dataset.speed_perturb = prev_sp
    arr = np.stack(auxs, axis=0).astype(np.float32)
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    std[std < 1e-6] = 1.0
    return mean, std


def build_llrd_param_groups(
    net: MultimodalEmotionStressNet,
    unfreeze_audio_top: int,
    unfreeze_text_top: int,
    lr_head: float,
    lr_audio: float,
    lr_text: float,
    llrd: float,
) -> List[dict]:
    """Freeze lower blocks and apply Layer-wise Learning Rate Decay (LLRD) to unfrozen upper blocks."""
    for p in net.audio_encoder.parameters():
        p.requires_grad = False
    for p in net.text_encoder.parameters():
        p.requires_grad = False

    head_params = (
        list(net.audio_layer_sum.parameters())
        + list(net.audio_pool.parameters())
        + list(net.fusion.parameters())
        + list(net.emotion_head.parameters())
        + list(net.stress_head.parameters())
    )
    groups: List[dict] = [{"params": head_params, "lr": lr_head}]

    if unfreeze_audio_top > 0:
        a_layers = list(getattr(net.audio_encoder, "layers", []))
        top_a = a_layers[-unfreeze_audio_top:]
        n_a = len(top_a)
        for idx, layer in enumerate(top_a):
            depth_from_top = (n_a - 1) - idx
            layer_lr = lr_audio * (llrd ** depth_from_top)
            for p in layer.parameters():
                p.requires_grad = True
            groups.append({"params": list(layer.parameters()), "lr": layer_lr})
        if hasattr(net.audio_encoder, "layer_norm"):
            for p in net.audio_encoder.layer_norm.parameters():
                p.requires_grad = True
            groups.append({"params": list(net.audio_encoder.layer_norm.parameters()), "lr": lr_audio})

    if unfreeze_text_top > 0:
        enc = getattr(net.text_encoder, "encoder", None)
        t_layers = list(getattr(enc, "layer", [])) if enc is not None else []
        top_t = t_layers[-unfreeze_text_top:]
        n_t = len(top_t)
        for idx, layer in enumerate(top_t):
            depth_from_top = (n_t - 1) - idx
            layer_lr = lr_text * (llrd ** depth_from_top)
            for p in layer.parameters():
                p.requires_grad = True
            groups.append({"params": list(layer.parameters()), "lr": layer_lr})

    return groups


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

    emo_probs = torch.softmax(emo_logits.float(), dim=-1)
    stress_probs = torch.softmax(stress_logits.float(), dim=-1)
    implied_stress = (emo_probs[:, 1] + emo_probs[:, 3]).clamp(0.0, 1.0)
    loss_cons = F.mse_loss(stress_probs[:, 1], implied_stress)
    return loss_emo + 0.8 * loss_stress + 0.2 * loss_cons


def forward_post_encoder_step(
    net: MultimodalEmotionStressNet,
    mel: torch.Tensor,
    rel_lens: torch.Tensor,
    input_ids: torch.Tensor,
    attn_mask: torch.Tensor,
    has_text: torch.Tensor,
    aux: torch.Tensor,
    y_emo: torch.Tensor,
    y_stress: torch.Tensor,
    emo_criterion: nn.Module,
    stress_criterion: nn.Module,
    augmentor: Optional[AudioAugmentor],
    text_dropout_prob: float,
    rdrop_weight: float,
    mixup_alpha: float,
) -> torch.Tensor:
    """Single encoder forward pass followed by R-Drop dual fusion passes and optional Manifold Mixup."""
    audio_vec = net.encode_audio(mel, rel_lens, augmentor=augmentor)
    text_vec = net.encode_text(input_ids, attn_mask)

    def _sample_has_text() -> torch.Tensor:
        if text_dropout_prob <= 0.0:
            return has_text
        keep = (torch.rand((has_text.shape[0], 1), device=has_text.device) >= text_dropout_prob).to(has_text.dtype)
        return has_text * keep

    shared_1 = net.fusion(audio_vec, text_vec, aux, _sample_has_text())
    emo_1, st_1 = net.emotion_head(shared_1), net.stress_head(shared_1)
    base_loss = compute_multitask_loss(emo_1, st_1, y_emo, y_stress, emo_criterion, stress_criterion)

    if rdrop_weight > 0.0:
        shared_2 = net.fusion(audio_vec, text_vec, aux, _sample_has_text())
        emo_2, st_2 = net.emotion_head(shared_2), net.stress_head(shared_2)
        loss_2 = compute_multitask_loss(emo_2, st_2, y_emo, y_stress, emo_criterion, stress_criterion)
        kl = symmetric_kl_loss(emo_1, emo_2) + 0.5 * symmetric_kl_loss(st_1, st_2)
        base_loss = 0.5 * (base_loss + loss_2) + rdrop_weight * kl

    if mixup_alpha > 0.0 and audio_vec.size(0) >= 2 and torch.rand(1).item() < 0.50:
        lam = float(np.random.beta(mixup_alpha, mixup_alpha))
        perm = torch.randperm(audio_vec.size(0), device=audio_vec.device)
        m_audio = lam * audio_vec + (1.0 - lam) * audio_vec[perm]
        m_text = lam * text_vec + (1.0 - lam) * text_vec[perm]
        m_aux = lam * aux + (1.0 - lam) * aux[perm]
        m_ht = torch.minimum(has_text, has_text[perm])
        m_shared = net.fusion(m_audio, m_text, m_aux, m_ht)
        m_emo, m_st = net.emotion_head(m_shared), net.stress_head(m_shared)
        mix_loss = lam * compute_multitask_loss(m_emo, m_st, y_emo, y_stress, emo_criterion, stress_criterion) + (
            1.0 - lam
        ) * compute_multitask_loss(m_emo, m_st, y_emo[perm], y_stress[perm], emo_criterion, stress_criterion)
        base_loss = 0.70 * base_loss + 0.30 * mix_loss

    return base_loss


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
    emo_logits_list, stress_logits_list = [], []
    emo_targets, stress_targets = [], []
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
        emo_logits_list.append(emo_logits.float().cpu().numpy())
        stress_logits_list.append(stress_logits.float().cpu().numpy())
        emo_targets.extend(y_emo.cpu().tolist())
        stress_targets.extend(y_stress.cpu().tolist())
        all_langs.extend(langs)

    emo_logits_arr = np.concatenate(emo_logits_list, axis=0)
    stress_logits_arr = np.concatenate(stress_logits_list, axis=0)
    emo_preds = emo_logits_arr.argmax(axis=-1).tolist()
    stress_preds = stress_logits_arr.argmax(axis=-1).tolist()

    return {
        "loss": total_loss / max(n_batches, 1),
        "emo_logits": emo_logits_arr,
        "stress_logits": stress_logits_arr,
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


def fit_posthoc_calibration(val_out: dict) -> dict:
    """Fit post-hoc Temperature Scaling + Logit Adjustment strictly on validation outputs."""
    emo_logits = val_out["emo_logits"]
    st_logits = val_out["stress_logits"]
    y_emo = np.asarray(val_out["emo_targets"], dtype=np.int64)
    y_st = np.asarray(val_out["stress_targets"], dtype=np.int64)

    if len(np.unique(y_emo)) < 2 or len(emo_logits) < 16:
        return {
            "temp_mm_emo": 1.0,
            "temp_mm_stress": 1.0,
            "emo_logit_bias": [0.0, 0.0, 0.0, 0.0],
            "stress_blend_weights": [1.0, 0.0],
            "stress_logit_delta": 0.0,
        }

    def _fit_t(logits, y, n_cls):
        def _nll(x):
            t = float(np.exp(x[0]))
            return float(log_loss(y, softmax(logits / t, axis=-1), labels=list(range(n_cls))))
        r = minimize(_nll, x0=[0.0], method="Nelder-Mead")
        return float(np.clip(np.exp(r.x[0]), 0.35, 5.0))

    t_emo = _fit_t(emo_logits, y_emo, 4)
    t_st = _fit_t(st_logits, y_st, 2)

    logp = log_softmax(emo_logits / t_emo, axis=-1)
    oh = np.eye(4, dtype=np.float32)[y_emo]

    def _emo_obj(b3):
        b = np.array([b3[0], b3[1], b3[2], -(b3[0] + b3[1] + b3[2])], dtype=np.float32)
        adj = softmax((logp + b[None, :]) * 4.0, axis=-1)
        acc = float((adj * oh).sum() / len(y_emo))
        rec = (adj * oh).sum(axis=0) / np.maximum(oh.sum(axis=0), 1.0)
        return -(0.55 * acc + 0.45 * float(rec.mean())) + 0.02 * float(np.sum(b ** 2))

    best_b3 = np.zeros(3, dtype=np.float32)
    best_emo_loss = _emo_obj(best_b3)
    for s0 in ([0.0, 0.0, 0.0], [0.35, -0.1, -0.15], [0.6, -0.15, -0.25], [-0.2, 0.1, 0.1]):
        r_try = minimize(_emo_obj, x0=s0, method="Nelder-Mead", options={"maxiter": 500})
        if r_try.fun < best_emo_loss:
            best_emo_loss = r_try.fun
            best_b3 = r_try.x
    cand_bias_emo = np.array([best_b3[0], best_b3[1], best_b3[2], -np.sum(best_b3)], dtype=np.float32)

    raw_emo_preds = logp.argmax(axis=-1)
    adj_emo_preds = (logp + cand_bias_emo[None, :]).argmax(axis=-1)
    raw_emo_sc = 0.55 * accuracy_score(y_emo, raw_emo_preds) + 0.45 * f1_score(y_emo, raw_emo_preds, average="macro", zero_division=0)
    adj_emo_sc = 0.55 * accuracy_score(y_emo, adj_emo_preds) + 0.45 * f1_score(y_emo, adj_emo_preds, average="macro", zero_division=0)
    bias_emo = cand_bias_emo if adj_emo_sc > raw_emo_sc + 1e-4 else np.zeros(4, dtype=np.float32)

    p_emo_adj = softmax(logp + bias_emo[None, :], axis=-1)
    p_st_head = np.clip(softmax(st_logits / t_st, axis=-1)[:, 1], 1e-5, 1.0 - 1e-5)
    p_st_imp = np.clip(p_emo_adj[:, 1] + p_emo_adj[:, 3], 1e-5, 1.0 - 1e-5)
    l_head, l_imp = logit(p_st_head), logit(p_st_imp)

    def _st_obj(params):
        w = np.exp(params[:2])
        w = w / np.sum(w)
        delta = float(params[2])
        p = expit((w[0] * l_head + w[1] * l_imp + delta) * 3.0)
        acc = float((p * y_st + (1.0 - p) * (1 - y_st)).mean())
        tp = float((p * y_st).sum())
        fp = float((p * (1 - y_st)).sum())
        fn = float(((1.0 - p) * y_st).sum())
        tn = float(((1.0 - p) * (1 - y_st)).sum())
        f1 = 0.5 * ((2 * tp) / max(2 * tp + fp + fn, 1e-6) + (2 * tn) / max(2 * tn + fp + fn, 1e-6))
        return -(0.55 * acc + 0.45 * f1) + 0.01 * (delta ** 2)

    r_st = minimize(_st_obj, x0=[0.5, 0.0, 0.0], method="Nelder-Mead", options={"maxiter": 600})
    cand_w = np.exp(r_st.x[:2])
    cand_w = cand_w / np.sum(cand_w)
    cand_delta = float(r_st.x[2])

    raw_st_preds = (p_st_head >= 0.5).astype(np.int64)
    adj_st_preds = (expit(cand_w[0] * l_head + cand_w[1] * l_imp + cand_delta) >= 0.5).astype(np.int64)
    raw_st_sc = 0.55 * accuracy_score(y_st, raw_st_preds) + 0.45 * f1_score(y_st, raw_st_preds, average="macro", zero_division=0)
    adj_st_sc = 0.55 * accuracy_score(y_st, adj_st_preds) + 0.45 * f1_score(y_st, adj_st_preds, average="macro", zero_division=0)
    if adj_st_sc > raw_st_sc + 1e-4:
        w_st, delta_st = cand_w, cand_delta
    else:
        w_st, delta_st = np.array([1.0, 0.0], dtype=np.float32), 0.0

    return {
        "temp_mm_emo": round(t_emo, 5),
        "temp_mm_stress": round(t_st, 5),
        "emo_logit_bias": [round(float(v), 5) for v in bias_emo],
        "stress_blend_weights": [round(float(v), 5) for v in w_st],
        "stress_logit_delta": round(float(delta_st), 5),
    }


def apply_calibration_arrays(emo_logits: np.ndarray, st_logits: np.ndarray, calib: dict) -> Tuple[List[int], List[int]]:
    t_emo = float(calib.get("temp_mm_emo", 1.0))
    t_st = float(calib.get("temp_mm_stress", 1.0))
    bias = np.asarray(calib.get("emo_logit_bias", [0.0, 0.0, 0.0, 0.0]), dtype=np.float32)
    w_st = np.asarray(calib.get("stress_blend_weights", [1.0, 0.0]), dtype=np.float32)
    delta = float(calib.get("stress_logit_delta", 0.0))

    logp = log_softmax(emo_logits / t_emo, axis=-1)
    p_emo = softmax(logp + bias[None, :], axis=-1)
    p_st_head = np.clip(softmax(st_logits / t_st, axis=-1)[:, 1], 1e-5, 1.0 - 1e-5)
    p_st_imp = np.clip(p_emo[:, 1] + p_emo[:, 3], 1e-5, 1.0 - 1e-5)
    p_st = expit(w_st[0] * logit(p_st_head) + w_st[1] * logit(p_st_imp) + delta)
    return p_emo.argmax(axis=-1).tolist(), (p_st >= 0.5).astype(np.int64).tolist()


def average_state_dicts(states: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    if len(states) == 1:
        return states[0]
    avg: Dict[str, torch.Tensor] = {}
    k_len = float(len(states))
    for key, t0 in states[0].items():
        if t0.is_floating_point():
            acc = sum(st[key].float() for st in states) / k_len
            avg[key] = acc.to(t0.dtype)
        else:
            avg[key] = t0.clone()
    return avg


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
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--unfreeze_audio_top", type=int, default=4)
    parser.add_argument("--unfreeze_text_top", type=int, default=3)
    parser.add_argument("--lr_audio", type=float, default=1.0e-5)
    parser.add_argument("--lr_text", type=float, default=1.5e-5)
    parser.add_argument("--lr_head", type=float, default=4.0e-4)
    parser.add_argument("--llrd", type=float, default=0.80, help="Layer-wise learning rate decay factor")
    parser.add_argument("--weight_decay", type=float, default=3e-2)
    parser.add_argument("--dropout", type=float, default=0.40)
    parser.add_argument("--text_dropout", type=float, default=0.25)
    parser.add_argument("--weight_power", type=float, default=0.35, help="Tempered inverse-frequency exponent (prevents crushing neu)")
    parser.add_argument("--neu_boost", type=float, default=1.15, help="Extra weight multiplier for neutral class to prevent neu->hap/sad collapse")
    parser.add_argument("--focal_gamma", type=float, default=1.5)
    parser.add_argument("--label_smoothing", type=float, default=0.10)
    parser.add_argument("--rdrop_weight", type=float, default=0.40)
    parser.add_argument("--mixup_alpha", type=float, default=0.30)
    parser.add_argument("--swa_top_k", type=int, default=3)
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
    train_ds = MultimodalSpeechDataset(
        train_m, augmentor=augmentor, speed_perturb=(not args.no_aug), max_items=args.max_items
    )
    aux_mean, aux_std = fit_aux_stats(train_ds)
    train_ds.aux_mean = aux_mean
    train_ds.aux_std = aux_std

    valid_ds = MultimodalSpeechDataset(
        valid_m, aux_mean=aux_mean, aux_std=aux_std, augmentor=None, speed_perturb=False, max_items=args.max_items
    )
    test_ds = MultimodalSpeechDataset(
        test_m, aux_mean=aux_mean, aux_std=aux_std, augmentor=None, speed_perturb=False, max_items=args.max_items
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
            f"[MultimodalGPU-Stage2] Building ({args.whisper_hub} + {args.text_hub}) on {device} "
            f"(amp={use_amp}, grad_ckpt={use_gc}, llrd={args.llrd}, rdrop={args.rdrop_weight}, mixup={args.mixup_alpha})..."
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

    # Tempered class weights + explicit neutral boost to prevent ViSEC neu->hap/sad collapse
    emo_counts = np.bincount([it["emo_label"] for it in train_ds.items], minlength=len(EMOTION_LABELS)).astype(np.float32)
    raw_emo_w = emo_counts.sum() / (len(EMOTION_LABELS) * np.maximum(emo_counts, 1.0))
    emo_weights = np.power(raw_emo_w, float(args.weight_power)).astype(np.float32)
    emo_weights[0] *= float(args.neu_boost)  # index 0 == 'neu'
    emo_weights = emo_weights / np.mean(emo_weights)

    stress_counts = np.bincount([it["stress_label"] for it in train_ds.items], minlength=len(STRESS_LABELS)).astype(np.float32)
    raw_st_w = stress_counts.sum() / (len(STRESS_LABELS) * np.maximum(stress_counts, 1.0))
    stress_weights = np.power(raw_st_w, float(args.weight_power)).astype(np.float32)
    stress_weights = stress_weights / np.mean(stress_weights)

    print(f"[MultimodalGPU] Emotion counts {EMOTION_LABELS}: {emo_counts.astype(int).tolist()} -> tempered_w={np.round(emo_weights, 3).tolist()}")
    print(f"[MultimodalGPU] Stress  counts {STRESS_LABELS}: {stress_counts.astype(int).tolist()} -> tempered_w={np.round(stress_weights, 3).tolist()}")

    emo_criterion = FocalLabelSmoothingLoss(
        weight=torch.tensor(emo_weights, dtype=torch.float32, device=device),
        gamma=args.focal_gamma,
        smoothing=args.label_smoothing,
    )
    stress_criterion = FocalLabelSmoothingLoss(
        weight=torch.tensor(stress_weights, dtype=torch.float32, device=device),
        gamma=max(0.0, args.focal_gamma - 0.5),
        smoothing=args.label_smoothing,
    )

    def _build_optimizer_and_scheduler(stage_epochs: int, unfreeze_a: int, unfreeze_t: int):
        groups = build_llrd_param_groups(
            net,
            unfreeze_audio_top=unfreeze_a,
            unfreeze_text_top=unfreeze_t,
            lr_head=args.lr_head,
            lr_audio=args.lr_audio,
            lr_text=args.lr_text,
            llrd=args.llrd,
        )
        opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
        total_steps = max(1, math.ceil(len(train_loader) / max(args.grad_accum, 1)) * max(1, stage_epochs))
        warm_steps = max(1, int(0.12 * total_steps))

        def lr_fn(step: int) -> float:
            if step < warm_steps:
                return float(step + 1) / float(warm_steps)
            prog = float(step - warm_steps) / float(max(1, total_steps - warm_steps))
            return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_fn)
        return opt, sched

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best_sel_score = -1e9
    best_combined = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    top_k_checkpoints: List[Tuple[float, int, Dict[str, torch.Tensor]]] = []
    bad_epochs = 0
    history = []

    warmup_ep = min(args.warmup_epochs, args.epochs)
    finetune_ep = max(0, args.epochs - warmup_ep)

    optimizer, scheduler = _build_optimizer_and_scheduler(
        stage_epochs=max(1, warmup_ep), unfreeze_a=0, unfreeze_t=0
    )

    for epoch in range(1, args.epochs + 1):
        if epoch == warmup_ep + 1 and finetune_ep > 0:
            print(
                f"\n[Stage 2] Unfreezing top {args.unfreeze_audio_top} Whisper encoder layers "
                f"and top {args.unfreeze_text_top} XLM-RoBERTa layers (LLRD={args.llrd})..."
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
                step_loss = forward_post_encoder_step(
                    net=net,
                    mel=mel,
                    rel_lens=rel_lens,
                    input_ids=input_ids,
                    attn_mask=attn_mask,
                    has_text=has_text,
                    aux=aux,
                    y_emo=y_emo,
                    y_stress=y_stress,
                    emo_criterion=emo_criterion,
                    stress_criterion=stress_criterion,
                    augmentor=augmentor,
                    text_dropout_prob=args.text_dropout,
                    rdrop_weight=args.rdrop_weight,
                    mixup_alpha=(args.mixup_alpha if epoch > warmup_ep else 0.0),
                )
                loss = step_loss / float(args.grad_accum)

            scaler.scale(loss).backward()
            running_loss += float(step_loss.item())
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
        best_val_loss = min(best_val_loss, val["loss"])
        # Penalize checkpoints whose validation loss surges (prevents selecting overfitted late epochs)
        loss_excess = max(0.0, val["loss"] - best_val_loss)
        sel_score = combined_f1 - 0.08 * loss_excess

        log_line = (
            f"epoch: {epoch:02d}/{args.epochs} [{stage_tag}] | train_loss: {train_loss:.4f} | "
            f"val_loss: {val['loss']:.4f} | val_emo_acc: {val['emo_acc']*100:.2f}% "
            f"(F1: {val['emo_f1']*100:.2f}%) | val_stress_acc: {val['stress_acc']*100:.2f}% "
            f"(F1: {val['stress_f1']*100:.2f}%) | sel: {sel_score*100:.2f}%"
        )
        print(log_line)
        history.append(log_line)

        snap = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if args.swa_top_k > 1 and val["loss"] <= best_val_loss * 1.15:
            top_k_checkpoints.append((sel_score, epoch, snap))
            top_k_checkpoints.sort(key=lambda x: x[0], reverse=True)
            top_k_checkpoints = top_k_checkpoints[: args.swa_top_k]

        if sel_score > best_sel_score + 1e-4:
            best_sel_score = sel_score
            best_combined = combined_f1
            best_epoch = epoch
            best_state = snap
            bad_epochs = 0
        elif epoch > warmup_ep:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"[EarlyStop] No val_loss-guarded score improvement for {args.patience} epochs.")
                break

    assert best_state is not None
    final_state = best_state
    used_swa = False

    if len(top_k_checkpoints) >= 2:
        swa_epochs = [ep for _, ep, _ in top_k_checkpoints]
        swa_state = average_state_dicts([st for _, _, st in top_k_checkpoints])
        net.load_state_dict(swa_state)
        val_swa = evaluate_split(net, valid_loader, emo_criterion, stress_criterion, device, use_amp)
        swa_comb = 0.60 * val_swa["emo_f1"] + 0.40 * val_swa["stress_f1"]
        swa_sel = swa_comb - 0.08 * max(0.0, val_swa["loss"] - best_val_loss)
        swa_msg = (
            f"[SWA] Averaged epochs {swa_epochs}: val_loss={val_swa['loss']:.4f} | "
            f"val_emo_acc={val_swa['emo_acc']*100:.2f}% | val_stress_acc={val_swa['stress_acc']*100:.2f}% | sel={swa_sel*100:.2f}%"
        )
        print(swa_msg)
        history.append(swa_msg)
        if swa_sel >= best_sel_score - 1e-3:
            final_state = swa_state
            best_combined = swa_comb
            used_swa = True

    with (out_dir / "train_log.txt").open("w", encoding="utf-8") as f:
        f.write("\n".join(history) + "\n")

    net.load_state_dict(final_state)
    val_final = evaluate_split(net, valid_loader, emo_criterion, stress_criterion, device, use_amp)
    calibration = fit_posthoc_calibration(val_final)
    print(f"[Calibration] Validation-fitted post-hoc parameters: {calibration}")

    test = evaluate_split(net, test_loader, emo_criterion, stress_criterion, device, use_amp)
    cal_emo_preds, cal_stress_preds = apply_calibration_arrays(
        test["emo_logits"], test["stress_logits"], calibration
    )

    vi_idx = [i for i, l in enumerate(test["langs"]) if l == "vi"]
    en_idx = [i for i, l in enumerate(test["langs"]) if l == "en"]

    emo_overall = summarize_subset(test["emo_targets"], cal_emo_preds, EMOTION_LABELS)
    emo_vi = summarize_subset([test["emo_targets"][i] for i in vi_idx], [cal_emo_preds[i] for i in vi_idx], EMOTION_LABELS)
    emo_en = summarize_subset([test["emo_targets"][i] for i in en_idx], [cal_emo_preds[i] for i in en_idx], EMOTION_LABELS)

    stress_overall = summarize_subset(test["stress_targets"], cal_stress_preds, STRESS_LABELS)
    stress_vi = summarize_subset([test["stress_targets"][i] for i in vi_idx], [cal_stress_preds[i] for i in vi_idx], STRESS_LABELS)
    stress_en = summarize_subset([test["stress_targets"][i] for i in en_idx], [cal_stress_preds[i] for i in en_idx], STRESS_LABELS)

    learned_weights = torch.softmax(net.audio_layer_sum.layer_weights.detach().cpu(), dim=0).tolist()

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
            "model_state_dict": final_state,
            "calibration": calibration,
            "best_epoch": best_epoch,
            "used_swa": used_swa,
            "valid_combined_f1": round(best_combined, 4),
            "test_emotion_accuracy": emo_overall["accuracy"],
            "test_emotion_macro_f1": emo_overall["macro_f1"],
            "test_stress_accuracy": stress_overall["accuracy"],
            "test_stress_macro_f1": stress_overall["macro_f1"],
        },
        tmp_ckpt,
    )
    os.replace(tmp_ckpt, ckpt_path)

    metrics = {
        "model_name": "multimodal_whisper_xlmr_gpu",
        "whisper_hub": args.whisper_hub,
        "text_hub": args.text_hub,
        "best_epoch": best_epoch,
        "used_swa": used_swa,
        "valid_combined_f1": round(best_combined, 4),
        "calibration": calibration,
        "raw_uncalibrated_test": {
            "emotion_accuracy": round(test["emo_acc"], 4),
            "emotion_macro_f1": round(test["emo_f1"], 4),
            "stress_accuracy": round(test["stress_acc"], 4),
            "stress_macro_f1": round(test["stress_f1"], 4),
        },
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
    print(f"📊 KẾT QUẢ MULTIMODAL STAGE-2 GPU ({args.whisper_hub} + {args.text_hub} | SWA={used_swa})")
    print("=" * 72)
    print(f"   - Best Epoch: {best_epoch} (Valid Combined F1: {best_combined*100:.2f}%)")
    print(
        f"   - [EMOTION 4 LỚP] Raw={test['emo_acc']*100:.2f}% -> Calibrated={emo_overall['accuracy']*100:.2f}% "
        f"| Macro F1={emo_overall['macro_f1']*100:.2f}%"
    )
    if emo_vi.get("count"):
        print(f"     • ViSEC VI (n={emo_vi['count']}): Acc={emo_vi['accuracy']*100:.2f}% | Macro F1={emo_vi['macro_f1']*100:.2f}%")
    if emo_en.get("count"):
        print(f"     • RAVDESS  (n={emo_en['count']}): Acc={emo_en['accuracy']*100:.2f}% | Macro F1={emo_en['macro_f1']*100:.2f}%")
    print(
        f"   - [STRESS  2 LỚP] Raw={test['stress_acc']*100:.2f}% -> Calibrated={stress_overall['accuracy']*100:.2f}% "
        f"| Macro F1={stress_overall['macro_f1']*100:.2f}%"
    )
    if stress_vi.get("count"):
        print(f"     • ViSEC VI (n={stress_vi['count']}): Acc={stress_vi['accuracy']*100:.2f}% | Macro F1={stress_vi['macro_f1']*100:.2f}%")
    if stress_en.get("count"):
        print(f"     • RAVDESS  (n={stress_en['count']}): Acc={stress_en['accuracy']*100:.2f}% | Macro F1={stress_en['macro_f1']*100:.2f}%")
    print(f"Saved checkpoint: {ckpt_path}")
    print(f"Saved metrics:    {metrics_path}")


if __name__ == "__main__":
    main()
