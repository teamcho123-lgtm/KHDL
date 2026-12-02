"""Vietnamese & Bilingual 4-class Speech Emotion Classifier (PA1 Weighted-Attentive + Legacy Support).

Predicts the 4 canonical dashboard emotions:
  - neu (neutral)
  - ang (angry)
  - hap (happy)
  - sad (sad)

Supports all 3 checkpoint formats seamlessly:
  1. PA1 GPU fine-tuned checkpoints (`arch == 'hf_weighted_attentive'`): HF backbone (XLSR-53 /
     WavLM / Wav2Vec2) + WeightedLayerSum across all hidden states + AttentiveStatisticsPooling +
     ResidualAudioHead, reconstructed completely offline from embedded `encoder_config`.
  2. Previous SpeechBrain Wav2Vec2 fine-tuned checkpoints (`wav2vec2_state_dict` + `aux_only`).
  3. Legacy frozen-backbone CPU checkpoints (`feat_mean` / `feat_std`).
"""

import os
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from speechbrain.integrations.huggingface.wav2vec2 import Wav2Vec2

from src.audio_backbone import build_pa1_model_from_payload, compute_energy_features


EMOTION_LABELS: List[str] = ["neu", "ang", "hap", "sad"]
RAW_TO_SHORT_EMOTION: Dict[str, str] = {
    "neutral": "neu",
    "neu": "neu",
    "angry": "ang",
    "ang": "ang",
    "happy": "hap",
    "hap": "hap",
    "sad": "sad",
}


class EmotionMLPHead(nn.Module):
    """Regularized residual MLP head (kept for backward compatibility with legacy checkpoints)."""

    def __init__(self, input_dim: int = 1543, num_classes: int = 4, dropout: float = 0.50):
        super().__init__()
        self.norm = nn.LayerNorm(input_dim)
        self.in_drop = nn.Dropout(dropout)
        self.linear_skip = nn.Linear(input_dim, num_classes)
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 96),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(96, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_drop(self.norm(x))
        return 0.7 * self.linear_skip(h) + 0.3 * self.mlp(h)


def masked_mean_std_pool(features: torch.Tensor, wav_lens: torch.Tensor) -> torch.Tensor:
    """Compute masked temporal mean and std pooling over Wav2Vec2 hidden states [B, T, D] -> [B, 2D]."""
    bsz, max_t, _ = features.shape
    frame_lens = torch.round(wav_lens * max_t).long().clamp(min=1, max=max_t)
    mask = (torch.arange(max_t, device=features.device)[None, :] < frame_lens[:, None]).unsqueeze(-1)
    mask_f = mask.to(features.dtype)

    denom = frame_lens.to(features.dtype).view(bsz, 1)
    mean = (features * mask_f).sum(dim=1) / denom
    diff_sq = ((features - mean.unsqueeze(1)) ** 2) * mask_f
    var = diff_sq.sum(dim=1) / denom.clamp(min=1.0)
    std = torch.sqrt(var + 1e-6)
    return torch.cat((mean, std), dim=-1)


class VietnameseEmotionModel:
    """Inference wrapper supporting PA1 Weighted-Attentive GPU and legacy emotion checkpoints."""

    def __init__(
        self,
        checkpoint_path: str,
        device: str = "cpu",
        wav2vec2_save_path: Optional[str] = None,
    ):
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(f"Emotion checkpoint not found: {checkpoint_path}")

        self.device = torch.device(device)
        payload = torch.load(checkpoint_path, map_location=self.device, weights_only=False)

        self.arch: str = str(payload.get("arch", "legacy_sb"))
        self.wav2vec2_hub: str = payload["wav2vec2_hub"]
        self.labels: List[str] = list(payload["labels"])
        self.model_name: str = str(payload.get("model_name", "visec_vietnamese_wav2vec2"))

        self.pa1_model = None
        self.wav2vec2 = None
        self.head = None
        self.aux_mean = None
        self.aux_std = None
        self.feat_mean = None
        self.feat_std = None

        if self.arch == "hf_weighted_attentive":
            self.pa1_model = build_pa1_model_from_payload(payload, self.device)
            self.aux_mean = np.asarray(payload["aux_mean"], dtype=np.float32)
            self.aux_std = np.asarray(payload["aux_std"], dtype=np.float32)
            self.aux_std[self.aux_std < 1e-6] = 1.0
            self.norm_mode = "aux_only"
            return

        # Legacy SpeechBrain Wav2Vec2 checkpoints
        self.input_dim: int = int(payload["input_dim"])
        self.norm_mode: str = str(payload.get("norm_mode", "full"))

        if self.norm_mode == "aux_only":
            self.aux_mean = np.asarray(payload["aux_mean"], dtype=np.float32)
            self.aux_std = np.asarray(payload["aux_std"], dtype=np.float32)
            self.aux_std[self.aux_std < 1e-6] = 1.0
        else:
            self.feat_mean = np.asarray(payload["feat_mean"], dtype=np.float32)
            self.feat_std = np.asarray(payload["feat_std"], dtype=np.float32)
            self.feat_std[self.feat_std < 1e-6] = 1.0

        save_dir = wav2vec2_save_path or os.path.join(
            os.path.dirname(os.path.abspath(checkpoint_path)), "wav2vec2_cache"
        )
        os.makedirs(save_dir, exist_ok=True)
        self.wav2vec2 = Wav2Vec2(
            source=self.wav2vec2_hub,
            save_path=save_dir,
            output_norm=True,
            freeze=True,
            freeze_feature_extractor=True,
        ).to(self.device)

        if "wav2vec2_state_dict" in payload and payload["wav2vec2_state_dict"] is not None:
            self.wav2vec2.load_state_dict(payload["wav2vec2_state_dict"], strict=True)
        self.wav2vec2.eval()

        self.head = EmotionMLPHead(
            input_dim=self.input_dim,
            num_classes=len(self.labels),
            dropout=float(payload.get("dropout", 0.50)),
        ).to(self.device)
        self.head.load_state_dict(payload["head_state_dict"])
        self.head.eval()

    @torch.inference_mode()
    def predict(
        self,
        waveform: torch.Tensor,
        acoustic_features: Optional[np.ndarray] = None,
        sample_rate: int = 16000,
    ) -> Dict[str, Any]:
        """Predict 4-class emotion probabilities from 16 kHz mono audio."""
        wav = waveform.flatten().float().to(self.device)
        total_samples = int(wav.numel())
        if total_samples == 0:
            raise ValueError("Cannot run VietnameseEmotionModel on an empty waveform")

        if acoustic_features is None:
            ac_vec = np.zeros(5, dtype=np.float32)
        else:
            ac_vec = np.asarray(acoustic_features, dtype=np.float32).flatten()[:5]
        energy_vec = compute_energy_features(wav, sample_rate=sample_rate)
        aux_vec = np.concatenate([ac_vec, energy_vec], axis=0).astype(np.float32)

        max_chunk = int(sample_rate * 30)
        min_tail = int(sample_rate * 1)
        if total_samples > max_chunk:
            raw_chunks = [wav[i : i + max_chunk] for i in range(0, total_samples, max_chunk)]
            if len(raw_chunks) > 1 and raw_chunks[-1].numel() < min_tail:
                raw_chunks[-2] = torch.cat((raw_chunks[-2], raw_chunks[-1]), dim=0)
                raw_chunks.pop()
        else:
            raw_chunks = [wav]

        if self.pa1_model is not None:
            pooled_chunks = []
            weights = []
            for chunk in raw_chunks:
                lens = torch.ones(1, dtype=torch.float32, device=self.device)
                pooled_chunks.append(self.pa1_model.extract_pooled(chunk.unsqueeze(0), lens))
                weights.append(float(chunk.numel()))
            if len(pooled_chunks) == 1:
                pooled = pooled_chunks[0]
            else:
                w_t = torch.tensor(weights, dtype=torch.float32, device=self.device)
                w_t = (w_t / w_t.sum()).view(-1, 1, 1)
                pooled = (torch.stack(pooled_chunks, dim=0) * w_t).sum(dim=0)

            aux_norm = (aux_vec - self.aux_mean) / self.aux_std
            aux_t = torch.from_numpy(aux_norm).unsqueeze(0).to(self.device)
            logits = self.pa1_model.head(torch.cat((pooled, aux_t), dim=-1))
        else:
            pooled_chunks = []
            weights = []
            for chunk in raw_chunks:
                lens = torch.ones(1, dtype=torch.float32, device=self.device)
                feats = self.wav2vec2(chunk.unsqueeze(0), lens)
                pooled_chunks.append(masked_mean_std_pool(feats, lens))
                weights.append(float(chunk.numel()))
            if len(pooled_chunks) == 1:
                w2v_vec = pooled_chunks[0].squeeze(0).cpu().numpy()
            else:
                w_t = torch.tensor(weights, dtype=torch.float32, device=self.device)
                w_t = (w_t / w_t.sum()).view(-1, 1, 1)
                w2v_vec = (torch.stack(pooled_chunks, dim=0) * w_t).sum(dim=0).squeeze(0).cpu().numpy()

            if self.norm_mode == "aux_only" and self.aux_mean is not None and self.aux_std is not None:
                aux_norm = (aux_vec - self.aux_mean) / self.aux_std
                full_vec = np.concatenate([w2v_vec.astype(np.float32), aux_norm], axis=0)
                x = torch.from_numpy(full_vec).unsqueeze(0).to(self.device)
            else:
                full_vec = np.concatenate([w2v_vec.astype(np.float32), aux_vec], axis=0)
                norm_vec = (full_vec - self.feat_mean) / self.feat_std
                x = torch.from_numpy(norm_vec).unsqueeze(0).to(self.device)
            logits = self.head(x)

        probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
        best_idx = int(np.argmax(probs))

        return {
            "label": self.labels[best_idx],
            "confidence": round(float(probs[best_idx]), 4),
            "probabilities": {
                name: round(float(prob), 4) for name, prob in zip(self.labels, probs)
            },
            "model": self.model_name,
        }
