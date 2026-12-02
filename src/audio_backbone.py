"""Shared speech representation architecture for PA1 Bilingual Emotion & Stress models.

Implements:
  - WeightedLayerSum: Learnable softmax-weighted average across all Transformer hidden layers
    (retains prosodic/emotional cues in middle layers rather than relying solely on ASR top layer).
  - AttentiveStatisticsPooling: Masked attention-weighted temporal mean & std pooling.
  - ResidualAudioHead: LayerNorm + Dropout + Linear skip + GELU bottleneck classifier.
  - AudioAugmentor: On-the-fly waveform gain/noise/shift + feature-level SpecAugment time masking.
"""

import os
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel


def compute_energy_features(waveform: torch.Tensor, sample_rate: int = 16000) -> np.ndarray:
    """Compute 2D frame-level log-RMS energy statistics [mean_log_rms, std_log_rms]."""
    y = waveform.detach().cpu().float().numpy().ravel()
    if y.size == 0:
        return np.zeros(2, dtype=np.float32)
    frame_len = max(1, int(0.025 * sample_rate))
    hop_len = max(1, int(0.010 * sample_rate))
    if y.size <= frame_len:
        rms = np.array([float(np.sqrt(np.mean(y ** 2)))], dtype=np.float32)
    else:
        num_frames = 1 + (y.size - frame_len) // hop_len
        idx = np.arange(frame_len)[None, :] + (np.arange(num_frames) * hop_len)[:, None]
        frames = y[idx]
        rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12).astype(np.float32)
    log_rms = np.log10(np.maximum(rms, 1e-6))
    return np.array([float(np.mean(log_rms)), float(np.std(log_rms))], dtype=np.float32)


class WeightedLayerSum(nn.Module):
    """Learnable softmax-weighted combination across all Transformer hidden states."""

    def __init__(self, num_layers: int):
        super().__init__()
        self.num_layers = int(num_layers)
        self.layer_weights = nn.Parameter(torch.zeros(self.num_layers, dtype=torch.float32))

    def forward(self, hidden_states) -> torch.Tensor:
        # hidden_states: tuple of L tensors each [B, T, D]
        stacked = torch.stack(list(hidden_states), dim=0)  # [L, B, T, D]
        weights = torch.softmax(self.layer_weights, dim=0).view(-1, 1, 1, 1).to(stacked.dtype)
        return (stacked * weights).sum(dim=0)  # [B, T, D]


class AttentiveStatisticsPooling(nn.Module):
    """Masked attention-weighted temporal mean & standard deviation pooling."""

    def __init__(self, hidden_size: int, attn_dim: int = 128):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_size, attn_dim),
            nn.Tanh(),
            nn.Linear(attn_dim, 1),
        )

    def forward(self, features: torch.Tensor, wav_lens: torch.Tensor) -> torch.Tensor:
        # features: [B, T, D], wav_lens: [B] in (0, 1]
        bsz, max_t, _ = features.shape
        frame_lens = torch.round(wav_lens * max_t).long().clamp(min=1, max=max_t)
        mask = torch.arange(max_t, device=features.device)[None, :] < frame_lens[:, None]  # [B, T]

        scores = self.attn(features).squeeze(-1)  # [B, T]
        scores = scores.masked_fill(~mask, -1e4)
        alpha = torch.softmax(scores, dim=1).unsqueeze(-1)  # [B, T, 1]

        mean = (features * alpha).sum(dim=1)  # [B, D]
        diff_sq = (features - mean.unsqueeze(1)) ** 2
        var = (diff_sq * alpha).sum(dim=1).clamp(min=1e-6)
        std = torch.sqrt(var)
        return torch.cat((mean, std), dim=-1)  # [B, 2D]


class ResidualAudioHead(nn.Module):
    """Regularized residual linear + bottleneck MLP head."""

    def __init__(self, input_dim: int, num_classes: int, hidden_dim: int = 128, dropout: float = 0.40):
        super().__init__()
        self.norm = nn.LayerNorm(input_dim)
        self.in_drop = nn.Dropout(dropout)
        self.linear_skip = nn.Linear(input_dim, num_classes)
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_drop(self.norm(x))
        return 0.65 * self.linear_skip(h) + 0.35 * self.mlp(h)


class AudioAugmentor:
    """Lightweight on-the-fly waveform & feature augmentation to prevent speaker overfitting."""

    def __init__(
        self,
        gain_prob: float = 0.7,
        noise_prob: float = 0.5,
        shift_prob: float = 0.5,
        time_mask_prob: float = 0.6,
    ):
        self.gain_prob = gain_prob
        self.noise_prob = noise_prob
        self.shift_prob = shift_prob
        self.time_mask_prob = time_mask_prob

    def augment_waveform(self, wav: torch.Tensor, sample_rate: int = 16000) -> torch.Tensor:
        out = wav.clone()
        # 1. Random gain (-6 dB to +6 dB)
        if torch.rand(1).item() < self.gain_prob:
            gain_db = float(torch.empty(1).uniform_(-6.0, 6.0).item())
            out = out * (10.0 ** (gain_db / 20.0))

        # 2. Random mild additive Gaussian noise (SNR 18..32 dB)
        if torch.rand(1).item() < self.noise_prob:
            sig_rms = float(torch.sqrt(torch.mean(out ** 2) + 1e-12).item())
            if sig_rms > 1e-5:
                snr_db = float(torch.empty(1).uniform_(18.0, 32.0).item())
                noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
                out = out + torch.randn_like(out) * noise_rms

        # 3. Random small time shift (±0.15s)
        if torch.rand(1).item() < self.shift_prob and out.numel() > int(0.5 * sample_rate):
            max_shift = int(0.15 * sample_rate)
            shift = int(torch.randint(-max_shift, max_shift + 1, (1,)).item())
            if shift != 0:
                out = torch.roll(out, shifts=shift, dims=0)

        return torch.clamp(out, -1.0, 1.0)

    def apply_spec_time_mask(self, features: torch.Tensor, wav_lens: torch.Tensor) -> torch.Tensor:
        """Apply 1-2 short temporal masks on valid frame spans (SpecAugment on hidden states)."""
        if torch.rand(1).item() >= self.time_mask_prob:
            return features
        bsz, max_t, _ = features.shape
        if max_t < 10:
            return features
        out = features.clone()
        frame_lens = torch.round(wav_lens * max_t).long().clamp(min=1, max=max_t)
        for b in range(bsz):
            t_len = int(frame_lens[b].item())
            if t_len < 10:
                continue
            n_masks = int(torch.randint(1, 3, (1,)).item())
            for _ in range(n_masks):
                width = max(1, int(t_len * float(torch.empty(1).uniform_(0.04, 0.12).item())))
                start = int(torch.randint(0, max(1, t_len - width), (1,)).item())
                out[b, start : start + width, :] = 0.0
        return out


class HFWeightedAttentiveModel(nn.Module):
    """End-to-end HuggingFace SSL backbone + WeightedLayerSum + AttentiveStatisticsPooling + Head."""

    def __init__(
        self,
        hub_name: str,
        num_classes: int,
        aux_dim: int = 7,
        dropout: float = 0.40,
        freeze_feature_extractor: bool = True,
        gradient_checkpointing: bool = False,
        cache_dir: Optional[str] = None,
        from_pretrained: bool = True,
        encoder_config: Optional[dict] = None,
    ):
        super().__init__()
        self.hub_name = hub_name
        self.num_classes = int(num_classes)
        self.aux_dim = int(aux_dim)

        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)

        if encoder_config is not None:
            cfg_copy = dict(encoder_config)
            model_type = cfg_copy.pop("model_type", "wav2vec2")
            cfg_copy["layerdrop"] = 0.0
            cfg = AutoConfig.for_model(model_type, **cfg_copy)
            self.encoder = AutoModel.from_config(cfg)
        elif from_pretrained:
            cfg = AutoConfig.from_pretrained(hub_name, cache_dir=cache_dir)
            if hasattr(cfg, "layerdrop"):
                cfg.layerdrop = 0.0
            self.encoder = AutoModel.from_pretrained(hub_name, config=cfg, cache_dir=cache_dir)
        else:
            cfg = AutoConfig.from_pretrained(hub_name, cache_dir=cache_dir)
            if hasattr(cfg, "layerdrop"):
                cfg.layerdrop = 0.0
            self.encoder = AutoModel.from_config(cfg)

        # Ensure layerdrop stays 0.0 so WeightedLayerSum receives a fixed number of hidden states
        if hasattr(self.encoder.config, "layerdrop"):
            self.encoder.config.layerdrop = 0.0

        if freeze_feature_extractor and hasattr(self.encoder, "freeze_feature_encoder"):
            self.encoder.freeze_feature_encoder()
        elif freeze_feature_extractor and hasattr(self.encoder, "freeze_feature_extractor"):
            self.encoder.freeze_feature_extractor()

        if gradient_checkpointing and hasattr(self.encoder, "gradient_checkpointing_enable"):
            self.encoder.gradient_checkpointing_enable()

        self.hidden_size = int(self.encoder.config.hidden_size)
        self.num_hidden_layers = int(self.encoder.config.num_hidden_layers) + 1
        self.layer_sum = WeightedLayerSum(self.num_hidden_layers)
        self.pool = AttentiveStatisticsPooling(self.hidden_size, attn_dim=128)
        self.input_dim = self.hidden_size * 2 + self.aux_dim
        self.head = ResidualAudioHead(
            input_dim=self.input_dim,
            num_classes=self.num_classes,
            hidden_dim=128,
            dropout=dropout,
        )

    @staticmethod
    def _build_attention_mask(wavs: torch.Tensor, wav_lens: torch.Tensor) -> torch.Tensor:
        bsz, max_s = wavs.shape
        sample_lens = torch.round(wav_lens * max_s).long().clamp(min=1, max=max_s)
        return (torch.arange(max_s, device=wavs.device)[None, :] < sample_lens[:, None]).long()

    def extract_pooled(
        self,
        wavs: torch.Tensor,
        wav_lens: torch.Tensor,
        augmentor: Optional[AudioAugmentor] = None,
    ) -> torch.Tensor:
        # Normalize each utterance to zero mean, unit variance (standard Wav2Vec2/XLSR/WavLM input)
        bsz, max_s = wavs.shape
        attn_mask = self._build_attention_mask(wavs, wav_lens)
        mask_f = attn_mask.to(wavs.dtype)
        denom = mask_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        mean = (wavs * mask_f).sum(dim=1, keepdim=True) / denom
        var = (((wavs - mean) ** 2) * mask_f).sum(dim=1, keepdim=True) / denom
        wavs_norm = ((wavs - mean) / torch.sqrt(var + 1e-7)) * mask_f

        outputs = self.encoder(
            input_values=wavs_norm,
            attention_mask=attn_mask,
            output_hidden_states=True,
            return_dict=True,
        )
        weighted = self.layer_sum(outputs.hidden_states)  # [B, T, D]
        if self.training and augmentor is not None:
            weighted = augmentor.apply_spec_time_mask(weighted, wav_lens)
        return self.pool(weighted, wav_lens)  # [B, 2D]

    def forward(
        self,
        wavs: torch.Tensor,
        wav_lens: torch.Tensor,
        aux: torch.Tensor,
        augmentor: Optional[AudioAugmentor] = None,
    ) -> torch.Tensor:
        pooled = self.extract_pooled(wavs, wav_lens, augmentor=augmentor)
        fused = torch.cat((pooled, aux), dim=-1)
        return self.head(fused)


def build_pa1_model_from_payload(payload: dict, device: torch.device) -> HFWeightedAttentiveModel:
    """Reconstruct and load a saved PA1 HFWeightedAttentiveModel offline without hub download."""
    model = HFWeightedAttentiveModel(
        hub_name=str(payload["wav2vec2_hub"]),
        num_classes=len(payload["labels"]),
        aux_dim=int(payload.get("aux_dim", 7)),
        dropout=float(payload.get("dropout", 0.40)),
        freeze_feature_extractor=True,
        gradient_checkpointing=False,
        from_pretrained=False,
        encoder_config=payload.get("encoder_config"),
    ).to(device)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    return model
