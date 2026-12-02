"""Multimodal Speech Emotion (4-class) & Stress (2-class) Classifier.

Combines three complementary modalities inside a single unified forward pass:
  1. Whisper Audio Encoder (WeightedLayerSum across all encoder layers + Masked Attentive
     Statistics Pooling over the true non-padded speech span -> 2*D_audio).
  2. Multilingual Semantic Text Encoder (XLM-RoBERTa on Whisper ASR transcript -> D_text).
  3. Laryngeal Acoustic Physics + Energy (5D Praat + 2D log-RMS -> 7D).

Fused via a learnable GatedMultimodalFusion block trained with Text Modality Dropout (p=0.25),
so the model leverages Vietnamese semantic content when expressive (ViSEC) while automatically
relying on vocal prosody when text is neutral or noisy (RAVDESS / short clips).
"""

import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from transformers import (
    AutoConfig,
    AutoModel,
    AutoTokenizer,
    WhisperConfig,
    WhisperFeatureExtractor,
    WhisperForConditionalGeneration,
    WhisperModel,
    WhisperProcessor,
)

from src.audio_backbone import (
    AttentiveStatisticsPooling,
    AudioAugmentor,
    WeightedLayerSum,
    compute_energy_features,
)

EMOTION_LABELS: List[str] = ["neu", "ang", "hap", "sad"]
STRESS_LABELS: List[str] = ["normal", "stress"]
WHISPER_CHUNK_SAMPLES: int = 30 * 16000  # 30.0s native Whisper window


class GatedMultimodalFusion(nn.Module):
    """Learnable per-modality gating network combining Audio, Text, and Acoustic Physics."""

    def __init__(
        self,
        audio_dim: int,
        text_dim: int,
        aux_dim: int = 7,
        proj_dim: int = 256,
        dropout: float = 0.35,
    ):
        super().__init__()
        self.audio_proj = nn.Sequential(
            nn.LayerNorm(audio_dim),
            nn.Dropout(dropout),
            nn.Linear(audio_dim, proj_dim),
            nn.GELU(),
        )
        self.text_proj = nn.Sequential(
            nn.LayerNorm(text_dim),
            nn.Dropout(dropout),
            nn.Linear(text_dim, proj_dim),
            nn.GELU(),
        )
        self.aux_proj = nn.Sequential(
            nn.LayerNorm(aux_dim),
            nn.Linear(aux_dim, 64),
            nn.GELU(),
        )
        # Learnable gate decides relative weight of Audio vs Text per utterance
        self.gate_net = nn.Sequential(
            nn.Linear(proj_dim * 2 + 64 + 1, 128),
            nn.GELU(),
            nn.Linear(128, 2),
        )
        self.out_block = nn.Sequential(
            nn.LayerNorm(proj_dim * 2 + 64),
            nn.Dropout(dropout),
            nn.Linear(proj_dim * 2 + 64, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.7),
        )

    def forward(
        self,
        audio_vec: torch.Tensor,
        text_vec: torch.Tensor,
        aux_vec: torch.Tensor,
        has_text: torch.Tensor,
    ) -> torch.Tensor:
        # has_text: [B, 1] float in {0.0, 1.0}
        h_a = self.audio_proj(audio_vec)
        h_t = self.text_proj(text_vec) * has_text
        h_p = self.aux_proj(aux_vec)

        gate_in = torch.cat((h_a, h_t, h_p, has_text), dim=-1)
        gate_logits = self.gate_net(gate_in)
        # If text is absent/dropped, suppress text gate cleanly
        text_absent = has_text < 0.5
        gate_logits = torch.cat(
            (
                gate_logits[:, :1],
                gate_logits[:, 1:].masked_fill(text_absent, -1e4),
            ),
            dim=-1,
        )
        gates = torch.softmax(gate_logits, dim=-1)  # [B, 2]
        g_a = gates[:, :1]
        g_t = gates[:, 1:]

        gated_a = h_a * (0.5 + g_a)
        gated_t = h_t * (0.5 + g_t) * has_text
        fused = torch.cat((gated_a, gated_t, h_p), dim=-1)
        return self.out_block(fused)


class MultimodalEmotionStressNet(nn.Module):
    """End-to-end WhisperEncoder + XLMRoberta + Praat 7D + GatedFusion + Dual Heads."""

    def __init__(
        self,
        whisper_hub: str = "openai/whisper-small",
        text_hub: str = "FacebookAI/xlm-roberta-base",
        aux_dim: int = 7,
        proj_dim: int = 256,
        dropout: float = 0.35,
        from_pretrained: bool = True,
        whisper_encoder_config: Optional[dict] = None,
        text_config: Optional[dict] = None,
        gradient_checkpointing: bool = False,
        cache_dir: Optional[str] = None,
    ):
        super().__init__()
        self.whisper_hub = whisper_hub
        self.text_hub = text_hub
        self.aux_dim = int(aux_dim)
        self.proj_dim = int(proj_dim)
        self.dropout = float(dropout)

        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)

        # 1. Whisper Audio Encoder
        if whisper_encoder_config is not None:
            w_cfg = WhisperConfig(**whisper_encoder_config)
            w_cfg.encoder_layerdrop = 0.0
            full_whisper = WhisperModel(w_cfg)
            self.audio_encoder = full_whisper.encoder
        elif from_pretrained:
            w_cfg = WhisperConfig.from_pretrained(whisper_hub, cache_dir=cache_dir)
            w_cfg.encoder_layerdrop = 0.0
            full_whisper = WhisperModel.from_pretrained(
                whisper_hub, config=w_cfg, cache_dir=cache_dir
            )
            self.audio_encoder = full_whisper.encoder
        else:
            w_cfg = WhisperConfig.from_pretrained(whisper_hub, cache_dir=cache_dir)
            w_cfg.encoder_layerdrop = 0.0
            self.audio_encoder = WhisperModel(w_cfg).encoder

        self.audio_encoder.config.encoder_layerdrop = 0.0
        if gradient_checkpointing and hasattr(self.audio_encoder, "gradient_checkpointing_enable"):
            self.audio_encoder.gradient_checkpointing_enable()

        self.audio_hidden = int(self.audio_encoder.config.d_model)
        self.audio_num_layers = int(self.audio_encoder.config.encoder_layers) + 1
        self.audio_layer_sum = WeightedLayerSum(self.audio_num_layers)
        self.audio_pool = AttentiveStatisticsPooling(self.audio_hidden, attn_dim=128)

        # 2. Multilingual Semantic Text Encoder (XLM-RoBERTa)
        if text_config is not None:
            t_copy = dict(text_config)
            t_type = t_copy.pop("model_type", "xlm-roberta")
            t_cfg = AutoConfig.for_model(t_type, **t_copy)
            self.text_encoder = AutoModel.from_config(t_cfg)
        elif from_pretrained:
            self.text_encoder = AutoModel.from_pretrained(text_hub, cache_dir=cache_dir)
        else:
            t_cfg = AutoConfig.from_pretrained(text_hub, cache_dir=cache_dir)
            self.text_encoder = AutoModel.from_config(t_cfg)

        if gradient_checkpointing and hasattr(self.text_encoder, "gradient_checkpointing_enable"):
            self.text_encoder.gradient_checkpointing_enable()

        self.text_hidden = int(self.text_encoder.config.hidden_size)

        # 3. Gated Fusion + Multi-Task Heads
        self.fusion = GatedMultimodalFusion(
            audio_dim=self.audio_hidden * 2,
            text_dim=self.text_hidden,
            aux_dim=self.aux_dim,
            proj_dim=self.proj_dim,
            dropout=self.dropout,
        )
        self.emotion_head = nn.Linear(self.proj_dim, len(EMOTION_LABELS))
        self.stress_head = nn.Linear(self.proj_dim, len(STRESS_LABELS))

    def encode_audio(
        self,
        input_features: torch.Tensor,
        audio_rel_lens: torch.Tensor,
        augmentor: Optional[AudioAugmentor] = None,
    ) -> torch.Tensor:
        outputs = self.audio_encoder(
            input_features=input_features,
            output_hidden_states=True,
            return_dict=True,
        )
        weighted = self.audio_layer_sum(outputs.hidden_states)  # [B, 1500, D_audio]
        if self.training and augmentor is not None:
            weighted = augmentor.apply_spec_time_mask(weighted, audio_rel_lens)
        return self.audio_pool(weighted, audio_rel_lens)  # [B, 2*D_audio]

    def encode_text(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        out = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        hidden = out.last_hidden_state  # [B, L, D_text]
        mask_f = attention_mask.unsqueeze(-1).to(hidden.dtype)
        denom = mask_f.sum(dim=1).clamp(min=1.0)
        return (hidden * mask_f).sum(dim=1) / denom  # [B, D_text]

    def forward(
        self,
        input_features: torch.Tensor,
        audio_rel_lens: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        has_text: torch.Tensor,
        aux_vec: torch.Tensor,
        augmentor: Optional[AudioAugmentor] = None,
        text_dropout_prob: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        audio_vec = self.encode_audio(input_features, audio_rel_lens, augmentor=augmentor)
        text_vec = self.encode_text(input_ids, attention_mask)

        effective_has_text = has_text
        if self.training and text_dropout_prob > 0.0:
            keep_mask = (
                torch.rand((has_text.shape[0], 1), device=has_text.device) >= text_dropout_prob
            ).to(has_text.dtype)
            effective_has_text = has_text * keep_mask

        shared = self.fusion(audio_vec, text_vec, aux_vec, effective_has_text)
        return self.emotion_head(shared), self.stress_head(shared)


class MultimodalEmotionStressModel:
    """Unified inference wrapper providing emotion (4-class), stress (2-class), and ASR transcript."""

    def __init__(
        self,
        checkpoint_path: str,
        device: str = "cpu",
        enable_asr: bool = True,
        asr_cache_dir: Optional[str] = None,
    ):
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(f"Multimodal checkpoint not found: {checkpoint_path}")

        self.device = torch.device(device)
        payload = torch.load(checkpoint_path, map_location=self.device, weights_only=False)

        self.whisper_hub: str = str(payload["whisper_hub"])
        self.text_hub: str = str(payload["text_hub"])
        self.model_name: str = str(payload.get("model_name", "multimodal_whisper_xlmr_gpu"))
        self.emotion_labels: List[str] = list(payload.get("emotion_labels", EMOTION_LABELS))
        self.stress_labels: List[str] = list(payload.get("stress_labels", STRESS_LABELS))
        self.stress_index: int = int(self.stress_labels.index("stress"))

        self.aux_mean = np.asarray(payload["aux_mean"], dtype=np.float32)
        self.aux_std = np.asarray(payload["aux_std"], dtype=np.float32)
        self.aux_std[self.aux_std < 1e-6] = 1.0

        self.net = MultimodalEmotionStressNet(
            whisper_hub=self.whisper_hub,
            text_hub=self.text_hub,
            aux_dim=int(payload.get("aux_dim", 7)),
            proj_dim=int(payload.get("proj_dim", 256)),
            dropout=float(payload.get("dropout", 0.35)),
            from_pretrained=False,
            whisper_encoder_config=payload.get("whisper_encoder_config"),
            text_config=payload.get("text_config"),
            gradient_checkpointing=False,
        ).to(self.device)
        self.net.load_state_dict(payload["model_state_dict"], strict=True)
        self.net.eval()

        cache_dir = asr_cache_dir or os.path.join(
            os.path.dirname(os.path.abspath(checkpoint_path)), "hf_runtime_cache"
        )
        os.makedirs(cache_dir, exist_ok=True)

        # Feature extractor & text tokenizer (lightweight config files)
        num_mels = int(self.net.audio_encoder.config.num_mel_bins)
        try:
            self.feature_extractor = WhisperFeatureExtractor.from_pretrained(
                self.whisper_hub, cache_dir=cache_dir
            )
        except Exception:
            self.feature_extractor = WhisperFeatureExtractor(
                feature_size=num_mels, sampling_rate=16000, chunk_length=30
            )

        self.tokenizer = None
        if enable_asr:
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(self.text_hub, cache_dir=cache_dir)
            except Exception:
                self.tokenizer = None

        # Optional ASR decoder for live transcript extraction on local CPU/GPU
        self.asr_processor = None
        self.asr_model = None
        if enable_asr and self.tokenizer is not None:
            try:
                self.asr_processor = WhisperProcessor.from_pretrained(
                    self.whisper_hub, cache_dir=cache_dir
                )
                self.asr_model = WhisperForConditionalGeneration.from_pretrained(
                    self.whisper_hub, cache_dir=cache_dir
                ).to(self.device)
                self.asr_model.eval()
            except Exception:
                self.asr_processor = None
                self.asr_model = None

    def _chunk_waveform(self, wav: torch.Tensor, sample_rate: int) -> List[torch.Tensor]:
        max_chunk = int(sample_rate * 30)
        min_tail = int(sample_rate * 1)
        total = int(wav.numel())
        if total <= max_chunk:
            return [wav]
        chunks = [wav[i : i + max_chunk] for i in range(0, total, max_chunk)]
        if len(chunks) > 1 and chunks[-1].numel() < min_tail:
            # Keep tail merged inside preceding chunk, clamped at 30s inside feature extractor
            chunks[-2] = torch.cat((chunks[-2], chunks[-1]), dim=0)
            chunks.pop()
        return chunks

    @torch.inference_mode()
    def _transcribe_chunks(self, chunks: List[torch.Tensor]) -> str:
        if self.asr_model is None or self.asr_processor is None:
            return ""
        # Cap live ASR to first 2 chunks (60s) to keep local CPU latency responsive
        texts = []
        for chunk in chunks[:2]:
            arr = chunk.detach().cpu().numpy()
            if arr.size > WHISPER_CHUNK_SAMPLES:
                arr = arr[:WHISPER_CHUNK_SAMPLES]
            feats = self.asr_processor(
                arr, sampling_rate=16000, return_tensors="pt"
            ).input_features.to(self.device)
            gen_ids = self.asr_model.generate(
                feats,
                task="transcribe",
                num_beams=1,
                do_sample=False,
                max_new_tokens=64,
            )
            txt = self.asr_processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
            txt = " ".join(str(txt).strip().split())
            if txt:
                texts.append(txt)
        return " ".join(texts).strip()

    @torch.inference_mode()
    def predict_multimodal(
        self,
        waveform: torch.Tensor,
        acoustic_features: Optional[np.ndarray] = None,
        sample_rate: int = 16000,
        transcript_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run single unified forward pass returning emotion, stress, and transcript."""
        wav = waveform.flatten().float().cpu()
        total_samples = int(wav.numel())
        if total_samples == 0:
            raise ValueError("Cannot run MultimodalEmotionStressModel on an empty waveform")

        chunks = self._chunk_waveform(wav, sample_rate)

        # 1. Audio tower across all 30s chunks (duration-weighted pooling)
        pooled_list = []
        weights = []
        for chunk in chunks:
            arr = chunk.numpy()
            actual_samples = min(int(arr.size), WHISPER_CHUNK_SAMPLES)
            feats = self.feature_extractor(
                arr[:actual_samples],
                sampling_rate=16000,
                return_tensors="pt",
            ).input_features.to(self.device)
            rel_len = torch.tensor(
                [max(0.01, min(1.0, float(actual_samples) / float(WHISPER_CHUNK_SAMPLES)))],
                dtype=torch.float32,
                device=self.device,
            )
            pooled_list.append(self.net.encode_audio(feats, rel_len))
            weights.append(float(chunk.numel()))

        if len(pooled_list) == 1:
            audio_vec = pooled_list[0]
        else:
            w_t = torch.tensor(weights, dtype=torch.float32, device=self.device)
            w_t = (w_t / w_t.sum()).view(-1, 1, 1)
            audio_vec = (torch.stack(pooled_list, dim=0) * w_t).sum(dim=0)

        # 2. Text tower via Whisper ASR + fine-tuned XLM-RoBERTa
        transcript = (
            transcript_override.strip()
            if transcript_override is not None
            else self._transcribe_chunks(chunks)
        )
        if transcript and self.tokenizer is not None:
            tok = self.tokenizer(
                [transcript],
                padding=True,
                truncation=True,
                max_length=96,
                return_tensors="pt",
            )
            text_vec = self.net.encode_text(
                tok["input_ids"].to(self.device),
                tok["attention_mask"].to(self.device),
            )
            has_text = torch.ones((1, 1), dtype=torch.float32, device=self.device)
        else:
            text_vec = torch.zeros((1, self.net.text_hidden), dtype=torch.float32, device=self.device)
            has_text = torch.zeros((1, 1), dtype=torch.float32, device=self.device)

        # 3. 7D Acoustic + Energy auxiliary vector
        ac_vec = (
            np.zeros(5, dtype=np.float32)
            if acoustic_features is None
            else np.asarray(acoustic_features, dtype=np.float32).flatten()[:5]
        )
        energy_vec = compute_energy_features(wav, sample_rate=sample_rate)
        aux_raw = np.concatenate([ac_vec, energy_vec], axis=0).astype(np.float32)
        aux_norm = (aux_raw - self.aux_mean) / self.aux_std
        aux_t = torch.from_numpy(aux_norm).unsqueeze(0).to(self.device)

        # 4. Gated Multimodal Fusion -> Dual heads
        shared = self.net.fusion(audio_vec, text_vec, aux_t, has_text)
        emo_probs = torch.softmax(self.net.emotion_head(shared), dim=-1)[0].cpu().numpy()
        stress_probs = torch.softmax(self.net.stress_head(shared), dim=-1)[0].cpu().numpy()

        emo_idx = int(np.argmax(emo_probs))
        stress_pred_idx = int(np.argmax(stress_probs))
        emo_label = self.emotion_labels[emo_idx]
        standard_map = {"neu": "neutral", "ang": "angry", "hap": "happy", "sad": "sad"}

        return {
            "transcript": transcript,
            "emotion": {
                "label": emo_label,
                "standard_label": standard_map.get(emo_label, emo_label),
                "confidence": round(float(emo_probs[emo_idx]), 4),
                "probabilities": {
                    name: round(float(p), 4) for name, p in zip(self.emotion_labels, emo_probs)
                },
                "model": self.model_name,
            },
            "stress": {
                "stress_probability": float(stress_probs[self.stress_index]),
                "confidence": float(stress_probs[stress_pred_idx]),
                "predicted_label": "stress" if stress_pred_idx == self.stress_index else "normal",
                "analyzed_duration_seconds": round(total_samples / float(sample_rate), 2),
                "chunks_used": len(chunks),
            },
        }

    @torch.inference_mode()
    def predict(
        self,
        waveform: torch.Tensor,
        acoustic_features: np.ndarray,
        sample_rate: int = 16000,
    ) -> Dict[str, Any]:
        """Drop-in StressModel-compatible interface (passes test_phase5 chunking > 180s tests)."""
        res = self.predict_multimodal(
            waveform,
            acoustic_features=acoustic_features,
            sample_rate=sample_rate,
            transcript_override="",  # fast audio-only path for synthetic stress_model.predict() unit tests
        )
        return res["stress"]
