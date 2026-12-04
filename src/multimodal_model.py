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

import json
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
from transformers.modeling_outputs import BaseModelOutput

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

        # 1. Whisper Audio Encoder (SDPA enabled for 2x faster CPU/GPU attention)
        if whisper_encoder_config is not None:
            cfg_dict = dict(whisper_encoder_config)
            cfg_dict.setdefault("_attn_implementation", "sdpa")
            w_cfg = WhisperConfig(**cfg_dict)
            w_cfg.encoder_layerdrop = 0.0
            full_whisper = WhisperModel(w_cfg)
            self.audio_encoder = full_whisper.encoder
        elif from_pretrained:
            w_cfg = WhisperConfig.from_pretrained(whisper_hub, cache_dir=cache_dir)
            w_cfg.encoder_layerdrop = 0.0
            full_whisper = WhisperModel.from_pretrained(
                whisper_hub, config=w_cfg, cache_dir=cache_dir, attn_implementation="sdpa"
            )
            self.audio_encoder = full_whisper.encoder
        else:
            w_cfg = WhisperConfig.from_pretrained(whisper_hub, cache_dir=cache_dir)
            w_cfg.encoder_layerdrop = 0.0
            w_cfg._attn_implementation = "sdpa"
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

    def encode_audio_from_prefix(
        self,
        prefix_hidden_states: Tuple[torch.Tensor, ...],
        shared_prefix: int,
        audio_rel_lens: torch.Tensor,
    ) -> torch.Tensor:
        """Fast exact inference reusing frozen lower Whisper encoder states from ASR pass."""
        mm_states = list(prefix_hidden_states[: shared_prefix + 1])
        h = mm_states[-1]
        for layer in self.audio_encoder.layers[shared_prefix:]:
            out = layer(h, None)
            h = out[0] if isinstance(out, tuple) else out
            mm_states.append(h)
        mm_states[-1] = self.audio_encoder.layer_norm(mm_states[-1])
        weighted = self.audio_layer_sum(mm_states)
        return self.audio_pool(weighted, audio_rel_lens)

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
    """Unified inference wrapper providing calibrated emotion (4-class), stress (2-class), and ASR transcript."""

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
        self.checkpoint_dir = os.path.dirname(os.path.abspath(checkpoint_path))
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

        # Load post-hoc validation calibration (external calibration_config.json overrides embedded payload)
        self.calibration: Optional[dict] = payload.get("calibration")
        ext_calib_path = os.path.join(self.checkpoint_dir, "calibration_config.json")
        if os.path.isfile(ext_calib_path):
            try:
                with open(ext_calib_path, "r", encoding="utf-8") as f:
                    ext_data = json.load(f)
                if isinstance(ext_data.get("standalone_1a"), dict):
                    self.calibration = ext_data["standalone_1a"]
            except Exception:
                pass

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

        cache_dir = asr_cache_dir or os.path.join(self.checkpoint_dir, "hf_runtime_cache")
        os.makedirs(cache_dir, exist_ok=True)

        num_mels = int(self.net.audio_encoder.config.num_mel_bins)
        self.feature_extractor = WhisperFeatureExtractor(
            feature_size=num_mels, sampling_rate=16000, chunk_length=30
        )

        self.tokenizer = None
        tokenizer_modes = (True, False) if enable_asr else (True,)
        for local_only in tokenizer_modes:
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.text_hub, cache_dir=cache_dir, local_files_only=local_only
                )
                break
            except Exception:
                continue

        self._text_head_path = os.path.join(self.checkpoint_dir, "text_emotion_head.pt")
        self.text_head: Optional[Dict[str, Any]] = None
        self._load_text_head_if_available()

        self.asr_processor = None
        self.asr_model = None
        self.shared_whisper_prefix = 0
        self._vi_token_id: Optional[int] = None
        self._en_token_id: Optional[int] = None

        if enable_asr and self.tokenizer is not None:
            for local_only in (True, False):
                try:
                    self.asr_processor = WhisperProcessor.from_pretrained(
                        self.whisper_hub, cache_dir=cache_dir, local_files_only=local_only
                    )
                    self.asr_model = WhisperForConditionalGeneration.from_pretrained(
                        self.whisper_hub,
                        cache_dir=cache_dir,
                        local_files_only=local_only,
                        attn_implementation="sdpa",
                    ).to(self.device)
                    self.asr_model.eval()
                    break
                except Exception:
                    self.asr_processor = None
                    self.asr_model = None

            if self.asr_model is not None and self.asr_processor is not None:
                self._vi_token_id = self.asr_processor.tokenizer.convert_tokens_to_ids("<|vi|>")
                self._en_token_id = self.asr_processor.tokenizer.convert_tokens_to_ids("<|en|>")
                n_layers = min(len(self.asr_model.model.encoder.layers), len(self.net.audio_encoder.layers))
                for idx in range(n_layers):
                    max_d = max(
                        (p1 - p2).abs().max().item()
                        for p1, p2 in zip(
                            self.asr_model.model.encoder.layers[idx].parameters(),
                            self.net.audio_encoder.layers[idx].parameters(),
                        )
                    )
                    if max_d < 1e-7:
                        self.shared_whisper_prefix = idx + 1
                    else:
                        break

    def _load_text_head_if_available(self) -> None:
        if self.text_head is not None or not os.path.isfile(self._text_head_path):
            return
        try:
            hp = torch.load(self._text_head_path, map_location=self.device, weights_only=False)
            w = hp.get("weight")
            b = hp.get("bias")
            if isinstance(w, torch.Tensor) and isinstance(b, torch.Tensor):
                self.text_head = {
                    "weight": w.to(self.device, dtype=torch.float32),
                    "bias": b.to(self.device, dtype=torch.float32),
                    "feature_space": str(hp.get("feature_space", "text_vec_768")),
                    "temperature": max(0.25, float(hp.get("temperature", 1.0))),
                    "labels": list(hp.get("emotion_labels", self.emotion_labels)),
                }
        except Exception:
            self.text_head = None

    @staticmethod
    def _infer_text_language(text: str) -> Optional[str]:
        if not text or not text.strip():
            return None
        vi_chars = set("àáảãạăắằẳẵặâấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ")
        low = text.lower()
        if any(ch in vi_chars for ch in low):
            return "vi"
        return "en"

    def _chunk_waveform(self, wav: torch.Tensor, sample_rate: int) -> List[torch.Tensor]:
        max_chunk = int(sample_rate * 30)
        min_tail = int(sample_rate * 1)
        total = int(wav.numel())
        if total <= max_chunk:
            return [wav]
        chunks = [wav[i : i + max_chunk] for i in range(0, total, max_chunk)]
        if len(chunks) > 1 and chunks[-1].numel() < min_tail:
            chunks[-2] = torch.cat((chunks[-2], chunks[-1]), dim=0)
            chunks.pop()
        return chunks

    @torch.inference_mode()
    def _decode_asr_from_encoder_with_lang(
        self, asr_last_hidden: torch.Tensor
    ) -> Tuple[str, Optional[str]]:
        """Decode VI/EN constrained transcript and detected language code ('vi'/'en')."""
        if self.asr_model is None or self.asr_processor is None:
            return "", None
        enc_out = BaseModelOutput(last_hidden_state=asr_last_hidden)
        whisper_lang = None
        lang_code: Optional[str] = None
        if self._vi_token_id is not None and self._en_token_id is not None:
            sot_id = self.asr_model.config.decoder_start_token_id
            dec_in = torch.full((1, 1), sot_id, dtype=torch.long, device=self.device)
            logits0 = self.asr_model(encoder_outputs=enc_out, decoder_input_ids=dec_in).logits[:, 0, :]
            is_vi = bool((logits0[0, self._vi_token_id] >= logits0[0, self._en_token_id]).item())
            whisper_lang = "vietnamese" if is_vi else "english"
            lang_code = "vi" if is_vi else "en"

        gen_kwargs = {
            "encoder_outputs": enc_out,
            "task": "transcribe",
            "num_beams": 1,
            "do_sample": False,
            "no_repeat_ngram_size": 3,
            "max_new_tokens": 48,
        }
        if whisper_lang is not None:
            gen_kwargs["language"] = whisper_lang

        gen_ids = self.asr_model.generate(**gen_kwargs)
        txt = self.asr_processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
        clean_txt = " ".join(str(txt).strip().split())
        if not clean_txt:
            return "", None
        return clean_txt, (lang_code or self._infer_text_language(clean_txt))

    @torch.inference_mode()
    def _decode_asr_from_encoder(self, asr_last_hidden: torch.Tensor) -> str:
        """Decode VI/EN constrained transcript from precomputed Whisper encoder hidden states."""
        txt, _ = self._decode_asr_from_encoder_with_lang(asr_last_hidden)
        return txt

    @torch.inference_mode()
    def _transcribe_chunks_with_lang(
        self, chunks: List[torch.Tensor]
    ) -> Tuple[str, Optional[str]]:
        if self.asr_model is None or self.asr_processor is None:
            return "", None
        texts = []
        detected_lang: Optional[str] = None
        for chunk in chunks[:2]:
            arr = chunk.detach().cpu().numpy()[:WHISPER_CHUNK_SAMPLES]
            feats = self.asr_processor(arr, sampling_rate=16000, return_tensors="pt").input_features.to(self.device)
            asr_out = self.asr_model.model.encoder(feats, return_dict=True)
            txt, lang_code = self._decode_asr_from_encoder_with_lang(asr_out.last_hidden_state)
            if txt:
                texts.append(txt)
                if detected_lang is None and lang_code is not None:
                    detected_lang = lang_code
        full_txt = " ".join(texts).strip()
        return full_txt, (detected_lang if full_txt else None)

    @torch.inference_mode()
    def _transcribe_chunks(self, chunks: List[torch.Tensor]) -> str:
        txt, _ = self._transcribe_chunks_with_lang(chunks)
        return txt

    @torch.inference_mode()
    def _score_text_vec(self, text_vec: torch.Tensor) -> Optional[Dict[str, Any]]:
        """Score a precomputed XLM-RoBERTa text embedding via the calibrated Text Emotion Head."""
        self._load_text_head_if_available()
        if self.text_head is None:
            return None
        feat = (
            self.net.fusion.text_proj(text_vec)
            if self.text_head["feature_space"] == "text_proj_256"
            else text_vec
        )
        logits = (
            torch.matmul(feat, self.text_head["weight"].t()) + self.text_head["bias"]
        ) / self.text_head["temperature"]
        probs = torch.softmax(logits.float(), dim=-1)[0].cpu().numpy()
        labels = self.text_head["labels"]
        idx = int(np.argmax(probs))
        emo_label = labels[idx]
        standard_map = {"neu": "neutral", "ang": "angry", "hap": "happy", "sad": "sad"}
        return {
            "label": emo_label,
            "standard_label": standard_map.get(emo_label, emo_label),
            "confidence": round(float(probs[idx]), 4),
            "probabilities": {name: round(float(p), 4) for name, p in zip(labels, probs)},
            "model": "xlmr_text_emotion_head",
        }

    @torch.inference_mode()
    def predict_text_only(self, text: str) -> Dict[str, Any]:
        """Predict 4-class emotion purely from spoken/typed text using fine-tuned XLM-RoBERTa."""
        clean_text = " ".join(str(text or "").strip().split())
        if not clean_text:
            return {
                "transcript": "",
                "detected_language": None,
                "text_emotion": None,
                "reason": "empty_transcript",
            }
        self._load_text_head_if_available()
        detected_lang = self._infer_text_language(clean_text)
        if self.tokenizer is None or self.text_head is None:
            return {
                "transcript": clean_text,
                "detected_language": detected_lang,
                "text_emotion": None,
                "reason": "text_head_unavailable",
            }
        tok = self.tokenizer(
            [clean_text],
            padding=True,
            truncation=True,
            max_length=96,
            return_tensors="pt",
        )
        text_vec = self.net.encode_text(
            tok["input_ids"].to(self.device),
            tok["attention_mask"].to(self.device),
        )
        return {
            "transcript": clean_text,
            "detected_language": detected_lang,
            "text_emotion": self._score_text_vec(text_vec),
            "reason": None,
        }

    @staticmethod
    def _apply_calibration(
        emo_logits: np.ndarray,
        stress_logits: np.ndarray,
        stress_index: int,
        calibration: Optional[dict],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Apply Temperature Scaling + Logit Adjustment + Coupled Stress Calibration."""
        if not calibration:
            e_exp = np.exp(emo_logits - np.max(emo_logits))
            emo_probs = e_exp / np.sum(e_exp)
            s_exp = np.exp(stress_logits - np.max(stress_logits))
            st_probs = s_exp / np.sum(s_exp)
            return emo_probs.astype(np.float32), st_probs.astype(np.float32)

        t_emo = max(0.25, float(calibration.get("temp_mm_emo", 1.0)))
        t_st = max(0.25, float(calibration.get("temp_mm_stress", 1.0)))
        bias = np.asarray(calibration.get("emo_logit_bias", [0.0, 0.0, 0.0, 0.0]), dtype=np.float64)
        w_st = np.asarray(calibration.get("stress_blend_weights", [1.0, 0.0]), dtype=np.float64)
        delta = float(calibration.get("stress_logit_delta", 0.0))

        scaled_e = emo_logits.astype(np.float64) / t_emo
        scaled_e = scaled_e - np.max(scaled_e)
        logp_e = scaled_e - np.log(np.sum(np.exp(scaled_e)))
        adj_e = logp_e + bias
        adj_e = adj_e - np.max(adj_e)
        emo_probs = np.exp(adj_e) / np.sum(np.exp(adj_e))

        scaled_s = stress_logits.astype(np.float64) / t_st
        scaled_s = scaled_s - np.max(scaled_s)
        s_probs_raw = np.exp(scaled_s) / np.sum(np.exp(scaled_s))
        p_head = float(np.clip(s_probs_raw[stress_index], 1e-5, 1.0 - 1e-5))
        p_imp = float(np.clip(emo_probs[1] + emo_probs[3], 1e-5, 1.0 - 1e-5))

        logit_head = np.log(p_head / (1.0 - p_head))
        logit_imp = np.log(p_imp / (1.0 - p_imp))
        comb_logit = float(w_st[0] * logit_head + w_st[1] * logit_imp + delta)
        p_stress = float(1.0 / (1.0 + np.exp(-np.clip(comb_logit, -30.0, 30.0))))

        st_probs = np.zeros(2, dtype=np.float32)
        st_probs[stress_index] = p_stress
        st_probs[1 - stress_index] = 1.0 - p_stress
        return emo_probs.astype(np.float32), st_probs

    @torch.inference_mode()
    def predict_multimodal(
        self,
        waveform: torch.Tensor,
        acoustic_features: Optional[np.ndarray] = None,
        sample_rate: int = 16000,
        transcript_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run single unified forward pass returning calibrated emotion, stress, and transcript."""
        wav = waveform.flatten().float().cpu()
        total_samples = int(wav.numel())
        if total_samples == 0:
            raise ValueError("Cannot run MultimodalEmotionStressModel on an empty waveform")

        chunks = self._chunk_waveform(wav, sample_rate)
        need_live_asr = (
            transcript_override is None
            and self.asr_model is not None
            and self.asr_processor is not None
        )

        # 1. Audio tower (+ shared frozen prefix ASR on first 2 chunks when live ASR is active)
        pooled_list = []
        weights = []
        live_texts: List[str] = []
        detected_lang: Optional[str] = None

        for c_idx, chunk in enumerate(chunks):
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

            if need_live_asr and c_idx < 2:
                asr_out = self.asr_model.model.encoder(
                    feats, output_hidden_states=(self.shared_whisper_prefix > 0), return_dict=True
                )
                txt, chunk_lang = self._decode_asr_from_encoder_with_lang(asr_out.last_hidden_state)
                if txt:
                    live_texts.append(txt)
                    if detected_lang is None and chunk_lang is not None:
                        detected_lang = chunk_lang
                if self.shared_whisper_prefix > 0 and asr_out.hidden_states is not None:
                    pooled = self.net.encode_audio_from_prefix(
                        asr_out.hidden_states, self.shared_whisper_prefix, rel_len
                    )
                else:
                    pooled = self.net.encode_audio(feats, rel_len)
            else:
                pooled = self.net.encode_audio(feats, rel_len)

            pooled_list.append(pooled)
            weights.append(float(chunk.numel()))

        if len(pooled_list) == 1:
            audio_vec = pooled_list[0]
        else:
            w_t = torch.tensor(weights, dtype=torch.float32, device=self.device)
            w_t = (w_t / w_t.sum()).view(-1, 1, 1)
            audio_vec = (torch.stack(pooled_list, dim=0) * w_t).sum(dim=0)

        # 2. Text tower via Whisper ASR + fine-tuned XLM-RoBERTa
        if transcript_override is not None:
            transcript = " ".join(transcript_override.strip().split())
            detected_lang = self._infer_text_language(transcript) if transcript else None
        elif need_live_asr:
            transcript = " ".join(live_texts).strip()
            if not transcript:
                detected_lang = None
        else:
            transcript, detected_lang = self._transcribe_chunks_with_lang(chunks)

        text_emotion: Optional[Dict[str, Any]] = None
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
            text_emotion = self._score_text_vec(text_vec)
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

        # 4. Gated Multimodal Fusion -> Dual heads + Post-hoc Calibration (unchanged fused path)
        shared = self.net.fusion(audio_vec, text_vec, aux_t, has_text)
        emo_logits_np = self.net.emotion_head(shared)[0].float().cpu().numpy()
        stress_logits_np = self.net.stress_head(shared)[0].float().cpu().numpy()

        emo_probs, stress_probs = self._apply_calibration(
            emo_logits_np, stress_logits_np, self.stress_index, self.calibration
        )

        # 5. Audio-only branch (valid trained path: text_dropout=0.25 -> has_text=0)
        if float(has_text.item()) > 0.5:
            zero_text = torch.zeros_like(text_vec)
            zero_has_text = torch.zeros((1, 1), dtype=torch.float32, device=self.device)
            shared_ao = self.net.fusion(audio_vec, zero_text, aux_t, zero_has_text)
            ao_emo_logits = self.net.emotion_head(shared_ao)[0].float().cpu().numpy()
            ao_st_logits = self.net.stress_head(shared_ao)[0].float().cpu().numpy()
            ao_emo_probs, _ = self._apply_calibration(
                ao_emo_logits, ao_st_logits, self.stress_index, self.calibration
            )
        else:
            ao_emo_probs = emo_probs

        standard_map = {"neu": "neutral", "ang": "angry", "hap": "happy", "sad": "sad"}
        ao_idx = int(np.argmax(ao_emo_probs))
        ao_label = self.emotion_labels[ao_idx]
        audio_only_emotion = {
            "label": ao_label,
            "standard_label": standard_map.get(ao_label, ao_label),
            "confidence": round(float(ao_emo_probs[ao_idx]), 4),
            "probabilities": {
                name: round(float(p), 4) for name, p in zip(self.emotion_labels, ao_emo_probs)
            },
            "model": f"{self.model_name}_audio_only",
        }

        emo_idx = int(np.argmax(emo_probs))
        stress_pred_idx = int(np.argmax(stress_probs))
        emo_label = self.emotion_labels[emo_idx]

        return {
            "transcript": transcript,
            "detected_language": detected_lang if transcript else None,
            "text_emotion": text_emotion,
            "audio_only_emotion": audio_only_emotion,
            "raw_emo_logits": emo_logits_np.tolist(),
            "raw_stress_logits": stress_logits_np.tolist(),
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
            transcript_override="",
        )
        return res["stress"]
