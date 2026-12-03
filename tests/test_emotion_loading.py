"""Unit & Integration Tests for Emotion Model Weight Repair and Uncertain-Band Acoustic Safeguard."""

import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.acoustic_extractor import AcousticExtractor
from src.pipeline import StressAnalysisPipeline, _POS_CONV_REMAP


def _create_calm_voiced_wav(path: str, duration_s: float = 2.0, sr: int = 16000, f0: float = 140.0):
    t = np.linspace(0, duration_s, int(duration_s * sr), endpoint=False)
    sig = (
        0.5 * np.sin(2 * np.pi * f0 * t)
        + 0.25 * np.sin(2 * np.pi * 2 * f0 * t)
        + 0.10 * np.sin(2 * np.pi * 3 * f0 * t)
    ).astype(np.float32)
    sf.write(path, sig, sr)


def test_uncertain_band_safeguard_logic():
    """Verify Acoustic Safeguard only fires in [safeguard_min_score, safeguard_max_score)."""
    print("\n1️⃣ Kiểm thử unit test Acoustic Safeguard theo vùng lưỡng lự (không cần nạp model)...")

    def _make_stub_pipeline(mock_stress_prob: float, all_valid: bool = True):
        p = StressAnalysisPipeline.__new__(StressAnalysisPipeline)
        p.device = "cpu"
        p.sample_rate = 16000
        p.baseline_dir = tempfile.gettempdir()
        p.enable_enhancer = False
        p.enhancer = None
        p.speaker_similarity_threshold = 0.50
        p.speaker_identification_threshold = 0.60
        p.stress_threshold = 50.0
        p.high_stress_threshold = 70.0
        p.zscore_alert_threshold = 1.5
        p.max_audio_seconds = 300.0
        p.acoustic_safeguard_enabled = True
        p.safeguard_min_score = 50.0
        p.safeguard_max_score = 70.0
        p.emotion_sad_safeguard_enabled = False
        p.emotion_model = None
        p.calibrator = None
        p.acoustic_extractor = SimpleNamespace(
            extract_features_with_quality=lambda path: {
                "metrics": {
                    "f0_mean": 135.0,
                    "f0_std": 18.0,
                    "jitter_percent": 0.85 if all_valid else None,
                    "shimmer_percent": 4.20 if all_valid else None,
                    "hnr_db": 16.5 if all_valid else None,
                },
                "quality": {
                    "voiced_frames": 140,
                    "total_frames": 200,
                    "voiced_fraction": 0.70,
                    "valid_flags": {
                        "f0": True,
                        "jitter": all_valid,
                        "shimmer": all_valid,
                        "hnr": all_valid,
                    },
                    "all_valid": all_valid,
                },
            },
            get_feature_vector=lambda path, features=None: np.array(
                [135.0, 18.0, 0.85, 4.20, 16.5], dtype=np.float32
            ),
        )
        p.stress_model = SimpleNamespace(
            predict=lambda waveform, fvec, sample_rate=16000: {
                "stress_probability": mock_stress_prob,
                "confidence": max(mock_stress_prob, 1.0 - mock_stress_prob),
                "predicted_label": "stress" if mock_stress_prob >= 0.5 else "normal",
                "analyzed_duration_seconds": 2.0,
                "chunks_used": 1,
            }
        )
        return p

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = tmp.name

    try:
        _create_calm_voiced_wav(wav_path)

        # Case A: High-confidence stress (95%) with calm acoustics -> MUST NOT override to CALM
        p_high = _make_stub_pipeline(0.95)
        res_high = p_high.analyze(wav_path, user_id=None, verify_speaker=False)
        assert res_high["assessment"]["method"] == "trained_hybrid_model", res_high["assessment"]
        assert res_high["assessment"]["safeguard_applied"] is False
        assert res_high["assessment"]["status"] == "HIGH_STRESS"
        assert res_high["assessment"]["stress_score"] == 95.0
        print("✅ [Safeguard] Dự đoán tự tin cao (95%) không bị đè xuống CALM.")

        # Case B: Uncertain band (60%) with calm acoustics -> SHOULD trigger safeguard
        p_mid = _make_stub_pipeline(0.60)
        res_mid = p_mid.analyze(wav_path, user_id=None, verify_speaker=False)
        assert res_mid["assessment"]["method"] == "acoustic_safeguard_hybrid", res_mid["assessment"]
        assert res_mid["assessment"]["safeguard_applied"] is True
        assert res_mid["assessment"]["status"] == "CALM"
        assert 25.0 <= res_mid["assessment"]["stress_score"] <= 35.0
        print("✅ [Safeguard] Vùng lưỡng lự (60%) + âm học ổn định được điều chỉnh về CALM.")

        # Case C: Below threshold (30%) -> stays trained_hybrid_model CALM
        p_low = _make_stub_pipeline(0.30)
        res_low = p_low.analyze(wav_path, user_id=None, verify_speaker=False)
        assert res_low["assessment"]["method"] == "trained_hybrid_model"
        assert res_low["assessment"]["safeguard_applied"] is False
        assert res_low["assessment"]["status"] == "CALM"
        print("✅ [Safeguard] Dưới ngưỡng (30%) giữ nguyên trained_hybrid_model.")

        # Case D: Uncertain band (60%) with invalid acoustic quality -> MUST NOT trigger safeguard
        p_bad = _make_stub_pipeline(0.60, all_valid=False)
        res_bad = p_bad.analyze(wav_path, user_id=None, verify_speaker=False)
        assert res_bad["assessment"]["status"] == "INSUFFICIENT_AUDIO"
        assert res_bad["assessment"]["safeguard_applied"] is False
        print("✅ [Safeguard] Chất lượng âm học không đạt -> INSUFFICIENT_AUDIO, không kích hoạt safeguard.")
    finally:
        if os.path.exists(wav_path):
            os.remove(wav_path)


def test_emotion_pos_conv_repair_and_tensor_inference():
    """Verify IEMOCAP wav2vec2 pos_conv_embed weights match checkpoint and classify_batch works."""
    print("\n2️⃣ Kiểm thử vá trọng số pos_conv_embed & suy luận tensor cho Emotion IEMOCAP...")
    ckpt_path = Path("pretrained_models/emotion-recognition-wav2vec2-IEMOCAP/wav2vec2.ckpt")
    if not ckpt_path.is_file():
        print("⚠️ Không tìm thấy wav2vec2.ckpt cục bộ; bỏ qua phần kiểm thử tích hợp.")
        return

    pipeline = StressAnalysisPipeline.from_config("configs/hparams_inference.yaml")
    assert pipeline.emotion_model is not None, f"Emotion model failed to load: {pipeline.emotion_load_error}"

    w2v_state = pipeline.emotion_model.mods.wav2vec2.state_dict()
    ckpt_state = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)

    for old_key, new_key in _POS_CONV_REMAP.items():
        if new_key in w2v_state:
            assert pipeline.emotion_pos_conv_repaired is True
            assert torch.equal(w2v_state[new_key].detach().cpu(), ckpt_state[old_key]), (
                f"Trọng số {new_key} chưa khớp với {old_key} trong checkpoint!"
            )
        else:
            assert old_key in w2v_state
            assert torch.equal(w2v_state[old_key].detach().cpu(), ckpt_state[old_key])
    print("✅ [Emotion Repair] Trọng số pos_conv_embed khớp 100% với wav2vec2.ckpt.")

    # Verify tensor inference returns valid 4-class distribution summing to ~1.0
    sample_wav = "data/raw/RAVDESS/Actor_21/03-01-01-01-01-01-21.wav"
    if os.path.isfile(sample_wav):
        waveform, _, tmp = pipeline._validate_and_prepare_audio(sample_wav)
        try:
            res = pipeline._classify_emotion(waveform)
            assert res is not None
            probs = res["probabilities"]
            assert set(probs.keys()) == {"neu", "ang", "hap", "sad"}, f"Unexpected labels: {probs}"
            prob_sum = sum(probs.values())
            assert abs(prob_sum - 1.0) < 0.02, f"Sum of probabilities != 1.0: {prob_sum}"
            print(f"✅ [Emotion Tensor Inference] {sample_wav} -> {res}")
        finally:
            if tmp and os.path.exists(tmp):
                os.remove(tmp)


if __name__ == "__main__":
    test_uncertain_band_safeguard_logic()
    test_emotion_pos_conv_repair_and_tensor_inference()
    print("\n🎉 TẤT CẢ KIỂM THỬ EMOTION REPAIR & SAFEGUARD ĐÃ VƯỢT QUA!")
