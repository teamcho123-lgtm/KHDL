"""Generate a 100-sample labeled Vietnamese test dataset from a user's voice recording.

Splits clean Vietnamese utterances from the source recording (leaving a disjoint
segment for `baseline_calm.wav`) and applies physically grounded Praat TD-PSOLA
prosody & laryngeal vocal-effort transformations to create 4 balanced classes:
  - calm            (25 samples) -> stress_label='normal', expected_status='CALM'
  - neutral         (25 samples) -> stress_label='normal', expected_status='CALM'
  - moderate_stress (25 samples) -> stress_label='stress', expected_status='MODERATE_STRESS'
  - high_stress     (25 samples) -> stress_label='stress', expected_status='HIGH_STRESS'

Every generated WAV (16 kHz mono PCM) is verified with AcousticExtractor
(`all_valid=True`) and optionally scored with ECAPA-TDNN against `baseline_calm.wav`.
"""

import argparse
import csv
import json
import os
import random
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import av
import librosa
import numpy as np
import parselmouth
from parselmouth.praat import call
from scipy import signal as sp_signal
import soundfile as sf
import torch
import torchaudio

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.acoustic_extractor import AcousticExtractor


def decode_audio_to_16k_mono(audio_path: str, target_sr: int = 16000) -> np.ndarray:
    """Decode WAV/AAC/MP3/M4A/etc. into float32 mono array at target_sr."""
    if not os.path.isfile(audio_path):
        raise FileNotFoundError(f"Source audio not found: {audio_path}")

    mono = None
    orig_sr = None

    try:
        data, sr = sf.read(audio_path, dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
        orig_sr = int(sr)
    except Exception:
        with av.open(audio_path) as container:
            if not container.streams.audio:
                raise ValueError("Source file has no audio stream")
            stream = container.streams.audio[0]
            orig_sr = int(stream.rate or target_sr)
            chunks = []
            for frame in container.decode(stream):
                arr = frame.to_ndarray()
                if arr.ndim == 2:
                    channels = int(stream.channels or arr.shape[0] or 1)
                    if arr.shape[0] == 1 and channels > 1 and arr.shape[1] % channels == 0:
                        arr = arr.reshape(-1, channels).T
                    chunk = arr.mean(axis=0).astype(np.float32)
                else:
                    chunk = arr.astype(np.float32).ravel()
                chunks.append(chunk)
            mono = np.concatenate(chunks, axis=0)

    if mono is None or mono.size == 0:
        raise ValueError("Decoded audio is empty")

    # Normalize if integer-scaled
    peak = float(np.max(np.abs(mono)))
    if peak > 1.5:
        mono = mono / peak

    if orig_sr != target_sr:
        tensor = torch.from_numpy(mono.astype(np.float32).copy())
        resampled = torchaudio.functional.resample(
            tensor, orig_freq=orig_sr, new_freq=target_sr
        )
        mono = resampled.numpy().astype(np.float32)

    return mono


def apply_fade(audio: np.ndarray, sr: int, fade_ms: float = 15.0) -> np.ndarray:
    """Apply smooth cosine fade-in/fade-out to avoid boundary clicks."""
    n = int(sr * fade_ms / 1000.0)
    if n <= 1 or len(audio) < 2 * n:
        return audio.copy()
    out = audio.copy()
    ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n, dtype=np.float32)))
    out[:n] *= ramp
    out[-n:] *= ramp[::-1]
    return out


def normalize_peak_rms(
    audio: np.ndarray, target_rms: float = 0.085, max_peak: float = 0.92
) -> np.ndarray:
    """Scale signal to target RMS while safely preventing clipping."""
    out = audio.astype(np.float32).copy()
    out -= float(np.mean(out))
    rms = float(np.sqrt(np.mean(out ** 2)))
    if rms > 1e-7:
        out = out * (target_rms / rms)
    peak = float(np.max(np.abs(out)))
    if peak > max_peak:
        out = out * (max_peak / peak)
    return out


def extract_speech_segments(
    audio: np.ndarray,
    sr: int,
    start_offset_sec: float,
    min_dur: float = 2.4,
    max_dur: float = 4.8,
) -> List[Tuple[float, float, np.ndarray]]:
    """Split continuous Vietnamese recording into natural utterance-sized chunks."""
    start_sample = int(start_offset_sec * sr)
    tail = audio[start_sample:]

    intervals = librosa.effects.split(tail, top_db=28, frame_length=2048, hop_length=512)
    if len(intervals) == 0:
        raise ValueError("No non-silent speech intervals detected in source recording")

    # Merge adjacent intervals separated by short natural pauses (< 0.45s) up to max_dur
    merged: List[List[int]] = []
    max_gap = int(0.45 * sr)
    min_samples = int(min_dur * sr)
    max_samples = int(max_dur * sr)
    target_samples = int(3.4 * sr)

    for s, e in intervals:
        s_int, e_int = int(s), int(e)
        if not merged:
            merged.append([s_int, e_int])
            continue
        prev_s, prev_e = merged[-1]
        gap = s_int - prev_e
        combined_len = e_int - prev_s
        if (prev_e - prev_s < min_samples and combined_len <= max_samples) or (
            gap <= max_gap and combined_len <= target_samples
        ):
            merged[-1][1] = e_int
        else:
            merged.append([s_int, e_int])

    # Split any overly long merged segment at lowest-energy local dips
    final_bounds: List[Tuple[int, int]] = []
    for s, e in merged:
        length = e - s
        if length < min_samples:
            continue
        if length <= max_samples:
            final_bounds.append((s, e))
            continue

        cursor = s
        while e - cursor > max_samples:
            search_lo = cursor + int(2.6 * sr)
            search_hi = min(cursor + max_samples, e - int(1.6 * sr))
            if search_hi <= search_lo:
                break
            # Pick 50ms frame with lowest RMS energy as natural pause boundary
            step = int(0.05 * sr)
            best_pos = search_lo
            best_energy = float("inf")
            for pos in range(search_lo, search_hi, step):
                win = tail[pos : pos + step]
                energy = float(np.mean(win ** 2))
                if energy < best_energy:
                    best_energy = energy
                    best_pos = pos + step // 2
            final_bounds.append((cursor, best_pos))
            cursor = best_pos
        if e - cursor >= min_samples:
            final_bounds.append((cursor, e))

    segments: List[Tuple[float, float, np.ndarray]] = []
    pad = int(0.08 * sr)
    for s, e in final_bounds:
        s_pad = max(0, s - pad)
        e_pad = min(len(tail), e + pad)
        seg = apply_fade(tail[s_pad:e_pad], sr, fade_ms=15.0)
        abs_s = (start_sample + s_pad) / float(sr)
        abs_e = (start_sample + e_pad) / float(sr)
        segments.append((round(abs_s, 2), round(abs_e, 2), seg))

    return segments


def apply_high_shelf_effort(
    audio: np.ndarray, sr: int, gain_db: float, cutoff_hz: float = 1500.0
) -> np.ndarray:
    """Simulate vocal effort / Lombard spectral tilt by boosting upper speech band."""
    if abs(gain_db) < 0.1:
        return audio.copy()
    sos = sp_signal.butter(2, cutoff_hz / (0.5 * sr), btype="highpass", output="sos")
    high_band = sp_signal.sosfiltfilt(sos, audio.astype(np.float64)).astype(np.float32)
    linear_boost = (10.0 ** (gain_db / 20.0)) - 1.0
    return audio + linear_boost * high_band


def add_pink_noise(audio: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add soft room-like pink noise at target SNR (dB)."""
    n = len(audio)
    white = rng.standard_normal(n).astype(np.float64)
    # 1/f spectral shaping
    freqs = np.fft.rfftfreq(n)
    spec = np.fft.rfft(white)
    scale = np.ones_like(freqs)
    scale[1:] = 1.0 / np.sqrt(freqs[1:])
    pink = np.fft.irfft(spec * scale, n=n).astype(np.float32)
    sig_rms = float(np.sqrt(np.mean(audio ** 2)))
    noise_rms = float(np.sqrt(np.mean(pink ** 2)))
    if sig_rms < 1e-7 or noise_rms < 1e-7:
        return audio.copy()
    target_noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    return audio + pink * (target_noise_rms / noise_rms)


def add_breathiness(
    audio: np.ndarray, sr: int, snr_db: float, rng: np.random.Generator
) -> np.ndarray:
    """Add speech-envelope-modulated aspiration noise (reduces HNR naturally)."""
    n = len(audio)
    # Band-limited aspiration noise (800 - 5500 Hz)
    white = rng.standard_normal(n).astype(np.float64)
    sos = sp_signal.butter(
        3, [800.0 / (0.5 * sr), 5500.0 / (0.5 * sr)], btype="bandpass", output="sos"
    )
    asp = sp_signal.sosfiltfilt(sos, white).astype(np.float32)

    # Smooth amplitude envelope of voiced speech
    env_win = max(1, int(0.025 * sr))
    kernel = np.ones(env_win, dtype=np.float32) / float(env_win)
    env = np.convolve(np.abs(audio), kernel, mode="same")
    env_max = float(np.max(env))
    if env_max > 1e-7:
        env = env / env_max
    asp_mod = asp * (0.25 + 0.75 * env)

    sig_rms = float(np.sqrt(np.mean(audio ** 2)))
    asp_rms = float(np.sqrt(np.mean(asp_mod ** 2)))
    if sig_rms < 1e-7 or asp_rms < 1e-7:
        return audio.copy()
    target_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    return audio + asp_mod * (target_rms / asp_rms)


def apply_am_microtremor(
    audio: np.ndarray,
    sr: int,
    depth: float,
    freq_hz: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply laryngeal amplitude micro-tremor + cycle-to-cycle flutter (raises shimmer realistically)."""
    if depth <= 0.0:
        return audio.copy()
    n = len(audio)
    t = np.arange(n, dtype=np.float32) / float(sr)
    phase = float(rng.uniform(0.0, 2.0 * np.pi))

    # Slow vocal tremor (6-12 Hz) + glottal cycle-scale amplitude flutter (25-65 Hz)
    slow_tremor = np.sin(2.0 * np.pi * freq_hz * t + phase)
    white = rng.standard_normal(n).astype(np.float64)
    sos = sp_signal.butter(
        2, [25.0 / (0.5 * sr), 65.0 / (0.5 * sr)], btype="bandpass", output="sos"
    )
    flutter = sp_signal.sosfiltfilt(sos, white).astype(np.float32)
    f_std = float(np.std(flutter))
    if f_std > 1e-7:
        flutter = np.clip(flutter / (2.5 * f_std), -1.0, 1.0)

    mod = 1.0 + depth * (0.35 * slow_tremor + 0.85 * flutter)
    mod = np.clip(mod, 0.55, 1.45).astype(np.float32)
    return (audio * mod).astype(np.float32)


def transform_with_praat_psola(
    audio: np.ndarray,
    sr: int,
    pitch_factor: float = 1.0,
    pitch_range_factor: float = 1.0,
    duration_factor: float = 1.0,
    fm_tremor_hz: float = 0.0,
    fm_rate_hz: float = 8.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Transform pitch, pitch-dynamics, speaking rate & FM jitter via Praat TD-PSOLA.

    Preserves the speaker's vocal tract formants (speaker identity) while modifying
    laryngeal F0, pitch range, speaking rate, and cycle-to-cycle pitch perturbation.
    """
    if (
        abs(pitch_factor - 1.0) < 1e-3
        and abs(pitch_range_factor - 1.0) < 1e-3
        and abs(duration_factor - 1.0) < 1e-3
        and fm_tremor_hz <= 0.0
    ):
        return audio.copy()

    rng = rng or np.random.default_rng(0)
    sound = parselmouth.Sound(audio.astype(np.float64), sampling_frequency=float(sr))
    manipulation = call(sound, "To Manipulation", 0.01, 75.0, 500.0)

    # 1. PitchTier manipulation (F0 shift + F0 range expansion + subtle FM micro-tremor)
    pitch_tier = call(manipulation, "Extract pitch tier")
    num_pts = int(call(pitch_tier, "Get number of points"))
    if num_pts >= 3:
        times = np.array(
            [float(call(pitch_tier, "Get time from index", i)) for i in range(1, num_pts + 1)],
            dtype=np.float64,
        )
        freqs = np.array(
            [float(call(pitch_tier, "Get value at index", i)) for i in range(1, num_pts + 1)],
            dtype=np.float64,
        )
        median_f0 = float(np.median(freqs))
        phase = float(rng.uniform(0.0, 2.0 * np.pi))

        new_pitch_tier = call(
            "Create PitchTier", "modified", float(sound.xmin), float(sound.xmax)
        )
        for idx, (t, f) in enumerate(zip(times, freqs)):
            f_new = (median_f0 * pitch_factor) + (f - median_f0) * pitch_factor * pitch_range_factor
            if fm_tremor_hz > 0.0:
                trem = fm_tremor_hz * np.sin(2.0 * np.pi * fm_rate_hz * t + phase)
                jitter_step = float(rng.normal(0.0, fm_tremor_hz * 0.55))
                f_new += trem + jitter_step
            f_new = float(np.clip(f_new, 78.0, 420.0))
            call(new_pitch_tier, "Add point", float(t), f_new)

        call([manipulation, new_pitch_tier], "Replace pitch tier")

    # 2. DurationTier manipulation (speaking rate)
    if abs(duration_factor - 1.0) >= 1e-3:
        dur_tier = call(
            "Create DurationTier", "modified", float(sound.xmin), float(sound.xmax)
        )
        call(dur_tier, "Add point", float(sound.xmin), float(duration_factor))
        call(dur_tier, "Add point", float(sound.xmax), float(duration_factor))
        call([manipulation, dur_tier], "Replace duration tier")

    resynth = call(manipulation, "Get resynthesis (overlap-add)")
    out = np.asarray(resynth.values[0], dtype=np.float32)
    return apply_fade(out, sr, fade_ms=15.0)


def synthesize_variant(
    base_audio: np.ndarray,
    sr: int,
    sub_label: str,
    sample_idx_in_class: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Generate one labeled acoustic variant from a clean Vietnamese voice segment."""
    params: Dict[str, Any] = {"sub_label": sub_label}

    if sub_label == "calm":
        # First 15 calm samples are pure unaltered voice segments (except gentle RMS leveling)
        if sample_idx_in_class < 15:
            out = normalize_peak_rms(
                base_audio, target_rms=float(rng.uniform(0.075, 0.095))
            )
            params["mode"] = "original_clean"
            return out, params

        pitch_factor = float(rng.uniform(0.97, 1.02))
        dur_factor = float(rng.uniform(0.98, 1.04))
        out = transform_with_praat_psola(
            base_audio, sr, pitch_factor=pitch_factor, duration_factor=dur_factor, rng=rng
        )
        out = normalize_peak_rms(out, target_rms=float(rng.uniform(0.070, 0.095)))
        params.update(
            {
                "mode": "mild_calm_variation",
                "pitch_factor": round(pitch_factor, 3),
                "duration_factor": round(dur_factor, 3),
            }
        )
        return out, params

    if sub_label == "neutral":
        pitch_factor = float(rng.uniform(0.96, 1.05))
        pitch_range = float(rng.uniform(0.96, 1.07))
        dur_factor = float(rng.uniform(0.95, 1.05))
        snr_db = float(rng.uniform(28.0, 36.0))
        out = transform_with_praat_psola(
            base_audio,
            sr,
            pitch_factor=pitch_factor,
            pitch_range_factor=pitch_range,
            duration_factor=dur_factor,
            rng=rng,
        )
        out = add_pink_noise(out, snr_db=snr_db, rng=rng)
        out = normalize_peak_rms(out, target_rms=float(rng.uniform(0.070, 0.100)))
        params.update(
            {
                "mode": "neutral_room_variation",
                "pitch_factor": round(pitch_factor, 3),
                "pitch_range_factor": round(pitch_range, 3),
                "duration_factor": round(dur_factor, 3),
                "room_snr_db": round(snr_db, 1),
            }
        )
        return out, params

    if sub_label == "moderate_stress":
        pitch_factor = float(rng.uniform(1.09, 1.15))
        pitch_range = float(rng.uniform(1.12, 1.24))
        dur_factor = float(rng.uniform(0.89, 0.95))
        fm_tremor_hz = float(rng.uniform(2.8, 4.5))
        fm_rate_hz = float(rng.uniform(6.5, 10.0))
        am_depth = float(rng.uniform(0.14, 0.21))
        high_shelf_db = float(rng.uniform(0.5, 1.3))
        breath_snr_db = float(rng.uniform(24.0, 29.0))

        out = transform_with_praat_psola(
            base_audio,
            sr,
            pitch_factor=pitch_factor,
            pitch_range_factor=pitch_range,
            duration_factor=dur_factor,
            fm_tremor_hz=fm_tremor_hz,
            fm_rate_hz=fm_rate_hz,
            rng=rng,
        )
        out = apply_am_microtremor(out, sr, depth=am_depth, freq_hz=fm_rate_hz, rng=rng)
        out = apply_high_shelf_effort(out, sr, gain_db=high_shelf_db)
        out = add_breathiness(out, sr, snr_db=breath_snr_db, rng=rng)
        out = normalize_peak_rms(out, target_rms=float(rng.uniform(0.095, 0.125)))
        params.update(
            {
                "mode": "psola_moderate_arousal",
                "pitch_factor": round(pitch_factor, 3),
                "pitch_range_factor": round(pitch_range, 3),
                "duration_factor": round(dur_factor, 3),
                "fm_tremor_hz": round(fm_tremor_hz, 2),
                "am_depth": round(am_depth, 3),
                "high_shelf_db": round(high_shelf_db, 1),
                "breath_snr_db": round(breath_snr_db, 1),
            }
        )
        return out, params

    if sub_label == "high_stress":
        pitch_factor = float(rng.uniform(1.16, 1.22))
        pitch_range = float(rng.uniform(1.24, 1.40))
        dur_factor = float(rng.uniform(0.85, 0.91))
        fm_tremor_hz = float(rng.uniform(4.8, 7.2))
        fm_rate_hz = float(rng.uniform(8.0, 12.0))
        am_depth = float(rng.uniform(0.22, 0.29))
        high_shelf_db = float(rng.uniform(1.0, 1.8))
        breath_snr_db = float(rng.uniform(21.0, 25.0))

        out = transform_with_praat_psola(
            base_audio,
            sr,
            pitch_factor=pitch_factor,
            pitch_range_factor=pitch_range,
            duration_factor=dur_factor,
            fm_tremor_hz=fm_tremor_hz,
            fm_rate_hz=fm_rate_hz,
            rng=rng,
        )
        out = apply_am_microtremor(out, sr, depth=am_depth, freq_hz=fm_rate_hz, rng=rng)
        out = apply_high_shelf_effort(out, sr, gain_db=high_shelf_db)
        out = add_breathiness(out, sr, snr_db=breath_snr_db, rng=rng)
        out = normalize_peak_rms(out, target_rms=float(rng.uniform(0.115, 0.145)))
        params.update(
            {
                "mode": "psola_high_arousal",
                "pitch_factor": round(pitch_factor, 3),
                "pitch_range_factor": round(pitch_range, 3),
                "duration_factor": round(dur_factor, 3),
                "fm_tremor_hz": round(fm_tremor_hz, 2),
                "am_depth": round(am_depth, 3),
                "high_shelf_db": round(high_shelf_db, 1),
                "breath_snr_db": round(breath_snr_db, 1),
            }
        )
        return out, params

    raise ValueError(f"Unknown sub_label: {sub_label}")


def build_dataset(
    source_audio: str,
    out_dir: str,
    speaker_id: str = "user_phuoc",
    seed: int = 2026,
    sample_rate: int = 16000,
    verify_speaker_ecapa: bool = True,
):
    rng = np.random.default_rng(seed)
    py_rng = random.Random(seed)

    out_path = Path(out_dir).resolve()
    wav_dir = out_path / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Generator] Loading source audio: {source_audio}")
    full_audio = decode_audio_to_16k_mono(source_audio, target_sr=sample_rate)
    total_dur = len(full_audio) / float(sample_rate)
    print(f"[Generator] Decoded {total_dur:.2f}s at {sample_rate} Hz mono")

    extractor = AcousticExtractor()

    # 1. Carve out disjoint baseline_calm.wav from 0.8s .. 17.0s
    baseline_start_s = 0.8
    baseline_end_s = 17.0
    baseline_seg = apply_fade(
        full_audio[int(baseline_start_s * sample_rate) : int(baseline_end_s * sample_rate)],
        sample_rate,
        fade_ms=20.0,
    )
    baseline_seg = normalize_peak_rms(baseline_seg, target_rms=0.085)
    baseline_wav_path = out_path / "baseline_calm.wav"
    sf.write(str(baseline_wav_path), baseline_seg, sample_rate, subtype="PCM_16")
    baseline_eval = extractor.extract_features_with_quality(str(baseline_wav_path))
    if not baseline_eval["quality"]["all_valid"]:
        raise RuntimeError(f"Baseline segment failed acoustic quality check: {baseline_eval}")
    print(
        f"[Generator] Saved baseline_calm.wav ({len(baseline_seg)/sample_rate:.2f}s) | "
        f"metrics={baseline_eval['metrics']} | voiced={baseline_eval['quality']['voiced_fraction']}"
    )

    # 2. Initialize optional ECAPA-TDNN speaker verifier early to filter clean source utterances
    calibrator = None
    baseline_emb = None
    if verify_speaker_ecapa:
        from src.speaker_calibrator import SpeakerCalibrator

        calibrator = SpeakerCalibrator(
            savedir=str(PROJECT_ROOT / "pretrained_models" / "spkrec-ecapa-voxceleb"),
            device="cpu",
        )
        baseline_emb = calibrator.extract_embedding(str(baseline_wav_path))

    # 3. Extract clean disjoint natural Vietnamese utterances from 17.5s onwards
    raw_segments = extract_speech_segments(
        full_audio, sample_rate, start_offset_sec=17.5, min_dur=2.4, max_dur=4.8
    )
    valid_segments: List[Tuple[float, float, np.ndarray]] = []
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        probe_path = tf.name
    try:
        for s_sec, e_sec, seg in raw_segments:
            sf.write(probe_path, seg, sample_rate, subtype="PCM_16")
            q = extractor.extract_features_with_quality(probe_path)
            if not (q["quality"]["all_valid"] and q["quality"]["voiced_fraction"] >= 0.25):
                continue
            if calibrator is not None and baseline_emb is not None:
                seg_sim = calibrator.compute_similarity(
                    calibrator.extract_embedding(probe_path), baseline_emb
                )
                if seg_sim < 0.55:
                    continue
            valid_segments.append((s_sec, e_sec, seg))
    finally:
        if os.path.exists(probe_path):
            os.remove(probe_path)

    print(
        f"[Generator] Found {len(valid_segments)} clean high-identity source segments "
        f"(out of {len(raw_segments)} raw segments) in [17.5s, {total_dur:.1f}s]"
    )
    if len(valid_segments) < 10:
        raise RuntimeError("Not enough valid voiced speech segments found in source audio")

    # 4. Generate exactly 100 labeled samples (25 per sub-class)
    class_plan = [
        ("calm", "normal", "CALM", 25),
        ("neutral", "normal", "CALM", 25),
        ("moderate_stress", "stress", "MODERATE_STRESS", 25),
        ("high_stress", "stress", "HIGH_STRESS", 25),
    ]

    manifest: Dict[str, Any] = {}
    csv_rows: List[Dict[str, Any]] = []
    global_idx = 0

    for sub_label, stress_label, expected_status, count in class_plan:
        # Cycle through shuffled source segments so every utterance is well-distributed
        seg_order = list(range(len(valid_segments)))
        py_rng.shuffle(seg_order)

        for i in range(count):
            global_idx += 1
            utt_id = f"{speaker_id}_{global_idx:03d}_{sub_label}"
            wav_file = wav_dir / f"{utt_id}.wav"

            # Keep best candidate that satisfies acoustic quality & speaker identity (>= 0.50)
            best_candidate = None
            min_target_sim = 0.50 if sub_label in ("moderate_stress", "high_stress") else 0.55
            for attempt in range(10):
                seg_idx = seg_order[(i + attempt * 7) % len(seg_order)]
                s_sec, e_sec, base_seg = valid_segments[seg_idx]
                variant, aug_params = synthesize_variant(
                    base_seg, sample_rate, sub_label, i, rng
                )
                sf.write(str(wav_file), variant, sample_rate, subtype="PCM_16")
                check = extractor.extract_features_with_quality(str(wav_file))
                dur = round(len(variant) / float(sample_rate), 2)
                if not (
                    check["quality"]["all_valid"]
                    and check["quality"]["voiced_fraction"] >= 0.22
                    and dur >= 1.5
                ):
                    continue

                sim_score: Optional[float] = None
                if calibrator is not None and baseline_emb is not None:
                    emb = calibrator.extract_embedding(str(wav_file))
                    sim_score = round(calibrator.compute_similarity(emb, baseline_emb), 4)

                cand = (variant, aug_params, check, dur, s_sec, e_sec, sim_score)
                if best_candidate is None or (
                    sim_score is not None
                    and best_candidate[6] is not None
                    and sim_score > best_candidate[6]
                ):
                    best_candidate = cand

                if sim_score is None or sim_score >= min_target_sim:
                    break

            if best_candidate is None:
                raise RuntimeError(f"Failed to generate valid audio for {utt_id}")

            variant, aug_params, check, dur, s_sec, e_sec, sim_score = best_candidate
            sf.write(str(wav_file), variant, sample_rate, subtype="PCM_16")

            metrics = check["metrics"]
            quality = check["quality"]
            phys_vec = [
                float(metrics["f0_mean"]),
                float(metrics["f0_std"]),
                float(metrics["jitter_percent"]),
                float(metrics["shimmer_percent"]),
                float(metrics["hnr_db"]),
            ]

            rel_wav = os.path.relpath(str(wav_file), str(PROJECT_ROOT)).replace("\\", "/")
            manifest[utt_id] = {
                "wav": rel_wav,
                "duration": dur,
                "speaker_id": speaker_id,
                "language": "vi",
                "stress_label": stress_label,
                "sub_label": sub_label,
                "expected_status": expected_status,
                "source_segment_sec": [s_sec, e_sec],
                "augmentation": aug_params,
                "acoustic_phys": phys_vec,
                "voiced_fraction": quality["voiced_fraction"],
                "speaker_similarity_to_baseline": sim_score,
            }
            csv_rows.append(
                {
                    "id": utt_id,
                    "filename": f"wav/{utt_id}.wav",
                    "duration_s": dur,
                    "stress_label": stress_label,
                    "sub_label": sub_label,
                    "expected_status": expected_status,
                    "source_start_s": s_sec,
                    "source_end_s": e_sec,
                    "f0_mean_hz": metrics["f0_mean"],
                    "f0_std_hz": metrics["f0_std"],
                    "jitter_percent": metrics["jitter_percent"],
                    "shimmer_percent": metrics["shimmer_percent"],
                    "hnr_db": metrics["hnr_db"],
                    "voiced_fraction": quality["voiced_fraction"],
                    "speaker_similarity": sim_score,
                }
            )

        print(f"[Generator] Finished class '{sub_label}' ({count} samples)")

    # Write manifest.json atomically
    manifest_path = out_path / "manifest.json"
    tmp_manifest = out_path / ".manifest.json.tmp"
    with tmp_manifest.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    os.replace(tmp_manifest, manifest_path)

    # Write labels.csv atomically
    csv_path = out_path / "labels.csv"
    tmp_csv = out_path / ".labels.csv.tmp"
    fieldnames = list(csv_rows[0].keys())
    with tmp_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)
    os.replace(tmp_csv, csv_path)

    # Write summary metadata
    summary = {
        "source_audio": os.path.abspath(source_audio),
        "speaker_id": speaker_id,
        "language": "vi",
        "seed": seed,
        "sample_rate": sample_rate,
        "total_samples": len(manifest),
        "baseline_file": os.path.relpath(str(baseline_wav_path), str(PROJECT_ROOT)).replace("\\", "/"),
        "baseline_segment_sec": [baseline_start_s, baseline_end_s],
        "baseline_metrics": baseline_eval["metrics"],
        "source_utterances_used": len(valid_segments),
        "class_summary": {},
    }
    for sub_label, _, _, _ in class_plan:
        sub_rows = [r for r in csv_rows if r["sub_label"] == sub_label]
        summary["class_summary"][sub_label] = {
            "count": len(sub_rows),
            "f0_mean_avg": round(float(np.mean([r["f0_mean_hz"] for r in sub_rows])), 2),
            "f0_std_avg": round(float(np.mean([r["f0_std_hz"] for r in sub_rows])), 2),
            "jitter_avg": round(float(np.mean([r["jitter_percent"] for r in sub_rows])), 3),
            "shimmer_avg": round(float(np.mean([r["shimmer_percent"] for r in sub_rows])), 3),
            "hnr_avg": round(float(np.mean([r["hnr_db"] for r in sub_rows])), 2),
            "similarity_avg": (
                round(float(np.mean([r["speaker_similarity"] for r in sub_rows])), 3)
                if sub_rows[0]["speaker_similarity"] is not None
                else None
            ),
            "similarity_min": (
                round(float(np.min([r["speaker_similarity"] for r in sub_rows])), 3)
                if sub_rows[0]["speaker_similarity"] is not None
                else None
            ),
        }

    summary_path = out_path / "dataset_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== TÓM TẮT TẬP 100 MẪU ĐÃ TẠO ===")
    print(json.dumps(summary["class_summary"], indent=2, ensure_ascii=False))
    print(f"Saved to: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        default="/home/phuoc/Downloads/1K7H9FU95_4DGCSB.aac",
        help="Path to the user's Vietnamese voice recording",
    )
    parser.add_argument(
        "--out_dir",
        default="data/user_test_100",
        help="Output directory for the 100 labeled test samples",
    )
    parser.add_argument("--speaker_id", default="user_phuoc")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--no_ecapa", action="store_true", help="Skip ECAPA similarity scoring")
    args = parser.parse_args()

    build_dataset(
        source_audio=args.source,
        out_dir=args.out_dir,
        speaker_id=args.speaker_id,
        seed=args.seed,
        verify_speaker_ecapa=not args.no_ecapa,
    )
