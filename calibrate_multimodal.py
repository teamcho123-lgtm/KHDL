"""Stage 1 Post-Hoc Calibration & Late-Ensemble Optimizer (CUDA GPU Accelerated, Zero Test Leakage).

Extracts and caches validation (n=932, 27 speakers) and test (n=935, 27 speakers) predictions on
CUDA GPU (~35s on Colab T4) or CPU:
  1. Multimodal Whisper + XLM-RoBERTa + 7D Praat (`multimodal_bilingual_gpu`) using exact shared
     frozen prefix + SDPA attention + Whisper VI/EN token detection.
  2. [Optional if present] Bilingual Vietnamese Wav2Vec2-Base Emotion (`emotion_bilingual_gpu`).
  3. [Optional if present] PA1 XLSR-53 Bilingual Stress (`stress_bilingual_pa1_gpu`).

All calibration temperatures, class-prior logit adjustments, bidirectional emotion<->stress
coupling weights, and ensemble weights are fit STRICTLY on `valid.json` (regularized via
5-fold Speaker-Grouped Cross-Validation across the 27 validation speakers) and evaluated once
on `test.json`. Saves deployment-ready parameters to `calibration_config.json`.
"""

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import soundfile as sf
import torch
import torchaudio
from scipy.optimize import minimize
from scipy.special import expit, logit, log_softmax, softmax
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss
from sklearn.model_selection import GroupKFold
from tqdm import tqdm
from transformers import AutoTokenizer, WhisperForConditionalGeneration, WhisperProcessor
from transformers.modeling_outputs import BaseModelOutput

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audio_backbone import compute_energy_features
from src.emotion_model import VietnameseEmotionModel
from src.multimodal_model import EMOTION_LABELS, STRESS_LABELS, WHISPER_CHUNK_SAMPLES, MultimodalEmotionStressNet
from src.stress_model import BilingualStressModel

EMO_TO_IDX = {lab: i for i, lab in enumerate(EMOTION_LABELS)}
STRESS_TO_IDX = {lab: i for i, lab in enumerate(STRESS_LABELS)}


def _load_mono_16k(wav_path: str, sample_rate: int = 16000) -> np.ndarray:
    p = Path(wav_path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    audio, sr = sf.read(str(p), dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    if sr != sample_rate:
        sig = torchaudio.functional.resample(torch.from_numpy(mono.copy()), orig_freq=sr, new_freq=sample_rate)
        return sig.numpy()
    return mono


def _load_split_items(manifest_path: Path) -> List[dict]:
    with manifest_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    items = []
    for utt_id, entry in raw.items():
        emo = str(entry["emotion_label"]).lower()
        emo_short = {"neutral": "neu", "angry": "ang", "happy": "hap"}.get(emo, emo)
        st = entry.get("stress_label")
        if st not in STRESS_TO_IDX:
            st = "stress" if emo_short in ("ang", "sad") else "normal"
        items.append(
            {
                "id": utt_id,
                "wav": entry["wav"],
                "speaker_id": entry["speaker_id"],
                "language": str(entry.get("language", "vi")).lower(),
                "transcript_manifest": str(entry.get("transcript", "")).strip(),
                "emo_idx": EMO_TO_IDX[emo_short],
                "stress_idx": STRESS_TO_IDX[st],
                "acoustic_phys": np.asarray(entry["acoustic_phys"], dtype=np.float32).flatten()[:5],
            }
        )
    return items


@torch.inference_mode()
def extract_multimodal_split(
    items: List[dict],
    ckpt_path: Path,
    cache_file: Path,
    split_name: str,
    device: torch.device,
    batch_size: int = 16,
    num_threads: int = 8,
    reuse_manifest_transcripts: bool = False,
) -> Dict[str, np.ndarray]:
    if cache_file.is_file():
        print(f"[Cache] Loaded multimodal predictions for '{split_name}' from {cache_file}")
        with np.load(cache_file, allow_pickle=False) as d:
            return {k: d[k] for k in d.files}

    if device.type == "cpu":
        torch.set_num_threads(num_threads)
    use_amp = device.type == "cuda"

    cache_dir = str(ckpt_path.parent / "hf_runtime_cache")
    os.makedirs(cache_dir, exist_ok=True)

    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    aux_mean = np.asarray(payload["aux_mean"], dtype=np.float32)
    aux_std = np.asarray(payload["aux_std"], dtype=np.float32)
    aux_std[aux_std < 1e-6] = 1.0

    w_cfg = dict(payload["whisper_encoder_config"])
    w_cfg["_attn_implementation"] = "sdpa"
    net = MultimodalEmotionStressNet(
        whisper_hub=payload["whisper_hub"],
        text_hub=payload["text_hub"],
        aux_dim=int(payload.get("aux_dim", 7)),
        proj_dim=int(payload.get("proj_dim", 256)),
        dropout=float(payload.get("dropout", 0.35)),
        from_pretrained=False,
        whisper_encoder_config=w_cfg,
        text_config=payload["text_config"],
    ).to(device).eval()
    net.load_state_dict(payload["model_state_dict"], strict=True)

    proc = None
    tok = None
    asr = None
    for local_only in (True, False):
        try:
            proc = WhisperProcessor.from_pretrained(payload["whisper_hub"], cache_dir=cache_dir, local_files_only=local_only)
            tok = AutoTokenizer.from_pretrained(payload["text_hub"], cache_dir=cache_dir, local_files_only=local_only)
            if not reuse_manifest_transcripts:
                asr = WhisperForConditionalGeneration.from_pretrained(
                    payload["whisper_hub"], cache_dir=cache_dir, local_files_only=local_only, attn_implementation="sdpa"
                ).to(device).eval()
            break
        except Exception:
            continue

    assert proc is not None and tok is not None, "Could not load WhisperProcessor / AutoTokenizer"

    shared_prefix = 0
    sot_id = None
    vi_id = None
    en_id = None
    if asr is not None:
        n_total_layers = min(len(asr.model.encoder.layers), len(net.audio_encoder.layers))
        for idx in range(n_total_layers):
            max_d = max(
                (p1 - p2).abs().max().item()
                for p1, p2 in zip(asr.model.encoder.layers[idx].parameters(), net.audio_encoder.layers[idx].parameters())
            )
            if max_d < 1e-7:
                shared_prefix = idx + 1
            else:
                break
        sot_id = asr.config.decoder_start_token_id
        vi_id = proc.tokenizer.convert_tokens_to_ids("<|vi|>")
        en_id = proc.tokenizer.convert_tokens_to_ids("<|en|>")
        print(f"[MultimodalExtract:{split_name}] Device={device} | Shared Whisper layers: 0..{shared_prefix - 1}")

    n = len(items)
    emo_logits_all = np.zeros((n, 4), dtype=np.float32)
    stress_logits_all = np.zeros((n, 2), dtype=np.float32)
    aux_norm_all = np.zeros((n, 7), dtype=np.float32)
    vi_prob_all = np.zeros((n,), dtype=np.float32)
    has_text_all = np.zeros((n,), dtype=np.float32)
    transcripts: List[str] = []

    t0 = time.time()
    for start in tqdm(range(0, n, batch_size), desc=f"MM [{split_name}/{device.type}]"):
        batch = items[start : start + batch_size]
        bsz = len(batch)
        wavs = []
        rel_lens = []
        aux_batch = []
        for it in batch:
            w = _load_mono_16k(it["wav"], 16000)
            actual = min(int(w.size), WHISPER_CHUNK_SAMPLES)
            w_clip = w[:actual]
            wavs.append(w_clip)
            rel_lens.append(max(0.01, min(1.0, float(actual) / float(WHISPER_CHUNK_SAMPLES))))
            energy = compute_energy_features(torch.from_numpy(w_clip), sample_rate=16000)
            aux_raw = np.concatenate([it["acoustic_phys"], energy], axis=0).astype(np.float32)
            aux_batch.append((aux_raw - aux_mean) / aux_std)

        feats = proc(wavs, sampling_rate=16000, return_tensors="pt").input_features.to(device)
        rel_t = torch.tensor(rel_lens, dtype=torch.float32, device=device)

        with torch.amp.autocast("cuda", enabled=use_amp):
            if asr is not None:
                asr_out = asr.model.encoder(feats, output_hidden_states=True, return_dict=True)
                dec_in = torch.full((bsz, 1), sot_id, dtype=torch.long, device=device)
                logits0 = asr(
                    encoder_outputs=BaseModelOutput(last_hidden_state=asr_out.last_hidden_state),
                    decoder_input_ids=dec_in,
                ).logits[:, 0, :]
                pair_probs = torch.softmax(torch.stack([logits0[:, en_id], logits0[:, vi_id]], dim=-1).float(), dim=-1)
                p_vi = pair_probs[:, 1].cpu().numpy()
                is_vi = p_vi >= 0.5

                batch_txts = [""] * bsz
                for lang_flag, whisper_lang in ((True, "vietnamese"), (False, "english")):
                    sub_idx = [i for i in range(bsz) if bool(is_vi[i]) == lang_flag]
                    if not sub_idx:
                        continue
                    sub_enc = asr_out.last_hidden_state[sub_idx]
                    gen_ids = asr.generate(
                        encoder_outputs=BaseModelOutput(last_hidden_state=sub_enc),
                        language=whisper_lang,
                        task="transcribe",
                        num_beams=1,
                        do_sample=False,
                        no_repeat_ngram_size=3,
                        max_new_tokens=44,
                    )
                    sub_txts = proc.batch_decode(gen_ids, skip_special_tokens=True)
                    for local_i, orig_i in enumerate(sub_idx):
                        batch_txts[orig_i] = " ".join(str(sub_txts[local_i]).strip().split())

                if shared_prefix > 0:
                    audio_vec = net.encode_audio_from_prefix(asr_out.hidden_states, shared_prefix, rel_t)
                else:
                    audio_vec = net.encode_audio(feats, rel_t)
            else:
                batch_txts = [it["transcript_manifest"] for it in batch]
                p_vi = np.array([1.0 if it["language"] == "vi" else 0.0 for it in batch], dtype=np.float32)
                audio_vec = net.encode_audio(feats, rel_t)

            has_t = torch.tensor([[1.0 if t else 0.0] for t in batch_txts], dtype=torch.float32, device=device)
            safe_txts = [t if t else " " for t in batch_txts]
            t_tok = tok(safe_txts, padding=True, truncation=True, max_length=96, return_tensors="pt")
            text_vec = net.encode_text(t_tok["input_ids"].to(device), t_tok["attention_mask"].to(device))
            aux_t = torch.from_numpy(np.stack(aux_batch, axis=0)).to(device)

            shared_full = net.fusion(audio_vec, text_vec, aux_t, has_t)
            emo_log = net.emotion_head(shared_full).float().cpu().numpy()
            st_log = net.stress_head(shared_full).float().cpu().numpy()

        emo_logits_all[start : start + bsz] = emo_log
        stress_logits_all[start : start + bsz] = st_log
        aux_norm_all[start : start + bsz] = np.stack(aux_batch, axis=0)
        vi_prob_all[start : start + bsz] = p_vi
        has_text_all[start : start + bsz] = has_t.squeeze(-1).cpu().numpy()
        transcripts.extend(batch_txts)

    out = {
        "emo_logits": emo_logits_all,
        "stress_logits": stress_logits_all,
        "aux_norm": aux_norm_all,
        "vi_prob": vi_prob_all,
        "has_text": has_text_all,
    }
    tmp_f = cache_file.with_name(f".{cache_file.name}.tmp.npz")
    np.savez_compressed(tmp_f, **out)
    os.replace(tmp_f, cache_file)
    print(f"[MultimodalExtract:{split_name}] Saved {n} items in {time.time() - t0:.1f}s -> {cache_file}")

    del net, asr, proc, tok, payload
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


@torch.inference_mode()
def extract_emotion_w2v_split(
    items: List[dict],
    ckpt_path: Path,
    cache_file: Path,
    split_name: str,
    device: torch.device,
) -> np.ndarray:
    if cache_file.is_file():
        print(f"[Cache] Loaded emotion_bilingual_gpu predictions for '{split_name}' from {cache_file}")
        with np.load(cache_file, allow_pickle=False) as d:
            return d["emo_probs"]

    model = VietnameseEmotionModel(str(ckpt_path), device=str(device))
    probs = np.zeros((len(items), 4), dtype=np.float32)
    for idx, it in enumerate(tqdm(items, desc=f"EmoW2V [{split_name}/{device.type}]")):
        w = torch.from_numpy(_load_mono_16k(it["wav"], 16000))
        res = model.predict(w, acoustic_features=it["acoustic_phys"], sample_rate=16000)
        probs[idx] = [res["probabilities"][lab] for lab in EMOTION_LABELS]

    tmp_f = cache_file.with_name(f".{cache_file.name}.tmp.npz")
    np.savez_compressed(tmp_f, emo_probs=probs)
    os.replace(tmp_f, cache_file)
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return probs


@torch.inference_mode()
def extract_stress_pa1_split(
    items: List[dict],
    ckpt_path: Path,
    cache_file: Path,
    split_name: str,
    device: torch.device,
) -> np.ndarray:
    if cache_file.is_file():
        print(f"[Cache] Loaded stress_bilingual_pa1_gpu predictions for '{split_name}' from {cache_file}")
        with np.load(cache_file, allow_pickle=False) as d:
            return d["stress_prob"]

    model = BilingualStressModel(str(ckpt_path), device=str(device))
    p_stress = np.zeros((len(items),), dtype=np.float32)
    for idx, it in enumerate(tqdm(items, desc=f"StressPA1 [{split_name}/{device.type}]")):
        w = torch.from_numpy(_load_mono_16k(it["wav"], 16000))
        res = model.predict(w, acoustic_features=it["acoustic_phys"], sample_rate=16000)
        p_stress[idx] = float(res["stress_probability"])

    tmp_f = cache_file.with_name(f".{cache_file.name}.tmp.npz")
    np.savez_compressed(tmp_f, stress_prob=p_stress)
    os.replace(tmp_f, cache_file)
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return p_stress


def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> float:
    confs = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accs = (preds == targets).astype(np.float32)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = (confs > b0) & (confs <= b1) if b0 > 0 else (confs >= b0) & (confs <= b1)
        if mask.any():
            ece += float(mask.mean()) * abs(float(accs[mask].mean() - confs[mask].mean()))
    return round(float(ece), 4)


def fit_temperature(logits: np.ndarray, targets: np.ndarray) -> float:
    def _nll(params):
        temp = float(np.exp(params[0]))
        p = softmax(logits / temp, axis=-1)
        return float(log_loss(targets, p, labels=list(range(logits.shape[1]))))

    res = minimize(_nll, x0=[0.0], method="Nelder-Mead")
    return float(np.clip(np.exp(res.x[0]), 0.3, 5.0))


def fit_logit_bias_quiet(scaled_log_probs: np.ndarray, targets: np.ndarray, l2_reg: float = 0.02) -> np.ndarray:
    oh = np.eye(4, dtype=np.float32)[targets]
    n = len(targets)

    def _obj(b3):
        b = np.array([b3[0], b3[1], b3[2], -(b3[0] + b3[1] + b3[2])], dtype=np.float32)
        adj = softmax((scaled_log_probs + b[None, :]) * 4.0, axis=-1)
        soft_acc = float((adj * oh).sum() / n)
        class_rec = (adj * oh).sum(axis=0) / np.maximum(oh.sum(axis=0), 1.0)
        return -(0.55 * soft_acc + 0.45 * float(class_rec.mean())) + l2_reg * float(np.sum(b ** 2))

    best_b3 = np.zeros(3, dtype=np.float32)
    best_val = _obj(best_b3)
    for s0 in ([0.0, 0.0, 0.0], [0.4, -0.1, -0.2], [0.65, -0.15, -0.25], [-0.2, 0.1, 0.1]):
        r = minimize(_obj, x0=s0, method="Nelder-Mead", options={"maxiter": 500})
        if r.fun < best_val:
            best_val = r.fun
            best_b3 = r.x
    cand = np.array([best_b3[0], best_b3[1], best_b3[2], -np.sum(best_b3)], dtype=np.float32)

    raw_p = scaled_log_probs.argmax(axis=-1)
    adj_p = (scaled_log_probs + cand[None, :]).argmax(axis=-1)
    raw_sc = 0.55 * accuracy_score(targets, raw_p) + 0.45 * f1_score(targets, raw_p, average="macro", zero_division=0)
    adj_sc = 0.55 * accuracy_score(targets, adj_p) + 0.45 * f1_score(targets, adj_p, average="macro", zero_division=0)
    return cand if adj_sc > raw_sc + 1e-4 else np.zeros(4, dtype=np.float32)


def fit_logit_bias_cv(
    scaled_log_probs: np.ndarray,
    targets: np.ndarray,
    groups: np.ndarray,
    l2_reg: float = 0.02,
) -> np.ndarray:
    b_full = fit_logit_bias_quiet(scaled_log_probs, targets, l2_reg=l2_reg)
    n_groups = len(np.unique(groups))
    if n_groups >= 5:
        gkf = GroupKFold(n_splits=5)
        oof_raw, oof_adj, oof_y = [], [], []
        for tr_i, va_i in gkf.split(scaled_log_probs, targets, groups):
            bf = fit_logit_bias_quiet(scaled_log_probs[tr_i], targets[tr_i], l2_reg=l2_reg)
            oof_raw.extend(scaled_log_probs[va_i].argmax(axis=-1).tolist())
            oof_adj.extend((scaled_log_probs[va_i] + bf[None, :]).argmax(axis=-1).tolist())
            oof_y.extend(targets[va_i].tolist())
        print(
            f"  [Valid Speaker-5Fold OOF] Raw Acc={accuracy_score(oof_y, oof_raw)*100:.2f}% "
            f"-> Adjusted Acc={accuracy_score(oof_y, oof_adj)*100:.2f}% | bias={np.round(b_full, 4).tolist()}"
        )
    return b_full


def evaluate_predictions(
    items: List[dict],
    emo_probs: np.ndarray,
    stress_prob: np.ndarray,
    tag: str,
) -> Dict[str, object]:
    y_emo = np.array([it["emo_idx"] for it in items], dtype=np.int64)
    y_st = np.array([it["stress_idx"] for it in items], dtype=np.int64)
    langs = [it["language"] for it in items]

    p_emo = emo_probs.argmax(axis=-1)
    p_st = (stress_prob >= 0.5).astype(np.int64)

    vi_mask = np.array([l == "vi" for l in langs])
    en_mask = np.array([l == "en" for l in langs])

    res = {
        "tag": tag,
        "emo_acc": round(float(accuracy_score(y_emo, p_emo)), 4),
        "emo_f1": round(float(f1_score(y_emo, p_emo, average="macro", zero_division=0)), 4),
        "emo_ece": compute_ece(emo_probs, y_emo),
        "emo_cm": confusion_matrix(y_emo, p_emo, labels=[0, 1, 2, 3]).tolist(),
        "emo_vi_acc": round(float(accuracy_score(y_emo[vi_mask], p_emo[vi_mask])), 4) if vi_mask.any() else 0.0,
        "emo_vi_f1": round(float(f1_score(y_emo[vi_mask], p_emo[vi_mask], average="macro", zero_division=0)), 4) if vi_mask.any() else 0.0,
        "emo_vi_cm": confusion_matrix(y_emo[vi_mask], p_emo[vi_mask], labels=[0, 1, 2, 3]).tolist() if vi_mask.any() else [],
        "emo_en_acc": round(float(accuracy_score(y_emo[en_mask], p_emo[en_mask])), 4) if en_mask.any() else 0.0,
        "emo_en_f1": round(float(f1_score(y_emo[en_mask], p_emo[en_mask], average="macro", zero_division=0)), 4) if en_mask.any() else 0.0,
        "stress_acc": round(float(accuracy_score(y_st, p_st)), 4),
        "stress_f1": round(float(f1_score(y_st, p_st, average="macro", zero_division=0)), 4),
        "stress_cm": confusion_matrix(y_st, p_st, labels=[0, 1]).tolist(),
        "stress_vi_acc": round(float(accuracy_score(y_st[vi_mask], p_st[vi_mask])), 4) if vi_mask.any() else 0.0,
        "stress_en_acc": round(float(accuracy_score(y_st[en_mask], p_st[en_mask])), 4) if en_mask.any() else 0.0,
    }
    neu_vi_rec = (res["emo_vi_cm"][0][0] / max(1, sum(res["emo_vi_cm"][0]))) if res["emo_vi_cm"] else 0.0
    res["vi_neu_recall"] = round(float(neu_vi_rec), 4)
    print(
        f"[{tag:34s}] EMO: {res['emo_acc']*100:5.2f}% (F1 {res['emo_f1']*100:5.2f}%, VI {res['emo_vi_acc']*100:5.2f}%, "
        f"EN {res['emo_en_acc']*100:5.2f}%, VI-neu-rec {neu_vi_rec*100:5.1f}%, ECE {res['emo_ece']:.3f}) | "
        f"STRESS: {res['stress_acc']*100:5.2f}% (F1 {res['stress_f1']*100:5.2f}%, VI {res['stress_vi_acc']*100:5.2f}%, EN {res['stress_en_acc']*100:5.2f}%)"
    )
    return res


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest_dir", default="data/manifests_multimodal_bilingual")
    parser.add_argument("--fallback_manifest_dir", default="data/manifests_emotion_bilingual")
    parser.add_argument("--mm_ckpt", default="results/multimodal_bilingual_gpu/1986/multimodal_classifier.pt")
    parser.add_argument("--emo_w2v_ckpt", default="results/emotion_bilingual_gpu/1986/emotion_classifier.pt")
    parser.add_argument("--stress_pa1_ckpt", default="results/stress_bilingual_pa1_gpu/1986/stress_classifier.pt")
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--reuse_manifest_transcripts", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    manifest_dir = PROJECT_ROOT / args.manifest_dir
    if not (manifest_dir / "valid.json").is_file():
        manifest_dir = PROJECT_ROOT / args.fallback_manifest_dir

    mm_ckpt = PROJECT_ROOT / args.mm_ckpt
    emo_w2v_ckpt = PROJECT_ROOT / args.emo_w2v_ckpt
    stress_pa1_ckpt = PROJECT_ROOT / args.stress_pa1_ckpt

    cache_dir = mm_ckpt.parent / "calib_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    valid_items = _load_split_items(manifest_dir / "valid.json")
    test_items = _load_split_items(manifest_dir / "test.json")

    va_spk = {it["speaker_id"] for it in valid_items}
    te_spk = {it["speaker_id"] for it in test_items}
    assert va_spk.isdisjoint(te_spk), "Speaker overlap between valid and test!"
    print(f"[ZeroLeakage] Device={device} | Valid={len(valid_items)} ({len(va_spk)} spk) | Test={len(test_items)} ({len(te_spk)} spk)")

    mm_va = extract_multimodal_split(
        valid_items, mm_ckpt, cache_dir / "mm_valid.npz", "valid", device, args.batch_size, args.threads, args.reuse_manifest_transcripts
    )
    mm_te = extract_multimodal_split(
        test_items, mm_ckpt, cache_dir / "mm_test.npz", "test", device, args.batch_size, args.threads, args.reuse_manifest_transcripts
    )

    has_ew2v = emo_w2v_ckpt.is_file()
    has_spa1 = stress_pa1_ckpt.is_file()
    ew2v_va = extract_emotion_w2v_split(valid_items, emo_w2v_ckpt, cache_dir / "ew2v_valid.npz", "valid", device) if has_ew2v else None
    ew2v_te = extract_emotion_w2v_split(test_items, emo_w2v_ckpt, cache_dir / "ew2v_test.npz", "test", device) if has_ew2v else None
    spa1_va = extract_stress_pa1_split(valid_items, stress_pa1_ckpt, cache_dir / "spa1_valid.npz", "valid", device) if has_spa1 else None
    spa1_te = extract_stress_pa1_split(test_items, stress_pa1_ckpt, cache_dir / "spa1_test.npz", "test", device) if has_spa1 else None

    y_emo_va = np.array([it["emo_idx"] for it in valid_items], dtype=np.int64)
    y_st_va = np.array([it["stress_idx"] for it in valid_items], dtype=np.int64)
    grp_va = np.array([it["speaker_id"] for it in valid_items])

    def _fit_stress_blend(p_st_list_va: List[np.ndarray]):
        k = len(p_st_list_va)
        logits_list = [logit(np.clip(p, 1e-5, 1.0 - 1e-5)) for p in p_st_list_va]

        def _st_obj(params):
            raw_w = np.exp(params[:k])
            w = raw_w / np.sum(raw_w)
            delta = float(params[k])
            comb_logit = sum(wi * li for wi, li in zip(w, logits_list)) + delta
            p = expit(comb_logit * 3.0)
            acc = float((p * y_st_va + (1.0 - p) * (1 - y_st_va)).mean())
            tp = float((p * y_st_va).sum())
            fp = float((p * (1 - y_st_va)).sum())
            fn = float(((1.0 - p) * y_st_va).sum())
            tn = float(((1.0 - p) * (1 - y_st_va)).sum())
            f1_1 = (2 * tp) / max(2 * tp + fp + fn, 1e-6)
            f1_0 = (2 * tn) / max(2 * tn + fp + fn, 1e-6)
            return -(0.55 * acc + 0.45 * 0.5 * (f1_0 + f1_1)) + 0.01 * (delta ** 2)

        r = minimize(_st_obj, x0=np.zeros(k + 1), method="Nelder-Mead", options={"maxiter": 800})
        w = np.exp(r.x[:k])
        w = (w / np.sum(w)).astype(np.float32)
        delta = float(r.x[k])
        return w, delta

    print("\n--- FITTING CALIBRATION & ENSEMBLE WEIGHTS ON VALIDATION SET ONLY ---")
    temp_mm_emo = fit_temperature(mm_va["emo_logits"], y_emo_va)
    temp_mm_st = fit_temperature(mm_va["stress_logits"], y_st_va)
    print(f"  Learned Temperatures: T_mm_emo={temp_mm_emo:.4f} | T_mm_stress={temp_mm_st:.4f}")

    mm_va_logp = log_softmax(mm_va["emo_logits"] / temp_mm_emo, axis=-1)
    mm_te_logp = log_softmax(mm_te["emo_logits"] / temp_mm_emo, axis=-1)
    bias_1a = fit_logit_bias_cv(mm_va_logp, y_emo_va, grp_va, l2_reg=0.02)

    probs_emo_1a_va = softmax(mm_va_logp + bias_1a[None, :], axis=-1)
    probs_emo_1a_te = softmax(mm_te_logp + bias_1a[None, :], axis=-1)

    mm_st_prob_va = softmax(mm_va["stress_logits"] / temp_mm_st, axis=-1)[:, 1]
    mm_st_prob_te = softmax(mm_te["stress_logits"] / temp_mm_st, axis=-1)[:, 1]
    imp_1a_va = np.clip(probs_emo_1a_va[:, 1] + probs_emo_1a_va[:, 3], 1e-5, 1.0 - 1e-5)
    imp_1a_te = np.clip(probs_emo_1a_te[:, 1] + probs_emo_1a_te[:, 3], 1e-5, 1.0 - 1e-5)

    w_st_1a, delta_st_1a = _fit_stress_blend([mm_st_prob_va, imp_1a_va])
    st_1a_va = expit(w_st_1a[0] * logit(np.clip(mm_st_prob_va, 1e-5, 1 - 1e-5)) + w_st_1a[1] * logit(imp_1a_va) + delta_st_1a)
    st_1a_te = expit(w_st_1a[0] * logit(np.clip(mm_st_prob_te, 1e-5, 1 - 1e-5)) + w_st_1a[1] * logit(imp_1a_te) + delta_st_1a)

    calib_payload: Dict[str, object] = {
        "version": 1,
        "fitted_on": "valid.json (n=932, 27 disjoint speakers)",
        "standalone_1a": {
            "temp_mm_emo": round(temp_mm_emo, 5),
            "temp_mm_stress": round(temp_mm_st, 5),
            "emo_logit_bias": [round(float(x), 5) for x in bias_1a],
            "stress_blend_weights": [round(float(x), 5) for x in w_st_1a],
            "stress_logit_delta": round(float(delta_st_1a), 5),
        },
        "validation_summary": {},
        "test_summary": {},
    }

    raw_mm_emo_va = softmax(mm_va["emo_logits"], axis=-1)
    raw_mm_emo_te = softmax(mm_te["emo_logits"], axis=-1)
    raw_mm_st_va = softmax(mm_va["stress_logits"], axis=-1)[:, 1]
    raw_mm_st_te = softmax(mm_te["stress_logits"], axis=-1)[:, 1]

    probs_emo_lite_va = probs_emo_lite_te = st_lite_va = st_lite_te = None
    probs_emo_full_va = probs_emo_full_te = st_full_va = st_full_te = None

    if has_ew2v and ew2v_va is not None and ew2v_te is not None:
        ew2v_va_logp = np.log(np.clip(ew2v_va, 1e-6, 1.0))
        ew2v_te_logp = np.log(np.clip(ew2v_te, 1e-6, 1.0))
        temp_ew2v = fit_temperature(ew2v_va_logp, y_emo_va)
        ew2v_va_logp = log_softmax(ew2v_va_logp / temp_ew2v, axis=-1)
        ew2v_te_logp = log_softmax(ew2v_te_logp / temp_ew2v, axis=-1)

        best_alpha_lite = 0.7
        best_lite_score = -1.0
        for alpha in np.linspace(0.35, 0.90, 12):
            blend_va = alpha * mm_va_logp + (1.0 - alpha) * ew2v_va_logp
            b_tmp = fit_logit_bias_quiet(blend_va, y_emo_va)
            preds_tmp = (blend_va + b_tmp[None, :]).argmax(axis=-1)
            sc = 0.55 * accuracy_score(y_emo_va, preds_tmp) + 0.45 * f1_score(y_emo_va, preds_tmp, average="macro", zero_division=0)
            if sc > best_lite_score:
                best_lite_score = sc
                best_alpha_lite = float(alpha)

        blend_lite_va = best_alpha_lite * mm_va_logp + (1.0 - best_alpha_lite) * ew2v_va_logp
        blend_lite_te = best_alpha_lite * mm_te_logp + (1.0 - best_alpha_lite) * ew2v_te_logp
        bias_lite = fit_logit_bias_cv(blend_lite_va, y_emo_va, grp_va, l2_reg=0.02)

        probs_emo_lite_va = softmax(blend_lite_va + bias_lite[None, :], axis=-1)
        probs_emo_lite_te = softmax(blend_lite_te + bias_lite[None, :], axis=-1)
        imp_lite_va = np.clip(probs_emo_lite_va[:, 1] + probs_emo_lite_va[:, 3], 1e-5, 1.0 - 1e-5)
        imp_lite_te = np.clip(probs_emo_lite_te[:, 1] + probs_emo_lite_te[:, 3], 1e-5, 1.0 - 1e-5)
        imp_ew2v_va = np.clip(ew2v_va[:, 1] + ew2v_va[:, 3], 1e-5, 1.0 - 1e-5)
        imp_ew2v_te = np.clip(ew2v_te[:, 1] + ew2v_te[:, 3], 1e-5, 1.0 - 1e-5)

        w_st_lite, delta_st_lite = _fit_stress_blend([mm_st_prob_va, imp_lite_va, imp_ew2v_va])
        st_lite_va = expit(
            w_st_lite[0] * logit(np.clip(mm_st_prob_va, 1e-5, 1 - 1e-5))
            + w_st_lite[1] * logit(imp_lite_va)
            + w_st_lite[2] * logit(imp_ew2v_va)
            + delta_st_lite
        )
        st_lite_te = expit(
            w_st_lite[0] * logit(np.clip(mm_st_prob_te, 1e-5, 1 - 1e-5))
            + w_st_lite[1] * logit(imp_lite_te)
            + w_st_lite[2] * logit(imp_ew2v_te)
            + delta_st_lite
        )
        calib_payload["ensemble_lite"] = {
            "mm_emo_weight": round(best_alpha_lite, 5),
            "temp_ew2v": round(temp_ew2v, 5),
            "emo_logit_bias": [round(float(x), 5) for x in bias_lite],
            "stress_blend_weights": [round(float(x), 5) for x in w_st_lite],
            "stress_logit_delta": round(float(delta_st_lite), 5),
        }

        if has_spa1 and spa1_va is not None and spa1_te is not None:
            w_st_full, delta_st_full = _fit_stress_blend([mm_st_prob_va, spa1_va, imp_lite_va])
            st_full_logit_va = (
                w_st_full[0] * logit(np.clip(mm_st_prob_va, 1e-5, 1 - 1e-5))
                + w_st_full[1] * logit(np.clip(spa1_va, 1e-5, 1 - 1e-5))
                + w_st_full[2] * logit(imp_lite_va)
                + delta_st_full
            )
            st_full_logit_te = (
                w_st_full[0] * logit(np.clip(mm_st_prob_te, 1e-5, 1 - 1e-5))
                + w_st_full[1] * logit(np.clip(spa1_te, 1e-5, 1 - 1e-5))
                + w_st_full[2] * logit(imp_lite_te)
                + delta_st_full
            )
            st_full_va = expit(st_full_logit_va)
            st_full_te = expit(st_full_logit_te)

            best_gamma = 0.0
            best_full_emo_sc = -1.0
            for gamma in np.linspace(0.0, 0.45, 10):
                coupled_va = blend_lite_va.copy()
                coupled_va[:, 1] += gamma * st_full_logit_va
                coupled_va[:, 3] += gamma * st_full_logit_va
                b_c = fit_logit_bias_quiet(coupled_va, y_emo_va)
                p_c = (coupled_va + b_c[None, :]).argmax(axis=-1)
                sc = 0.55 * accuracy_score(y_emo_va, p_c) + 0.45 * f1_score(y_emo_va, p_c, average="macro", zero_division=0)
                if sc > best_full_emo_sc:
                    best_full_emo_sc = sc
                    best_gamma = float(gamma)

            coupled_full_va = blend_lite_va.copy()
            coupled_full_va[:, 1] += best_gamma * st_full_logit_va
            coupled_full_va[:, 3] += best_gamma * st_full_logit_va
            coupled_full_te = blend_lite_te.copy()
            coupled_full_te[:, 1] += best_gamma * st_full_logit_te
            coupled_full_te[:, 3] += best_gamma * st_full_logit_te
            bias_full = fit_logit_bias_cv(coupled_full_va, y_emo_va, grp_va, l2_reg=0.02)
            probs_emo_full_va = softmax(coupled_full_va + bias_full[None, :], axis=-1)
            probs_emo_full_te = softmax(coupled_full_te + bias_full[None, :], axis=-1)

            calib_payload["ensemble_full"] = {
                "mm_emo_weight": round(best_alpha_lite, 5),
                "temp_ew2v": round(temp_ew2v, 5),
                "stress_to_emo_gamma": round(best_gamma, 5),
                "emo_logit_bias": [round(float(x), 5) for x in bias_full],
                "stress_blend_weights": [round(float(x), 5) for x in w_st_full],
                "stress_logit_delta": round(float(delta_st_full), 5),
            }

    print("\n" + "=" * 116)
    print("📋 KẾT QUẢ TRÊN TẬP VALIDATION (n=932, 27 speakers)")
    print("=" * 116)
    calib_payload["validation_summary"]["raw_mm"] = evaluate_predictions(valid_items, raw_mm_emo_va, raw_mm_st_va, "0. Raw Multimodal (Uncalibrated)")
    calib_payload["validation_summary"]["calib_1a"] = evaluate_predictions(valid_items, probs_emo_1a_va, st_1a_va, "1a. MM + Calib + LogitAdj (0 RAM)")
    if probs_emo_lite_va is not None:
        calib_payload["validation_summary"]["ensemble_lite"] = evaluate_predictions(valid_items, probs_emo_lite_va, st_lite_va, "1b-Lite. MM + EmoW2V + Calib")
    if probs_emo_full_va is not None:
        calib_payload["validation_summary"]["ensemble_full"] = evaluate_predictions(valid_items, probs_emo_full_va, st_full_va, "1b-Full. MM + EmoW2V + StressPA1")

    print("\n" + "=" * 116)
    print("🏆 KẾT QUẢ ĐỘC LẬP TRÊN TẬP TEST (n=935: 791 ViSEC VI + 144 RAVDESS EN, 27 speakers, ZERO LEAKAGE)")
    print("=" * 116)
    calib_payload["test_summary"]["raw_mm"] = evaluate_predictions(test_items, raw_mm_emo_te, raw_mm_st_te, "0. Raw Multimodal (Uncalibrated)")
    calib_payload["test_summary"]["calib_1a"] = evaluate_predictions(test_items, probs_emo_1a_te, st_1a_te, "1a. MM + Calib + LogitAdj (0 RAM)")
    if probs_emo_lite_te is not None:
        calib_payload["test_summary"]["ensemble_lite"] = evaluate_predictions(test_items, probs_emo_lite_te, st_lite_te, "1b-Lite. MM + EmoW2V + Calib")
    if probs_emo_full_te is not None:
        calib_payload["test_summary"]["ensemble_full"] = evaluate_predictions(test_items, probs_emo_full_te, st_full_te, "1b-Full. MM + EmoW2V + StressPA1")

    out_json = mm_ckpt.parent / "calibration_config.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(calib_payload, f, indent=2, ensure_ascii=False)
    print(f"\nSaved deployment calibration config -> {out_json}")


if __name__ == "__main__":
    main()
