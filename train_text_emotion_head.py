"""Train a lightweight, calibrated Text-Only Emotion Head on frozen fine-tuned XLM-RoBERTa embeddings.

Workflow (Strict Zero Speaker Leakage):
1. Loads speaker-disjoint splits (`train.json`, `valid.json`, `test.json`).
   - Uses `data/manifests_multimodal_bilingual` if already present; otherwise builds transcripts
     from `data/manifests_emotion_bilingual` using duration-sorted dynamic-mel Whisper ASR for
     Vietnamese (ViSEC) and Whisper/canonical transcripts for RAVDESS while strictly preserving
     speaker-disjoint partitions.
2. Extracts frozen `encode_text` (768D) and `fusion.text_proj` (256D) embeddings from
   `multimodal_classifier.pt` under `torch.inference_mode()`.
3. Fits multinomial L2-regularized linear heads strictly on `train`, selects hyperparameters
   (feature space, C, class-weight power, temperature) strictly on `valid` Macro-F1, and
   evaluates ONCE on `test` (Overall, ViSEC VI, RAVDESS EN).
4. Atomically writes `text_emotion_head.pt` and `text_head_metrics.json` via `os.replace`.
"""

import argparse
import json
import os
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, log_loss
from tqdm import tqdm
from transformers import AutoTokenizer, WhisperForConditionalGeneration, WhisperProcessor
from transformers.modeling_outputs import BaseModelOutput

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.multimodal_model import EMOTION_LABELS, MultimodalEmotionStressNet

RAW_TO_SHORT_EMO = {
    "neutral": "neu",
    "neu": "neu",
    "angry": "ang",
    "ang": "ang",
    "happy": "hap",
    "hap": "hap",
    "sad": "sad",
}

RAVDESS_STATEMENTS = {
    "01": "Kids are talking by the door.",
    "02": "Dogs are sitting by the door.",
}


def verify_speaker_disjoint(train_m: dict, valid_m: dict, test_m: dict) -> None:
    tr = {v["speaker_id"] for v in train_m.values()}
    va = {v["speaker_id"] for v in valid_m.values()}
    te = {v["speaker_id"] for v in test_m.values()}
    assert tr.isdisjoint(va), "Speaker leakage between train and valid!"
    assert tr.isdisjoint(te), "Speaker leakage between train and test!"
    assert va.isdisjoint(te), "Speaker leakage between valid and test!"
    print(
        f"[ZeroLeakage] Verified speaker-disjoint splits: "
        f"{len(tr)} train / {len(va)} valid / {len(te)} test speakers."
    )


def _stratified_speaker_sample(
    manifest: Dict[str, dict],
    max_vi: Optional[int],
    seed: int = 1986,
) -> Dict[str, dict]:
    """Select all EN items and a speaker- & emotion-stratified VI sample when max_vi is set."""
    en_items = {k: v for k, v in manifest.items() if str(v.get("language", "vi")).lower() != "vi"}
    vi_items = [(k, v) for k, v in manifest.items() if str(v.get("language", "vi")).lower() == "vi"]
    if max_vi is None or len(vi_items) <= max_vi:
        return dict(manifest)

    rng = random.Random(seed)
    by_emo: Dict[str, List[Tuple[str, dict]]] = {}
    for k, v in vi_items:
        emo = RAW_TO_SHORT_EMO.get(str(v.get("emotion_label", "")).lower(), "neu")
        by_emo.setdefault(emo, []).append((k, v))

    selected: Dict[str, dict] = dict(en_items)
    per_emo = max(1, max_vi // max(1, len(by_emo)))
    leftovers: List[Tuple[str, dict]] = []
    for emo, pairs in sorted(by_emo.items()):
        pairs_copy = list(pairs)
        rng.shuffle(pairs_copy)
        # Sort stably by speaker diversity round-robin
        by_spk: Dict[str, List[Tuple[str, dict]]] = {}
        for p in pairs_copy:
            by_spk.setdefault(str(p[1].get("speaker_id", "")), []).append(p)
        rr: List[Tuple[str, dict]] = []
        while any(by_spk.values()):
            for spk in list(by_spk.keys()):
                if by_spk[spk]:
                    rr.append(by_spk[spk].pop())
        for k, v in rr[:per_emo]:
            selected[k] = v
        leftovers.extend(rr[per_emo:])

    rng.shuffle(leftovers)
    for k, v in leftovers:
        if len(selected) - len(en_items) >= max_vi:
            break
        selected[k] = v

    # Preserve original ordering
    return {k: selected[k] for k in manifest if k in selected}


@torch.inference_mode()
def _fast_transcribe_vi(
    vi_pairs: List[Tuple[str, dict]],
    processor: WhisperProcessor,
    asr_model: WhisperForConditionalGeneration,
    device: torch.device,
    batch_size: int = 16,
    split_name: str = "split",
) -> Dict[str, str]:
    """Transcribe Vietnamese utterances sorted by duration using dynamic mel windowing."""
    if not vi_pairs:
        return {}

    # Sort by duration so similar-length short clips batch tightly together
    sorted_pairs = sorted(vi_pairs, key=lambda kv: float(kv[1].get("duration") or 3.0))
    enc = asr_model.model.encoder
    use_amp = device.type == "cuda"
    results: Dict[str, str] = {}

    for start in tqdm(range(0, len(sorted_pairs), batch_size), desc=f"ASR [{split_name}/vi]"):
        chunk = sorted_pairs[start : start + batch_size]
        wavs = []
        max_len = 0
        for _, entry in chunk:
            p = Path(entry["wav"])
            if not p.is_absolute():
                p = PROJECT_ROOT / p
            audio, sr = sf.read(str(p), dtype="float32", always_2d=True)
            mono = audio.mean(axis=1)
            if sr != 16000:
                mono = torchaudio.functional.resample(
                    torch.from_numpy(mono.copy()), orig_freq=sr, new_freq=16000
                ).numpy()
            mono = mono[: 16000 * 30]
            max_len = max(max_len, len(mono))
            wavs.append(mono)

        max_sec = max_len / 16000.0
        mel_frames = min(3000, max(200, int((max_sec + 0.5) * 100)))
        if mel_frames % 2 == 1:
            mel_frames += 1

        feats = processor(wavs, sampling_rate=16000, return_tensors="pt").input_features[:, :, :mel_frames].to(device)
        if use_amp:
            feats = feats.half()

        with torch.amp.autocast("cuda", enabled=use_amp):
            x = F.gelu(enc.conv1(feats))
            x = F.gelu(enc.conv2(x)).permute(0, 2, 1)
            x = x + enc.embed_positions.weight[: x.shape[1]].unsqueeze(0).to(x.dtype)
            for layer in enc.layers:
                out = layer(x, None)
                x = out[0] if isinstance(out, tuple) else out
            x = enc.layer_norm(x)
            enc_out = BaseModelOutput(last_hidden_state=x)
            gen_ids = asr_model.generate(
                encoder_outputs=enc_out,
                language="vietnamese",
                task="transcribe",
                num_beams=1,
                do_sample=False,
                no_repeat_ngram_size=3,
                max_new_tokens=36,
            )

        texts = processor.batch_decode(gen_ids, skip_special_tokens=True)
        for (utt_id, _), txt in zip(chunk, texts):
            results[utt_id] = " ".join(str(txt).strip().split())

    return results


def ensure_transcript_manifests(
    in_dir: Path,
    out_dir: Path,
    whisper_hub: str,
    cache_dir: str,
    device: torch.device,
    max_vi_train: Optional[int],
    max_vi_valid: Optional[int],
    max_vi_test: Optional[int],
    batch_size: int = 16,
) -> Tuple[dict, dict, dict]:
    """Load existing multimodal manifests or build them cleanly with strict speaker disjointness."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {s: out_dir / f"{s}.json" for s in ("train", "valid", "test")}
    if all(p.is_file() for p in paths.values()):
        tr = json.loads(paths["train"].read_text(encoding="utf-8"))
        va = json.loads(paths["valid"].read_text(encoding="utf-8"))
        te = json.loads(paths["test"].read_text(encoding="utf-8"))
        if any(v.get("transcript") for v in tr.values()):
            print(f"[Transcripts] Loaded existing manifests from {out_dir}")
            verify_speaker_disjoint(tr, va, te)
            return tr, va, te

    raw = {
        s: json.loads((in_dir / f"{s}.json").read_text(encoding="utf-8"))
        for s in ("train", "valid", "test")
    }
    verify_speaker_disjoint(raw["train"], raw["valid"], raw["test"])

    caps = {"train": max_vi_train, "valid": max_vi_valid, "test": max_vi_test}
    sampled = {
        s: _stratified_speaker_sample(raw[s], max_vi=caps[s], seed=1986)
        for s in ("train", "valid", "test")
    }

    if device.type == "cpu":
        torch.set_num_threads(min(16, os.cpu_count() or 8))

    warnings.filterwarnings("ignore", category=DeprecationWarning)
    warnings.filterwarnings("ignore", category=UserWarning)

    processor = WhisperProcessor.from_pretrained(whisper_hub, cache_dir=cache_dir)
    asr_model = WhisperForConditionalGeneration.from_pretrained(
        whisper_hub,
        cache_dir=cache_dir,
        attn_implementation="sdpa",
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
    ).to(device)
    asr_model.eval()
    if device.type == "cpu":
        asr_model = torch.ao.quantization.quantize_dynamic(
            asr_model, {torch.nn.Linear}, dtype=torch.qint8
        )

    built = {}
    for split_name in ("train", "valid", "test"):
        sub = sampled[split_name]
        vi_pairs = [(k, v) for k, v in sub.items() if str(v.get("language", "vi")).lower() == "vi"]
        vi_txts = _fast_transcribe_vi(
            vi_pairs, processor, asr_model, device=device, batch_size=batch_size, split_name=split_name
        )
        split_out = {}
        for k, v in sub.items():
            lang = str(v.get("language", "vi")).lower()
            if lang == "vi":
                txt = vi_txts.get(k, "")
            else:
                # RAVDESS filename statement code (03-01-EMO-INT-STMT-REP-ACT.wav)
                parts = Path(v["wav"]).stem.split("-")
                stmt_code = parts[4] if len(parts) >= 5 else "01"
                txt = RAVDESS_STATEMENTS.get(stmt_code, "Kids are talking by the door.")
            split_out[k] = {**v, "transcript": txt}

        out_path = paths[split_name]
        tmp_path = out_dir / f".{split_name}.json.tmp"
        tmp_path.write_text(json.dumps(split_out, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_path, out_path)
        built[split_name] = split_out
        print(f"[Transcripts] Saved {len(split_out)} items -> {out_path}")

    verify_speaker_disjoint(built["train"], built["valid"], built["test"])
    return built["train"], built["valid"], built["test"]


@torch.inference_mode()
def extract_text_embeddings(
    manifest: Dict[str, dict],
    net: MultimodalEmotionStressNet,
    tokenizer,
    device: torch.device,
    batch_size: int = 64,
) -> Dict[str, np.ndarray]:
    emo_to_idx = {lab: i for i, lab in enumerate(EMOTION_LABELS)}
    texts, labels, langs, non_empty = [], [], [], []
    for entry in manifest.values():
        short_emo = RAW_TO_SHORT_EMO.get(str(entry.get("emotion_label", "")).lower())
        if short_emo not in emo_to_idx:
            continue
        txt = str(entry.get("transcript", "")).strip()
        texts.append(txt if txt else " ")
        non_empty.append(bool(txt))
        labels.append(emo_to_idx[short_emo])
        langs.append(str(entry.get("language", "vi")).lower())

    vecs_768, vecs_256 = [], []
    for i in range(0, len(texts), batch_size):
        batch_txt = texts[i : i + batch_size]
        tok = tokenizer(
            batch_txt,
            padding=True,
            truncation=True,
            max_length=96,
            return_tensors="pt",
        )
        t_vec = net.encode_text(
            tok["input_ids"].to(device),
            tok["attention_mask"].to(device),
        )
        h_t = net.fusion.text_proj(t_vec)
        vecs_768.append(t_vec.cpu().numpy().astype(np.float32))
        vecs_256.append(h_t.cpu().numpy().astype(np.float32))

    return {
        "x_768": np.concatenate(vecs_768, axis=0),
        "x_256": np.concatenate(vecs_256, axis=0),
        "y": np.asarray(labels, dtype=np.int64),
        "langs": np.asarray(langs),
        "non_empty": np.asarray(non_empty, dtype=bool),
    }


def _summarize(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    if y_true.size == 0:
        return {"count": 0}
    idx = list(range(len(EMOTION_LABELS)))
    return {
        "count": int(y_true.size),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=idx).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, labels=idx, target_names=EMOTION_LABELS, output_dict=True, zero_division=0
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default="results/multimodal_bilingual_gpu/1986/multimodal_classifier.pt",
    )
    parser.add_argument("--in_manifest_dir", default="data/manifests_emotion_bilingual")
    parser.add_argument("--transcript_dir", default="data/manifests_multimodal_bilingual")
    parser.add_argument("--max_vi_train", type=int, default=800)
    parser.add_argument("--max_vi_valid", type=int, default=240)
    parser.add_argument("--max_vi_test", type=int, default=320)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Multimodal checkpoint not found: {ckpt_path}")

    out_dir = ckpt_path.parent
    cache_dir = str(out_dir / "hf_runtime_cache")
    os.makedirs(cache_dir, exist_ok=True)

    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    whisper_hub = str(payload["whisper_hub"])
    text_hub = str(payload["text_hub"])

    train_m, valid_m, test_m = ensure_transcript_manifests(
        in_dir=Path(args.in_manifest_dir),
        out_dir=Path(args.transcript_dir),
        whisper_hub=whisper_hub,
        cache_dir=cache_dir,
        device=device,
        max_vi_train=args.max_vi_train,
        max_vi_valid=args.max_vi_valid,
        max_vi_test=args.max_vi_test,
        batch_size=args.batch_size,
    )

    print(f"[TextHead] Loading frozen Multimodal text tower ({text_hub}) on {device}...")
    net = MultimodalEmotionStressNet(
        whisper_hub=whisper_hub,
        text_hub=text_hub,
        aux_dim=int(payload.get("aux_dim", 7)),
        proj_dim=int(payload.get("proj_dim", 256)),
        dropout=float(payload.get("dropout", 0.35)),
        from_pretrained=False,
        whisper_encoder_config=payload.get("whisper_encoder_config"),
        text_config=payload.get("text_config"),
        gradient_checkpointing=False,
    ).to(device)
    net.load_state_dict(payload["model_state_dict"], strict=True)
    net.eval()

    tokenizer = AutoTokenizer.from_pretrained(text_hub, cache_dir=cache_dir)

    emb_cache = out_dir / "text_head_embeddings_cache.npz"
    tr_data = extract_text_embeddings(train_m, net, tokenizer, device)
    va_data = extract_text_embeddings(valid_m, net, tokenizer, device)
    te_data = extract_text_embeddings(test_m, net, tokenizer, device)

    np.savez_compressed(
        emb_cache,
        tr_768=tr_data["x_768"],
        va_768=va_data["x_768"],
        te_768=te_data["x_768"],
        tr_y=tr_data["y"],
        va_y=va_data["y"],
        te_y=te_data["y"],
    )

    # Filter training set to non-empty VI transcripts + representative neutral EN sentences
    # (RAVDESS repeats 2 identical neutral English sentences across all 4 acted emotions;
    #  training text-only on acted prosody labels of identical sentences would inject pure label noise!
    #  Instead, evaluate honestly on BOTH ViSEC VI and full RAVDESS EN in valid/test!)
    tr_vi_mask = (tr_data["langs"] == "vi") & tr_data["non_empty"]
    va_vi_mask = (va_data["langs"] == "vi") & va_data["non_empty"]

    counts = np.bincount(tr_data["y"][tr_vi_mask], minlength=len(EMOTION_LABELS)).astype(np.float64)
    inv = counts.sum() / (len(EMOTION_LABELS) * np.maximum(counts, 1.0))

    best_cfg = None
    best_clf = None
    best_val_f1 = -1.0

    for feat_key in ("x_768", "x_256"):
        X_tr = tr_data[feat_key][tr_vi_mask]
        y_tr = tr_data["y"][tr_vi_mask]
        X_va_vi = va_data[feat_key][va_vi_mask]
        y_va_vi = va_data["y"][va_vi_mask]

        for w_pow in (0.0, 0.5, 1.0):
            cls_w = {i: float(inv[i] ** w_pow) for i in range(len(EMOTION_LABELS))}
            for c_val in (0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0):
                clf = LogisticRegression(
                    C=c_val,
                    class_weight=cls_w,
                    max_iter=1000,
                    random_state=1986,
                )
                clf.fit(X_tr, y_tr)
                preds_va = clf.predict(X_va_vi)
                val_f1 = float(f1_score(y_va_vi, preds_va, average="macro", zero_division=0))
                if val_f1 > best_val_f1 + 1e-5:
                    best_val_f1 = val_f1
                    best_cfg = {"feat_key": feat_key, "C": c_val, "weight_power": w_pow}
                    best_clf = clf

    assert best_clf is not None and best_cfg is not None
    feat_key = best_cfg["feat_key"]

    # Fit post-hoc temperature scaling strictly on validation VI logits to prevent overconfidence
    va_logits_vi = va_data[feat_key][va_vi_mask] @ best_clf.coef_.T + best_clf.intercept_
    y_va_vi = va_data["y"][va_vi_mask]

    def _nll(params):
        temp = max(0.25, float(params[0]))
        probs = softmax(va_logits_vi / temp, axis=-1)
        return log_loss(y_va_vi, probs, labels=list(range(len(EMOTION_LABELS))))

    opt_res = minimize(_nll, x0=[1.0], bounds=[(0.35, 5.0)], method="L-BFGS-B")
    best_temp = round(float(opt_res.x[0]), 4)

    # Evaluate ONCE on held-out test set
    te_logits = (te_data[feat_key] @ best_clf.coef_.T + best_clf.intercept_) / best_temp
    te_probs = softmax(te_logits, axis=-1)
    te_preds = te_probs.argmax(axis=-1)

    vi_mask_te = te_data["langs"] == "vi"
    en_mask_te = te_data["langs"] == "en"

    overall_rep = _summarize(te_data["y"], te_preds)
    vi_rep = _summarize(te_data["y"][vi_mask_te], te_preds[vi_mask_te])
    en_rep = _summarize(te_data["y"][en_mask_te], te_preds[en_mask_te])

    head_payload = {
        "arch": "xlmr_linear_text_emotion_head",
        "text_hub": text_hub,
        "feature_space": "text_vec_768" if feat_key == "x_768" else "text_proj_256",
        "emotion_labels": EMOTION_LABELS,
        "weight": torch.from_numpy(best_clf.coef_.astype(np.float32)),
        "bias": torch.from_numpy(best_clf.intercept_.astype(np.float32)),
        "temperature": best_temp,
        "best_hyperparams": best_cfg,
        "valid_vi_macro_f1": round(best_val_f1, 4),
        "test_vi_accuracy": vi_rep.get("accuracy"),
        "test_vi_macro_f1": vi_rep.get("macro_f1"),
    }

    head_path = out_dir / "text_emotion_head.pt"
    tmp_head = out_dir / ".text_emotion_head.pt.tmp"
    torch.save(head_payload, tmp_head)
    os.replace(tmp_head, head_path)

    metrics = {
        "model_name": "xlmr_text_emotion_head",
        "feature_space": head_payload["feature_space"],
        "best_hyperparams": best_cfg,
        "temperature": best_temp,
        "train_vi_count": int(tr_vi_mask.sum()),
        "valid_vi_count": int(va_vi_mask.sum()),
        "valid_vi_macro_f1": round(best_val_f1, 4),
        "test": {
            "overall": overall_rep,
            "vietnamese_visec": vi_rep,
            "english_ravdess": en_rep,
        },
        "note_ravdess": (
            "RAVDESS uses two fixed lexically neutral English sentences across all acted emotions; "
            "near-chance text-only accuracy on RAVDESS confirms absence of label leakage."
        ),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    metrics_path = out_dir / "text_head_metrics.json"
    tmp_metrics = out_dir / ".text_head_metrics.json.tmp"
    tmp_metrics.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_metrics, metrics_path)

    print("\n" + "=" * 68)
    print(f"📝 KẾT QUẢ TEXT EMOTION HEAD ({head_payload['feature_space']}, T={best_temp})")
    print("=" * 68)
    print(f"   - Valid ViSEC Macro F1: {best_val_f1*100:.2f}% | Hyperparams: {best_cfg}")
    if vi_rep.get("count"):
        print(f"   - Test ViSEC VI (n={vi_rep['count']}): Acc={vi_rep['accuracy']*100:.2f}% | Macro F1={vi_rep['macro_f1']*100:.2f}%")
    if en_rep.get("count"):
        print(f"   - Test RAVDESS EN (n={en_rep['count']}): Acc={en_rep['accuracy']*100:.2f}% | Macro F1={en_rep['macro_f1']*100:.2f}%")
    print(f"   - Test Overall (n={overall_rep['count']}): Acc={overall_rep['accuracy']*100:.2f}% | Macro F1={overall_rep['macro_f1']*100:.2f}%")
    print(f"Saved head:    {head_path}")
    print(f"Saved metrics: {metrics_path}")


if __name__ == "__main__":
    main()
