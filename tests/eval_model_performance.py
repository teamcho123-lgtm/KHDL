"""Reproducible Model Recognition Performance Evaluation Script (Zero Data Leakage).

Evaluates all 3 models on speaker-independent RAVDESS splits:
- valid: Actor_17..20 (use for threshold/safeguard calibration)
- test:  Actor_21..24 (use strictly for final reporting)

Usage:
    python tests/eval_model_performance.py --split valid --sweep-safeguard 55,60,65,70,75 --sweep-speaker 0.45,0.48,0.50,0.55,0.58,0.60
    python tests/eval_model_performance.py --split test
"""

import argparse
import glob
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.pipeline import StressAnalysisPipeline

EMO_CODE_MAP = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

SPLIT_ACTORS = {
    "valid": ("Actor_17", "Actor_18", "Actor_19", "Actor_20"),
    "test": ("Actor_21", "Actor_22", "Actor_23", "Actor_24"),
}


def actor_gender(actor_code: str) -> str:
    return "female" if int(actor_code.split("_")[1]) % 2 == 0 else "male"


def emo_from_utt(utt_id: str) -> str:
    parts = utt_id.split("-")
    return EMO_CODE_MAP.get(parts[2], "unknown") if len(parts) == 7 else "unknown"


def parse_float_list(csv_str: str) -> list[float]:
    return [float(x.strip()) for x in csv_str.split(",") if x.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["valid", "test"], default="test")
    parser.add_argument("--config", default="configs/hparams_inference.yaml")
    parser.add_argument("--sweep-safeguard", default="", help="Comma-separated max_score values to sweep")
    parser.add_argument("--sweep-speaker", default="", help="Comma-separated speaker thresholds to sweep")
    args = parser.parse_args()

    t0 = time.perf_counter()
    pipeline = StressAnalysisPipeline.from_config(args.config)
    load_s = time.perf_counter() - t0
    print("=" * 72)
    print(f"MODEL PERFORMANCE EVALUATION | split={args.split.upper()} | startup={load_s:.2f}s | ready={pipeline.ready}")
    print(
        f"Config: safeguard={pipeline.acoustic_safeguard_enabled} "
        f"[{pipeline.safeguard_min_score}, {pipeline.safeguard_max_score}), "
        f"emo_sad_safeguard={pipeline.emotion_sad_safeguard_enabled}, "
        f"spk_sim={pipeline.speaker_similarity_threshold}, spk_id={pipeline.speaker_identification_threshold}, "
        f"pos_conv_repaired={pipeline.emotion_pos_conv_repaired}"
    )
    print("=" * 72)

    manifest_path = ROOT / "data" / "manifests" / f"{args.split}.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # =========================================================================
    # 1. HYBRID STRESS MODEL + SAFEGUARD
    # =========================================================================
    y_true = []
    y_raw_pred = []
    y_raw_prob = []
    y_pipe_pred = []
    is_calm_flags = []
    genders = []
    emos = []
    methods = Counter()

    t_acoustic_list, t_stress_list, t_ecapa_list, t_emo_list = [], [], [], []
    embeddings_by_utt = {}
    meta_by_utt = {}

    for utt_id, item in sorted(manifest.items()):
        wav_path = str(ROOT / item["wav"])
        true_lbl = 1 if item["stress_label"] == "stress" else 0
        gender = actor_gender(item["speaker_id"])
        emo_true = emo_from_utt(utt_id)

        waveform, effective_wav, temp_wav = pipeline._validate_and_prepare_audio(wav_path)
        try:
            ta0 = time.perf_counter()
            extracted = pipeline.acoustic_extractor.extract_features_with_quality(effective_wav)
            t_acoustic_list.append((time.perf_counter() - ta0) * 1000.0)
            raw_metrics = extracted["metrics"]
            quality = extracted["quality"]

            ts0 = time.perf_counter()
            valid_feats = {k: float(v) for k, v in raw_metrics.items() if v is not None}
            fvec = pipeline.acoustic_extractor.get_feature_vector(effective_wav, features=valid_feats)
            pred = pipeline.stress_model.predict(waveform, fvec, sample_rate=pipeline.sample_rate)
            t_stress_list.append((time.perf_counter() - ts0) * 1000.0)

            raw_prob = float(pred["stress_probability"])
            raw_score = raw_prob * 100.0
            raw_pred = 1 if pred["predicted_label"] == "stress" else 0

            is_calm = pipeline._is_acoustically_calm(raw_metrics, quality)
            in_band = pipeline.safeguard_min_score <= raw_score < pipeline.safeguard_max_score
            if pipeline.acoustic_safeguard_enabled and in_band and is_calm:
                pipe_score = round(float(np.clip(raw_score * 0.40, 25.0, 35.0)), 1)
                method = "acoustic_safeguard_hybrid"
            else:
                pipe_score = round(raw_score, 1)
                method = "trained_hybrid_model"
            pipe_pred = 1 if pipe_score >= pipeline.stress_threshold else 0

            methods[method] += 1
            y_true.append(true_lbl)
            y_raw_pred.append(raw_pred)
            y_raw_prob.append(raw_prob)
            y_pipe_pred.append(pipe_pred)
            is_calm_flags.append(is_calm)
            genders.append(gender)
            emos.append(emo_true)

            te0 = time.perf_counter()
            emb = pipeline.calibrator.extract_embedding(effective_wav)
            t_ecapa_list.append((time.perf_counter() - te0) * 1000.0)
            embeddings_by_utt[utt_id] = emb
            meta_by_utt[utt_id] = {
                "speaker_id": item["speaker_id"],
                "gender": gender,
                "emo": emo_true,
                "stress_label": item["stress_label"],
            }
        finally:
            if temp_wav and os.path.exists(temp_wav):
                os.remove(temp_wav)

    y_true_arr = np.array(y_true)
    y_raw_pred_arr = np.array(y_raw_pred)
    y_raw_prob_arr = np.array(y_raw_prob)
    y_pipe_pred_arr = np.array(y_pipe_pred)

    def summarize(title, preds, probs=None):
        acc = accuracy_score(y_true_arr, preds)
        mf1 = f1_score(y_true_arr, preds, average="macro", zero_division=0)
        cm = confusion_matrix(y_true_arr, preds).tolist()
        tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
        n_rec = tn / max(tn + fp, 1)
        s_rec = tp / max(tp + fn, 1)
        auc_s = f", ROC-AUC={roc_auc_score(y_true_arr, probs):.4f}" if probs is not None else ""
        print(
            f"\n[{title}]\n"
            f"  Acc={acc*100:.2f}%, Macro-F1={mf1*100:.2f}%{auc_s}\n"
            f"  Normal Recall={n_rec*100:.2f}% ({tn}/{tn+fp}) | Stress Recall={s_rec*100:.2f}% ({tp}/{tp+fn})\n"
            f"  CM [[TN, FP], [FN, TP]]: {cm}"
        )

    print(f"\n1. HYBRID STRESS MODEL ({args.split}.json, n={len(y_true_arr)})")
    summarize("Raw StressModel (no safeguard)", y_raw_pred_arr, y_raw_prob_arr)
    summarize("Pipeline Uncalibrated (configured safeguard)", y_pipe_pred_arr)
    print(f"  Methods: {dict(methods)}")

    for g in ("male", "female"):
        idx = [i for i, x in enumerate(genders) if x == g]
        acc_r = accuracy_score(y_true_arr[idx], y_raw_pred_arr[idx])
        acc_p = accuracy_score(y_true_arr[idx], y_pipe_pred_arr[idx])
        cm_p = confusion_matrix(y_true_arr[idx], y_pipe_pred_arr[idx]).tolist()
        print(f"  Gender {g:<6} (n={len(idx)}): Raw Acc={acc_r*100:.2f}% | +Safeguard Acc={acc_p*100:.2f}% CM={cm_p}")

    if args.sweep_safeguard:
        print("\n  --- Safeguard Max-Score Sweep (on current split) ---")
        for max_s in parse_float_list(args.sweep_safeguard):
            preds = []
            for prob, calm in zip(y_raw_prob_arr, is_calm_flags):
                sc = prob * 100.0
                if pipeline.safeguard_min_score <= sc < max_s and calm:
                    preds.append(0)
                else:
                    preds.append(1 if sc >= pipeline.stress_threshold else 0)
            preds_arr = np.array(preds)
            cm = confusion_matrix(y_true_arr, preds_arr).tolist()
            tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
            acc = accuracy_score(y_true_arr, preds_arr)
            mf1 = f1_score(y_true_arr, preds_arr, average="macro", zero_division=0)
            print(
                f"    band=[{pipeline.safeguard_min_score:.0f}, {max_s:.0f}): "
                f"Acc={acc*100:.2f}%, Macro-F1={mf1*100:.2f}%, "
                f"NormRec={tn/(tn+fp)*100:.2f}%, StressRec={tp/(tp+fn)*100:.2f}%, CM={cm}"
            )

    # =========================================================================
    # 2. EMOTION MODEL (IEMOCAP Wav2Vec2)
    # =========================================================================
    print(f"\n2. EMOTION MODEL (IEMOCAP Wav2Vec2, actors={SPLIT_ACTORS[args.split]})")
    rav_to_iemocap = {"01": "neu", "02": "neu", "03": "hap", "04": "sad", "05": "ang"}
    emo_y_true, emo_raw_pred, emo_safe_pred = [], [], []
    emo_by_rav = defaultdict(Counter)
    safeguard_flips = Counter()

    for actor in SPLIT_ACTORS[args.split]:
        for wav_file in sorted(glob.glob(str(ROOT / "data/raw/RAVDESS" / actor / "*.wav"))):
            utt = Path(wav_file).stem
            parts = utt.split("-")
            if len(parts) != 7 or parts[2] not in ("01", "02", "03", "04", "05", "06"):
                continue
            code = parts[2]
            rav_name = EMO_CODE_MAP[code]

            waveform, effective_wav, temp_wav = pipeline._validate_and_prepare_audio(wav_file)
            try:
                extracted = pipeline.acoustic_extractor.extract_features_with_quality(effective_wav)
                is_calm = pipeline._is_acoustically_calm(extracted["metrics"], extracted["quality"])

                tm0 = time.perf_counter()
                emo_res = pipeline._classify_emotion(waveform)
                t_emo_list.append((time.perf_counter() - tm0) * 1000.0)

                raw_lbl = emo_res["label"]
                safe_lbl = "neu" if (raw_lbl == "sad" and is_calm) else raw_lbl
                if safe_lbl != raw_lbl:
                    safeguard_flips[rav_name] += 1

                emo_by_rav[rav_name][raw_lbl] += 1
                if code in rav_to_iemocap:
                    emo_y_true.append(rav_to_iemocap[code])
                    emo_raw_pred.append(raw_lbl)
                    emo_safe_pred.append(safe_lbl)
            finally:
                if temp_wav and os.path.exists(temp_wav):
                    os.remove(temp_wav)

    labels_4 = ["neu", "ang", "hap", "sad"]
    raw_acc = accuracy_score(emo_y_true, emo_raw_pred)
    raw_f1 = f1_score(emo_y_true, emo_raw_pred, labels=labels_4, average="macro", zero_division=0)
    safe_acc = accuracy_score(emo_y_true, emo_safe_pred)
    safe_f1 = f1_score(emo_y_true, emo_safe_pred, labels=labels_4, average="macro", zero_division=0)
    print(f"  Raw IEMOCAP (n={len(emo_y_true)}):        Acc={raw_acc*100:.2f}%, Macro-F1={raw_f1*100:.2f}%")
    print(f"  +Emotion Safeguard (sad->neu): Acc={safe_acc*100:.2f}%, Macro-F1={safe_f1*100:.2f}%")
    print("\n  Raw IEMOCAP Classification Report:")
    print(classification_report(emo_y_true, emo_raw_pred, labels=labels_4, zero_division=0))
    print("  +Emotion Safeguard Classification Report:")
    print(classification_report(emo_y_true, emo_safe_pred, labels=labels_4, zero_division=0))
    print("  Raw predictions by RAVDESS emotion:")
    for r in ("neutral", "calm", "happy", "sad", "angry", "fearful"):
        print(f"    {r:<8} -> {dict(emo_by_rav[r])}")
    print(f"  Emotion Safeguard flips (sad->neu) by RAVDESS label: {dict(safeguard_flips)}")

    # =========================================================================
    # 3. SPEAKER VERIFICATION (ECAPA-TDNN): 1-SAMPLE vs 3-SAMPLE BASELINE
    # =========================================================================
    print(f"\n3. SPEAKER VERIFICATION (ECAPA-TDNN, actors={SPLIT_ACTORS[args.split]})")
    utt_keys = sorted(embeddings_by_utt.keys())
    same_calm, same_cross, diff_spk = [], [], []
    for i in range(len(utt_keys)):
        u1, m1, e1 = utt_keys[i], meta_by_utt[utt_keys[i]], embeddings_by_utt[utt_keys[i]]
        for j in range(i + 1, len(utt_keys)):
            u2, m2, e2 = utt_keys[j], meta_by_utt[utt_keys[j]], embeddings_by_utt[utt_keys[j]]
            sim = pipeline.calibrator.compute_similarity(e1, e2)
            if m1["speaker_id"] == m2["speaker_id"]:
                if m1["stress_label"] == "normal" and m2["stress_label"] == "normal":
                    same_calm.append(sim)
                elif m1["stress_label"] != m2["stress_label"]:
                    same_cross.append(sim)
            else:
                diff_spk.append(sim)

    # Multi-sample baseline simulation: average 3 L2-normalized calm utterances per actor, evaluate against remaining
    multi_same_calm, multi_same_cross, multi_diff = [], [], []
    by_actor_normal = defaultdict(list)
    for u in utt_keys:
        if meta_by_utt[u]["stress_label"] == "normal":
            by_actor_normal[meta_by_utt[u]["speaker_id"]].append(u)

    actor_proto = {}
    proto_used = set()
    for actor, norm_utts in by_actor_normal.items():
        enroll = norm_utts[:3]
        proto_used.update(enroll)
        vecs = []
        for u in enroll:
            v = embeddings_by_utt[u]
            n = np.linalg.norm(v)
            vecs.append(v / max(n, 1e-8))
        mean_v = np.mean(vecs, axis=0)
        actor_proto[actor] = mean_v / max(np.linalg.norm(mean_v), 1e-8)

    for u in utt_keys:
        if u in proto_used:
            continue
        m = meta_by_utt[u]
        e = embeddings_by_utt[u]
        for actor, proto in actor_proto.items():
            sim = pipeline.calibrator.compute_similarity(e, proto)
            if m["speaker_id"] == actor:
                if m["stress_label"] == "normal":
                    multi_same_calm.append(sim)
                else:
                    multi_same_cross.append(sim)
            else:
                multi_diff.append(sim)

    print(
        f"  1-Sample Pairwise: calm-calm med={np.median(same_calm):.3f} (min={np.min(same_calm):.3f}), "
        f"calm-stress med={np.median(same_cross):.3f}, impostor max={np.max(diff_spk):.3f}"
    )
    print(
        f"  3-Sample Baseline: calm-calm med={np.median(multi_same_calm):.3f} (min={np.min(multi_same_calm):.3f}), "
        f"calm-stress med={np.median(multi_same_cross):.3f}, impostor max={np.max(multi_diff):.3f}"
    )

    thresholds = parse_float_list(args.sweep_speaker) if args.sweep_speaker else [
        pipeline.speaker_similarity_threshold,
        pipeline.speaker_identification_threshold,
    ]
    for thr in sorted(set(thresholds)):
        t1_c = float(np.mean(np.array(same_calm) >= thr)) * 100.0
        t1_s = float(np.mean(np.array(same_cross) >= thr)) * 100.0
        f1_i = float(np.mean(np.array(diff_spk) >= thr)) * 100.0
        t3_c = float(np.mean(np.array(multi_same_calm) >= thr)) * 100.0
        t3_s = float(np.mean(np.array(multi_same_cross) >= thr)) * 100.0
        f3_i = float(np.mean(np.array(multi_diff) >= thr)) * 100.0
        print(
            f"  thr={thr:.2f} | 1-sample: calm={t1_c:6.2f}%, cross={t1_s:5.2f}%, FAR={f1_i:4.2f}% "
            f"| 3-sample: calm={t3_c:6.2f}%, cross={t3_s:5.2f}%, FAR={f3_i:4.2f}%"
        )

    # =========================================================================
    # 4. CPU LATENCY
    # =========================================================================
    print("\n4. CPU LATENCY (ms per clip)")
    for name, arr in [
        ("Parselmouth Acoustic (5D)", t_acoustic_list),
        ("ECAPA-TDNN Embedding", t_ecapa_list),
        ("Stress Hybrid Wav2Vec2", t_stress_list),
        ("Emotion IEMOCAP Wav2Vec2", t_emo_list),
    ]:
        a = np.array(arr)
        print(f"  {name:<26}: mean={a.mean():.1f} ms, p50={np.median(a):.1f} ms, p95={np.percentile(a,95):.1f} ms")
    total_mean = np.mean(t_acoustic_list) + np.mean(t_ecapa_list) + np.mean(t_stress_list) + np.mean(t_emo_list)
    print(f"  Estimated Total Pipeline  : ~{total_mean:.1f} ms/clip")


if __name__ == "__main__":
    main()
