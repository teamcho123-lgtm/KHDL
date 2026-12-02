"""Evaluate StressAnalysisPipeline on the 100-sample user Vietnamese voice dataset.

Runs both:
  1. Uncalibrated mode (no user_id / no baseline)
  2. Calibrated mode (registered temporary baseline 'test_eval_user_phuoc', auto-deleted in finally)

Outputs binary accuracy, macro F1, normal recall, stress recall, confusion matrix,
per-subclass breakdown, and emotion distribution.
"""

import json
import os
import sys
from collections import Counter
from pathlib import Path

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import StressAnalysisPipeline


def evaluate_mode(pipeline: StressAnalysisPipeline, manifest: dict, user_id=None):
    y_true = []
    y_pred = []
    by_sub = {}
    emotions_by_sub = {}

    for utt_id, item in manifest.items():
        wav_path = PROJECT_ROOT / item["wav"]
        res = pipeline.analyze(
            str(wav_path),
            user_id=user_id,
            verify_speaker=bool(user_id),
        )
        score = res["assessment"]["stress_score"]
        status = res["assessment"]["status"]
        sub = item["sub_label"]
        true_bin = 1 if item["stress_label"] == "stress" else 0
        pred_bin = 1 if (score is not None and score >= pipeline.stress_threshold) else 0

        y_true.append(true_bin)
        y_pred.append(pred_bin)

        by_sub.setdefault(sub, []).append(
            {
                "score": score,
                "status": status,
                "verified": res["speaker"]["verified"],
                "method": res["assessment"]["method"],
                "correct": int(pred_bin == true_bin),
            }
        )
        em_label = res["emotion"]["label"] if res["emotion"] else "none"
        emotions_by_sub.setdefault(sub, Counter())[em_label] += 1

    acc = accuracy_score(y_true, y_pred)
    mf1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    norm_rec = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
    stress_rec = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    cm = confusion_matrix(y_true, y_pred).tolist()

    return {
        "accuracy": round(float(acc), 4),
        "macro_f1": round(float(mf1), 4),
        "normal_recall": round(float(norm_rec), 4),
        "stress_recall": round(float(stress_rec), 4),
        "confusion_matrix": cm,
        "by_sub": {
            sub: {
                "count": len(vals),
                "acc": round(sum(v["correct"] for v in vals) / len(vals), 4),
                "avg_score": round(
                    sum(v["score"] for v in vals if v["score"] is not None) / len(vals), 1
                ),
                "verified_count": sum(1 for v in vals if v["verified"] is True),
                "status_counts": dict(Counter(v["status"] for v in vals)),
                "emotions": dict(emotions_by_sub[sub]),
            }
            for sub, vals in by_sub.items()
        },
    }


def main():
    manifest_path = PROJECT_ROOT / "data" / "user_test_100" / "manifest.json"
    baseline_wav = PROJECT_ROOT / "data" / "user_test_100" / "baseline_calm.wav"
    if not manifest_path.is_file():
        print(f"Manifest not found: {manifest_path}")
        sys.exit(1)

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    pipeline = StressAnalysisPipeline.from_config(str(PROJECT_ROOT / "configs" / "hparams_inference.yaml"))
    print(f"Active Stress Dataset: {pipeline.stress_dataset_label}")
    print(f"Active Emotion Backend: {pipeline.emotion_backend}")

    temp_uid = "test_eval_user_phuoc"
    try:
        print("\n[1/2] Evaluating UNCALIBRATED mode (no baseline) on 100 samples...")
        uncal = evaluate_mode(pipeline, manifest, user_id=None)

        print("[2/2] Registering temporary baseline & evaluating CALIBRATED mode on 100 samples...")
        pipeline.register_baseline(temp_uid, str(baseline_wav), overwrite=True)
        cal = evaluate_mode(pipeline, manifest, user_id=temp_uid)

        report = {"uncalibrated": uncal, "calibrated": cal}
        out_path = PROJECT_ROOT / "data" / "user_test_100" / "evaluation_report.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        print("\n=== KẾT QUẢ BENCHMARK 100 MẪU GIỌNG TIẾNG VIỆT ===")
        print(json.dumps(report, indent=2, ensure_ascii=False))
        print(f"\nSaved evaluation report to: {out_path}")
    finally:
        pipeline.delete_baseline(temp_uid)


if __name__ == "__main__":
    main()
