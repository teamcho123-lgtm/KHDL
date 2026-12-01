"""Train and evaluate the hybrid Wav2Vec2 + acoustic stress classifier."""

import argparse
import json
import os

import speechbrain as sb
import torch
from hyperpyyaml import load_hyperpyyaml

from src.brain_trainer import StressBrain
from src.dataset import create_dynamic_dataloader, dataio_prep


def _masked_mean_pool(features: torch.Tensor, wav_lens: torch.Tensor) -> torch.Tensor:
    """Exact same Masked Mean Pooling used in StressBrain and StressModel."""
    frame_lens = torch.round(wav_lens * features.shape[1]).long()
    frame_lens = frame_lens.clamp(min=1, max=features.shape[1])
    mask = (
        torch.arange(features.shape[1], device=features.device)[None, :]
        < frame_lens[:, None]
    )
    pooled = (features * mask.unsqueeze(-1)).sum(dim=1)
    return pooled / frame_lens.unsqueeze(-1)


@torch.inference_mode()
def _extract_frozen_split(wav2vec2, loader, device: str, desc: str):
    """Extract concatenated [pooled_wav2vec2, acoustic_phys] features once for frozen encoder."""
    from tqdm import tqdm

    wav2vec2.to(device).eval()
    xs, ys = [], []
    for batch in tqdm(loader, desc=desc):
        batch = batch.to(device)
        wavs, wav_lens = batch.sig
        acoustic = batch.acoustic_phys_tensor.data.float().to(device)
        labels = batch.stress_label_encoded.data.long().view(-1)
        features = wav2vec2(wavs, wav_lens)
        pooled = _masked_mean_pool(features, wav_lens)
        fused = torch.cat((pooled, acoustic), dim=-1)
        xs.append(fused.cpu())
        ys.append(labels.cpu())
    return torch.cat(xs, dim=0), torch.cat(ys, dim=0)


def _train_fast_frozen(hparams, train_loader, valid_loader, test_loader, device: str):
    """Fast mathematically equivalent training when wav2vec2 is frozen."""
    wav2vec2 = hparams["modules"]["wav2vec2"]
    output_mlp = hparams["modules"]["output_mlp"].to(device)
    checkpointer = hparams["checkpointer"]

    print("[FastFrozen] Extracting frozen Wav2Vec2 + Acoustic features once (Train / Valid / Test)...")
    x_train, y_train = _extract_frozen_split(wav2vec2, train_loader, device, "Extract Train")
    x_valid, y_valid = _extract_frozen_split(wav2vec2, valid_loader, device, "Extract Valid")
    x_test, y_test = _extract_frozen_split(wav2vec2, test_loader, device, "Extract Test")

    optimizer = torch.optim.AdamW(
        output_mlp.parameters(),
        lr=float(hparams["lr"]),
        weight_decay=float(hparams["weight_decay"]),
    )
    class_weights = None
    if hparams.get("class_weights"):
        class_weights = torch.tensor(hparams["class_weights"], dtype=torch.float32, device=device)

    batch_size = 64
    num_epochs = int(hparams["number_of_epochs"])
    best_valid_loss = float("inf")
    bad_epochs = 0

    for epoch in range(1, num_epochs + 1):
        output_mlp.train()
        perm = torch.randperm(x_train.shape[0])
        total_loss = 0.0
        n_batches = 0
        for start in range(0, x_train.shape[0], batch_size):
            idx = perm[start : start + batch_size]
            xb = x_train[idx].to(device)
            yb = y_train[idx].to(device)
            optimizer.zero_grad()
            log_probs = torch.log_softmax(output_mlp(xb), dim=-1)
            loss = torch.nn.functional.nll_loss(log_probs, yb, weight=class_weights)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1
        train_loss = total_loss / max(n_batches, 1)

        output_mlp.eval()
        with torch.inference_mode():
            v_log_probs = torch.log_softmax(output_mlp(x_valid.to(device)), dim=-1)
            v_loss = float(torch.nn.functional.nll_loss(v_log_probs, y_valid.to(device), weight=class_weights).item())
            v_preds = v_log_probs.argmax(dim=-1).cpu()
            v_acc = float((v_preds == y_valid).float().mean().item())
            v_err = 1.0 - v_acc

        if v_loss < best_valid_loss - float(hparams["lr_min_delta"]):
            best_valid_loss = v_loss
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= int(hparams["lr_patience"]):
                for group in optimizer.param_groups:
                    group["lr"] = max(group["lr"] * float(hparams["lr_factor"]), float(hparams["min_learning_rate"]))
                bad_epochs = 0

        hparams["train_logger"].log_stats(
            stats_meta={"epoch": epoch, "output_mlp": optimizer.param_groups[0]["lr"]},
            train_stats={"loss": train_loss},
            valid_stats={"loss": v_loss, "accuracy": v_acc, "error_rate": v_err},
        )
        checkpointer.save_and_keep_only(
            meta={"error_rate": v_err},
            min_keys=["error_rate"],
        )

    checkpointer.recover_if_possible(min_key="error_rate")
    output_mlp.eval()
    with torch.inference_mode():
        t_log_probs = torch.log_softmax(output_mlp(x_test.to(device)), dim=-1)
        t_loss = float(torch.nn.functional.nll_loss(t_log_probs, y_test.to(device), weight=class_weights).item())
        t_preds = t_log_probs.argmax(dim=-1).cpu().tolist()
        t_targets = y_test.tolist()
        t_acc = sum(int(p == y) for p, y in zip(t_preds, t_targets)) / max(len(t_targets), 1)
    hparams["train_logger"].log_stats(
        stats_meta={},
        test_stats={"loss": t_loss, "accuracy": t_acc, "error_rate": 1.0 - t_acc},
    )
    return t_loss, t_preds, t_targets, {"loss": t_loss, "accuracy": t_acc, "error_rate": 1.0 - t_acc}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hparams", default="configs/hparams_train.yaml")
    parser.add_argument("--device", default=None, help="cpu, cuda, or cuda:0")
    parser.add_argument(
        "--fast_frozen",
        action="store_true",
        help="Cache frozen Wav2Vec2 embeddings once to accelerate CPU training",
    )
    args = parser.parse_args()

    with open(args.hparams, "r", encoding="utf-8") as stream:
        hparams = load_hyperpyyaml(stream)

    sb.utils.seed_everything(int(hparams["seed"]))
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(hparams["output_folder"], exist_ok=True)
    os.makedirs(hparams["save_folder"], exist_ok=True)

    train_data, valid_data, test_data, _ = dataio_prep(hparams)
    train_loader = create_dynamic_dataloader(
        train_data,
        max_batch_length=float(hparams["max_batch_length"]),
        num_buckets=int(hparams["num_buckets"]),
        shuffle=True,
        num_workers=int(hparams["num_workers"]),
    )
    valid_loader = create_dynamic_dataloader(
        valid_data,
        max_batch_length=float(hparams["max_batch_length"]),
        num_buckets=int(hparams["num_buckets"]),
        shuffle=False,
        num_workers=int(hparams["num_workers"]),
    )
    test_loader = create_dynamic_dataloader(
        test_data,
        max_batch_length=float(hparams["max_batch_length"]),
        num_buckets=int(hparams["num_buckets"]),
        shuffle=False,
        num_workers=int(hparams["num_workers"]),
    )

    from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score, recall_score

    if args.fast_frozen and getattr(hparams["modules"]["wav2vec2"], "freeze", False):
        test_loss, preds, targets, last_metrics = _train_fast_frozen(
            hparams, train_loader, valid_loader, test_loader, device
        )
    else:
        brain = StressBrain(
            modules=hparams["modules"],
            hparams=hparams,
            run_opts={"device": device},
            checkpointer=hparams["checkpointer"],
        )
        brain.fit(
            epoch_counter=hparams["epoch_counter"],
            train_set=train_loader,
            valid_set=valid_loader,
        )
        test_loss = brain.evaluate(test_loader, min_key="error_rate")
        preds = getattr(brain, "all_preds", [])
        targets = getattr(brain, "all_targets", [])
        last_metrics = getattr(brain, "last_metrics", {})

    acc = accuracy_score(targets, preds) if len(preds) > 0 else (1.0 - last_metrics.get("error_rate", 0.0))
    macro_f1 = f1_score(targets, preds, average="macro", zero_division=0) if len(preds) > 0 else 0.0
    stress_recall = recall_score(targets, preds, pos_label=1, zero_division=0) if len(preds) > 0 else 0.0
    cm = confusion_matrix(targets, preds).tolist() if len(preds) > 0 else []
    target_names = ["normal", "stress"]

    metrics = {
        "test_loss": float(test_loss),
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "stress_recall": float(stress_recall),
        "confusion_matrix": cm,
        "target_names": target_names,
        **last_metrics,
    }

    metrics_path = os.path.join(hparams["output_folder"], "test_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as stream:
        json.dump(metrics, stream, indent=2)

    report_path = os.path.join(hparams["output_folder"], "test_evaluation_report.json")
    with open(report_path, "w", encoding="utf-8") as stream:
        json.dump(metrics, stream, indent=2)

    print("\n" + "=" * 65)
    print("📊 BẢNG BÁO CÁO ĐÁNH GIÁ CHẤT LƯỢNG MÔ HÌNH (TEST EVALUATION REPORT)")
    print("=" * 65)
    print(f"   - Độ chính xác (Accuracy): {acc * 100:.2f}%")
    print(f"   - Macro F1-Score:           {macro_f1 * 100:.2f}%")
    print(f"   - Stress Class Recall:      {stress_recall * 100:.2f}%")
    print(f"   - Ma trận nhầm lẫn:         {cm}")
    if len(preds) > 0:
        print(classification_report(targets, preds, target_names=target_names, zero_division=0))
    print(f"Test metrics saved to {metrics_path} and {report_path}")


if __name__ == "__main__":
    main()
