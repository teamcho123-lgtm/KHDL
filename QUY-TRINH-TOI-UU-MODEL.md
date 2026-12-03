# Quy Trình Tối Ưu Hiệu Suất Nhận Diện Model (Emotion · Stress Safeguard · ECAPA-TDNN)

> **Ngày lập:** 22/11/2026 · **Commit nền:** `04e3023` (+ thay đổi chưa commit ở `api/main.py`, Docker/Nginx)
> **Phạm vi:** 3 hạng mục ưu tiên rút ra từ lượt đo thực nghiệm trên tập test độc lập người nói (`Actor_21..24`, RAVDESS).
> **Trạng thái:** Tài liệu quy trình — **chưa áp dụng vào mã nguồn**. Các con số "dự kiến" là ước lượng mô phỏng, phải đo lại sau khi sửa.

---

## 0. Hiện trạng đo được (baseline để so sánh)

| Thành phần | Chỉ số hiện tại | Vấn đề |
| :--- | :--- | :--- |
| Emotion IEMOCAP Wav2Vec2 | Acc **25.00%**, Macro-F1 **13.21%** (4 lớp, n=144) | Dự đoán `ang` cho 159/176 mẫu (sụp lớp) |
| Stress model thô (không safeguard) | Acc **93.75%**, Macro-F1 **93.52%**, ROC-AUC **0.9906** | Ổn |
| Stress + Acoustic Safeguard (luồng chưa có baseline) | Acc **83.93%**, Stress Recall **78.12%** | Safeguard đè 13 mẫu stress thật (raw score 58–98%) xuống CALM; nữ tụt 98.21% → 80.36% |
| ECAPA-TDNN | FAR **0.00%** (impostor max `0.425`); TAR calm–calm @0.70 = **69.70%**; TAR calm–stress @0.50 = **48.18%** | Ngưỡng nhận diện quá chặt, baseline chỉ 1 mẫu |

Script đo dùng cho các số trên: `C:/Users/Admin/.gemini/antigravity/brain/2e9b7897-fdfa-49b2-b770-bd6c02d7f396/scratch/eval_models.py` (sẽ được chuyển vào repo ở Bước 0).

---

## 1. Thứ tự thực hiện

```mermaid
flowchart TD
    S0["Bước 0: Chuẩn bị - git status, venv, đưa script đo vào tests/"] --> S1
    S1["Bước 1: Sửa nạp trọng số pos_conv_embed + classify_batch từ tensor"] --> V1{"Emotion hết sụp lớp?"}
    V1 -- "Không" --> S1b["Phương án B: thay mô hình SER tương thích transformers mới"] --> V1
    V1 -- "Có" --> S2
    S2["Bước 2: Safeguard theo vùng lưỡng lự 50-70%"] --> V2{"Stress Recall >= 93%?"}
    V2 -- "Không" --> S2t["Tinh chỉnh dải trên tập VALID"] --> V2
    V2 -- "Có" --> S3
    S3["Bước 3: Hiệu chuẩn ngưỡng ECAPA trên VALID + baseline nhiều mẫu"] --> S4
    S4["Bước 4: Hồi quy toàn bộ tests + cập nhật README/graphify"] --> S5["Bước 5: Diff & bàn giao"]
```

> [!IMPORTANT]
> **Chống rò rỉ dữ liệu (data leakage):** mọi ngưỡng (safeguard, speaker threshold) phải được chọn trên **tập VALID (`Actor_17..20`)**, chỉ dùng tập **TEST (`Actor_21..24`)** để báo cáo kết quả cuối cùng. Không tinh chỉnh ngưỡng trực tiếp theo số liệu test.

---

## Bước 0 — Chuẩn bị

```bash
git status --short                      # ghi nhận thay đổi đang có, không đụng vào
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
.venv/bin/python -m py_compile src/*.py api/*.py tests/*.py
```

1. Đưa script đo vào repo: `tests/eval_model_performance.py` (bản sạch của `scratch/eval_models.py`), bổ sung tham số `--split valid|test` để dùng cho cả hiệu chuẩn và báo cáo.
2. Chạy và lưu kết quả **trước khi sửa** làm mốc:
   ```bash
   .venv/bin/python tests/eval_model_performance.py --split test > results/eval_before.txt
   ```
   *(`results/` đã nằm trong `.gitignore`, không commit file kết quả.)*

> [!NOTE]
> Máy hiện tại đang chạy Python global `3.14.6`, chưa có `.venv`. Dự án chuẩn hóa ở Python 3.11 (Dockerfile, AGENTS.md) — nên tạo venv 3.11 trước khi sửa để kết quả tái lập được.

---

## Bước 1 — Sửa Emotion Model (Ưu tiên số 1)

### 1.1. Nguyên nhân gốc rễ (đã xác minh)

| Nơi | Tên khóa trọng số Positional Conv |
| :--- | :--- |
| `pretrained_models/emotion-recognition-wav2vec2-IEMOCAP/wav2vec2.ckpt` (định dạng cũ) | `model.encoder.pos_conv_embed.conv.weight_g`, `...weight_v` |
| `transformers` hiện tại (`torch.nn.utils.parametrizations.weight_norm`) | `model.encoder.pos_conv_embed.conv.parametrizations.weight.original0`, `...original1` |

SpeechBrain nạp checkpoint bằng `load_state_dict(..., strict=False)` (`speechbrain/integrations/huggingface/huggingface.py`, dòng 338–339) nên 2 khóa này bị **bỏ qua im lặng** → lớp Positional Conv giữ trọng số `facebook/wav2vec2-base` gốc, không khớp phần đã fine-tune trên IEMOCAP → logits lệch (ví dụ `[1.42, 19.78, -6.05, -9.95]`) → `ang ≈ 1.0` cho hầu hết file.

Lỗi phụ: `emotion_model.classify_file(path)` trên Windows ghép sai đường dẫn (`C:\...\KHDL\C:\...\Temp\...wav`), luôn ném `RuntimeError` rồi mới rơi vào nhánh fallback ([`src/pipeline.py`](src/pipeline.py#L460-L501)).

### 1.2. Phương án A (khuyến nghị) — Vá trọng số sau khi nạp

**File:** [`src/pipeline.py`](src/pipeline.py)

**(a) Thêm helper vá khóa**, gọi ngay sau `foreign_class(...)` trong `__init__`:

```python
_POS_CONV_REMAP = {
    "model.encoder.pos_conv_embed.conv.weight_g":
        "model.encoder.pos_conv_embed.conv.parametrizations.weight.original0",
    "model.encoder.pos_conv_embed.conv.weight_v":
        "model.encoder.pos_conv_embed.conv.parametrizations.weight.original1",
}

def _repair_emotion_pos_conv(self, ckpt_path: str) -> bool:
    """Map legacy weight_norm keys (weight_g/weight_v) to torch parametrizations keys."""
    w2v = self.emotion_model.mods.wav2vec2
    target = w2v.state_dict()
    # Môi trường cũ vẫn dùng weight_g/weight_v: SpeechBrain đã nạp đúng, không cần vá.
    if all(old in target for old in _POS_CONV_REMAP):
        return False

    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    patch = {}
    for old_key, new_key in _POS_CONV_REMAP.items():
        if old_key not in state or new_key not in target:
            raise RuntimeError(f"Cannot remap emotion checkpoint key {old_key} -> {new_key}")
        if state[old_key].shape != target[new_key].shape:
            raise RuntimeError(
                f"Shape mismatch {old_key}{tuple(state[old_key].shape)} "
                f"vs {new_key}{tuple(target[new_key].shape)}"
            )
        patch[new_key] = state[old_key]

    w2v.load_state_dict(patch, strict=False)
    after = w2v.state_dict()
    for new_key, tensor in patch.items():
        if not torch.equal(after[new_key].cpu(), tensor):
            raise RuntimeError(f"Emotion pos_conv patch did not apply for {new_key}")
    logger.info("Repaired emotion wav2vec2 pos_conv_embed weights (weight_norm key remap)")
    return True
```

Gọi trong `__init__` (bên trong khối `try` nạp emotion, để lỗi vá được ghi vào `self.emotion_load_error` và `/health/ready` báo `degraded` thay vì âm thầm cho kết quả sai):

```python
self.emotion_model = foreign_class(...)
self._repair_emotion_pos_conv(str(Path(emotion_savedir) / "wav2vec2.ckpt"))
self.emotion_model.mods.eval()
```

> [!WARNING]
> Nếu vá thất bại, **không được** giữ `emotion_model` đang lỗi: đặt `self.emotion_model = None` và ghi `emotion_load_error`. Kết quả cảm xúc sai còn nguy hiểm hơn việc không có cảm xúc.

**(b) Phân loại trực tiếp từ tensor** — bỏ `classify_file` và nhánh fallback:

```python
@torch.inference_mode()
def _classify_emotion(self, waveform: torch.Tensor):
    if self.emotion_model is None:
        return None
    sig = waveform.flatten().float().unsqueeze(0).to(self.device)   # [1, T] @ 16 kHz
    lens = torch.ones(1, device=self.device)
    probabilities, _, _, labels = self.emotion_model.classify_batch(sig, lens)
    probabilities = probabilities.reshape(-1).cpu()
    # ... phần ánh xạ nhãn / dict probabilities giữ nguyên như hiện tại
```

Trong `analyze()` đổi lời gọi `self._classify_emotion(effective_wav)` → `self._classify_emotion(waveform)` (waveform đã ở 16 kHz mono, đã qua enhancer nếu bật). Cách này đồng thời bỏ một lần đọc đĩa và một lần ném exception mỗi request.

**(c) Kiểm tra nhanh checkpoint Stress model** (cùng loại rủi ro): xác nhận `results/stress_wav2vec2/1986/save/CKPT+*/wav2vec2.ckpt` chứa khóa `parametrizations.weight.original0/1` (được lưu bằng môi trường hiện tại nên dự kiến không lỗi):

```bash
.venv/bin/python -c "
import glob, torch
p = sorted(glob.glob('results/stress_wav2vec2/1986/save/CKPT+*/wav2vec2.ckpt'))[-1]
k = [x for x in torch.load(p, map_location='cpu', weights_only=True) if 'pos_conv' in x]
print(p, k)"
```

### 1.3. Phương án B (dự phòng) — Thay mô hình SER

Chỉ dùng nếu Phương án A vẫn cho phân bố lệch. Yêu cầu khi chọn mô hình thay thế:
- Tương thích `transformers` hiện tại, có model card nêu dữ liệu huấn luyện và nhãn.
- Đầu ra ánh xạ được về `neutral / angry / happy / sad` (giữ hợp đồng JSON hiện tại cho frontend: `label`, `standard_label`, `confidence`, `probabilities`).
- Cập nhật `emotion_hub`, `emotion_savedir`, `emotion_pymodule_file`, `emotion_classname` trong [`configs/hparams_inference.yaml`](configs/hparams_inference.yaml).

> Thay mô hình là thay đổi kiến trúc → cần người dùng duyệt trước theo AGENTS.md.

### 1.4. Kiểm thử & tiêu chí nghiệm thu Bước 1

- **Unit test mới** `tests/test_emotion_loading.py`:
  - Sau khi khởi tạo pipeline, `parametrizations.weight.original0/1` của emotion wav2vec2 **bằng** tensor `weight_g/weight_v` trong `wav2vec2.ckpt`.
  - `_classify_emotion(waveform)` trả về dict đủ 4 xác suất, tổng ≈ 1.0, không ném exception trên đường dẫn Windows.
- **Đo lại:** `.venv/bin/python tests/eval_model_performance.py --split test`

| Tiêu chí | Ngưỡng tối thiểu (tạm thời) |
| :--- | :--- |
| Không còn sụp lớp | Không lớp nào chiếm > 60% dự đoán trên 176 mẫu |
| `hap` và `sad` | Recall > 0% (mô hình phải dự đoán được cả 2 lớp) |
| Accuracy 4 lớp | Tăng rõ rệt so với 25.00% (mục tiêu tham khảo ≥ 45%, sẽ chốt lại sau lần đo đầu) |
| Raw logits | Không còn dạng một lớp ≈ +20 áp đảo trên mọi file |

> [!NOTE]
> Mô hình huấn luyện trên IEMOCAP (tiếng Anh, hội thoại) nên vẫn có độ lệch miền với RAVDESS (diễn xuất) và tiếng Việt. Không kỳ vọng đạt độ chính xác như trên IEMOCAP; ghi rõ con số đo được trong README.

Sau khi Bước 1 đạt, **đo lại Emotion Safeguard (`sad → neu`)** vì lần đo trước không đánh giá được (mô hình không bao giờ ra `sad`). Thêm cờ `emotion_sad_safeguard_enabled` vào config; nếu safeguard làm giảm Recall lớp `sad` thật trên tập VALID thì tắt mặc định.

---

## Bước 2 — Hiệu chỉnh Acoustic Safeguard cho Stress Model

### 2.1. Vấn đề

Điều kiện hiện tại ([`src/pipeline.py`](src/pipeline.py#L681-L695)) kích hoạt khi `model_score >= 50` và 5 cờ âm học "bình tĩnh" → mọi mẫu kể cả `model_score = 98.6%` đều bị ép về `25–35`. Trên tập test: safeguard chạy 15 lần, cứu 2 mẫu `neutral` nhưng đè sai 13 mẫu `angry/fearful`.

### 2.2. Thay đổi cấu hình

**File:** [`configs/hparams_inference.yaml`](configs/hparams_inference.yaml)

```yaml
# Acoustic Safeguard chỉ áp dụng trong vùng mô hình lưỡng lự (chưa có baseline cá nhân)
acoustic_safeguard_enabled: true
safeguard_min_score: 50.0      # dưới mức này đã là CALM, không cần safeguard
safeguard_max_score: 70.0      # từ mức này trở lên: tin mô hình, KHÔNG ép giảm
emotion_sad_safeguard_enabled: true   # đánh giá lại sau Bước 1
```

Thêm 4 tham số tương ứng vào `__init__` và `from_config` của `StressAnalysisPipeline` (đọc bằng `config.get(..., default)` để config cũ vẫn chạy).

### 2.3. Thay đổi mã nguồn

**(a) Gộp logic trùng lặp** (đang lặp ở 2 chỗ: dòng 667–680 và 730–741) thành 1 helper:

```python
@staticmethod
def _is_acoustically_calm(raw_metrics: Dict[str, Any], quality: Dict[str, Any]) -> bool:
    if not quality.get("all_valid") or quality.get("voiced_fraction", 0.0) < 0.30:
        return False
    f0, f0_std = float(raw_metrics["f0_mean"]), float(raw_metrics["f0_std"])
    jitter, shimmer = float(raw_metrics["jitter_percent"]), float(raw_metrics["shimmer_percent"])
    hnr = float(raw_metrics["hnr_db"])
    return (
        75.0 <= f0 <= 320.0 and f0_std <= 35.0
        and 0.05 <= jitter <= 2.2
        and 0.10 <= shimmer <= 12.0
        and hnr >= 10.0
    )
```

**(b) Điều kiện safeguard mới** (nhánh chưa có baseline):

```python
in_uncertain_band = self.safeguard_min_score <= model_score < self.safeguard_max_score
if (
    self.acoustic_safeguard_enabled
    and in_uncertain_band
    and self._is_acoustically_calm(raw_metrics, quality)
):
    stress_score = round(float(np.clip(model_score * 0.40, 25.0, 35.0)), 1)
    scoring_method = "acoustic_safeguard_hybrid"
    explanations.append(
        f"Mô hình lưỡng lự ({model_score:.1f}%) và các chỉ số thanh quản nằm trong ngưỡng ổn định; "
        "điểm được điều chỉnh giảm (chỉ báo thực nghiệm, chưa có baseline cá nhân)."
    )
else:
    stress_score = round(model_score, 1)
    scoring_method = "trained_hybrid_model"
    if model_score >= self.safeguard_max_score and self._is_acoustically_calm(raw_metrics, quality):
        explanations.append(
            "Chỉ số thanh quản trông ổn định nhưng mô hình tự tin cao; giữ nguyên điểm mô hình."
        )
```

**(c) Nhánh có baseline cá nhân** (`calibrated_hybrid_model`, dòng 645–662) giữ nguyên cơ chế dampening theo Z-score — đây là cách "baseline xác nhận Z-score bình thường" đã có. Chỉ bổ sung vào `assessment` trường `safeguard_applied: bool` để frontend/kiểm thử đọc được.

### 2.4. Kết quả dự kiến (mô phỏng lại trên 112 mẫu test với dải 50–70)

| Cấu hình | TN / FP / FN / TP | Accuracy | Normal Recall | Stress Recall | Macro-F1 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Mô hình thô | 42 / 6 / 1 / 63 | 93.75% | 87.50% | 98.44% | 93.52% |
| Safeguard hiện tại | 44 / 4 / 14 / 50 | 83.93% | 91.67% | 78.12% | 83.88% |
| **Safeguard dải 50–70 (dự kiến)** | **44 / 4 / 3 / 61** | **≈ 93.75%** | **91.67%** | **≈ 95.31%** | **≈ 93.6%** |

Hai mẫu stress vẫn bị đè ở dải này: `03-01-05-01-02-01-24` (raw 67.1) và `03-01-06-01-02-01-22` (raw 58.3). Đây là **ước lượng tính tay từ log đo**, phải xác nhận bằng script sau khi sửa.

### 2.5. Tinh chỉnh dải (chỉ trên VALID)

```bash
.venv/bin/python tests/eval_model_performance.py --split valid --sweep-safeguard 55,60,65,70,75
```

Chọn `safeguard_max_score` có Macro-F1 cao nhất trên VALID, ưu tiên Stress Recall khi hòa; sau đó chỉ báo cáo kết quả trên TEST.

### 2.6. Kiểm thử & nghiệm thu Bước 2

- Bổ sung unit test (không cần nạp model, dùng `StressAnalysisPipeline.__new__` + giả lập `stress_model.predict`):
  - `model_score = 95`, âm học bình tĩnh → `scoring_method == "trained_hybrid_model"`, status `HIGH_STRESS`.
  - `model_score = 60`, âm học bình tĩnh → `acoustic_safeguard_hybrid`, score ∈ [25, 35].
  - `model_score = 60`, `quality.all_valid = False` → không safeguard.
- Tiêu chí: Stress Recall (pipeline, chưa baseline) **≥ 93%** trên TEST; Normal Recall không thấp hơn mô hình thô (≥ 87.5%); chênh lệch Accuracy nam/nữ ≤ 10 điểm %.

---

## Bước 3 — Hiệu chuẩn ECAPA-TDNN & Baseline nhiều mẫu

### 3.1. Hiệu chuẩn ngưỡng (trên VALID, báo cáo trên TEST)

Phân bố cosine đo trên TEST (tham khảo):

| Cặp | n | median | p10 | max |
| :--- | ---: | ---: | ---: | ---: |
| Cùng người calm–calm | 264 | 0.744 | 0.644 | 0.918 |
| Cùng người calm–stress | 768 | 0.496 | 0.345 | 0.755 |
| Khác người | 4 704 | 0.090 | −0.011 | **0.425** |

| Ngưỡng | TAR calm–calm | TAR calm–stress | FAR |
| :---: | ---: | ---: | ---: |
| 0.50 | 100.00% | 48.18% | 0.00% |
| 0.60 | 96.59% | 20.96% | 0.00% |
| 0.70 | 69.70% | 2.99% | 0.00% |

**Đề xuất cấu hình (cần xác nhận lại trên VALID):**

```yaml
# Tự nhận diện người nói (identify_speaker) và check-in giọng bình tĩnh
speaker_identification_threshold: 0.60   # cũ 0.70; TEST: TAR 96.59%, FAR 0%
# Xác minh user_id đã khai báo khi giọng đang kích động
speaker_similarity_threshold: 0.48       # cũ 0.50; cân nhắc 0.45 nếu VALID vẫn FAR = 0
```

> [!CAUTION]
> Impostor cao nhất là **0.425**; ngưỡng 0.45 chỉ cách biên 0.025 và mới được đo trên **4 người nói**. Không hạ xuống 0.45 nếu FAR trên VALID > 0 hoặc khoảng cách biên < 0.05. Ngưỡng thấp làm tăng nguy cơ áp baseline của người A cho người B (ghi đè ngữ cảnh cá nhân sai).

Chạy quét ngưỡng:

```bash
.venv/bin/python tests/eval_model_performance.py --split valid --sweep-speaker 0.45,0.48,0.50,0.55,0.58,0.60
```

Quy tắc chọn: **FAR = 0% trên VALID là bắt buộc**, sau đó chọn ngưỡng cho TAR cao nhất. Cập nhật đồng bộ: `configs/hparams_inference.yaml`, giá trị mặc định trong `StressAnalysisPipeline.__init__`/`from_config`, README mục 4, nhãn checkbox trong [`frontend/index.html`](frontend/index.html#L124) (`Ngưỡng Cosine ≥ 0.70` → giá trị mới), và assertion trong [`tests/test_phase4.py`](tests/test_phase4.py#L77-L91).

### 3.2. Baseline nhiều mẫu (cộng dồn)

**Mục tiêu:** thay độ lệch chuẩn suy ra bằng hệ số cố định (`0.35 × mean`, [`src/pipeline.py`](src/pipeline.py#L378-L388)) bằng độ biến thiên quan sát thật, và làm embedding người nói ổn định hơn (trung bình nhiều câu → tăng TAR).

**(a) Schema profile `.npz` mới (tương thích ngược):**

| Khóa | Kiểu | Ghi chú |
| :--- | :--- | :--- |
| `speaker_embedding` | (192,) | Trung bình các embedding đã chuẩn hóa L2 (giữ tên cũ) |
| `embedding_samples` | (n, 192) | **Mới** — từng embedding |
| `feature_samples` | (n, 5) | **Mới** — `[f0_mean, f0_std, jitter, shimmer, hnr]` từng mẫu |
| `n_samples` | int | **Mới** |
| `f0_mean`, `f0_std`, `jitter_mean`, ... | float | Giữ nguyên tên; tính lại từ `feature_samples` |
| `schema_version` | int | **Mới** = 2 |

`load_baseline()`: nếu thiếu các khóa mới → coi là profile v1 (`n_samples = 1`), vẫn chạy như hiện tại.

**(b) Quy tắc tính độ lệch chuẩn:**

```python
n = feature_samples.shape[0]
heuristic_std = {  # giữ sàn hiện tại cho trường hợp ít mẫu
    "f0": max(f0_std_mean, 15.0), "jitter": max(jitter_mean * 0.35, 0.2),
    "shimmer": max(shimmer_mean * 0.35, 0.5), "hnr": max(abs(hnr_mean) * 0.2, 2.0),
}
if n >= 3:
    observed = feature_samples.std(axis=0, ddof=1)
    std_k = max(observed_k, floor_k)      # floor_k = sàn tối thiểu (15 Hz, 0.2, 0.5, 2.0)
else:
    std_k = heuristic_std_k
```

Response trả thêm `baseline_quality: "provisional" | "stable"` (`stable` khi `n >= 3`).

**(c) Chống "đầu độc" baseline:** khi thêm mẫu vào profile đã có, embedding mẫu mới phải có cosine ≥ `speaker_identification_threshold` với `speaker_embedding` hiện tại; nếu không → HTTP `409` ("Giọng không khớp hồ sơ hiện có"). Mỗi mẫu vẫn phải qua quality gate hiện tại (`all_valid`, `voiced_fraction ≥ 0.20`). Giới hạn tối đa **10 mẫu**/profile (giữ 10 mẫu mới nhất). Ghi file nguyên tử bằng `tempfile.mkstemp` + `os.replace` như hiện tại.

**(d) API** ([`api/main.py`](api/main.py#L274-L302)):

```python
@app.post("/api/v1/register-baseline", dependencies=[Depends(verify_api_access)])
async def register_baseline(
    user_id: str = Form(...),
    overwrite: bool = Form(False),
    append: bool = Form(False),            # mới: cộng dồn vào profile đã có
    files: List[UploadFile] = File(...),   # mới: 1–5 file/request (field cũ "file" vẫn nhận để tương thích)
):
```

- `overwrite=True` và `append=True` cùng lúc → `400`.
- Mỗi file lưu tạm bằng `_save_upload` và dọn trong `finally`; tổng dung lượng request vẫn bị middleware 20 MiB chặn.
- Toàn bộ xử lý chạy trong `_run_bounded_inference` (thread pool + semaphore + timeout).

**(e) Frontend** ([`frontend/index.html`](frontend/index.html), [`frontend/app.js`](frontend/app.js)): thêm nút **"➕ Thêm mẫu vào Baseline"** (gửi `append=true`), hiển thị `n_samples` và `baseline_quality`; xử lý đủ 4 trạng thái Loading / Empty / Error / Success; dựng DOM bằng `textContent`.

### 3.3. Kiểm thử & nghiệm thu Bước 3

Mở rộng [`tests/test_phase4.py`](tests/test_phase4.py) (mọi profile dùng tiền tố `test_`, thư mục tạm, xóa trong `finally`):

1. Đăng ký 3 mẫu calm của `Actor_01` (`append`) → `n_samples == 3`, `baseline_quality == "stable"`, std lấy từ quan sát (≥ sàn).
2. Thêm mẫu của `Actor_02` vào profile `Actor_01` → bị từ chối `409`.
3. Profile v1 cũ (1 mẫu) vẫn nạp và phân tích được.
4. Mẫu calm khác của cùng người: verified ở ngưỡng mới; mẫu người khác: không verified.

Đo lại TAR với baseline 3 mẫu so với 1 mẫu trên VALID (kỳ vọng TAR calm–stress tăng; FAR phải giữ 0%).

---

## Bước 4 — Hồi quy toàn bộ

```bash
.venv/bin/python -m py_compile src/*.py api/*.py tests/*.py
.venv/bin/python tests/test_inference_sanity.py
.venv/bin/python tests/test_phase1.py
.venv/bin/python tests/test_phase2.py
.venv/bin/python tests/test_phase3.py
.venv/bin/python tests/test_phase4.py
.venv/bin/python tests/test_phase5.py
.venv/bin/python tests/test_benchmark_collection.py
.venv/bin/python tests/test_emotion_loading.py
.venv/bin/python tests/eval_model_performance.py --split test > results/eval_after.txt
```

Thử trên Dashboard:

```bash
.venv/bin/uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
# Mở http://127.0.0.1:8000 → 3 mẫu demo: Calm phải ra cảm xúc khác "Angry";
# Angry/Fearful phải giữ HIGH/MODERATE_STRESS (không bị safeguard đè).
```

Cập nhật tài liệu và đồ thị:
- `README.md`: bảng metric mới (Emotion 4 lớp, Stress có/không safeguard, TAR/FAR ECAPA), ngưỡng mới, endpoint `register-baseline` có `append`/`files`.
- `PROJECT_REVIEW.md`: đánh dấu các mục đã xử lý.
- `graphify update .` sau khi sửa code.

## Bước 5 — Đối chiếu Git & bàn giao

```bash
git status --short
git diff --stat
git diff -- src/pipeline.py configs/hparams_inference.yaml api/main.py frontend/ tests/
```

Kiểm tra: không có file `.npz` profile thật, không có `results/`, `.env`, `HF_TOKEN` trong diff. Bàn giao theo 4 mục của AGENTS.md: file thay đổi · kết quả kiểm thử kèm lệnh · cách thử · giới hạn còn lại.

---

## 6. Bảng tổng hợp file bị tác động

| File | Bước | Thay đổi |
| :--- | :---: | :--- |
| `src/pipeline.py` | 1, 2, 3 | Vá `pos_conv_embed`; `_classify_emotion(waveform)` dùng `classify_batch`; `_is_acoustically_calm()`; safeguard theo dải; baseline nhiều mẫu, schema v2 |
| `configs/hparams_inference.yaml` | 2, 3 | `acoustic_safeguard_enabled`, `safeguard_min/max_score`, `emotion_sad_safeguard_enabled`; ngưỡng speaker mới |
| `api/main.py` | 3 | `register-baseline` nhận `files[]`, `append` |
| `frontend/index.html`, `frontend/app.js` | 3 | Nút thêm mẫu baseline, hiển thị `n_samples`, nhãn ngưỡng mới |
| `tests/eval_model_performance.py` | 0 | **Mới** — đo hiệu suất 3 model, `--split`, sweep ngưỡng |
| `tests/test_emotion_loading.py` | 1 | **Mới** — kiểm tra vá trọng số & classify từ tensor |
| `tests/test_phase4.py`, `tests/test_phase5.py` | 2, 3 | Cập nhật ngưỡng, thêm ca safeguard & baseline nhiều mẫu |
| `README.md`, `PROJECT_REVIEW.md` | 4 | Số liệu và hành vi mới |

## 7. Rủi ro & cách quay lui

| Rủi ro | Dấu hiệu | Cách xử lý |
| :--- | :--- | :--- |
| Vá trọng số không khớp shape trên phiên bản `transformers` khác | `RuntimeError` khi khởi động, `/health/ready` = `degraded` | Đã chặn bằng kiểm tra shape; khóa phiên bản `transformers`/`torch` trong lockfile; chuyển Phương án B |
| Emotion vẫn lệch miền sau khi vá | Accuracy 4 lớp thấp nhưng không sụp lớp | Ghi rõ giới hạn trong README; cân nhắc Phương án B hoặc fine-tune trên dữ liệu benchmark thu thập |
| Ngưỡng speaker thấp gây nhận nhầm | FAR > 0 trên VALID/benchmark | Giữ 0.50/0.70; dùng baseline nhiều mẫu thay vì hạ ngưỡng |
| Safeguard dải hẹp làm tăng báo động giả ở `neutral` | Normal Recall < 87.5% | Nới `safeguard_max_score` (chọn trên VALID) |
| Profile v1 cũ không tương thích | Lỗi khi `load_baseline` | Nhánh tương thích ngược v1; test riêng |

Quay lui: mọi thay đổi hành vi đều có cờ trong `hparams_inference.yaml` (`acoustic_safeguard_enabled`, `safeguard_max_score`, ngưỡng speaker) — có thể khôi phục hành vi cũ bằng config mà không cần revert code.
