# Báo Cáo Chi Tiết Quá Trình Phát Triển Dự Án
## Hệ Thống Phân Tích Cảm Xúc & Chỉ Báo Stress Giọng Nói Song Ngữ (KHDL)

> [!NOTE]
> Tài liệu tổng hợp toàn bộ lịch sử nghiên cứu, thiết kế kiến trúc, xử lý dữ liệu, huấn luyện thực nghiệm, kiểm toán bảo mật và tối ưu mô hình từ ngày **16/11/2026** đến **03/12/2026** (12 mốc commit chính từ `e654b8b` đến `0a976c1` cùng kết quả huấn luyện thực tế trên GPU RTX 3060). Tất cả số liệu đều đối chiếu trực tiếp từ mã nguồn, manifest và tệp kết quả thực nghiệm trong dự án.

---

## 1. Tổng Quan Đề Tài & Mục Tiêu Khoa Học

### 1.1. Bối cảnh và Bài toán
Phân tích cảm xúc và mức độ căng thẳng giọng nói (*Speech Emotion & Vocal Stress Analysis*) trong thực tế gặp 4 thách thức lớn:
1. **Khác biệt cá nhân (Speaker Variability):** Mỗi người có cao độ giọng ($F_0$), độ rung thanh quản và năng lượng nền khác nhau; đánh giá theo ngưỡng cố định dễ gây báo động giả.
2. **Khoảng cách ngôn ngữ & miền dữ liệu (Domain/Language Shift):** Các mô hình mã nguồn mở phổ biến (như IEMOCAP) chủ yếu huấn luyện trên tiếng Anh, suy giảm mạnh khi áp dụng cho tiếng Việt.
3. **Giới hạn của âm thanh thuần (Audio-only Ambiguity):** Các câu nói tiếng Việt mang sắc thái giận lạnh lùng, mỉa mai hoặc tâm sự buồn nhẹ khó tách bạch nếu chỉ dựa vào âm học mà thiếu ngữ nghĩa lời nói.
4. **Khoảng cách từ mô hình đến ứng dụng thực tế (ML-to-Production Gap):** Cần giải mã đa định dạng âm thanh, kiểm soát chất lượng thu âm, bảo mật API, chống quá tải tài nguyên và cung cấp giải thích trực quan (XAI).

### 1.2. Mục tiêu của Hệ thống
Xây dựng một hệ thống hoàn chỉnh từ dữ liệu, mô hình học sâu đến API & Web Dashboard có khả năng:
- Phân loại đồng thời **4 lớp cảm xúc** (`neutral`, `angry`, `happy`, `sad`) và **2 lớp chỉ báo kích hoạt/stress** (`normal`, `stress`) trên cả **tiếng Việt (ViSEC)** và **tiếng Anh (RAVDESS)**.
- Trích xuất **đặc trưng vật lý thanh quản** bằng Praat-Parselmouth ($F_0$ mean, $F_0$ std, Jitter local, Shimmer local, HNR) và năng lượng tín hiệu.
- **Cá nhân hóa theo người nói** bằng mô hình sinh trắc học giọng nói ECAPA-TDNN (vector 192 chiều) kết hợp hiệu chuẩn **Z-score** theo hồ sơ giọng bình tĩnh cá nhân.
- Cung cấp **giải thích minh bạch (XAI)** dựa trên biến thiên vật lý thanh quản và triển khai an toàn qua FastAPI + Web Dashboard hỗ trợ thu âm trực tiếp.

> [!IMPORTANT]
> **Lưu ý khoa học về Giá trị Khái niệm (Construct Validity) khi báo cáo giảng viên:**
> Nhãn `normal` / `stress` trong hệ thống được xây dựng theo hướng **chỉ báo kích hoạt giọng nói thực nghiệm (Vocal Arousal / Stress Proxy)** ánh xạ từ các lớp cảm xúc cường độ cao (`angry`, `fearful`, `sad` → `stress`; `neutral`, `calm`, `happy` → `normal`) trên tập dữ liệu cảm xúc. Do đó kết quả đầu ra phản ánh mức độ căng giọng/kích hoạt cảm xúc âm học, **không phải kết luận chẩn đoán stress sinh lý hay y khoa lâm sàng**. Việc chủ động nêu rõ phạm vi này thể hiện tính trung thực khoa học của đề tài.

---

## 2. Lộ Trình Tiến Hóa Dự Án (8 Giai Đoạn)

```mermaid
flowchart TD
    P1["GĐ 1 (16/11): Lõi Âm học Praat + ECAPA + Mô hình Lai Wav2Vec2 trên RAVDESS"]
    P2["GĐ 2 (16/11): FastAPI Backend + Web Dashboard + Baseline Cá nhân & XAI"]
    P3["GĐ 3 (17-18/11): Kiểm toán Toàn diện (12 lỗi P1-P3) & Gia cố Bảo mật / Quality Gate"]
    P4["GĐ 4 (18-22/11): Thu âm Trực tiếp Web Audio + Thu thập Benchmark + Chẩn đoán Lỗi SER"]
    P5["GĐ 5 (01/12): Mở rộng Song ngữ Việt-Anh (ViSEC + RAVDESS, 6.133 mẫu Zero Leakage)"]
    P6["GĐ 6 (02/12): Nâng cấp Kiến trúc PA1 (XLSR-53 + WeightedLayerSum + AttentivePooling)"]
    P7["GĐ 7 (02-03/12): Mô hình Đa phương thức 2-trong-1 (Whisper + XLM-R + 7D Praat) trên RTX 3060"]
    P8["GĐ 8 (03/12): Stage 1 Calibration/Ensemble + Stage 2 Anti-Overfitting + Đóng gói Docker/Nginx"]

    P1 --> P2 --> P3 --> P4 --> P5 --> P6 --> P7 --> P8
```

---

## 3. Mô Tả Chi Tiết Từng Giai Đoạn Phát Triển

### Giai đoạn 1 — Xây dựng Lõi Âm học, Dữ liệu RAVDESS & Mô hình Lai Đầu Tiên (`16/11/2026`, commits `e654b8b`, `c68063d`)
- **Mục tiêu:** Thiết lập nền tảng trích xuất đặc trưng vật lý thanh quản, nhận dạng người nói và huấn luyện mô hình phân loại stress đầu tiên đảm bảo không rò rỉ dữ liệu người nói (*Zero Speaker Leakage*).
- **Các thành phần đã xây dựng:**
  - [acoustic_extractor.py](src/acoustic_extractor.py): Trích xuất 5 đặc trưng thanh quản bằng Praat-Parselmouth gồm tần số cơ bản trung bình ($F_0$ mean), độ biến thiên cao độ ($F_0$ std), độ nhiễu chu kỳ (**Jitter local %**), độ nhiễu biên độ (**Shimmer local %**) và tỷ số hài-nhiễu (**HNR dB**).
  - [speaker_calibrator.py](src/speaker_calibrator.py): Sử dụng mô hình **ECAPA-TDNN** (`speechbrain/spkrec-ecapa-voxceleb`) trích xuất vector nhúng 192 chiều, tính độ tương đồng Cosine để xác minh danh tính (`verify_speaker`) và tìm người nói khớp nhất (`find_best_match`).
  - [enhancer.py](src/enhancer.py): Tích hợp mô-đun khử nhiễu giọng nói **MetricGAN+** (`speechbrain/metricgan-plus-voicebank`).
  - [prepare_manifest.py](data/prepare_manifest.py) & [dataset.py](src/dataset.py): Chia tập RAVDESS hoàn toàn tách biệt diễn viên (**Actor 01–16** train: 448 mẫu; **Actor 17–20** valid: 112 mẫu; **Actor 21–24** test: 112 mẫu). Thống kê chuẩn hóa đặc trưng (`mean/std`) chỉ tính trên tập `train`.
  - [stress_model.py](src/stress_model.py), [brain_trainer.py](src/brain_trainer.py) & [train.py](train.py): Thiết kế mô hình lai kết hợp biểu diễn sâu từ **Wav2Vec2-Base** với **5 đặc trưng vật lý Praat**, huấn luyện qua SpeechBrain Brain với Weighted Loss và Masked Pooling.
  - Bổ sung giải mã âm thanh đa định dạng (SoundFile + PyAV hỗ trợ WAV, MP3, M4A, AAC, FLAC, OGG, WebM) và cơ chế cắt cửa sổ (chunking) cho âm thanh dài.
- **Kết quả đạt được trên tập Test độc lập người nói (RAVDESS, `n=112`):**
  - Phiên bản đầu: `Accuracy 87.50%`, `Macro F1 86.67%`, `Stress Recall 98.44%`.
  - Sau tinh chỉnh checkpoint ([test_metrics.json](results/stress_wav2vec2/1986/test_metrics.json)): **`Accuracy 94.64%`**, **`Macro F1 94.47%`**, **`Stress Recall 98.44%`** (Confusion Matrix: `[[43, 5], [1, 63]]`).

---

### Giai đoạn 2 — Backend REST API, Cá nhân hóa Baseline & Web Dashboard (`16/11/2026`, commit `d9c302b`)
- **Mục tiêu:** Đưa mô hình AI thành hệ thống ứng dụng hoàn chỉnh có giao diện trực quan và cá nhân hóa theo từng người dùng.
- **Các thành phần đã xây dựng:**
  - [pipeline.py](src/pipeline.py): Điều phối trọn luồng phân tích: chuẩn hóa audio → trích xuất Praat → xác minh người nói ECAPA-TDNN → suy luận Emotion & Stress → hiệu chuẩn Z-score theo baseline cá nhân (`.npz`) → sinh câu giải thích XAI tiếng Việt.
  - [main.py](api/main.py): Xây dựng FastAPI phục vụ các endpoint đăng ký baseline, phân tích stress, kiểm tra sức khỏe hệ thống và kho mẫu demo.
  - [index.html](frontend/index.html), [app.js](frontend/app.js), [style.css](frontend/style.css): Thiết kế Web Dashboard hiển thị vòng tròn Stress Gauge, xác suất 4 cảm xúc, thẻ chỉ số thanh quản ($F_0$, Jitter, Shimmer, HNR), trạng thái xác minh người nói và thẻ giải thích XAI.
  - Xây dựng bộ kiểm thử tự động 5 giai đoạn ([test_phase1.py](tests/test_phase1.py) → [test_phase5.py](tests/test_phase5.py)).

---

### Giai đoạn 3 — Kiểm toán Toàn diện (Code Audit) & Gia cố Hệ thống (`17–18/11/2026`, commits `9b6180a`, `4ea0778`)
- **Mục tiêu:** Đánh giá nghiêm ngặt điểm yếu kỹ thuật, lỗ hổng bảo mật và sai lệch logic trước khi mở rộng.
- **Phát hiện kiểm toán ([PROJECT_REVIEW.md](PROJECT_REVIEW.md)):** Chỉ ra 12 vấn đề (4 mức P1 nghiêm trọng, 7 mức P2, 1 mức P3), nổi bật nhất là:
  1. API chưa có xác thực, bật CORS mở rộng và cho phép ghi đè hồ sơ baseline không kiểm soát.
  2. Giới hạn upload 20 MiB và thời lượng 300s chỉ kiểm tra sau khi multipart và PyAV đã giải mã toàn bộ vào RAM.
  3. Khi Praat đo lỗi, giá trị bị gán `0.0` khiến Acoustic Safeguard hiểu nhầm là giọng bình tĩnh và ép sai kết quả về `CALM`.
  4. Audio dài >180s bị cắt bớt; ngưỡng xác minh người nói chưa đồng nhất; MetricGAN+ nạp thừa khi khởi động dù không gọi; frontend chèn HTML trực tiếp tiềm ẩn DOM-XSS.
- **Giải pháp gia cố đã triển khai (commit `4ea0778`):**
  - **Bảo mật API:** Thêm xác thực `API_KEY` (hoặc khóa chặt chỉ chấp nhận loopback `127.0.0.1` khi không đặt key), giới hạn CORS allow-list, Path Traversal Guard bằng regex `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$`, chặn ghi đè baseline (`409 Conflict` trừ khi `overwrite=true`), bổ sung `DELETE /api/v1/baseline/{user_id}`.
  - **Bảo vệ tài nguyên:** ASGI middleware chặn body vượt **20 MiB** *trước* bước parse multipart; giải mã theo luồng (*streaming sample cap*) dừng ngay khi vượt **300 giây**; giới hạn tối đa 2 tác vụ inference đồng thời (`semaphore`) và timeout 120s.
  - **Cổng Chất lượng Âm học (Acoustic Quality Gate):** Giữ nguyên `None` khi đo thất bại kèm `voiced_fraction` và `all_valid`; trả trạng thái `INSUFFICIENT_AUDIO` thay vì suy diễn thành `CALM`.
  - **Suy luận dài & hiệu năng:** Áp dụng **Duration-Weighted Pooling** cho toàn bộ 300 giây (không bỏ đoạn cuối); tách `/health/live` và `/health/ready`; chuyển MetricGAN+ sang tùy chọn (`enable_enhancer: false` mặc định); vá DOM-XSS bằng `textContent`.
  - **Chuẩn hóa ngưỡng ECAPA-TDNN:** Tách rõ ngưỡng xác minh xuyên cảm xúc (`0.50`) cho phân tích stress và ngưỡng nghiêm ngặt (`0.70`) cho kiểm tra giọng bình tĩnh / tự động nhận diện người nói.

---

### Giai đoạn 4 — Thu âm Trực tiếp trên Trình duyệt, Thu thập Benchmark & Phân tích Lỗi Sâu (`18–22/11/2026`, commit `04e3023` & [QUY-TRINH-TOI-UU-MODEL.md](QUY-TRINH-TOI-UU-MODEL.md))
- **Tính năng mới (`04e3023`):**
  - Tích hợp thu âm trực tiếp từ Microphone trên trình duyệt bằng **Web Audio API** kèm đồ thị sóng âm thời gian thực, tự động chuyển mã sang **16-bit PCM WAV 16 kHz mono** ngay phía client.
  - Xây dựng pipeline thu thập dữ liệu benchmark có kiểm định chất lượng âm học và ghi tệp nguyên tử (`POST /api/v1/benchmarks/submit`, `GET /api/v1/benchmarks/stats`, bộ kiểm thử `user_test_100`).
- **Phát hiện kỹ thuật đột phá từ đo kiểm thực nghiệm (`22/11/2026`):**
  - Khi đo độc lập toàn hệ thống trên `Actor 21–24`, phát hiện mô hình cảm xúc SpeechBrain IEMOCAP bị **sụp lớp nghiêm trọng** (`Accuracy 25.00%`, `Macro F1 13.21%`, dự đoán `ang` cho 159/176 mẫu).
  - **Truy vết tận gốc nguyên nhân:** Checkpoint cũ dùng tên khóa `pos_conv_embed.conv.weight_g / weight_v`, trong khi `transformers` mới đổi sang `parametrizations.weight.original0 / original1`. SpeechBrain gọi `load_state_dict(..., strict=False)` nên bỏ qua im lặng 2 trọng số này làm lệch toàn bộ logits.
  - Đồng thời đo được Acoustic Safeguard đè nhầm 13 mẫu stress thật có điểm mô hình 58–98% xuống `CALM`, làm tụt độ chính xác từ `93.75%` xuống `83.93%`.
  - **Bài học rút ra:** Đây là bước ngoặt thúc đẩy quyết định xây dựng pipeline huấn luyện riêng **song ngữ Việt–Anh** thay vì phụ thuộc vào checkpoint tiếng Anh đóng gói sẵn.

---

### Giai đoạn 5 — Mở rộng Dữ liệu & Huấn luyện Mô hình Song ngữ Việt–Anh (`01/12/2026`, commits `eba76ba`, `3c37913`)
- **Mục tiêu:** Đưa tiếng Việt vào hệ thống một cách bài bản với quy chuẩn chống rò rỉ người nói.
- **Xây dựng bộ dữ liệu song ngữ (Zero Speaker Leakage):**
  - Tích hợp bộ dữ liệu cảm xúc tiếng Việt **ViSEC** cùng **RAVDESS** (tiếng Anh) qua [prepare_visec_manifest.py](data/prepare_visec_manifest.py) và [prepare_bilingual_emotion_manifest.py](data/prepare_bilingual_emotion_manifest.py).
  - Quy mô tập dữ liệu song ngữ chuẩn hóa 4 lớp cảm xúc (`neu`, `ang`, `hap`, `sad`):
    - **Train:** `4.266` mẫu (`117` người nói)
    - **Valid:** `932` mẫu (`27` người nói)
    - **Test:** `935` mẫu (`27` người nói — gồm `791` mẫu ViSEC tiếng Việt và `144` mẫu RAVDESS tiếng Anh)
    - **Tổng cộng:** **6.133 mẫu**, 100% tập người nói giữa `train / valid / test` rời nhau hoàn toàn.
- **Kết quả huấn luyện Emotion Song ngữ trên GPU (`emotion_bilingual_gpu`, Wav2Vec2-Base):**
  - Đạt **`63.53% Accuracy`** và **`64.05% Macro F1`** trên toàn bộ 935 mẫu song ngữ (riêng RAVDESS EN đạt **`81.94%`**) — giải quyết triệt để tình trạng sụp lớp 25% trước đó.

---

### Giai đoạn 6 — Nâng cấp Kiến trúc Audio Backbone: PA1 (`02/12/2026`, commit `f98f71c`)
- **Mục tiêu:** Khai thác thông tin ngữ điệu ở nhiều tầng ẩn của mô hình Speech SSL đa ngôn ngữ (**XLSR-53**) thay vì chỉ lấy tầng cuối.
- **Cải tiến kỹ thuật ([audio_backbone.py](src/audio_backbone.py)):**
  - **Weighted Layer Sum:** Học trọng số tổ hợp tất cả các tầng ẩn của encoder (các tầng giữa giữ tốt thông tin ngữ điệu cảm xúc, tầng cuối giàu thông tin ngữ âm).
  - **Masked Attentive Statistics Pooling:** Gom trung bình và độ lệch chuẩn có trọng số chú ý **chỉ trên vùng tiếng nói thực**, loại bỏ hoàn toàn phần đệm (padding).
  - **Mở rộng đặc trưng thanh học từ 5D lên 7D:** Bổ sung 2 đặc trưng năng lượng tín hiệu (`log-RMS` mean & std) vào 5 đặc trưng Praat.
  - **AudioAugmentor:** Bổ sung tăng cường sóng âm và SpecAugment ngay trong quá trình huấn luyện.
- **Kết quả thực nghiệm trên tập Test song ngữ (`n=935`):**
  - **Stress Song ngữ PA1 (XLSR-53):** Đạt **`78.07% Accuracy`** và **`76.89% Macro F1`** — trở thành mô hình Stress song ngữ chủ lực trước khi có bản Đa phương thức.
  - **Nhận xét quan trọng:** Với bài toán Emotion 4 lớp, PA1 XLSR-53 chỉ đạt `58.40% Acc / 57.98% F1` (thấp hơn Wav2Vec2 63.53%). Phân tích cho thấy âm thanh thuần vẫn rất khó phân biệt các câu tiếng Việt nói đều giọng nhưng mang ý nghĩa tức giận/buồn/vui rõ rệt về mặt ngôn từ.

---

### Giai đoạn 7 — Kiến trúc Đột phá: Mô hình Đa phương thức Hợp nhất 2-trong-1 (`02–03/12/2026`, commits `b295fa8`, `833350a` + Huấn luyện cục bộ trên RTX 3060)
- **Động lực:** Kết hợp đồng thời **ngữ điệu âm thanh** + **nội dung lời nói tiếng Việt/Anh** + **vật lý thanh quản 7D** trong **một checkpoint duy nhất** xuất đồng thời Cảm xúc, Stress và Transcript.
- **Thiết kế kiến trúc ([multimodal_model.py](src/multimodal_model.py)):**
  1. **Audio Tower:** `openai/whisper-small` Encoder + `WeightedLayerSum` (13 tầng) + `Masked AttentiveStatisticsPooling`.
  2. **Text Tower:** Sinh ASR transcript tự động bằng chính Whisper *không dùng nhãn* ([prepare_multimodal_transcripts.py](data/prepare_multimodal_transcripts.py), bảo đảm Zero Data Leakage) → mã hóa ngữ nghĩa đa ngôn ngữ bằng `FacebookAI/xlm-roberta-base`.
  3. **Aux Tower:** Vector 7D `[5D Praat + 2D log-RMS]` chuẩn hóa theo tập `train`.
  4. **Gated Multimodal Fusion + Text Modality Dropout (`p=0.25`):** Cổng học tự động phân bổ trọng số giữa Audio và Text cho từng câu nói; dropout nhánh Text giúp mô hình không bị phụ thuộc mù quáng vào lời thoại khi gặp câu trung tính cố định (như RAVDESS).
  5. **Multi-Task + Consistency Loss:** Huấn luyện đồng thời 2 đầu ra với hàm mất mát liên kết:
     $$\mathcal{L} = \mathcal{L}_{\text{emo}} + 0.8\,\mathcal{L}_{\text{stress}} + 0.2\,\text{MSE}\!\left(P(\text{stress}),\, \text{clip}(P(\text{ang}) + P(\text{sad}), 0, 1)\right)$$
     giúp loại bỏ mâu thuẫn logic giữa nhãn Cảm xúc và chỉ báo Stress.
- **Huấn luyện thực tế trên máy cục bộ (GPU NVIDIA RTX 3060 12 GB, PyTorch 2.11.0+cu128):**
  - Sinh ASR transcript toàn bộ 6.133 mẫu: **385.6 giây (~6.4 phút)**, `935/935` mẫu test có transcript hợp lệ.
  - Huấn luyện 2-Stage (Stage 1 Warmup 2 epoch đóng băng encoder → Stage 2 mở khóa top 6 tầng Whisper & top 4 tầng XLM-R với AMP fp16, `batch_size=4`, `grad_accum=4`, gradient checkpointing): **2.955,5 giây (~49.3 phút)**, tiêu thụ ổn định ~5.1 GB VRAM / 58°C, dừng sớm tại Epoch 8 và lưu trọng số tốt nhất tại **Epoch 4** (`Valid Combined F1 = 67.45%`).
- **Kết quả thực nghiệm trên tập Test độc lập người nói (`n=935`, [test_metrics.json](results/multimodal_bilingual_gpu/1986/test_metrics.json)):**
  - **Emotion 4 lớp (Tổng thể):** **`65.24% Accuracy` | `65.40% Macro F1`** (ViSEC VI: `63.34% Acc / 62.66% F1`; RAVDESS EN: `75.69% Acc / 73.49% F1`).
  - **Stress 2 lớp (Tổng thể):** **`79.36% Accuracy` | `79.09% Macro F1`** (ViSEC VI: `79.14% Acc / 79.00% F1`; RAVDESS EN: `80.56% Acc / 78.75% F1`).
  - Trọng số tầng ẩn học được (`learned_whisper_layer_weights`) tăng dần ở các tầng cao (tầng 8–12 đạt `0.085–0.093`), chứng minh cơ chế `WeightedLayerSum` hoạt động đúng kỳ vọng.

---

### Giai đoạn 8 — Chẩn đoán Sau Huấn luyện, Hiệu chuẩn/Ensemble (Stage 1), Chống Overfit (Stage 2) & Triển khai Production (`03/12/2026`, commit `0a976c1`)
- **Phân tích lỗi từ kết quả Giai đoạn 7:**
  - Từ Epoch 5 đến Epoch 8, `train_loss` giảm sâu (`1.16 → 0.50`) trong khi `val_loss` tăng (`1.32 → 1.84`), biểu hiện **overfitting theo người nói**.
  - Ma trận nhầm lẫn cho thấy lớp `neutral` trên ViSEC có recall còn thấp (`31.11%`, dễ bị kéo sang `happy`/`sad`), và `sad` trên RAVDESS dễ nhầm về `neutral` (`recall 40.63%`).
- **2 nâng cấp học sâu mới nhất đã thiết kế trong commit `0a976c1`:**
  1. **Stage 1 — Hiệu chuẩn & Kết hợp Mô hình ([calibrate_multimodal.py](calibrate_multimodal.py)):**
     - Học Temperature Scaling, điều chỉnh prior logit theo lớp, ghép nối hai chiều Emotion↔Stress và Late Ensemble (kết hợp Multimodal với Wav2Vec2 Emotion / PA1 XLSR-53 Stress).
     - Toàn bộ siêu tham số chỉ fit trên `valid.json` bằng **5-fold Speaker-Grouped Cross-Validation** (trên 27 người nói validation), đảm bảo tuyệt đối không rò rỉ tập `test`.
  2. **Stage 2 — Trainer Chống Overfit ([train_multimodal_gpu.py](train_multimodal_gpu.py)):**
     - **Tempered Class Weights** (`weight_power=0.35`, `neu_boost=1.15`) + **Focal Label-Smoothing Loss** ($\gamma=1.5$, smoothing `0.10`) để cứu recall lớp `neutral`.
     - Mở khóa bảo thủ hơn (`top 4` Whisper, `top 3` XLM-R) kết hợp **Layer-wise LR Decay (`llrd=0.80`)**.
     - Tăng cường dữ liệu **Vocal-Tract Speed Perturbation (`0.92x–1.08x`)**, **Post-Encoder R-Drop**, **Manifold Mixup** và **Top-K Stochastic Weight Averaging (SWA)**.
     - Tích hợp sẵn kết quả hiệu chuẩn vào checkpoint `.pt` và tự động nạp trong [pipeline.py](src/pipeline.py).
- **Đóng gói Triển khai (Production Readiness):**
  - Chuẩn bị sẵn `Dockerfile`, `docker-compose.yml`, cấu hình `nginx/` với SSL/HTTPS (bắt buộc cho Microphone trên trình duyệt) và tài liệu [DEPLOYMENT.md](DEPLOYMENT.md).

---

## 4. Bảng Tổng Hợp Tiến Hóa Hiệu Năng Mô Hình

> [!TIP]
> Khi trình bày với giảng viên, cần nhấn mạnh sự khác biệt giữa tập kiểm thử **đơn ngữ phòng thu (RAVDESS, n=112)** và tập kiểm thử **song ngữ Việt–Anh thực tế khó hơn nhiều (ViSEC + RAVDESS, n=935)** — tất cả đều tuân thủ tuyệt đối **Zero Speaker Leakage**.

| Giai đoạn / Mô hình | Kiến trúc chính | Tập Test (độc lập người nói) | Emotion Acc / Macro F1 | Stress Acc / Macro F1 | Ghi chú kỹ thuật |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **GĐ 1 — Baseline Stress** | Wav2Vec2-Base + 5D Praat | RAVDESS EN (`n=112`) | — | `87.50%` / `86.67%` | Bản huấn luyện đầu tiên |
| **GĐ 1 — Tuned Stress** | Wav2Vec2-Base + 5D Praat | RAVDESS EN (`n=112`) | — | **`94.64%` / `94.47%`** | Recall Stress `98.44%` |
| **GĐ 4 — Pretrained SER (trước sửa)** | SpeechBrain IEMOCAP Wav2Vec2 | RAVDESS EN (`n=144`) | `25.00%` / `13.21%` | — | Sụp lớp do lệch khóa `weight_norm` |
| **GĐ 5 — Emotion Song ngữ** | Wav2Vec2-Base Fine-tune GPU | Song ngữ VI+EN (`n=935`) | `63.53%` / `64.05%` | — | RAVDESS EN đạt `81.94%` |
| **GĐ 6 — PA1 Emotion** | XLSR-53 + WLS + ASP + 7D | Song ngữ VI+EN (`n=935`) | `58.40%` / `57.98%` | — | Hội tụ kém hơn bản Wav2Vec2 ở 12 epoch |
| **GĐ 6 — PA1 Stress** | XLSR-53 + WLS + ASP + 7D | Song ngữ VI+EN (`n=935`) | — | `78.07%` / `76.89%` | Mốc Audio-only tốt nhất cho Stress song ngữ |
| **GĐ 7 — Multimodal 2-trong-1 (Mới nhất đã train)** | **Whisper-Small + XLM-R + 7D Praat (Gated Fusion)** | **Song ngữ VI+EN (`n=935`)** | **`65.24%` / `65.40%`** *(VI: 63.34% · EN: 75.69%)* | **`79.36%` / `79.09%`** *(VI: 79.14% · EN: 80.56%)* | **Vượt trội cả 2 tác vụ trong 1 checkpoint duy nhất** |

---

## 5. Kiến Trúc Tổng Thể Hệ Thống Hiện Tại

```mermaid
flowchart LR
    U["Người dùng (Web Dashboard / Mic 16kHz PCM / File Audio)"] --> API["FastAPI + ASGI Guard (20MiB, Auth, CORS, Semaphore)"]
    API --> DEC["Streaming Audio Decoder (SoundFile / PyAV, max 300s)"]
    DEC --> QG["Praat 5D + 2D Log-RMS + Acoustic Quality Gate"]
    DEC --> SPK["ECAPA-TDNN 192D (Xác minh người nói / Baseline .npz)"]
    DEC --> ASR["Whisper Audio Encoder + ASR Transcript (VI/EN)"]
    ASR --> TXT["XLM-RoBERTa Text Encoder"]
    ASR --> FUS["Gated Multimodal Fusion + Dual Heads"]
    TXT --> FUS
    QG --> FUS
    FUS --> CAL["Calibration / Baseline Z-score / Consistency & XAI Engine"]
    SPK --> CAL
    QG --> CAL
    CAL --> OUT["JSON Response & Web Dashboard (Gauge, 4 Cảm xúc, Thanh quản, Transcript, XAI)"]
```

---

## 6. Kiểm Thử, Hạn Chế Hiện Tại & Hướng Phát Triển

### 6.1. Hệ thống Kiểm thử Tự động
Dự án duy trì bộ kiểm thử phân tầng trong thư mục `tests/`:
- **Tầng 1–3 (`test_phase1.py` → `test_phase3.py`):** Kiểm tra Praat extractor, ECAPA-TDNN, Zero Speaker Leakage của manifest và checkpoint huấn luyện.
- **Tầng 4–5 (`test_phase4.py`, `test_phase5.py`, `test_inference_sanity.py`):** Kiểm tra đăng ký/chống ghi đè baseline, xác minh người nói, Acoustic Quality Gate, bảo mật API, chunking >180s và luồng E2E Dashboard.
- **Thu thập & đánh giá mở rộng (`test_benchmark_collection.py`, `eval_model_performance.py`, `eval_user_test_100.py`):** Đánh giá độc lập theo tập người nói và kiểm thử thu âm thực tế.

### 6.2. Hạn chế còn tồn tại (Trả lời trung thực khi thầy hỏi)
1. **Construct Validity của nhãn Stress:** Dữ liệu huấn luyện vẫn dựa trên nhãn cảm xúc diễn xuất/tự nhiên làm proxy cho stress, chưa có dữ liệu stress sinh lý gắn cảm biến nhịp tim/HRV/cortisol ngoài đời thực.
2. **Chất lượng lớp `neutral` tiếng Việt:** Trên tập ViSEC, ranh giới giữa `neutral` và `happy`/`sad` nhẹ còn chồng lấn (`recall neu = 31.11%` ở bản Multimodal GĐ 7) và mô hình có dấu hiệu overfit sau Epoch 4.
3. **Chưa hoàn tất thực nghiệm GĐ 8 & tối ưu triển khai CPU:** Mã nguồn Stage 1 Calibration ([calibrate_multimodal.py](calibrate_multimodal.py)) và Stage 2 Anti-Overfitting ([train_multimodal_gpu.py](train_multimodal_gpu.py)) vừa được tích hợp vào nhánh `main`, cần chạy thực nghiệm trên RTX 3060 để đo mức cải thiện cụ thể; đồng thời checkpoint Multimodal hiện nặng ~1.4 GB nên cần lượng tử hóa (ONNX/INT8) nếu muốn chạy nhanh trên VPS không có GPU.

### 6.3. Kế hoạch Bước tiếp theo
1. Chạy **Stage 1 (`calibrate_multimodal.py`)** trên checkpoint hiện tại và huấn luyện **Stage 2 Anti-Overfitting** trên RTX 3060 để nâng `Macro F1` và recall lớp `neutral` tiếng Việt.
2. Thu thập thêm dữ liệu giọng nói thực tế (nhiều câu bình tĩnh/căng thẳng trên cùng một người nói qua tính năng thu âm trình duyệt) để kiểm chứng hiệu quả cá nhân hóa Baseline nhiều mẫu.
3. Chạy trọn bộ hồi quy E2E (`test_phase5.py`) trên checkpoint mới và xuất báo cáo định lượng cuối cùng trước khi bảo vệ.

---

## 7. Gợi Ý Dàn Ý Báo Cáo 10–15 Phút Với Thầy Hướng Dẫn

1. **Phần 1 — Bài toán & Phạm vi khoa học (2 phút):** Nêu 4 thách thức (khác biệt cá nhân, thiếu tiếng Việt, âm thanh thuần thiếu ngữ nghĩa, khoảng cách triển khai) và nhấn mạnh rõ khái niệm *Vocal Arousal / Stress Proxy* (Construct Validity).
2. **Phần 2 — Lộ trình phát triển theo tư duy khoa học (3 phút):** Trình bày mạch phát triển *“Xây dựng → Đo kiểm & Kiểm toán → Phát hiện nút thắt → Nâng cấp kiến trúc”* từ GĐ 1 đến GĐ 8 (dùng sơ đồ Mermaid Mục 2).
3. **Phần 3 — Điểm nhấn kỹ thuật & Đóng góp chính (4 phút):**
   - Quy trình chống rò rỉ dữ liệu tuyệt đối (*Zero Speaker Leakage* trên 6.133 mẫu / 171 người nói).
   - Kiến trúc **Multimodal Whisper + XLM-RoBERTa + 7D Praat** với *Gated Fusion*, *Text Dropout* và *Consistency Loss*.
   - Cá nhân hóa **ECAPA-TDNN + Z-score Baseline** và **Acoustic Quality Gate**.
   - Kỹ nghệ phần mềm & bảo mật hệ thống (chủ động kiểm toán và xử lý 12 lỗi P1–P3).
4. **Phần 4 — Kết quả thực nghiệm & Phân tích lỗi (3 phút):** Chiếu Bảng so sánh Mục 4 (từ 25% sụp lớp → 63.53% audio-only → **65.24% Emotion / 79.36% Stress** ở bản Multimodal trên 935 mẫu song ngữ), đồng thời phân tích thẳng lỗi overfit sau Epoch 4 và recall lớp `neutral` → dẫn sang hướng giải quyết ở GĐ 8.
5. **Phần 5 — Demo trực tiếp Web Dashboard & Hướng phát triển (3 phút):** Demo thu âm trực tiếp, đăng ký baseline, xem Stress Gauge + 4 Cảm xúc + Transcript + Thẻ giải thích XAI, rồi chốt kế hoạch chạy Stage 1/Stage 2 và kiểm thử E2E.
