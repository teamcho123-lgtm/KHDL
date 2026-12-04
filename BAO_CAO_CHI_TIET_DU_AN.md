# BÁO CÁO TỔNG HỢP CHI TIẾT DỰ ÁN KHOA HỌC DỮ LIỆU (KHDL)
## Hệ Thống Phân Tích Cảm Xúc Đa Phương Thức & Ước Lượng Chỉ Báo Căng Thẳng Giọng Nói Hiệu Chuẩn Cá Nhân Hóa

**Ngày tổng hợp:** 03/12/2026  
** Môi trường kỹ thuật:** Python 3.11, PyTorch, SpeechBrain 1.0, HuggingFace Transformers (Whisper, XLM-RoBERTa, Wav2Vec2, XLSR-53), Praat-Parselmouth, PyAV, FastAPI, Vanilla ES6+ Web Dashboard  

---

## Mục Lục
1. [Tổng quan Đề tài, Mục tiêu & Giá trị Khái niệm Khoa học](#1-tổng-quan-đề-tài-mục-tiêu--giá-trị-khái-niệm-khoa-học)
2. [Kiến trúc Tổng thể Hệ thống & Bản đồ Mã nguồn](#2-kiến-trúc-tổng-thể-hệ-thống--bản-đồ-mã-nguồn)
3. [Hệ sinh thái Dữ liệu & Quy chuẩn Chống Rò rỉ Người nói (Zero Speaker Leakage)](#3-hệ-sinh-thái-dữ-liệu--quy-chuẩn-chống-rò-rỉ-người-nói-zero-speaker-leakage)
4. [Lộ trình Phát triển & Kết quả Thực nghiệm các Thế hệ Mô hình Học sâu](#4-lộ-trình-phát-triển--kết-quả-thực-nghiệm-các-thế-hệ-mô-hình-học-sâu)
5. [Đặc trưng Vật lý Thanh môn, Cổng Chất lượng Âm học & Cá nhân hóa Baseline](#5-đặc-trưng-vật-lý-thanh-môn-cổng-chất-lượng-âm-học--cá-nhân-hóa-baseline)
6. [Kỹ thuật Hệ thống, Bảo mật API & Khắc phục Toàn diện Đánh giá Kỹ thuật (P1/P2)](#6-kỹ-thuật-hệ-thống-bảo-mật-api--khắc-phục-toàn-diện-đánh-giá-kỹ-thuật-p1p2)
7. [Giao diện Web Dashboard Trực quan & Bộ Kiểm thử Chọn tích Song ngữ](#7-giao-diện-web-dashboard-trực-quan--bộ-kiểm-thử-chọn-tích-song-ngữ)
8. [Hệ thống Kiểm thử Tự động 5 Giai đoạn (End-to-End QA)](#8-hệ-thống-kiểm-thử-tự-động-5-giai-đoạn-end-to-end-qa)
9. [Nhận định Khoa học, Hạn chế Hiện tại & Hướng Phát triển Tiếp theo](#9-nhận-định-khoa-học-hạn-chế-hiện-tại--hướng-phát-triển-tiếp-theo)

---

## 1. Tổng quan Đề tài, Mục tiêu & Giá trị Khái niệm Khoa học

Dự án xây dựng một hệ thống hoàn chỉnh từ khâu tiền xử lý dữ liệu âm thanh, huấn luyện mô hình học sâu đa phương thức song ngữ (Việt – Anh), trích xuất chỉ số vật lý dây thanh âm, xác minh sinh trắc học người nói đến phục vụ REST API và giao diện Web Dashboard trực quan để:
1. **Nhận diện 4 trạng thái cảm xúc cốt lõi** (`Neutral`, `Angry`, `Happy`, `Sad`) trên cả tiếng Việt và tiếng Anh.
2. **Ước lượng chỉ báo kích hoạt âm học / căng thẳng giọng nói (`Vocal Arousal / Stress Proxy`)** trên thang điểm $0 - 100$ (`CALM`, `MODERATE_STRESS`, `HIGH_STRESS`).
3. **Hiệu chuẩn cá nhân hóa theo người nói** bằng mạng định danh giọng nói **ECAPA-TDNN** kết hợp chuẩn hóa độ lệch **Z-Score** so với hồ sơ giọng nền bình tĩnh (`Baseline Profile`) của từng cá nhân.
4. **Giải thích minh bạch (Explainable AI – XAI)**: Cung cấp lý giải sinh lý thanh quản (biến thiên tần số $F_0$, Jitter, Shimmer, HNR) và nội dung lời nói nhận diện qua **Whisper ASR**.

> [!IMPORTANT]
> **Minh bạch về Giá trị Khái niệm (Construct Validity):**  
> Nhãn huấn luyện `normal` / `stress` trong các tập dữ liệu chuẩn (ViSEC Tiếng Việt và RAVDESS Tiếng Anh) được ánh xạ từ các trạng thái cảm xúc có nhãn (`neutral`, `calm`, `happy` $\rightarrow$ `normal`; `angry`, `fearful`, `sad` $\rightarrow$ `stress`). Vì vậy, toàn bộ hệ thống, tài liệu và giao diện đều định danh trung thực đầu ra là **Chỉ báo Kích hoạt Âm học Thực nghiệm (Vocal Arousal / Stress Proxy)** — phản ánh mức độ căng giọng và kích động thanh quản, **không thay thế phép đo stress sinh lý lâm sàng (cortisol, HRV) hay chẩn đoán y khoa**.

---

## 2. Kiến trúc Tổng thể Hệ thống & Bản đồ Mã nguồn

### 2.1. Sơ đồ Luồng Xử lý Trung tâm

```mermaid
flowchart TD
    A["Đầu vào Âm thanh (Upload WAV/MP3/M4A/FLAC/OGG/WebM hoặc Thu âm Micro 16kHz)"] --> B["Tầng Bảo vệ API (ASGI Size Limit <= 20 MiB, Auth Guard, Streaming Decode <= 300s)"]
    B --> C["Tiền xử lý Chuẩn hóa Mono 16kHz PCM + Tùy chọn MetricGAN+ Denoiser"]
    
    C --> D["Nhánh 1: Vật lý Thanh môn (Praat-Parselmouth)"]
    C --> E["Nhánh 2: Sinh trắc Người nói (ECAPA-TDNN 192-dim)"]
    C --> F["Nhánh 3: Mô hình Học sâu Đa phương thức / Song ngữ"]

    D --> D1["5 chỉ số Praat (F0 mean, F0 std, Jitter, Shimmer, HNR) + 2D Log-RMS Energy"]
    D1 --> D2{"Cổng Chất lượng Âm học (Quality Gate)"}
    D2 -- "Mất F0 / Vô thanh" --> Z1["Trả về INSUFFICIENT_AUDIO (Không ép về CALM)"]
    
    E --> E1["Xác minh User ID (Cosine >= 0.50) hoặc Tự khớp (Cosine >= 0.70)"]
    E1 --> E2["Tính độ lệch Z-Score cá nhân hóa theo Baseline .npz"]

    D2 -- "Hợp lệ" --> F
    F --> F1["Whisper Audio Encoder (Weighted Layer Sum + Masked Attentive Pooling)"]
    F --> F2["Whisper ASR Transcript -> XLM-RoBERTa Semantic Encoder"]
    D1 --> F3["Gated Multimodal Fusion (Audio + Text + 7D Physics)"]
    F1 --> F3
    F2 --> F3
    
    F3 --> G["Dự đoán Đồng thời: 4 Cảm xúc + Điểm Stress Proxy + Hiệu chuẩn Hậu kỳ"]
    E2 --> H["Hợp nhất Điểm Cá nhân hóa + Cơ chế Bảo vệ Âm học (Acoustic Safeguard)"]
    G --> H
    H --> I["Sinh Giải thích XAI Tiếng Việt + Phản hồi JSON & Hiển thị Dashboard"]
```

### 2.2. Bản đồ Cấu trúc Thư mục & Thành phần Mã nguồn

| Phân hệ / Tệp tin | Vai trò Kỹ thuật Chính |
| :--- | :--- |
| `src/pipeline.py` | Pipeline điều phối trung tâm: kiểm tra bảo mật/thời lượng âm thanh, gọi trích xuất Praat, ECAPA-TDNN, mô hình Multimodal/Ensemble, hiệu chuẩn Z-score, Acoustic Safeguard và sinh giải thích XAI. |
| `src/multimodal_model.py` | Kiến trúc Đa phương thức hợp nhất: **Whisper Encoder + XLM-RoBERTa + 7D Praat/Energy**, cổng `GatedMultimodalFusion`, đầu ra kép (4 Cảm xúc + 2 Stress) kèm suy luận Whisper ASR và hiệu chuẩn nhiệt độ/logit. |
| `src/audio_backbone.py` | Các khối cốt lõi cho âm học học sâu: `WeightedLayerSum` (học trọng số các tầng Transformer), `AttentiveStatisticsPooling` có mask độ dài thực, trích xuất năng lượng `compute_energy_features` và `AudioAugmentor` (SpecAugment, nhiễu, gain). |
| `src/emotion_model.py` | Bộ nhận diện cảm xúc 4 lớp hỗ trợ mô hình Wav2Vec2 Tiếng Việt/Song ngữ, kiến trúc PA1 XLSR-53 và fallback SpeechBrain IEMOCAP. |
| `src/stress_model.py` | Mô hình phân loại Stress lai (`Wav2Vec2 + 5D/7D Acoustic`) hỗ trợ chia cửa sổ 30 giây kèm **Duration-Weighted Pooling** cho tệp âm thanh dài tới 300 giây. |
| `src/acoustic_extractor.py` | Trích xuất 5 thông số vật lý dây thanh âm bằng `praat-parselmouth` với cờ kiểm định chất lượng `voiced_fraction` và `all_valid` (giữ nguyên `None` khi đo thất bại). |
| `src/speaker_calibrator.py` | Trích xuất embedding giọng nói 192 chiều bằng `speechbrain/spkrec-ecapa-voxceleb`, xác minh Cosine Similarity và tìm kiếm người nói khớp nhất. |
| `src/enhancer.py` | Mô-đun khử nhiễu giọng nói tùy chọn bằng `speechbrain/metricgan-plus-voicebank` (tắt mặc định để tối ưu RAM khởi động). |
| `src/dataset.py`, `src/brain_trainer.py`, `train.py` | Pipeline huấn luyện SpeechBrain gốc (DynamicBatchSampler, Masked Mean Pooling, Weighted NLLLoss). |
| `train_emotion_visec.py`, `train_emotion_gpu.py`, `train_pa1_gpu.py` | Các script huấn luyện chuyên sâu trên CPU/GPU cho ViSEC đơn ngữ, Song ngữ Wav2Vec2 và kiến trúc PA1 XLSR-53. |
| `train_multimodal_gpu.py` | Trình huấn luyện Multimodal 2 giai đoạn trên GPU (phiên bản Stage 2 chống overfitting với Focal Label-Smoothing Loss, Speed Perturbation, R-Drop, Manifold Mixup, SWA). |
| `calibrate_multimodal.py` | Tối ưu hóa hậu kỳ (Post-Hoc Temperature Scaling, Prior Logit Adjustment, Coupling hai chiều Emotion $\leftrightarrow$ Stress và Late-Ensemble) bằng 5-fold Speaker-Grouped CV trên tập `valid`. |
| `data/` | Toàn bộ script tải dữ liệu, trích xuất manifest độc lập người nói, sinh transcript Whisper (`prepare_multimodal_transcripts.py`), tạo bộ test cá nhân và quản lý hồ sơ baseline. |
| `notebooks/` | 4 Google Colab T4 GPU Notebooks tự động hóa hoàn toàn quy trình huấn luyện và đóng gói checkpoint lên Google Drive. |
| `api/main.py` | Dịch vụ FastAPI: giới hạn dung lượng tầng ASGI middleware, xác thực `X-API-Key` / Loopback, quản lý baseline, phục vụ kho mẫu thử song ngữ, thu thập benchmark và mount Dashboard tĩnh. |
| `frontend/` | Giao diện Web Dashboard (`index.html`, `style.css`, `app.js`): tải tệp, thu âm Web Audio API trực tiếp, vòng tròn Gauge, biểu đồ cảm xúc, thẻ vật lý âm học, giải thích XAI và Checkbox Batch Test Runner (lọc riêng Tiếng Việt / Tiếng Anh). |
| `tests/` | Bộ kiểm thử tự động toàn diện từ Giai đoạn 1 đến Giai đoạn 5, kiểm thử sanity mô hình và kiểm thử thu thập benchmark. |

---

## 3. Hệ sinh thái Dữ liệu & Quy chuẩn Chống Rò rỉ Người nói (Zero Speaker Leakage)

Một nguyên tắc xuyên suốt toàn bộ dự án là **phân chia tập dữ liệu độc lập hoàn toàn theo người nói (Speaker-Disjoint Split)**: không một diễn viên hay người nói nào xuất hiện đồng thời ở cả `train`, `valid` và `test`. Điều này được kiểm tra tự động bằng câu lệnh `assert` trong cả script tạo manifest, script huấn luyện và bộ kiểm thử `test_phase2.py`.

### Bảng Tổng hợp các Tập Dữ liệu đã Xây dựng trong Dự án

| Tên Bộ Manifest | Ngôn ngữ | Train | Valid | Test | Tổng mẫu | Số Người nói | Mục đích Sử dụng |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `data/manifests` (RAVDESS gốc) | Tiếng Anh (EN) | 448 | 112 | 112 | **672** | 24 (16/4/4) | Huấn luyện mô hình Stress lai giai đoạn đầu (`neutral/calm` vs `angry/fearful`). |
| `data/manifests_visec` (ViSEC Stress) | Tiếng Việt (VI) | 2.079 | 444 | 446 | **2.969** | 147 | Huấn luyện mô hình Stress tiếng Việt chuyên biệt (`neutral` vs `angry/fearful/sad`). |
| `data/manifests_visec_emotion` | Tiếng Việt (VI) | 3.692 | 788 | 791 | **5.271** | 147 (101/23/23) | Toàn bộ 4 lớp cảm xúc (`neu`, `ang`, `hap`, `sad`) của tập dữ liệu ViSEC đời thực. |
| **`data/manifests_emotion_bilingual`** | **Song ngữ (VI + EN)** | **4.266** *(3.692 VI + 574 EN)* | **932** *(788 VI + 144 EN)* | **935** *(791 VI + 144 EN)* | **6.133** | **171** *(117/27/27)* | **Bộ dữ liệu chuẩn chính** dùng để huấn luyện và đánh giá công bằng các mô hình Song ngữ & Đa phương thức. |
| `data/user_test_100` | Tiếng Việt (VI) | — | — | 100 (+1 baseline) | **101** | 1 (`user_phuoc`) | Bộ kiểm thử đánh giá hiệu quả hiệu chuẩn cá nhân hóa (Uncalibrated vs Calibrated). |
| `data/collected_benchmark` | Đa dạng | — | — | Động | Mở rộng | Nhiều người | Pipeline thu thập mẫu thu âm thực tế (in-the-wild) trực tiếp từ người dùng trên Dashboard có kiểm định chất lượng âm học. |

---

## 4. Lộ trình Phát triển & Kết quả Thực nghiệm các Thế hệ Mô hình Học sâu

Dự án đã trải qua **6 thế hệ cải tiến mô hình liên tiếp**, giải quyết từng điểm nghẽn thực tế từ dữ liệu diễn xuất tiếng Anh sang dữ liệu tiếng Việt tự nhiên và cuối cùng là kiến trúc Đa phương thức (Audio + Text + Physics).

### 4.1. Bảng Đối chiếu Định lượng Tất cả các Checkpoint đã Huấn luyện

| Thế hệ / Mô hình | Thư mục Kết quả (`results/...`) | Backbone Chính | Tập Test Đánh giá | Độ chính xác (Accuracy) | Macro F1-Score | Ghi chú Kỹ thuật Nổi bật |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **G1. Stress RAVDESS (CPU)** | `stress_wav2vec2/1986` | `facebook/wav2vec2-base` + 5D Praat | RAVDESS EN (112 mẫu) | **87.50%** | **86.67%** | Stress Recall đạt **98.44%** (63/64 mẫu); xác lập kiến trúc lai đầu tiên. |
| **G2a. Stress ViSEC (CPU)** | `stress_wav2vec2_visec/1986` | `wav2vec2-base-vietnamese-250h` (đóng băng) + 5D Praat | ViSEC Stress (446 mẫu) | 69.28% | 68.23% | Cho thấy đóng băng backbone chưa đủ cho ngữ điệu tiếng Việt tự nhiên. |
| **G2b. Stress ViSEC (GPU Fine-tune)** | `stress_wav2vec2_visec_gpu/1986` | `wav2vec2-base-vietnamese-250h` (fine-tune GPU) + 5D Praat | ViSEC Stress (446 mẫu) | **84.75%** | **83.56%** | Tăng vọt **+15.47% Accuracy** nhờ mở khóa fine-tune Wav2Vec2 tiếng Việt trên GPU Colab T4. |
| **G3a. Emotion ViSEC (CPU)** | `emotion_visec_wav2vec2/1986` | `wav2vec2-base-vietnamese-250h` (head-only) | ViSEC 4 lớp (791 mẫu) | 48.29% | 48.57% | Mốc cơ sở ban đầu cho bài toán phân loại 4 cảm xúc tiếng Việt. |
| **G3b. Emotion Song ngữ (GPU)** | `emotion_bilingual_gpu/1986` | `wav2vec2-base-vietnamese-250h` (fine-tune 2 giai đoạn) | Song ngữ 4 lớp (935 mẫu) | **63.53%** *(VI: 60.18% / EN: 81.94%)* | **64.05%** *(VI: 60.48% / EN: 81.42%)* | Tăng **+11.89%** trên ViSEC và đạt **81.94%** trên RAVDESS chỉ với 1 mô hình duy nhất. |
| **G4. Kiến trúc PA1 Song ngữ (GPU)** | `stress_bilingual_pa1_gpu/1986` & `emotion_bilingual_pa1_gpu/1986` | `wav2vec2-large-xlsr-53` + `WeightedLayerSum` (25 tầng) + `AttentivePooling` + 7D Aux | Song ngữ (935 mẫu) | **Stress: 78.07%** *(VI: 77.62% / EN: 80.56%)*<br>Emotion: 58.40% | **Stress: 76.89%**<br>Emotion: 57.98% | Áp dụng tổng có trọng số qua 25 tầng ẩn XLSR-53 và tăng cường dữ liệu âm thanh trực tiếp. |
| **G5. Đa phương thức Multimodal v1 (Đang chạy chính)** | **`multimodal_bilingual_gpu/1986`** | **`openai/whisper-small` + `FacebookAI/xlm-roberta-base` + 7D Praat/Energy + `GatedFusion`** | **Song ngữ (935 mẫu)** | **Emotion: 66.31%** *(VI: 63.72% / EN: 80.56%)*<br>**Stress: 79.25%** *(VI: 78.26% / EN: 84.72%)* | **Emotion: 66.44%**<br>**Stress: 79.15%** | **Mô hình hợp nhất 2-trong-1 tốt nhất hiện tại**: tăng đồng loạt cả Emotion (+3.54% VI) và Stress (+4.16% EN, Recall Stress tổng tăng từ 65.4% lên **85.4%**), kèm phiên âm lời nói trực tiếp. |

### 4.2. Chi tiết Đột phá của Kiến trúc Đa phương thức (Multimodal Whisper + XLM-RoBERTa + 7D Physics)

1. **Giải quyết điểm mù ngữ nghĩa của mô hình âm thanh thuần**:
   - Trong giao tiếp tiếng Việt đời thực (ViSEC), nhiều câu giận dữ lạnh lùng, mỉa mai hoặc buồn trầm có cường độ âm thanh rất giống bình thường. Nhánh **Whisper ASR $\rightarrow$ XLM-RoBERTa** đọc trực tiếp nội dung câu nói giúp Recall lớp `Angry` trên ViSEC tăng vọt từ **72.35%** lên **85.29%** và `Happy` tăng từ **58.97%** lên **67.09%**.
2. **Cơ chế Cổng Hợp nhất (`GatedMultimodalFusion`) & Text Modality Dropout ($p = 0.25$)**:
   - Mạng học cổng chú ý động giữa nhánh Âm thanh và nhánh Văn bản cho từng câu nói. Nhờ tắt ngẫu nhiên nhánh văn bản 25% trong lúc huấn luyện, khi gặp các câu nói trung tính lặp lại cố định như trong RAVDESS (*"Dogs are sitting by the door"*), mô hình tự động dồn trọng số về ngữ điệu thanh học và đạt **84.72%** độ chính xác Stress trên RAVDESS.
3. **Học Đa nhiệm (Multi-Task) kèm Hàm Mất mát Nhất quán (`Consistency Loss`)**:
   - Huấn luyện chung một mạng cho cả 4 lớp cảm xúc và 2 lớp stress với ràng buộc xác suất $P(\text{stress}) \approx P(\text{ang}) + P(\text{sad})$, loại bỏ tình trạng mâu thuẫn đầu ra giữa hai mô hình rời (ví dụ: trước đây mẫu `angry_male` từng bị đoán `Angry 92%` nhưng Stress lại báo `CALM 28.8`; nay cả hai đều khớp `Angry` & `HIGH_STRESS 75.3`).
4. **Nâng cấp Chống Overfitting & Hiệu chuẩn Hậu kỳ (Stage 1 & Stage 2 mới bổ sung)**:
   - **Stage 1 (`calibrate_multimodal.py`)**: Tối ưu hóa nhiệt độ (Temperature Scaling), điều chỉnh logit theo phân bố lớp (Prior Logit Adjustment), liên kết xác suất hai chiều Emotion $\leftrightarrow$ Stress và kết hợp Late-Ensemble 3 mô hình trên tập `valid` bằng **5-fold Speaker-Grouped Cross-Validation** (tuyệt đối không chạm vào tập `test`).
   - **Stage 2 (`train_multimodal_gpu.py` nâng cấp)**: Trang bị `FocalLabelSmoothingLoss` ($\gamma=1.5$, $\text{smoothing}=0.10$), trọng số lớp làm dịu ưu tiên lớp `Neutral` (`neu_boost=1.15`), biến đổi tốc độ đường thanh đạo trực tiếp (`Speed Perturbation 0.92x–1.08x`), mở khóa bảo thủ kèm suy giảm tốc độ học theo tầng (`Layer-wise LR Decay = 0.80`), chính quy hóa `R-Drop` + `Manifold Mixup` và trung bình trọng số `Top-K SWA`.

### 4.3. Tách lớp Speech-to-Text $\rightarrow$ Cảm xúc Ngữ nghĩa Văn bản & Đối chiếu 3 Tầng (`train_text_emotion_head.py`)

Để hiển thị minh bạch vai trò của từng kênh thông tin thay vì chỉ trả một kết quả hộp đen duy nhất, hệ thống bổ sung bộ phân loại **Text Emotion Head** (`results/multimodal_bilingual_gpu/1986/text_emotion_head.pt`) huấn luyện trên biểu diễn `text_proj_256` đóng băng của **XLM-RoBERTa** (tuân thủ nghiêm ngặt chia tách độc lập 117/27/27 người nói):
- **Kết quả đánh giá độc lập của nhánh Văn bản thuần (`text_head_metrics.json`)**:
  - **ViSEC Tiếng Việt (`n = 240` mẫu test)**: Đạt **Accuracy `40.83%` / Macro F1 `40.26%`** chỉ từ các câu phiên âm tự động rất ngắn ($1.5 - 3\text{ giây}$) của Whisper ASR (cao hơn đáng kể mức ngẫu nhiên 25% của 4 lớp; trong đó F1 lớp `Angry` đạt `44.26%`, `Happy` đạt `44.27%`, `Sad` đạt `42.52%`).
  - **RAVDESS Tiếng Anh (`n = 144` mẫu test)**: Đạt **`22.22%`** (tương đương mức ngẫu nhiên), phản ánh trung thực bản chất RAVDESS chỉ lặp lại 2 câu tiếng Anh trung tính cố định cho mọi cảm xúc diễn xuất — chứng minh hoàn toàn **không có rò rỉ nhãn (Zero Label Leakage)**.
- **Đối chiếu 3 lớp trực tiếp trong mỗi lần phân tích (`speech_to_text`)**:
  1. 🎙️ **Từ Giọng điệu (`audio_only_emotion`)**: Chạy cổng hợp nhất với `has_text = 0` (nhánh đã được học qua `text_dropout = 0.25`).
  2. 📝 **Từ Lời nói (`text_emotion`)**: Dự đoán thuần ngữ nghĩa từ văn bản Whisper ASR (hoặc văn bản người dùng nhập/chỉnh sửa qua `POST /api/v1/analyze-text`).
  3. 🔗 **Kết quả Hợp nhất (`emotion` Multimodal)**: Bảo toàn bất biến 100% độ chính xác của mô hình hợp nhất, đồng thời tự động gắn nhãn trạng thái **Đồng thuận Giọng – Lời**, **Ngữ điệu chiếm ưu thế**, **Ngữ nghĩa chiếm ưu thế** hoặc **Lệch pha Giọng – Lời**.

---

## 5. Đặc trưng Vật lý Thanh môn, Cổng Chất lượng Âm học & Cá nhân hóa Baseline

Bên cạnh mạng nơ-ron học sâu, hệ thống tích hợp chặt chẽ các nguyên lý vật lý âm học thanh quản để tăng độ tin cậy và khả năng giải thích:

1. **5 Chỉ số Vật lý Thanh môn (`src/acoustic_extractor.py`) + 2 Chỉ số Năng lượng**:
   - **$F_0\text{ mean}$ & $F_0\text{ std}$ (Hz)**: Tần số cơ bản và độ biến thiên cao độ giọng nói (phản ánh độ căng cơ nhẫn – giáp của dây thanh).
   - **Jitter local (%)**: Độ rung chu kỳ tần số vi mô khi dây thanh mất ổn định.
   - **Shimmer local (%)**: Độ rung biên độ vi mô phản ánh áp lực luồng khí dưới thanh môn.
   - **HNR – Harmonics-to-Noise Ratio (dB)**: Tỷ lệ sóng điều hòa trên nhiễu (giảm mạnh khi giọng khàn, nghẹn hoặc hụt hơi).
   - **Log-RMS Mean & Std**: Năng lượng âm lượng động bổ sung cho vector phụ trợ 7 chiều.
2. **Cổng Kiểm định Chất lượng Âm học (Acoustic Quality Gate)**:
   - Nếu đoạn âm thanh bị câm, chỉ có tiếng ồn trắng/tiếng gió hoặc không trích xuất được chu kỳ thanh môn hữu thanh (`f0_mean is None`, `voiced_fraction < 0.20` khi đăng ký baseline), hệ thống giữ nguyên giá trị `None` (không bao giờ biến lỗi thành `0.0`) và trả trạng thái an toàn `INSUFFICIENT_AUDIO`.
3. **Sinh trắc học Giọng nói ECAPA-TDNN & Hiệu chuẩn Z-Score Cá nhân hóa**:
   - Mỗi người dùng đăng ký một đoạn giọng bình tĩnh để tạo hồ sơ `.npz` chứa vector đặc trưng người nói **192 chiều** và thông số nền cá nhân (có cơ chế chống ghi đè `overwrite=False` trả HTTP `409 Conflict`).
   - Áp dụng **2 ngưỡng Cosine Similarity tách biệt theo ngữ cảnh sinh lý**:
     - `0.50` khi xác minh một `user_id` đã khai báo trong lúc nói có cảm xúc mạnh (do căng thẳng làm biến thiên thanh quản khiến điểm tương đồng giảm tự nhiên về vùng `0.55 - 0.66`, trong khi kẻ giả mạo nằm dưới `0.45`).
     - `0.70` nghiêm ngặt khi tự động nhận diện người nói không khai báo ID (`identify_speaker=True`) hoặc đối chiếu giọng bình tĩnh.
   - Thử nghiệm thực tế trên `user_test_100` cho thấy khi bật hiệu chuẩn cá nhân hóa, tỷ lệ nhận đúng trạng thái bình thường (`normal_recall`) tăng từ **78.0%** lên **98.0%** (giảm báo động giả từ 11 ca xuống chỉ còn 1 ca).
4. **Cơ chế Bảo vệ Âm học (`Acoustic Safeguard`)**:
   - Khi giọng nói có các chỉ số vật lý hoàn toàn ổn định ($F_0 \in [75, 320]\text{ Hz}$, $F_0\text{ std} \le 35\text{ Hz}$, Jitter/Shimmer thấp, HNR cao) nhưng mạng học sâu bị nhiễu dự đoán quá cao, Safeguard tự động điều chỉnh làm dịu điểm số và ghi rõ chú thích trong phần XAI.

---

## 6. Kỹ thuật Hệ thống, Bảo mật API & Khắc phục Toàn diện Đánh giá Kỹ thuật (P1/P2)

Sau đợt rà soát kỹ thuật độc lập ([`PROJECT_REVIEW.md`](PROJECT_REVIEW.md)), toàn bộ các lỗ hổng bảo mật, hiệu năng và độ tin cậy mức **P1** và **P2** đã được xử lý triệt để:

- **Chặn sớm tấn công làm tràn bộ nhớ (Pre-Multipart Body Size Guard)**: Middleware ASGI kiểm tra `Content-Length` và đếm từng byte luồng nhận *trước khi* trình phân tích `multipart/form-data` của Starlette hoạt động, từ chối ngay lập tức mọi tải lên vượt quá **20 MiB** với mã HTTP `413 Payload Too Large`.
- **Xác thực Truy cập & Kiểm soát Nguồn gốc (Auth & CORS)**:
  - Mặc định chỉ cho phép truy cập từ `loopback` (`127.0.0.1`, `::1`, `localhost`), chặn truy cập từ mạng ngoài với `403 Forbidden` nếu quản trị viên chưa cấu hình khóa `API_KEY`.
  - Khi bật `API_KEY`, kiểm tra khóa bằng `hmac.compare_digest` chống tấn công định thời (timing attack) qua header `X-API-Key` hoặc `Bearer` token.
  - Khóa chặt danh sách `ALLOWED_ORIGINS` (từ chối origin rỗng `null`), kiểm tra `user_id` bằng biểu thức chính quy `^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$` chống tấn công leo thang thư mục (Path Traversal) và loại bỏ hoàn toàn API liệt kê danh sách người dùng.
- **Giải mã Đa định dạng An toàn & Xử lý Tệp Dài tới 300 giây**:
  - Hỗ trợ trực tiếp `WAV, MP3, M4A, AAC, FLAC, OGG, WebM` qua SoundFile và PyAV giải mã theo luồng có giới hạn mẫu cứng (`max_audio_seconds: 300.0`).
  - Xử lý trọn vẹn tệp dài đến 300 giây bằng cơ chế chia khung 30 giây và gộp kết quả theo **trọng số thời lượng thực (`Duration-Weighted Pooling`)**, khắc phục hoàn toàn giới hạn cắt cụt 180 giây trước đó.
- **Quản lý Tài nguyên & Tách biệt Health Check**:
  - Giới hạn số tác vụ suy luận chạy đồng thời bằng `asyncio.Semaphore` (`max_concurrent_inferences: 2`, trả `429` nếu quá tải, `504` nếu quá thời gian `120s`).
  - Tách riêng `/health/live` (kiểm tra tiến trình sống) và `/health/ready` (báo chính xác `healthy` hoặc `degraded` khi thiếu mô hình).
  - Mọi thao tác ghi hồ sơ `.npz`, manifest benchmark và checkpoint `.pt` đều ghi qua tệp tạm rồi hoán đổi nguyên tử bằng `os.replace`, kèm khối `try...finally` tự động dọn sạch tệp âm thanh tạm.

---

## 7. Giao diện Web Dashboard Trực quan & Bộ Kiểm thử Chọn tích Song ngữ

Giao diện người dùng tại `frontend/` được thiết kế hiện đại, rõ ràng và chống hoàn toàn lỗ hổng **DOM-XSS** (100% dựng phần tử bằng `document.createElement` và `textContent`, tuyệt đối không dùng `innerHTML`):

1. **Ba phương thức nhập dữ liệu linh hoạt**:
   - **📁 Tải tệp / Kéo thả**: Tự động nhận diện định dạng thật qua *magic bytes* đầu tệp và chuẩn hóa bộ phát nghe lại trên trình duyệt.
   - **🎙️ Thu âm Microphone trực tiếp**: Tích hợp Web Audio API kèm biểu đồ sóng tần số thời gian thực, tắt bộ lọc DSP làm méo giọng của trình duyệt khi phần cứng hỗ trợ và tự động đóng gói thành tệp **WAV PCM 16-bit Mono** không nén.
   - **✍️ Nhập Văn bản trực tiếp (`POST /api/v1/analyze-text`)**: Cho phép gõ câu thoại Tiếng Việt hoặc Tiếng Anh để kiểm tra tức thì cảm xúc ngữ nghĩa qua XLM-RoBERTa.
2. **Bảng Kết quả Trực quan, Thẻ Speech-to-Text 3 Cột & Giải thích XAI**:
   - Vòng tròn **Stress Proxy Gauge** đổi màu động theo ngưỡng nguy cơ, hiển thị thời lượng phân tích và tên mô hình đang hoạt động.
   - Biểu đồ thanh ngang xác suất 4 lớp cảm xúc (`Neutral`, `Angry`, `Happy`, `Sad`).
   - **Thẻ Nhận diện Lời nói & Đối chiếu Cảm xúc 3 Tầng**: Hiển thị văn bản Whisper ASR (kèm nhãn ngôn ngữ 🇻🇳/🇬🇧, nút sao chép, cho phép chỉnh sửa văn bản để phân tích lại hoặc hợp nhất lại với Audio) và đặt cạnh nhau 3 cột xác suất **Giọng điệu (Audio-Only) | Lời nói (Text-Only) | Hợp nhất (Multimodal)**.
   - 4 thẻ thông số vật lý thanh môn ($F_0$, Jitter, Shimmer, HNR) và bảng đối chiếu chi tiết với Baseline.
3. **Kho Mẫu Thử & Bộ Kiểm thử Chọn tích Hàng loạt (`Checkbox Batch Test Runner` – 938 mẫu)**:
   - Tích hợp toàn bộ 935 mẫu tập Test độc lập người nói + 3 mẫu Demo nhanh ngay trên giao diện.
   - **Thanh chuyển đổi nhanh theo Ngôn ngữ**:
     - 🌐 **Tất cả dữ liệu (938)**
     - 🇻🇳 **Chỉ Tiếng Việt – ViSEC (791)**
     - 🇬🇧 **Chỉ Tiếng Anh – RAVDESS (147)**
   - Tự động đồng bộ danh mục nguồn dữ liệu theo ngôn ngữ, thống kê trực tiếp **Độ chính xác Stress**, **Cảm xúc Hợp nhất** và **Cảm xúc Lời nói (Text)**, kèm trích đoạn lời nói nhận diện ngay trên từng dòng bảng kết quả.
4. **Mô-đun Đóng góp Dữ liệu Thực tế (`Benchmark Collection`)**:
   - Cho phép lưu mẫu giọng nói mới kèm nhãn Ground Truth, loại thiết bị thu âm, ngữ cảnh và xác nhận đồng thuận ẩn danh (kiểm định tự động thời lượng $1.5\text{s} - 60\text{s}$ và sự tồn tại của $F_0$ trước khi lưu).

---

## 8. Hệ thống Kiểm thử Tự động 5 Giai đoạn (End-to-End QA)

Dự án duy trì quy trình kiểm định chất lượng nghiêm ngặt qua bộ kiểm thử tự động trong thư mục `tests/`:

| Kịch bản Kiểm thử | Lệnh Thực thi | Nội dung Kiểm chứng Cốt lõi | Trạng thái |
| :--- | :--- | :--- | :---: |
| **Giai đoạn 1** | `.venv/bin/python tests/test_phase1.py` | Tiền xử lý âm thanh, trích xuất 5 đặc trưng Praat-Parselmouth và sinh vector 192 chiều ECAPA-TDNN. | **PASS** |
| **Giai đoạn 2** | `.venv/bin/python tests/test_phase2.py` | Kiểm tra tính toàn vẹn của Manifest, chuẩn hóa đặc trưng theo tập train và cam kết **Zero Speaker Leakage**. | **PASS** |
| **Giai đoạn 3** | `.venv/bin/python tests/test_phase3.py` | Kiểm tra nạp checkpoint học sâu, tính toán chỉ số Accuracy, Macro F1 và Confusion Matrix trên tập Test. | **PASS** |
| **Giai đoạn 4** | `.venv/bin/python tests/test_phase4.py` | Đăng ký Baseline cá nhân, chặn ghi đè hồ sơ, xác minh chính chủ vs kẻ giả mạo (Impostor Rejection) và sinh luật XAI. | **PASS** |
| **Giai đoạn 5** | `.venv/bin/python tests/test_phase5.py` | Kiểm thử toàn diện FastAPI: Liveness/Readiness, xác thực `X-API-Key`, chặn upload > 20 MiB (HTTP 413), Quality Gate với nhiễu trắng, Chunking âm thanh dài 195 giây (7 chunks) và phục vụ Dashboard tĩnh an toàn. | **PASS** |
| **Benchmark & Sanity** | `.venv/bin/python tests/test_benchmark_collection.py`<br>`.venv/bin/python tests/test_inference_sanity.py` | Kiểm thử luồng đóng góp mẫu thu thực tế, chống Path Traversal và kiểm tra độ nhạy phân loại của mô hình. | **PASS** |

---

## 9. Nhận định Khoa học, Hạn chế Hiện tại & Hướng Phát triển Tiếp theo

### 9.1. Những Giới hạn Thực tế cần Lưu ý
1. **Giới hạn Trần Dữ liệu Cảm xúc Tự nhiên (ViSEC Neutral Boundary)**:
   - Trên tập dữ liệu tiếng Việt đời thực ViSEC (độc lập người nói), ranh giới giữa lời nói bình thường (`Neutral`) với vui nhẹ (`Happy`) hoặc trầm buồn (`Sad`) trên các đoạn cắt ngắn $1.5 - 3\text{ giây}$ vốn có độ chồng lấn tự nhiên cao (ngay cả sự đồng thuận của con người thường chỉ đạt ~70–75%). Hiện lớp `Neutral` trên ViSEC vẫn là lớp có Recall thấp nhất (`32.89%` ở Multimodal v1), gây ra một phần cảnh báo dương tính giả sang nhóm Stress.
2. **Độ trễ Suy luận Đa phương thức trên CPU**:
   - Việc chạy đồng thời Whisper ASR để sinh văn bản + XLM-RoBERTa + Whisper Encoder trên máy cục bộ chỉ có CPU mất khoảng $1.5 - 3.5\text{ giây}$ cho mỗi mẫu ngắn (so với $<0.5\text{ giây}$ của mô hình âm thanh thuần).
3. **Khoảng cách từ Cảm xúc Diễn xuất/Hội thoại đến Stress Sinh lý Thực tế**:
   - Điểm số hiện tại đo lường **kích hoạt âm học & biểu cảm ngôn ngữ**, chưa được hiệu chuẩn trực tiếp với các chỉ dấu sinh học lâm sàng (nhịp tim HRV, dẫn truyền da EDA hay nồng độ cortisol).

### 9.2. Lộ trình Tối ưu hóa Tiếp theo (Đã chuẩn bị sẵn công cụ trong mã nguồn)
1. **Chạy Hiệu chuẩn Hậu kỳ & Kết hợp Đa mô hình (`calibrate_multimodal.py`)**:
   - Chạy trên GPU để xuất tệp `calibration_config.json`, kết hợp sức mạnh của cả 3 mô hình (`Multimodal Whisper+XLM-R` + `Wav2Vec2-VI` + `XLSR-53`) và cân bằng lại ngưỡng phân loại lớp `Neutral` mà không cần huấn luyện lại từ đầu.
2. **Huấn luyện Multimodal Stage 2 Chống Overfitting (`train_multimodal_gpu.py`)**:
   - Sử dụng kiến trúc Stage 2 đã tích hợp sẵn (`FocalLabelSmoothingLoss`, `neu_boost`, `Speed Perturbation`, `R-Drop`, `SWA`) và có thể nâng cấp backbone lên `openai/whisper-medium` để cải thiện chất lượng nhận dạng tiếng Việt và nâng cao Recall cho lớp `Neutral`.
3. **Mở rộng Tập Kiểm chứng Đa thiết bị (`collected_benchmark`)**:
   - Sử dụng tính năng thu âm và đóng góp mẫu trên Dashboard để thu thập thêm giọng nói thực tế từ nhiều người nói và nhiều loại microphone khác nhau, đánh giá độ bền vững của mô hình ngoài môi trường phòng thu.
