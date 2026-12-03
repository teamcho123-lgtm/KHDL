# Hướng Dẫn Triển Khai Hệ Thống Lên Web (Production Deployment Guide)

Tài liệu hướng dẫn chi tiết cách đóng gói và triển khai hệ thống **Speech Emotion & Vocal Arousal/Stress Proxy Analyzer** lên môi trường Web trực tuyến.

---

## 1. Yêu cầu Hệ thống (System Requirements)

- **Hệ điều hành:** Ubuntu 22.04 LTS / Debian 12 (hoặc bất kỳ OS nào hỗ trợ Docker).
- **RAM:** Tối thiểu **4 GB** (khuyến nghị **8 GB** để nạp đồng thời Wav2Vec2, MetricGAN+ và ECAPA-TDNN).
- **CPU:** 2 đến 4 vCPU (chạy tốt trên CPU inference).
- **Ổ cứng (Disk):** Tối thiểu **15 GB SSD** (chứa Docker Image ~4.5 GB bao gồm cả base packages và weights mô hình).
- **Yêu cầu quan trọng:** Bắt buộc phải có **HTTPS (SSL)** để trình duyệt cho phép truy cập **Microphone** thu âm trực tiếp.

---

## 2. Phương án 1: Triển khai VPS Linux với Docker Compose & Nginx SSL (Khuyến nghị)

Phương án tự chủ, ổn định, dữ liệu baseline cá nhân được lưu trữ lâu dài.

### Bước 2.1: Cài đặt Docker & Docker Compose trên VPS Ubuntu

Đăng nhập vào VPS qua SSH và chạy các lệnh sau:

```bash
# Cập nhật hệ thống
sudo apt update && sudo apt upgrade -y

# Cài đặt Docker & Docker Compose Plugin
sudo apt install -y curl git nginx certbot python3-certbot-nginx
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh
sudo usermod -aG docker $USER
```

*Lưu ý: Sau khi thêm user vào group docker, chạy `newgrp docker` hoặc đăng xuất và SSH lại.*

### Bước 2.2: Đưa mã nguồn và Checkpoint lên VPS

Clone repository hoặc copy toàn bộ mã nguồn lên thư mục trên server (ví dụ `/opt/speech-stress-analyzer`):

```bash
cd /opt
sudo git clone <URL_REPO_CỦA_BẠN> speech-stress-analyzer
cd speech-stress-analyzer
```

*Đảm bảo các thư mục trọng số mô hình đã có đầy đủ: `pretrained_models/` và `results/stress_wav2vec2/1986/save/`.*

### Bước 2.3: Khởi chạy ứng dụng bằng Docker Compose

Dự án đã có sẵn file `docker-compose.yml`. Khởi chạy container:

```bash
docker compose up -d --build
```

Kiểm tra trạng thái container và log:

```bash
docker compose ps
docker compose logs -f
```

Kiểm tra endpoint sức khỏe tại cổng 8000 cục bộ:

```bash
curl http://127.0.0.1:8000/health
```

### Bước 2.4: Thiết lập Nginx Reverse Proxy & Cấp chứng chỉ HTTPS (Let's Encrypt)

1. Sao chép file cấu hình mẫu vào Nginx:

```bash
sudo cp nginx/nginx.conf /etc/nginx/sites-available/speech_analyzer
```

2. Mở file chỉnh sửa domain của bạn:

```bash
sudo nano /etc/nginx/sites-available/speech_analyzer
# Thay đổi 'your-domain.com' thành tên miền thực của bạn (đã trỏ bản ghi A về IP VPS)
```

3. Kích hoạt cấu hình và cấp SSL tự động:

```bash
sudo ln -s /etc/nginx/sites-available/speech_analyzer /etc/nginx/sites-enabled/
sudo nginx -t
sudo systemctl reload nginx

# Cấp chứng chỉ SSL HTTPS miễn phí bằng Certbot
sudo certbot --nginx -d your-domain.com
```

Truy cập `https://your-domain.com` trên trình duyệt: Bạn đã có Web Dashboard hoàn chỉnh, hỗ trợ thu âm trực tiếp qua mic!

---

## 3. Phương án 2: Triển khai Miễn phí lên Hugging Face Spaces (Portfolio Demo)

Hugging Face Spaces cung cấp phần cứng miễn phí **2 vCPU, 16 GB RAM** và tự động có sẵn HTTPS.

### Bước 3.1: Tạo Space mới trên Hugging Face
1. Truy cập [huggingface.co/spaces](https://huggingface.co/spaces) -> Nhấn **Create new Space**.
2. Đặt tên Space: ví dụ `speech-stress-analyzer`.
3. Chọn License: `MIT` hoặc `Apache 2.0`.
4. Chọn **Space SDK: Docker** (chọn `Blank`).
5. Không gian phần cứng: Chọn **CPU basic - 2 vCPU · 16 GB RAM (Free)**.
6. Nhấn **Create Space**.

### Bước 3.2: Đẩy Code và Checkpoint lên Hugging Face Space
Clone repository của Space về máy:

```bash
git clone https://huggingface.co/spaces/<username>/speech-stress-analyzer hf-space
cd hf-space
```

Copy các file từ dự án sang thư mục `hf-space`:
- `Dockerfile`
- `requirements.txt`
- Thư mục `configs/`, `src/`, `api/`, `frontend/`
- Thư mục trọng số: `pretrained_models/`, `results/`
- Cài Git LFS để theo dõi các file trọng số lớn:
  ```bash
  git lfs install
  git lfs track "*.ckpt" "*.bin" "*.pt" "*.npz"
  ```

Tạo file `README.md` của Space có metadata header:

```yaml
---
title: Speech Emotion & Vocal Arousal/Stress Proxy Analyzer
emoji: 🎙️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 8000
pinned: false
---
```

Commit và đẩy lên:

```bash
git add .
git commit -m "feat: deploy Speech Stress Analyzer to Hugging Face Spaces"
git push
```

Hugging Face sẽ tự động build Docker Image và mở public web ứng dụng có sẵn HTTPS!

---

## 4. Quản lý Biến Môi Trường (Environment Variables)

| Biến | Mặc định | Ý nghĩa |
| :--- | :--- | :--- |
| `PORT` | `8000` | Cổng HTTP mà dịch vụ FastAPI lắng nghe. |
| `ALLOW_REMOTE_WITHOUT_KEY` | `false` | Đặt `true` nếu muốn mở Web Dashboard công khai cho mọi người dùng thử mà không bắt buộc nhập API Key. |
| `API_KEY` | *(trống)* | Khóa bí mật bảo vệ API. Khi được đặt, mọi request `/api/v1/*` bắt buộc phải kèm header `X-API-Key` (hoặc nhập trên giao diện). |
| `ALLOWED_ORIGINS` | `*` | Danh sách các domain được phép gọi API (ngăn chặn tấn công CORS trái phép). |

---

## 5. Sao Lưu và Bảo Toàn Dữ Liệu (Backup & Persistence)

Mọi dữ liệu baseline cá nhân và benchmark được lưu trữ tại máy chủ trong thư mục:
- `data/baseline_profiles/`: Chứa file profile vector `.npz` của từng người dùng.
- `data/collected_benchmark/`: Chứa mẫu âm thanh thu thập và nhãn kiểm chứng.

Khi chạy với Docker, 2 thư mục này đã được mount ra ngoài ổ đĩa máy chủ (xem `docker-compose.yml`), đảm bảo an toàn và không bị mất khi build lại container.
