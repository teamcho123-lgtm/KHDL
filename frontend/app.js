// Elements
const fileInput = document.querySelector("#audio-file");
const dropZone = document.querySelector("#drop-zone");
const userInput = document.querySelector("#user-id");
const overwriteCheckbox = document.querySelector("#overwrite-baseline");
const identifyCheckbox = document.querySelector("#identify-speaker");
const apiInput = document.querySelector("#api-url");
const apiKeyInput = document.querySelector("#api-key");
const message = document.querySelector("#message");
const analyzeButton = document.querySelector("#analyze-button");
const baselineButton = document.querySelector("#baseline-button");
const deleteBaselineButton = document.querySelector("#delete-baseline-button");
const sampleButtons = document.querySelectorAll(".sample-btn");
const health = document.querySelector("#health");
const heading = document.querySelector("#result-heading");
const statusBadge = document.querySelector("#status-badge");
const speakerBadge = document.querySelector("#speaker-badge");
const emptyState = document.querySelector("#empty-state");
const resultsContent = document.querySelector("#results-content");
const jsonResult = document.querySelector("#json-result");
const copyJsonBtn = document.querySelector("#copy-json-btn");
const playerContainer = document.querySelector("#player-container");
const audioPlayer = document.querySelector("#audio-player");
const fileMeta = document.querySelector("#file-meta");

// Tab elements
const tabUpload = document.querySelector("#tab-upload");
const tabRecord = document.querySelector("#tab-record");
const tabText = document.querySelector("#tab-text");
const uploadPanel = document.querySelector("#upload-panel");
const recordPanel = document.querySelector("#record-panel");
const textPanel = document.querySelector("#text-panel");
const directTextInput = document.querySelector("#direct-text-input");
const analyzeDirectTextBtn = document.querySelector("#analyze-direct-text-btn");

// Speech-to-Text & Modality Comparison elements
const sttSection = document.querySelector("#stt-section");
const sttLangBadge = document.querySelector("#stt-lang-badge");
const sttAgreementBadge = document.querySelector("#stt-agreement-badge");
const sttTranscriptInput = document.querySelector("#stt-transcript-input");
const sttCopyBtn = document.querySelector("#stt-copy-btn");
const sttReanalyzeTextBtn = document.querySelector("#stt-reanalyze-text-btn");
const sttRefuseAudioBtn = document.querySelector("#stt-refuse-audio-btn");
const sttNoteBanner = document.querySelector("#stt-note-banner");
const modAudioLabel = document.querySelector("#mod-audio-label");
const modAudioConf = document.querySelector("#mod-audio-conf");
const modAudioBars = document.querySelector("#mod-audio-bars");
const modTextLabel = document.querySelector("#mod-text-label");
const modTextConf = document.querySelector("#mod-text-conf");
const modTextBars = document.querySelector("#mod-text-bars");
const modFusedLabel = document.querySelector("#mod-fused-label");
const modFusedConf = document.querySelector("#mod-fused-conf");
const modFusedBars = document.querySelector("#mod-fused-bars");

// Record elements
const recordCanvas = document.querySelector("#record-canvas");
const recordStatusDot = document.querySelector("#record-status-dot");
const recordTimer = document.querySelector("#record-timer");
const recordHint = document.querySelector("#record-hint");
const recordToggleBtn = document.querySelector("#record-toggle-btn");
const recordBtnText = document.querySelector("#record-btn-text");
const recordCancelBtn = document.querySelector("#record-cancel-btn");
const recordSecureWarning = document.querySelector("#record-secure-warning");

// Benchmark elements
const toggleBenchmarkBtn = document.querySelector("#toggle-benchmark-btn");
const benchmarkSection = document.querySelector("#benchmark-section");
const benchmarkStatsBadge = document.querySelector("#benchmark-stats-badge");
const benchmarkGroundTruth = document.querySelector("#benchmark-ground-truth");
const benchmarkDevice = document.querySelector("#benchmark-device");
const benchmarkContext = document.querySelector("#benchmark-context");
const benchmarkConsent = document.querySelector("#benchmark-consent");
const submitBenchmarkBtn = document.querySelector("#submit-benchmark-btn");

// Gauge elements
const gaugeBar = document.querySelector("#gauge-bar");
const gaugeNumber = document.querySelector("#gauge-number");
const confidenceText = document.querySelector("#confidence-text");
const durationText = document.querySelector("#duration-text");
const methodText = document.querySelector("#method-text");

// Emotion elements
const emotionIcon = document.querySelector("#emotion-icon");
const dominantEmotionLabel = document.querySelector("#dominant-emotion-label");
const emotionConfidenceText = document.querySelector("#emotion-confidence-text");
const barNeu = document.querySelector("#bar-neu");
const barAng = document.querySelector("#bar-ang");
const barHap = document.querySelector("#bar-hap");
const barSad = document.querySelector("#bar-sad");
const valNeu = document.querySelector("#val-neu");
const valAng = document.querySelector("#val-ang");
const valHap = document.querySelector("#val-hap");
const valSad = document.querySelector("#val-sad");

// XAI elements
const xaiSection = document.querySelector("#xai-section");
const xaiAlerts = document.querySelector("#xai-alerts");

// Physics elements
const valF0 = document.querySelector("#val-f0");
const baselineF0 = document.querySelector("#baseline-f0");
const zscoreF0 = document.querySelector("#zscore-f0");
const badgeF0 = document.querySelector("#badge-f0");

const valJitter = document.querySelector("#val-jitter");
const baselineJitter = document.querySelector("#baseline-jitter");
const zscoreJitter = document.querySelector("#zscore-jitter");
const badgeJitter = document.querySelector("#badge-jitter");

const valShimmer = document.querySelector("#val-shimmer");
const baselineShimmer = document.querySelector("#baseline-shimmer");
const zscoreShimmer = document.querySelector("#zscore-shimmer");
const badgeShimmer = document.querySelector("#badge-shimmer");

const valHnr = document.querySelector("#val-hnr");
const baselineHnr = document.querySelector("#baseline-hnr");
const zscoreHnr = document.querySelector("#zscore-hnr");
const badgeHnr = document.querySelector("#badge-hnr");

const breakdownTbody = document.querySelector("#breakdown-tbody");

// Initialize API URL
if (!apiInput.value) {
  if (window.location.protocol.startsWith("http")) {
    apiInput.value = window.location.origin;
  } else {
    apiInput.value = "http://127.0.0.1:8000";
  }
}

function setMessage(text, isError = false) {
  message.textContent = text;
  message.classList.toggle("error", isError);
}

function getBaseUrl() {
  return apiInput.value.trim().replace(/\/+$/, "");
}

function getAuthHeaders() {
  const headers = {};
  const key = apiKeyInput?.value.trim();
  if (key) {
    headers["X-API-Key"] = key;
  }
  return headers;
}

// Check Health (Readiness)
async function checkHealth() {
  const base = getBaseUrl();
  try {
    const response = await fetch(`${base}/health`, { headers: getAuthHeaders() });
    if (!response.ok) throw new Error("API chưa sẵn sàng");
    const result = await response.json();
    const isReady = Boolean(result.ready);
    health.className = isReady ? "health ok" : "health error";
    if (result.status === "healthy") {
      health.lastElementChild.textContent = "API Sẵn sàng · Đủ Model";
    } else if (result.status === "degraded") {
      health.lastElementChild.textContent = "API Hoạt động (Thiếu Model / Cần Baseline)";
    } else {
      health.lastElementChild.textContent = "API Đang khởi động...";
    }
  } catch {
    health.className = "health error";
    health.lastElementChild.textContent = "Không kết nối được API";
  }
}

// File handling & Audio preview
let currentFile = null;

// Sniff audio format by reading magic bytes to prevent browser demuxer errors
// when files have mismatched extensions (e.g. ADTS AAC or MP3 named .wav)
async function sniffAudioMime(file) {
  try {
    const slice = await file.slice(0, 16).arrayBuffer();
    const bytes = new Uint8Array(slice);
    if (bytes[0] === 0x52 && bytes[1] === 0x49 && bytes[2] === 0x46 && bytes[3] === 0x46) {
      return "audio/wav";
    }
    if (bytes[0] === 0xFF && (bytes[1] & 0xF6) === 0xF0) {
      return "audio/aac";
    }
    if (
      (bytes[0] === 0x49 && bytes[1] === 0x44 && bytes[2] === 0x33) ||
      (bytes[0] === 0xFF && (bytes[1] & 0xFE) === 0xFA)
    ) {
      return "audio/mpeg";
    }
    if (bytes[0] === 0x4F && bytes[1] === 0x67 && bytes[2] === 0x67 && bytes[3] === 0x53) {
      return "audio/ogg";
    }
    if (bytes[0] === 0x66 && bytes[1] === 0x4C && bytes[2] === 0x61 && bytes[3] === 0x43) {
      return "audio/flac";
    }
    if (bytes[4] === 0x66 && bytes[5] === 0x74 && bytes[6] === 0x79 && bytes[7] === 0x70) {
      return "audio/mp4";
    }
  } catch {}
  return file.type || "audio/wav";
}

// Convert AudioBuffer to a clean 16-bit PCM WAV Blob with exact RIFF headers.
// Optimized using typed Int16Array and pre-cached channels to eliminate GC freezing on long audio.
function bufferToWavBlob(buffer) {
  const numChannels = buffer.numberOfChannels;
  const sampleRate = buffer.sampleRate;
  const format = 1; // PCM
  const bitDepth = 16;
  const bytesPerSample = bitDepth / 8;
  const blockAlign = numChannels * bytesPerSample;
  const byteRate = sampleRate * blockAlign;
  const dataSize = buffer.length * blockAlign;
  const totalSize = 44 + dataSize;

  const arrayBuffer = new ArrayBuffer(totalSize);
  const view = new DataView(arrayBuffer);

  function writeString(offset, string) {
    for (let i = 0; i < string.length; i++) {
      view.setUint8(offset + i, string.charCodeAt(i));
    }
  }

  writeString(0, "RIFF");
  view.setUint32(4, 36 + dataSize, true);
  writeString(8, "WAVE");
  writeString(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, format, true);
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, byteRate, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, bitDepth, true);
  writeString(36, "data");
  view.setUint32(40, dataSize, true);

  // Pre-fetch channel Float32Arrays once to avoid millions of allocations in loop
  const channels = [];
  for (let c = 0; c < numChannels; c++) {
    channels.push(buffer.getChannelData(c));
  }

  // Fast write using typed Int16Array directly on buffer offset
  const int16 = new Int16Array(arrayBuffer, 44, buffer.length * numChannels);
  let idx = 0;
  for (let i = 0; i < buffer.length; i++) {
    for (let c = 0; c < numChannels; c++) {
      const s = Math.max(-1, Math.min(1, channels[c][i]));
      int16[idx++] = s < 0 ? s * 0x8000 : s * 0x7FFF;
    }
  }

  return new Blob([arrayBuffer], { type: "audio/wav" });
}

async function setAudioSource(fileOrUrl, fileName, fileSize = "") {
  playerContainer.classList.remove("hidden");
  if (typeof fileOrUrl === "string") {
    audioPlayer.src = fileOrUrl;
    fileMeta.textContent = `${fileName} ${fileSize ? `· ${fileSize}` : ""}`;
    audioPlayer.load();
  } else {
    currentFile = fileOrUrl;
    const sizeStr = `${(fileOrUrl.size / (1024 * 1024)).toFixed(2)} MiB`;
    fileMeta.textContent = `${fileOrUrl.name} · ${sizeStr}`;

    // Sniff actual audio format so browser player uses the right demuxer
    const sniffedMime = await sniffAudioMime(fileOrUrl);
    const initialBlob = sniffedMime !== fileOrUrl.type
      ? new Blob([fileOrUrl], { type: sniffedMime })
      : fileOrUrl;
    audioPlayer.src = URL.createObjectURL(initialBlob);
    audioPlayer.load();

    // Decode audio buffer via Web Audio API to obtain exact physical duration (e.g. 2:55)
    // and re-feed as a clean WAV Blob to fix Chrome native audio player 50:00 bug.
    try {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (AudioCtx) {
        const buf = await fileOrUrl.arrayBuffer();
        const ctx = new AudioCtx();
        const decodePromise = ctx.decodeAudioData(
          buf.slice(0),
          (decoded) => {
            const sec = decoded.duration;
            const m = Math.floor(sec / 60);
            const s = Math.floor(sec % 60);
            fileMeta.textContent = `${fileOrUrl.name} · ${sizeStr} · ⏱️ ${m}:${s.toString().padStart(2, "0")}`;

            // Re-feed as clean WAV so Chrome's native player controls display exact duration
            try {
              const cleanWavBlob = bufferToWavBlob(decoded);
              audioPlayer.src = URL.createObjectURL(cleanWavBlob);
              audioPlayer.load();
              // Replace currentFile with the pristine WAV so upload is standard PCM
              currentFile = new File(
                [cleanWavBlob],
                fileOrUrl.name.replace(/\.[^/.]+$/, "") + ".wav",
                { type: "audio/wav" }
              );
            } catch {}

            try { ctx.close(); } catch {}
          },
          () => {
            // If browser decode fails (e.g. exotic container), keep original file
            // and let backend PyAV handle universal decoding
            try { ctx.close(); } catch {}
          }
        );
        if (decodePromise && typeof decodePromise.catch === "function") {
          decodePromise.catch(() => {
            try { ctx.close(); } catch {}
          });
        }
      }
    } catch {}
  }
}

fileInput.addEventListener("change", () => {
  if (fileInput.files?.[0]) {
    currentFile = fileInput.files[0];
    setAudioSource(currentFile);
  }
});

// Drag & Drop
if (dropZone) {
  ["dragenter", "dragover"].forEach((evt) => {
    dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropZone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropZone.classList.remove("dragover");
    });
  });
  dropZone.addEventListener("drop", (e) => {
    if (e.dataTransfer.files?.length) {
      currentFile = e.dataTransfer.files[0];
      setAudioSource(currentFile);
    }
  });
}

// Sample buttons
sampleButtons.forEach((btn) => {
  btn.addEventListener("click", async () => {
    const sampleId = btn.getAttribute("data-sample");
    const base = getBaseUrl();
    setMessage(`Đang tải mẫu âm thanh ${btn.textContent.trim()}...`);
    try {
      const audioUrl = `${base}/api/v1/sample-audio/${sampleId}`;
      const res = await fetch(audioUrl, { headers: getAuthHeaders() });
      if (!res.ok) throw new Error("Không thể tải mẫu âm thanh (kiểm tra API hoặc X-API-Key)");
      const blob = await res.blob();
      currentFile = new File([blob], `${sampleId}.wav`, { type: "audio/wav" });
      setAudioSource(currentFile);
      if (sampleId.includes("calm_male") || sampleId.includes("angry_male")) {
        userInput.value = "driver_actor_01";
      }
      setMessage(`Đã tải mẫu: ${btn.textContent.trim()}. Bấm "Phân tích Audio" để kiểm tra.`);
    } catch (err) {
      setMessage(`Lỗi tải mẫu: ${err.message}`, true);
    }
  });
});

// Format numbers
function fmt(val, digits = 1) {
  if (val === null || val === undefined || Number.isNaN(val)) return "--";
  return typeof val === "number" ? val.toFixed(digits) : String(val);
}

// Update Gauge (circumference = 2 * PI * 50 = 314.159)
function updateGauge(score, status) {
  const circumference = 314.159;
  const hasValidScore = typeof score === "number" && !Number.isNaN(score);
  const numScore = hasValidScore ? Math.max(0, Math.min(100, score)) : 0;
  const offset = circumference - (circumference * numScore) / 100;
  gaugeBar.style.strokeDashoffset = offset;
  gaugeNumber.textContent = hasValidScore ? fmt(score, 1) : "--";

  if (!hasValidScore || status === "UNCALIBRATED" || status === "INSUFFICIENT_AUDIO") {
    gaugeBar.style.stroke = "#64748b";
  } else if (status === "HIGH_STRESS") {
    gaugeBar.style.stroke = "#ef4444";
  } else if (status === "MODERATE_STRESS") {
    gaugeBar.style.stroke = "#f59e0b";
  } else if (status === "CALM") {
    gaugeBar.style.stroke = "#10b981";
  } else {
    gaugeBar.style.stroke = "#64748b";
  }
}

// Render Analysis Results (Strictly using DOM textContent to prevent XSS)
function renderResult(data) {
  emptyState.classList.add("hidden");
  resultsContent.classList.remove("hidden");

  const assessment = data.assessment || {};
  const emotion = data.emotion || {};
  const speaker = data.speaker || {};
  const acoustic = data.acoustic_breakdown || {};
  const explanations = Array.isArray(data.explanations) ? data.explanations : [];

  // Status Badge (Explicit checks; unknown statuses default to neutral/unknown, NOT CALM)
  statusBadge.classList.remove("hidden");
  const status = assessment.status || "UNKNOWN";
  if (status === "HIGH_STRESS") {
    heading.textContent = "Chỉ báo Kích hoạt / Stress Proxy Cao (High)";
    statusBadge.textContent = "HIGH STRESS (PROXY)";
    statusBadge.className = "badge danger";
  } else if (status === "MODERATE_STRESS") {
    heading.textContent = "Chỉ báo Kích hoạt / Stress Proxy Vừa (Moderate)";
    statusBadge.textContent = "MODERATE STRESS (PROXY)";
    statusBadge.className = "badge warning";
  } else if (status === "CALM") {
    heading.textContent = "Chỉ báo Kích hoạt Thấp / Bình tĩnh (Calm Proxy)";
    statusBadge.textContent = "CALM (PROXY)";
    statusBadge.className = "badge calm";
  } else if (status === "INSUFFICIENT_AUDIO") {
    heading.textContent = "Chất lượng âm học chưa đủ để kết luận";
    statusBadge.textContent = "INSUFFICIENT AUDIO";
    statusBadge.className = "badge neutral";
  } else if (status === "UNCALIBRATED") {
    heading.textContent = "Chưa hiệu chuẩn (Uncalibrated)";
    statusBadge.textContent = "UNCALIBRATED";
    statusBadge.className = "badge neutral";
  } else {
    heading.textContent = "Trạng thái Chưa xác định";
    statusBadge.textContent = String(status);
    statusBadge.className = "badge neutral";
  }

  // Speaker Verification Badge
  if (speaker.user_id && speaker.user_id !== "null" && speaker.user_id !== "anonymous") {
    speakerBadge.classList.remove("hidden");
    const sim = typeof speaker.similarity_score === "number" ? ` (Cosine: ${speaker.similarity_score.toFixed(3)})` : "";
    if (speaker.verified === true) {
      speakerBadge.textContent = `✓ Đã xác minh: ${speaker.user_id}${sim}`;
      speakerBadge.className = "badge verified";
    } else if (speaker.verified === false) {
      speakerBadge.textContent = `✗ Không khớp: ${speaker.user_id}${sim}`;
      speakerBadge.className = "badge unverified";
    } else {
      speakerBadge.textContent = `Người nói: ${speaker.user_id}`;
      speakerBadge.className = "badge neutral";
    }
  } else {
    speakerBadge.classList.add("hidden");
  }

  // Stress Gauge
  updateGauge(assessment.stress_score, status);
  confidenceText.textContent = `Độ tin cậy phân loại: ${typeof assessment.confidence === "number" ? (assessment.confidence * 100).toFixed(1) + "%" : "--"}`;

  if (durationText) {
    const durSec = assessment.analyzed_duration_seconds;
    if (typeof durSec === "number" && durSec > 0) {
      const dm = Math.floor(durSec / 60);
      const ds = Math.floor(durSec % 60);
      durationText.textContent = `⏱️ Thời lượng: ${dm}:${ds.toString().padStart(2, "0")} (${durSec.toFixed(1)}s)`;
      durationText.classList.remove("hidden");
      if (fileMeta && currentFile) {
        const sizeStr = `${(currentFile.size / (1024 * 1024)).toFixed(2)} MiB`;
        fileMeta.textContent = `${currentFile.name} · ${sizeStr} · ⏱️ Thời lượng: ${dm}:${ds.toString().padStart(2, "0")} (${durSec.toFixed(1)}s)`;
      }
    } else {
      durationText.textContent = "";
      durationText.classList.add("hidden");
    }
  }

  const datasetLabel = assessment.model_dataset || "ViSEC Tiếng Việt";
  const methodMap = {
    acoustic_safeguard_hybrid: "Điều chỉnh Âm học + Mô hình Lai (Proxy)",
    trained_hybrid_model: `Mô hình Lai Học Sâu (${datasetLabel})`,
    calibrated_hybrid_model: "Hiệu chuẩn Z-Score Nền Cá nhân",
    personal_baseline_rules: "Quy tắc Z-Score Baseline Cá nhân",
    insufficient_acoustic_quality: "Chất lượng Âm học Chưa Đạt",
    uncalibrated: "Chưa hiệu chuẩn",
  };
  methodText.textContent = methodMap[assessment.method] || assessment.method || "Chưa xác định";

  // Dominant Emotion & Active Emotion Backend Caption
  const emotionModelCaption = document.querySelector("#emotion-model-caption");
  if (emotionModelCaption) {
    if (emotion.model === "multimodal_whisper_xlmr_gpu") {
      emotionModelCaption.textContent = "NHẬN DIỆN CẢM XÚC CHÍNH (ĐA PHƯƠNG THỨC WHISPER + XLM-R GPU)";
    } else if (emotion.model === "bilingual_emotion_pa1_gpu") {
      emotionModelCaption.textContent = "NHẬN DIỆN CẢM XÚC CHÍNH (PA1 SONG NGỮ VISEC + RAVDESS GPU)";
    } else if (emotion.model === "bilingual_visec_ravdess_gpu") {
      emotionModelCaption.textContent = "NHẬN DIỆN CẢM XÚC CHÍNH (SONG NGỮ VISEC + RAVDESS GPU)";
    } else if (emotion.model === "visec_vietnamese_wav2vec2") {
      emotionModelCaption.textContent = "NHẬN DIỆN CẢM XÚC CHÍNH (VISEC TIẾNG VIỆT WAV2VEC2)";
    } else if (emotion.model) {
      emotionModelCaption.textContent = `NHẬN DIỆN CẢM XÚC CHÍNH (${String(emotion.model).toUpperCase()})`;
    }
  }
  const emoMap = {
    neu: { label: "Bình thường / Điềm đạm (Neutral)", icon: "😐" },
    ang: { label: "Giận dữ / Căng thẳng (Anger)", icon: "😠" },
    hap: { label: "Vui vẻ / Hào hứng (Happy)", icon: "😊" },
    sad: { label: "Buồn bã / Trầm uất (Sadness)", icon: "😢" },
  };
  const currentEmo = emoMap[emotion.label] || { label: emotion.label || "Chưa có", icon: "🎙️" };
  dominantEmotionLabel.textContent = currentEmo.label;
  emotionIcon.textContent = currentEmo.icon;
  let confText = `Độ tin cậy cảm xúc: ${fmt(emotion.confidence, 2)}`;
  if (emotion.adjusted_by_safeguard) {
    confText += " (🛡️ Đã chuẩn hóa âm học)";
  }
  emotionConfidenceText.textContent = confText;

  // Probabilities
  const probs = emotion.probabilities || {};
  const neuP = (probs.neu || 0) * 100;
  const angP = (probs.ang || 0) * 100;
  const hapP = (probs.hap || 0) * 100;
  const sadP = (probs.sad || 0) * 100;

  barNeu.style.width = `${Math.min(100, neuP)}%`;
  valNeu.textContent = `${neuP.toFixed(1)}%`;
  barAng.style.width = `${Math.min(100, angP)}%`;
  valAng.textContent = `${angP.toFixed(1)}%`;
  barHap.style.width = `${Math.min(100, hapP)}%`;
  valHap.textContent = `${hapP.toFixed(1)}%`;
  barSad.style.width = `${Math.min(100, sadP)}%`;
  valSad.textContent = `${sadP.toFixed(1)}%`;

  // Speech-to-Text & 3-Layer Modality Comparison
  renderSpeechToText(data);

  // XAI Explanations (Safe DOM creation via textContent, no innerHTML)
  if (explanations.length > 0) {
    xaiSection.classList.remove("hidden");
    xaiAlerts.replaceChildren();
    for (const exp of explanations) {
      const expText = String(exp);
      const alert = document.createElement("div");
      let icon = "🔍";
      let typeClass = "info";
      if (expText.includes("Nội dung lời nói nhận diện")) {
        icon = "📝";
        typeClass = "info";
      } else if (expText.includes("Đồng thuận Giọng điệu")) {
        icon = "✅";
        typeClass = "safeguard";
      } else if (expText.includes("Lệch pha") || expText.includes("chiếm ưu thế")) {
        icon = "⚖️";
        typeClass = "info";
      } else if (expText.includes("ổn định") || expText.includes("điều chỉnh giảm")) {
        icon = "🛡️";
        typeClass = "safeguard";
      } else if (expText.includes("vượt ngưỡng") || expText.includes("tăng vọt") || expText.includes("không đủ")) {
        icon = "⚠️";
        typeClass = "warning";
      }
      alert.className = `xai-alert ${typeClass}`;
      const iconSpan = document.createElement("span");
      iconSpan.className = "xai-icon";
      iconSpan.textContent = icon;
      const textSpan = document.createElement("span");
      textSpan.textContent = expText;
      alert.append(iconSpan, textSpan);
      xaiAlerts.appendChild(alert);
    }
  } else {
    xaiSection.classList.add("hidden");
  }

  // Acoustic Physics Cards
  function setAcousticCard(elVal, elBase, elZ, elBadge, item, unit) {
    const hasVal = item && item.value !== null && item.value !== undefined;
    elVal.textContent = hasVal ? fmt(item.value, 2) : "--";
    elBase.textContent = `Baseline: ${fmt(item?.baseline, 2)} ${unit}`;
    const z = item?.z_score;
    elZ.textContent = `Z: ${z !== null && z !== undefined ? (z > 0 ? "+" : "") + z.toFixed(2) : "--"}`;

    if (!hasVal) {
      elBadge.textContent = "Invalid/Unvoiced";
      elBadge.className = "mini-badge reduced";
    } else if (z !== null && z !== undefined) {
      if (z >= 1.5) {
        elBadge.textContent = "Elevated (+Z)";
        elBadge.className = "mini-badge elevated";
      } else if (z <= -1.5) {
        elBadge.textContent = "Reduced (-Z)";
        elBadge.className = "mini-badge reduced";
      } else {
        elBadge.textContent = "Normal";
        elBadge.className = "mini-badge normal";
      }
    } else {
      elBadge.textContent = "Measured";
      elBadge.className = "mini-badge";
    }
  }

  setAcousticCard(valF0, baselineF0, zscoreF0, badgeF0, acoustic.f0_mean_hz, "Hz");
  setAcousticCard(valJitter, baselineJitter, zscoreJitter, badgeJitter, acoustic.jitter_percent, "%");
  setAcousticCard(valShimmer, baselineShimmer, zscoreShimmer, badgeShimmer, acoustic.shimmer_percent, "%");
  setAcousticCard(valHnr, baselineHnr, zscoreHnr, badgeHnr, acoustic.hnr_db, "dB");

  // Breakdown Table (Safe DOM creation via textContent, no innerHTML)
  const tableDescriptions = {
    f0_mean_hz: "Tần số cơ bản (Pitch) - Phản ánh độ căng dây thanh âm",
    jitter_percent: "Rung tần số chu kỳ vi mô - Dấu hiệu run giọng khi kích động",
    shimmer_percent: "Rung biên độ chu kỳ vi mô - Áp lực khí dưới thanh môn",
    hnr_db: "Tỷ số sóng điều hòa trên nhiễu - Độ trong thanh âm vs hụt hơi",
  };

  breakdownTbody.replaceChildren();
  for (const [key, row] of Object.entries(acoustic)) {
    const tr = document.createElement("tr");
    const z = row?.z_score;
    const zText = z !== null && z !== undefined ? (z > 0 ? "+" : "") + z.toFixed(2) : "--";

    const tdKey = document.createElement("td");
    const strongKey = document.createElement("strong");
    strongKey.textContent = key;
    tdKey.appendChild(strongKey);

    const tdVal = document.createElement("td");
    tdVal.textContent = fmt(row?.value, 2);

    const tdBase = document.createElement("td");
    tdBase.textContent = fmt(row?.baseline, 2);

    const tdZ = document.createElement("td");
    tdZ.textContent = zText;

    const tdDesc = document.createElement("td");
    tdDesc.textContent = tableDescriptions[key] || "Chỉ số âm học thanh quản";

    tr.append(tdKey, tdVal, tdBase, tdZ, tdDesc);
    breakdownTbody.appendChild(tr);
  }

  // Raw JSON
  jsonResult.textContent = JSON.stringify(data, null, 2);
}

const MODALITY_EMO_TITLE = {
  neu: "😐 Bình thường (Neutral)",
  ang: "😠 Giận dữ (Angry)",
  hap: "😊 Vui vẻ (Happy)",
  sad: "😢 Buồn bã (Sad)",
};

function renderModalityCard(labelEl, confEl, barsEl, emoObj, emptyMsg = "Không có dữ liệu") {
  if (!labelEl || !confEl || !barsEl) return;
  barsEl.replaceChildren();
  if (!emoObj || !emoObj.label) {
    labelEl.textContent = emptyMsg;
    labelEl.className = "modality-main-label muted";
    confEl.textContent = "--";
    return;
  }
  labelEl.textContent = MODALITY_EMO_TITLE[emoObj.label] || emoObj.label;
  labelEl.className = "modality-main-label";
  confEl.textContent =
    typeof emoObj.confidence === "number" ? `${(emoObj.confidence * 100).toFixed(1)}%` : "--";

  const probs = emoObj.probabilities || {};
  const specs = [
    ["neu", "Neu"],
    ["ang", "Ang"],
    ["hap", "Hap"],
    ["sad", "Sad"],
  ];
  for (const [k, shortName] of specs) {
    const p = Math.max(0, Math.min(100, (probs[k] || 0) * 100));
    const row = document.createElement("div");
    row.className = "mini-prob-row";
    const nameSpan = document.createElement("span");
    nameSpan.className = "mini-prob-name";
    nameSpan.textContent = shortName;
    const track = document.createElement("div");
    track.className = "mini-bar-track";
    const fill = document.createElement("div");
    fill.className = `bar-fill ${k}`;
    fill.style.width = `${p}%`;
    track.appendChild(fill);
    const valSpan = document.createElement("span");
    valSpan.className = "mini-prob-val";
    valSpan.textContent = `${p.toFixed(0)}%`;
    row.append(nameSpan, track, valSpan);
    barsEl.appendChild(row);
  }
}

function renderSpeechToText(data) {
  if (!sttSection) return;
  sttSection.classList.remove("hidden");

  const stt = data?.speech_to_text || {};
  const transcript = (stt.transcript ?? data?.transcript ?? "").trim();
  const lang = stt.detected_language || null;
  const textEmo = stt.text_emotion || null;
  const audioOnlyEmo = stt.audio_only_emotion || null;
  const fusedEmo = data?.emotion || null;
  const agreement = stt.agreement || null;

  if (sttTranscriptInput) {
    sttTranscriptInput.value = transcript;
  }
  if (sttRefuseAudioBtn) {
    sttRefuseAudioBtn.classList.toggle("hidden", !currentFile);
  }

  if (sttLangBadge) {
    if (lang === "vi") {
      sttLangBadge.textContent = "🇻🇳 Tiếng Việt";
      sttLangBadge.className = "badge verified";
      sttLangBadge.classList.remove("hidden");
    } else if (lang === "en") {
      sttLangBadge.textContent = "🇬🇧 Tiếng Anh";
      sttLangBadge.className = "badge neutral";
      sttLangBadge.classList.remove("hidden");
    } else {
      sttLangBadge.classList.add("hidden");
    }
  }

  if (sttAgreementBadge) {
    if (agreement === "aligned") {
      sttAgreementBadge.textContent = "✓ Đồng thuận Giọng – Lời";
      sttAgreementBadge.className = "badge calm";
      sttAgreementBadge.classList.remove("hidden");
    } else if (agreement === "prosody_dominant") {
      sttAgreementBadge.textContent = "🎙️ Ngữ điệu chiếm ưu thế";
      sttAgreementBadge.className = "badge warning";
      sttAgreementBadge.classList.remove("hidden");
    } else if (agreement === "semantics_dominant") {
      sttAgreementBadge.textContent = "📝 Ngữ nghĩa chiếm ưu thế";
      sttAgreementBadge.className = "badge verified";
      sttAgreementBadge.classList.remove("hidden");
    } else if (agreement === "divergent") {
      sttAgreementBadge.textContent = "⚠ Lệch pha Giọng – Lời";
      sttAgreementBadge.className = "badge danger";
      sttAgreementBadge.classList.remove("hidden");
    } else {
      sttAgreementBadge.classList.add("hidden");
    }
  }

  if (sttNoteBanner) {
    let noteText = stt.note || "";
    if (!transcript) {
      noteText =
        noteText ||
        "Trạng thái rỗng: Không nhận diện được lời nói rõ ràng từ âm thanh (câm, quá ngắn hoặc chỉ có nhiễu).";
      sttNoteBanner.className = "stt-note-banner empty";
    } else if (
      lang === "en" &&
      (transcript.toLowerCase().includes("talking by the door") ||
        transcript.toLowerCase().includes("sitting by the door"))
    ) {
      noteText = `${noteText} (Lưu ý: RAVDESS sử dụng câu tiếng Anh trung tính cố định, nên cảm xúc chủ yếu nằm ở ngữ điệu giọng nói).`;
      sttNoteBanner.className = "stt-note-banner info";
    } else if (agreement === "aligned") {
      sttNoteBanner.className = "stt-note-banner ok";
    } else {
      sttNoteBanner.className = "stt-note-banner info";
    }
    sttNoteBanner.textContent = noteText;
  }

  renderModalityCard(modAudioLabel, modAudioConf, modAudioBars, audioOnlyEmo, "Chưa có Audio");
  renderModalityCard(
    modTextLabel,
    modTextConf,
    modTextBars,
    textEmo,
    transcript ? "Chưa nạp Text Head" : "Không có lời nói"
  );
  renderModalityCard(modFusedLabel, modFusedConf, modFusedBars, fusedEmo, "Chưa hợp nhất");
}

async function runTextOnlyAnalysis(rawText) {
  const clean = (rawText || "").trim();
  if (!clean) {
    setMessage("Vui lòng nhập hoặc chọn nội dung văn bản cần phân tích cảm xúc.", true);
    return;
  }
  if (sttNoteBanner) {
    sttNoteBanner.textContent = "⏳ Đang phân tích cảm xúc ngữ nghĩa qua XLM-RoBERTa...";
    sttNoteBanner.className = "stt-note-banner info";
  }
  if (analyzeDirectTextBtn) analyzeDirectTextBtn.disabled = true;
  if (sttReanalyzeTextBtn) sttReanalyzeTextBtn.disabled = true;

  try {
    const base = getBaseUrl();
    const res = await fetch(`${base}/api/v1/analyze-text`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...getAuthHeaders(),
      },
      body: JSON.stringify({ text: clean }),
    });
    const result = await res.json();
    if (!res.ok) {
      throw new Error(result.detail || `HTTP ${res.status}`);
    }

    emptyState?.classList.add("hidden");
    resultsContent?.classList.remove("hidden");

    const tEmo = result.text_emotion;
    if (sttTranscriptInput) sttTranscriptInput.value = result.transcript || clean;
    if (sttLangBadge) {
      if (result.detected_language === "vi") {
        sttLangBadge.textContent = "🇻🇳 Tiếng Việt";
        sttLangBadge.className = "badge verified";
        sttLangBadge.classList.remove("hidden");
      } else if (result.detected_language === "en") {
        sttLangBadge.textContent = "🇬🇧 Tiếng Anh";
        sttLangBadge.className = "badge neutral";
        sttLangBadge.classList.remove("hidden");
      }
    }

    renderModalityCard(
      modTextLabel,
      modTextConf,
      modTextBars,
      tEmo,
      result.reason === "text_head_unavailable" ? "Chưa nạp Text Head" : "Không có kết quả"
    );

    if (sttNoteBanner) {
      if (tEmo) {
        sttNoteBanner.textContent = `Kết quả phân tích thuần văn bản (${result.processing_time_ms} ms): ${MODALITY_EMO_TITLE[tEmo.label] || tEmo.label} (${(tEmo.confidence * 100).toFixed(1)}%).`;
        sttNoteBanner.className = "stt-note-banner ok";
      } else {
        sttNoteBanner.textContent = "Chưa có bộ phân loại cảm xúc văn bản (text_emotion_head.pt) trên server.";
        sttNoteBanner.className = "stt-note-banner error";
      }
    }

    // If user ran standalone text tab without an audio result on screen, also update main emotion card
    if (tEmo && (!currentFile || heading.textContent === "Sẵn sàng phân tích" || heading.textContent.startsWith("Phân tích Cảm xúc Văn bản"))) {
      heading.textContent = "Phân tích Cảm xúc Văn bản (Text-Only Mode)";
      statusBadge.classList.remove("hidden");
      statusBadge.textContent = "TEXT SEMANTIC ONLY";
      statusBadge.className = "badge verified";
      updateGauge(null, "UNCALIBRATED");
      methodText.textContent = "XLM-RoBERTa Text Emotion Head";

      const emoMap = {
        neu: { label: "Bình thường / Điềm đạm (Neutral)", icon: "😐" },
        ang: { label: "Giận dữ / Căng thẳng (Anger)", icon: "😠" },
        hap: { label: "Vui vẻ / Hào hứng (Happy)", icon: "😊" },
        sad: { label: "Buồn bã / Trầm uất (Sadness)", icon: "😢" },
      };
      const cur = emoMap[tEmo.label] || { label: tEmo.label, icon: "📝" };
      dominantEmotionLabel.textContent = cur.label;
      emotionIcon.textContent = cur.icon;
      emotionConfidenceText.textContent = `Độ tin cậy văn bản: ${(tEmo.confidence * 100).toFixed(1)}%`;
      const probs = tEmo.probabilities || {};
      barNeu.style.width = `${Math.min(100, (probs.neu || 0) * 100)}%`;
      valNeu.textContent = `${((probs.neu || 0) * 100).toFixed(1)}%`;
      barAng.style.width = `${Math.min(100, (probs.ang || 0) * 100)}%`;
      valAng.textContent = `${((probs.ang || 0) * 100).toFixed(1)}%`;
      barHap.style.width = `${Math.min(100, (probs.hap || 0) * 100)}%`;
      valHap.textContent = `${((probs.hap || 0) * 100).toFixed(1)}%`;
      barSad.style.width = `${Math.min(100, (probs.sad || 0) * 100)}%`;
      valSad.textContent = `${((probs.sad || 0) * 100).toFixed(1)}%`;

      renderModalityCard(modAudioLabel, modAudioConf, modAudioBars, null, "Không dùng Audio");
      renderModalityCard(modFusedLabel, modFusedConf, modFusedBars, null, "Chế độ Văn bản thuần");
      jsonResult.textContent = JSON.stringify(result, null, 2);
    }

    setMessage("Phân tích cảm xúc từ văn bản hoàn tất!");
  } catch (err) {
    if (sttNoteBanner) {
      sttNoteBanner.textContent = `Lỗi phân tích văn bản: ${err.message}`;
      sttNoteBanner.className = "stt-note-banner error";
    }
    setMessage(`Lỗi: ${err.message}`, true);
  } finally {
    if (analyzeDirectTextBtn) analyzeDirectTextBtn.disabled = false;
    if (sttReanalyzeTextBtn) sttReanalyzeTextBtn.disabled = false;
  }
}

sttCopyBtn?.addEventListener("click", () => {
  const txt = sttTranscriptInput?.value || "";
  if (!txt) return;
  navigator.clipboard.writeText(txt).then(() => {
    sttCopyBtn.textContent = "✓ Đã sao chép!";
    setTimeout(() => {
      sttCopyBtn.textContent = "📋 Sao chép lời nói";
    }, 1800);
  });
});

sttReanalyzeTextBtn?.addEventListener("click", () => {
  runTextOnlyAnalysis(sttTranscriptInput?.value || "");
});

analyzeDirectTextBtn?.addEventListener("click", () => {
  runTextOnlyAnalysis(directTextInput?.value || "");
});

sttRefuseAudioBtn?.addEventListener("click", () => {
  const overrideTxt = (sttTranscriptInput?.value || "").trim();
  sendAudio("/api/v1/analyze-stress", "Đã hợp nhất lại Audio với văn bản chỉnh sửa!", true, overrideTxt);
});

// Send Audio API Request
async function sendAudio(endpoint, successMessage, render = true, transcriptOverride = null) {
  if (!currentFile) {
    setMessage("Vui lòng chọn hoặc kéo thả tệp âm thanh trước.", true);
    return;
  }

  const formData = new FormData();
  formData.append("file", currentFile);
  const uid = userInput.value.trim();
  if (uid) {
    formData.append("user_id", uid);
  }
  if (endpoint === "/api/v1/register-baseline" && overwriteCheckbox?.checked) {
    formData.append("overwrite", "true");
  }
  if (endpoint === "/api/v1/analyze-stress" && !uid && identifyCheckbox?.checked) {
    formData.append("identify_speaker", "true");
  }
  if (endpoint === "/api/v1/analyze-stress" && transcriptOverride !== null) {
    formData.append("transcript_override", transcriptOverride || " ");
  }

  analyzeButton.disabled = true;
  baselineButton.disabled = true;
  if (sttNoteBanner && render) {
    sttNoteBanner.textContent = "⏳ Đang giải mã giọng nói ra văn bản (Whisper ASR) & phân tích đa phương thức...";
    sttNoteBanner.className = "stt-note-banner info";
  }
  setMessage("Đang truyền và phân tích âm thanh qua SpeechBrain & Acoustic Physics (tệp dài có thể mất 15-35 giây)...");

  try {
    const base = getBaseUrl();
    const response = await fetch(`${base}${endpoint}`, {
      method: "POST",
      headers: getAuthHeaders(),
      body: formData,
    });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.detail || "Yêu cầu API không thành công.");
    }

    if (render) {
      renderResult(result);
    } else {
      emptyState.classList.add("hidden");
      resultsContent.classList.remove("hidden");
      heading.textContent = `Đã Đăng Ký Baseline Cho ${result.result?.user_id || uid}`;
      statusBadge.classList.remove("hidden");
      statusBadge.textContent = "BASELINE REGISTERED";
      statusBadge.className = "badge verified";
      jsonResult.textContent = JSON.stringify(result, null, 2);
    }
    setMessage(successMessage);
  } catch (err) {
    setMessage(`Lỗi: ${err.message}`, true);
  } finally {
    analyzeButton.disabled = false;
    baselineButton.disabled = false;
  }
}

// Delete Baseline
deleteBaselineButton?.addEventListener("click", async () => {
  const uid = userInput.value.trim();
  if (!uid) {
    setMessage("Nhập User ID cần xóa baseline.", true);
    userInput.focus();
    return;
  }
  try {
    const base = getBaseUrl();
    const response = await fetch(`${base}/api/v1/baseline/${encodeURIComponent(uid)}`, {
      method: "DELETE",
      headers: getAuthHeaders(),
    });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.detail || "Không thể xóa baseline.");
    }
    setMessage(`Đã xóa baseline của '${uid}' thành công.`);
  } catch (err) {
    setMessage(`Lỗi: ${err.message}`, true);
  }
});

// Button Events
analyzeButton.addEventListener("click", () => {
  sendAudio("/api/v1/analyze-stress", "Phân tích âm thanh hoàn tất!");
});

baselineButton.addEventListener("click", () => {
  if (!userInput.value.trim()) {
    setMessage("Vui lòng nhập Mã người dùng (User ID) để lưu giọng nền baseline.", true);
    userInput.focus();
    return;
  }
  sendAudio("/api/v1/register-baseline", "Đăng ký baseline cá nhân thành công!", false);
});

// Copy JSON
copyJsonBtn?.addEventListener("click", () => {
  navigator.clipboard.writeText(jsonResult.textContent).then(() => {
    copyJsonBtn.textContent = "✓ Đã sao chép!";
    setTimeout(() => {
      copyJsonBtn.textContent = "📋 Sao chép JSON";
    }, 2000);
  });
});

// Tab Switching
function checkMicrophoneEnvironment() {
  const isLocal = ["localhost", "127.0.0.1", "[::1]"].includes(window.location.hostname);
  const isSecure = window.isSecureContext || isLocal || window.location.protocol === "https:";
  if (recordSecureWarning) {
    if (!isSecure) {
      recordSecureWarning.classList.remove("hidden");
      const directLink = document.querySelector("#record-secure-link");
      if (directLink) {
        directLink.href = `http://127.0.0.1:${window.location.port || 8000}`;
      }
    } else {
      recordSecureWarning.classList.add("hidden");
    }
  }
  return isSecure;
}

function switchInputTab(mode) {
  const tabs = [
    [tabUpload, uploadPanel, "upload"],
    [tabRecord, recordPanel, "record"],
    [tabText, textPanel, "text"],
  ];
  for (const [btn, panel, name] of tabs) {
    const active = name === mode;
    btn?.classList.toggle("active", active);
    btn?.setAttribute("aria-selected", active ? "true" : "false");
    panel?.classList.toggle("hidden", !active);
  }
  if (mode === "record") {
    checkMicrophoneEnvironment();
  }
}

tabUpload?.addEventListener("click", () => switchInputTab("upload"));
tabRecord?.addEventListener("click", () => switchInputTab("record"));
tabText?.addEventListener("click", () => switchInputTab("text"));

// Recording state variables
let isRecording = false;
let mediaRecorder = null;
let recordMediaStream = null;
let recordAudioCtx = null;
let recordAnalyser = null;
let recordAnimFrame = null;
let recordChunks = [];
let recordStartTime = null;
let recordTimerInterval = null;
const MAX_RECORD_SECONDS = 15;

function stopVisualizer() {
  if (recordAnimFrame) {
    cancelAnimationFrame(recordAnimFrame);
    recordAnimFrame = null;
  }
  if (recordCanvas) {
    const ctx = recordCanvas.getContext("2d");
    if (ctx) {
      ctx.fillStyle = "#0f172a";
      ctx.fillRect(0, 0, recordCanvas.width, recordCanvas.height);
    }
  }
}

function startVisualizer(stream) {
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx || !recordCanvas) return;
    recordAudioCtx = new AudioCtx();
    if (recordAudioCtx.state === "suspended") {
      recordAudioCtx.resume().catch(() => {});
    }
    const source = recordAudioCtx.createMediaStreamSource(stream);
    recordAnalyser = recordAudioCtx.createAnalyser();
    recordAnalyser.fftSize = 128;
    source.connect(recordAnalyser);

    const canvasCtx = recordCanvas.getContext("2d");
    if (!canvasCtx) return;
    const bufferLength = recordAnalyser.frequencyBinCount;
    const dataArray = new Uint8Array(bufferLength);

    function draw() {
      if (!isRecording) return;
      recordAnimFrame = requestAnimationFrame(draw);
      recordAnalyser.getByteFrequencyData(dataArray);

      canvasCtx.fillStyle = "#0f172a";
      canvasCtx.fillRect(0, 0, recordCanvas.width, recordCanvas.height);

      const barWidth = (recordCanvas.width / bufferLength) * 2;
      let x = 0;
      for (let i = 0; i < bufferLength; i++) {
        const barHeight = (dataArray[i] / 255) * recordCanvas.height;
        canvasCtx.fillStyle = dataArray[i] > 180 ? "#ef4444" : "#38bdf8";
        canvasCtx.fillRect(x, recordCanvas.height - barHeight, barWidth - 1, barHeight);
        x += barWidth + 1;
      }
    }
    draw();
  } catch (err) {
    console.warn("Visualizer init skipped:", err);
  }
}

function cleanupRecordingStream() {
  if (recordTimerInterval) {
    clearInterval(recordTimerInterval);
    recordTimerInterval = null;
  }
  stopVisualizer();
  if (recordAudioCtx) {
    try { recordAudioCtx.close(); } catch {}
    recordAudioCtx = null;
  }
  if (recordMediaStream) {
    try {
      recordMediaStream.getTracks().forEach((track) => track.stop());
    } catch {}
    recordMediaStream = null;
  }
  isRecording = false;
  recordStatusDot?.classList.remove("active");
  recordToggleBtn?.classList.remove("recording");
  if (recordBtnText) recordBtnText.textContent = "Bắt đầu thu âm";
  recordCancelBtn?.classList.add("hidden");
}

async function startRecording() {
  if (isRecording) return;

  const isLocal = ["localhost", "127.0.0.1", "[::1]"].includes(window.location.hostname);
  const isSecure = window.isSecureContext || isLocal || window.location.protocol === "https:";
  if (!isSecure) {
    const directUrl = `http://127.0.0.1:${window.location.port || 8000}`;
    setMessage(`Microphone yêu cầu Secure Context (HTTPS hoặc http://127.0.0.1:8000). Vui lòng truy cập qua: ${directUrl}`, true);
    if (recordSecureWarning) recordSecureWarning.classList.remove("hidden");
    return;
  }

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setMessage("Trình duyệt không hỗ trợ MediaDevices / Microphone trực tiếp hoặc đang chặn quyền.", true);
    return;
  }

  try {
    recordChunks = [];
    let stream = null;

    // Tầng 1: Thử lấy stream với cấu hình tắt DSP để giữ nguyên đặc trưng âm học vật lý
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
        },
      });
    } catch (constraintErr) {
      console.warn("Constraints audio nâng cao không được phần cứng hỗ trợ, fallback sang audio tiêu chuẩn:", constraintErr);
      // Tầng 2: Fallback sang cấu hình cơ bản tương thích 100% mọi micro và driver phần cứng
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    }

    recordMediaStream = stream;
    isRecording = true;
    recordStartTime = Date.now();

    recordStatusDot?.classList.add("active");
    recordToggleBtn?.classList.add("recording");
    if (recordBtnText) recordBtnText.textContent = "⏹ Dừng thu âm";
    recordCancelBtn?.classList.remove("hidden");
    if (recordHint) recordHint.textContent = "Đang thu âm... Hãy nói rõ ràng";

    startVisualizer(stream);

    recordTimerInterval = setInterval(() => {
      const elapsedSec = Math.floor((Date.now() - recordStartTime) / 1000);
      const m = Math.floor(elapsedSec / 60).toString().padStart(2, "0");
      const s = (elapsedSec % 60).toString().padStart(2, "0");
      if (recordTimer) recordTimer.textContent = `${m}:${s} / 00:15`;

      if (elapsedSec >= MAX_RECORD_SECONDS) {
        stopRecording();
      }
    }, 200);

    // Khởi tạo MediaRecorder an toàn với MIME format tối ưu
    let recorderOptions = undefined;
    if (typeof MediaRecorder !== "undefined") {
      const supportedMimes = [
        "audio/webm;codecs=opus",
        "audio/webm",
        "audio/ogg;codecs=opus",
        "audio/ogg",
        "audio/mp4",
        "audio/wav",
      ];
      for (const mime of supportedMimes) {
        if (typeof MediaRecorder.isTypeSupported === "function" && MediaRecorder.isTypeSupported(mime)) {
          recorderOptions = { mimeType: mime };
          break;
        }
      }
    }

    try {
      mediaRecorder = recorderOptions ? new MediaRecorder(stream, recorderOptions) : new MediaRecorder(stream);
    } catch (recErr) {
      console.warn("MediaRecorder với options thất bại, khởi tạo mặc định:", recErr);
      mediaRecorder = new MediaRecorder(stream);
    }

    mediaRecorder.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) {
        recordChunks.push(e.data);
      }
    };

    mediaRecorder.onstop = async () => {
      const mimeType = mediaRecorder.mimeType || "audio/webm";
      const recordedBlob = new Blob(recordChunks, { type: mimeType });
      const elapsedSec = recordStartTime ? Math.max(0.5, (Date.now() - recordStartTime) / 1000) : 0;
      cleanupRecordingStream();

      if (recordChunks.length === 0 || recordedBlob.size < 600) {
        setMessage("Chưa thu được tín hiệu âm thanh hợp lệ (đoạn thu âm quá ngắn hoặc micro không có âm).", true);
        return;
      }

      setMessage("Đang chuẩn hóa âm thanh...");
      let finalFile = null;
      let finalDuration = elapsedSec;

      // Cố gắng decode qua Web Audio API để chuyển thành WAV PCM chuẩn hóa
      try {
        const arrayBuf = await recordedBlob.arrayBuffer();
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        if (AudioCtx) {
          const decodeCtx = new AudioCtx();
          const decoded = await decodeCtx.decodeAudioData(arrayBuf);
          finalDuration = decoded.duration;
          const cleanWav = bufferToWavBlob(decoded);
          try { decodeCtx.close(); } catch {}
          const fileName = `recorded_speech_${Date.now()}.wav`;
          finalFile = new File([cleanWav], fileName, { type: "audio/wav" });
        }
      } catch (decodeErr) {
        console.warn("Trình duyệt không thể decode container WebM/Opus, chuyển sang stream gốc cho backend PyAV:", decodeErr);
        // Fallback: Sử dụng trực tiếp stream gốc (WebM/OGG) - backend PyAV giải mã hoàn hảo 100%
        const ext = mimeType.includes("ogg") ? "ogg" : (mimeType.includes("mp4") ? "m4a" : (mimeType.includes("wav") ? "wav" : "webm"));
        const fileName = `recorded_speech_${Date.now()}.${ext}`;
        finalFile = new File([recordedBlob], fileName, { type: mimeType });
      }

      if (!finalFile) {
        finalFile = new File([recordedBlob], `recorded_speech_${Date.now()}.webm`, { type: recordedBlob.type || "audio/webm" });
      }

      await setAudioSource(finalFile, finalFile.name);
      if (recordTimer) recordTimer.textContent = "00:00 / 00:15";
      const m = Math.floor(finalDuration / 60);
      const s = Math.floor(finalDuration % 60);
      const timeStr = `${m}:${s.toString().padStart(2, "0")}`;
      if (recordHint) recordHint.textContent = `Đã thu: ${timeStr} (${finalDuration.toFixed(1)}s)`;

      if (finalDuration < 1.5) {
        setMessage(`Âm thanh thu được (${finalDuration.toFixed(1)}s) hơi ngắn. Khuyến nghị nói từ 3s - 10s để phân tích chính xác nhất.`, true);
      } else {
        setMessage(`Thu âm hoàn tất (${finalDuration.toFixed(1)}s)! Bấm "Phân tích Audio" hoặc "Lưu vào Benchmark".`);
      }
    };

    mediaRecorder.start(200);
  } catch (err) {
    cleanupRecordingStream();
    let msg = `Không thể kích hoạt Microphone: ${err.message || err.name}`;
    if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
      msg = "Quyền truy cập Microphone bị từ chối. Vui lòng bấm vào biểu tượng Ổ khóa / Cài đặt trang trên thanh địa chỉ trình duyệt để Cho phép (Allow) Microphone.";
    } else if (err.name === "NotFoundError" || err.name === "DevicesNotFoundError") {
      msg = "Không tìm thấy thiết bị Microphone. Vui lòng kiểm tra lại micro hoặc tai nghe của bạn.";
    } else if (err.name === "NotReadableError" || err.name === "TrackStartError") {
      msg = "Microphone đang bị ứng dụng khác sử dụng hoặc bị hệ điều hành chặn truy cập.";
    } else if (err.name === "OverconstrainedError") {
      msg = "Microphone không hỗ trợ cấu hình âm thanh yêu cầu. Vui lòng thử lại.";
    } else if (err.name === "SecurityError") {
      msg = "Trình duyệt chặn truy cập Microphone do bảo mật. Vui lòng truy cập qua http://127.0.0.1:8000";
    }
    setMessage(msg, true);
  }
}

function stopRecording() {
  if (!isRecording) return;
  if (mediaRecorder && mediaRecorder.state !== "inactive") {
    try {
      mediaRecorder.stop();
    } catch {
      cleanupRecordingStream();
    }
  } else {
    cleanupRecordingStream();
  }
}

function cancelRecording() {
  if (mediaRecorder && mediaRecorder.state !== "inactive") {
    mediaRecorder.ondataavailable = null;
    mediaRecorder.onstop = null;
    try { mediaRecorder.stop(); } catch {}
  }
  recordChunks = [];
  cleanupRecordingStream();
  if (recordTimer) recordTimer.textContent = "00:00 / 00:15";
  if (recordHint) recordHint.textContent = "Đã hủy thu âm.";
  setMessage("Đã hủy đoạn thu âm vừa rồi.");
}

recordToggleBtn?.addEventListener("click", () => {
  if (!isRecording) {
    startRecording();
  } else {
    stopRecording();
  }
});

recordCancelBtn?.addEventListener("click", cancelRecording);
checkMicrophoneEnvironment();

// Benchmark Toggle & Stats
async function loadBenchmarkStats() {
  if (!benchmarkStatsBadge) return;
  try {
    const base = getBaseUrl();
    const res = await fetch(`${base}/api/v1/benchmarks/stats`, { headers: getAuthHeaders() });
    if (!res.ok) return;
    const data = await res.json();
    benchmarkStatsBadge.textContent = `${data.total_samples} mẫu (${data.speakers_count} người nói)`;
  } catch {
    benchmarkStatsBadge.textContent = "Mẫu: --";
  }
}

toggleBenchmarkBtn?.addEventListener("click", () => {
  if (!benchmarkSection) return;
  const isHidden = benchmarkSection.classList.toggle("hidden");
  if (!isHidden) {
    loadBenchmarkStats();
    benchmarkSection.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
});

// Benchmark Submit
submitBenchmarkBtn?.addEventListener("click", async () => {
  if (!currentFile) {
    setMessage("Vui lòng tải tệp hoặc thu âm một đoạn giọng nói trước khi lưu vào benchmark.", true);
    return;
  }

  const uid = userInput?.value.trim();
  if (!uid) {
    setMessage("Vui lòng nhập Mã người dùng (User ID) để quản lý độc lập người nói.", true);
    userInput?.focus();
    return;
  }

  const groundTruth = benchmarkGroundTruth?.value || "normal";
  const device = benchmarkDevice?.value || "built_in_mic";
  const context = benchmarkContext?.value.trim() || "";
  const consent = benchmarkConsent?.checked;

  if (!consent) {
    setMessage("Bạn cần đánh dấu đồng ý cam kết lưu trữ mẫu kiểm chứng ẩn danh.", true);
    return;
  }

  const formData = new FormData();
  formData.append("file", currentFile);
  formData.append("user_id", uid);
  formData.append("ground_truth", groundTruth);
  formData.append("device", device);
  if (context) formData.append("context", context);
  formData.append("consent", "true");

  submitBenchmarkBtn.disabled = true;
  setMessage("Đang xác thực chất lượng âm học và lưu vào tập dữ liệu benchmark...");

  try {
    const base = getBaseUrl();
    const res = await fetch(`${base}/api/v1/benchmarks/submit`, {
      method: "POST",
      headers: getAuthHeaders(),
      body: formData,
    });
    const result = await res.json();
    if (!res.ok) {
      throw new Error(result.detail || "Không thể lưu mẫu benchmark.");
    }

    setMessage(`✅ ${result.message} (Sample ID: ${result.sample_id})`);
    loadBenchmarkStats();
  } catch (err) {
    setMessage(`Lỗi lưu benchmark: ${err.message}`, true);
  } finally {
    submitBenchmarkBtn.disabled = false;
  }
});

// ============================================================================
// INTERACTIVE SAMPLE SUITE & CHECKBOX BATCH TEST RUNNER
// ============================================================================
const suiteTotalBadge = document.querySelector("#suite-total-badge");
const suiteReloadBtn = document.querySelector("#suite-reload-btn");
const suiteLangButtons = document.querySelectorAll(".suite-lang-btn");
const langCountAll = document.querySelector("#lang-count-all");
const langCountVi = document.querySelector("#lang-count-vi");
const langCountEn = document.querySelector("#lang-count-en");
const suiteCategorySelect = document.querySelector("#suite-category");
const suiteLabelSelect = document.querySelector("#suite-label");
const suiteSearchInput = document.querySelector("#suite-search");
const suiteSelectAllCheckbox = document.querySelector("#suite-select-all");
const suiteSelect10Btn = document.querySelector("#suite-select-10");
const suiteClearSelectionBtn = document.querySelector("#suite-clear-selection");
const suiteSelectedCount = document.querySelector("#suite-selected-count");
const suiteRunBtn = document.querySelector("#suite-run-btn");
const suiteRunBtnText = document.querySelector("#suite-run-btn-text");
const suiteStopBtn = document.querySelector("#suite-stop-btn");
const suiteSummary = document.querySelector("#suite-summary");
const suiteProgressText = document.querySelector("#suite-progress-text");
const suiteScopeBadge = document.querySelector("#suite-scope-badge");
const suiteProgressBar = document.querySelector("#suite-progress-bar");
const suiteStatDone = document.querySelector("#suite-stat-done");
const suiteStatStress = document.querySelector("#suite-stat-stress");
const suiteStatEmotion = document.querySelector("#suite-stat-emotion");
const suiteStatTextEmotion = document.querySelector("#suite-stat-text-emotion");
const suiteStatErrors = document.querySelector("#suite-stat-errors");
const suiteStatusMsg = document.querySelector("#suite-status-msg");
const suiteTbody = document.querySelector("#suite-tbody");

let suiteAllSamples = [];
let suiteAllCategories = [];
let suiteFilteredSamples = [];
let suiteActiveLang = "all"; // "all" | "vi" | "en"
const suiteSelectedIds = new Set();
const suiteResultsMap = new Map(); // sample_id -> { data, error, stressMatch, emoMatch, textEmoMatch }
let suiteIsRunning = false;
let suiteStopRequested = false;

const EMO_SHORT_VN = {
  neu: "Neutral",
  ang: "Angry",
  hap: "Happy",
  sad: "Sad",
};

function setSuiteStatus(text, isError = false) {
  if (!suiteStatusMsg) return;
  suiteStatusMsg.textContent = text;
  suiteStatusMsg.classList.toggle("error", isError);
}

function updateSuiteSelectionUI() {
  const selCount = suiteSelectedIds.size;
  if (suiteSelectedCount) {
    suiteSelectedCount.textContent = `Đã tích: ${selCount}`;
  }
  if (suiteRunBtn) {
    suiteRunBtn.disabled = suiteIsRunning || selCount === 0;
  }
  if (suiteRunBtnText) {
    suiteRunBtnText.textContent =
      selCount > 0 ? `Chạy Test ${selCount} mẫu đã tích` : "Chạy Test mẫu đã tích";
  }
  if (suiteSelectAllCheckbox) {
    const visibleCount = suiteFilteredSamples.length;
    if (visibleCount === 0) {
      suiteSelectAllCheckbox.checked = false;
      suiteSelectAllCheckbox.indeterminate = false;
    } else {
      let checkedVisible = 0;
      for (const s of suiteFilteredSamples) {
        if (suiteSelectedIds.has(s.id)) checkedVisible += 1;
      }
      suiteSelectAllCheckbox.checked = checkedVisible === visibleCount;
      suiteSelectAllCheckbox.indeterminate = checkedVisible > 0 && checkedVisible < visibleCount;
    }
  }
}

function evaluateSampleMatch(sample, data) {
  const assessment = data?.assessment || {};
  const emotion = data?.emotion || {};
  const textEmo = data?.speech_to_text?.text_emotion || null;
  const score = assessment.stress_score;

  let stressMatch = null;
  if (sample.expected_stress && typeof score === "number") {
    const predStress = score >= 50.0 ? "stress" : "normal";
    stressMatch = predStress === sample.expected_stress;
  }

  let emoMatch = null;
  if (sample.expected_emotion && emotion.label) {
    emoMatch = String(emotion.label).toLowerCase() === String(sample.expected_emotion).toLowerCase();
  }

  let textEmoMatch = null;
  if (sample.expected_emotion && textEmo?.label) {
    textEmoMatch = String(textEmo.label).toLowerCase() === String(sample.expected_emotion).toLowerCase();
  }

  return { stressMatch, emoMatch, textEmoMatch };
}

function createBadgeEl(text, variant = "neutral") {
  const span = document.createElement("span");
  span.className = `badge ${variant}`;
  span.textContent = text;
  return span;
}

function updateSuiteRowResultCells(tr, sample) {
  const tdStress = tr.querySelector(".cell-stress");
  const tdEmotion = tr.querySelector(".cell-emotion");
  const tdTextStt = tr.querySelector(".cell-text-stt");
  const tdVerdict = tr.querySelector(".cell-verdict");
  const viewBtn = tr.querySelector(".btn-view-result");
  if (!tdStress || !tdEmotion || !tdVerdict) return;

  tdStress.replaceChildren();
  tdEmotion.replaceChildren();
  if (tdTextStt) tdTextStt.replaceChildren();
  tdVerdict.replaceChildren();
  tr.classList.remove("row-running", "row-pass", "row-fail");

  const entry = suiteResultsMap.get(sample.id);
  if (!entry) {
    tdStress.textContent = "--";
    tdEmotion.textContent = "--";
    if (tdTextStt) tdTextStt.textContent = "--";
    tdVerdict.textContent = "Chưa test";
    if (viewBtn) viewBtn.disabled = true;
    return;
  }

  if (entry.running) {
    tr.classList.add("row-running");
    tdStress.textContent = "Đang chạy...";
    tdEmotion.textContent = "Đang chạy...";
    if (tdTextStt) tdTextStt.textContent = "Đang nghe...";
    tdVerdict.appendChild(createBadgeEl("⏳ Đang test", "verified"));
    if (viewBtn) viewBtn.disabled = true;
    return;
  }

  if (entry.error) {
    tr.classList.add("row-fail");
    tdStress.textContent = "Lỗi";
    tdEmotion.textContent = "--";
    if (tdTextStt) tdTextStt.textContent = "--";
    tdVerdict.appendChild(createBadgeEl(`✕ ${entry.error}`, "danger"));
    if (viewBtn) viewBtn.disabled = true;
    return;
  }

  const data = entry.data;
  const a = data.assessment || {};
  const em = data.emotion || {};
  const stt = data.speech_to_text || {};
  const scoreStr = typeof a.stress_score === "number" ? `${a.stress_score.toFixed(1)}` : "--";
  const stStatus = a.status || "UNKNOWN";
  const stressVariant =
    stStatus === "HIGH_STRESS" ? "danger" : stStatus === "MODERATE_STRESS" ? "warning" : "calm";
  tdStress.appendChild(createBadgeEl(`${stStatus} (${scoreStr})`, stressVariant));

  if (em.label) {
    const emoConf = typeof em.confidence === "number" ? `${(em.confidence * 100).toFixed(0)}%` : "";
    const emoName = EMO_SHORT_VN[em.label] || em.label;
    tdEmotion.appendChild(createBadgeEl(`${emoName} ${emoConf}`, "neutral"));
  } else {
    tdEmotion.textContent = "--";
  }

  if (tdTextStt) {
    const txt = (stt.transcript || data.transcript || "").trim();
    const tEmo = stt.text_emotion;
    const cellWrap = document.createElement("div");
    cellWrap.className = "suite-stt-cell";
    if (tEmo?.label) {
      const tConf = typeof tEmo.confidence === "number" ? `${(tEmo.confidence * 100).toFixed(0)}%` : "";
      const tName = EMO_SHORT_VN[tEmo.label] || tEmo.label;
      cellWrap.appendChild(createBadgeEl(`📝 ${tName} ${tConf}`, "verified"));
    }
    if (txt) {
      const snip = document.createElement("div");
      snip.className = "suite-stt-snippet";
      snip.textContent = txt.length > 42 ? `"${txt.slice(0, 42)}…"` : `"${txt}"`;
      snip.title = txt;
      cellWrap.appendChild(snip);
    } else if (!tEmo?.label) {
      cellWrap.textContent = "--";
    }
    tdTextStt.appendChild(cellWrap);
  }

  const verdictWrap = document.createElement("div");
  verdictWrap.className = "verdict-pills";
  let hasVerdict = false;
  let overallPass = true;
  if (entry.stressMatch !== null) {
    hasVerdict = true;
    verdictWrap.appendChild(
      createBadgeEl(entry.stressMatch ? "Stress ✓" : "Stress ✗", entry.stressMatch ? "calm" : "danger")
    );
    if (!entry.stressMatch) overallPass = false;
  }
  if (entry.emoMatch !== null) {
    hasVerdict = true;
    verdictWrap.appendChild(
      createBadgeEl(entry.emoMatch ? "Cảm xúc ✓" : "Cảm xúc ✗", entry.emoMatch ? "calm" : "danger")
    );
    if (!entry.emoMatch) overallPass = false;
  }
  if (!hasVerdict) {
    tdVerdict.appendChild(createBadgeEl("Đã chạy", "verified"));
  } else {
    tr.classList.add(overallPass ? "row-pass" : "row-fail");
    tdVerdict.appendChild(verdictWrap);
  }

  if (viewBtn) viewBtn.disabled = false;
}

async function previewSuiteSample(sample) {
  const base = getBaseUrl();
  setMessage(`Đang tải mẫu thử ${sample.name}...`);
  try {
    const res = await fetch(`${base}${sample.url}`, { headers: getAuthHeaders() });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const blob = await res.blob();
    const safeName = `${sample.id}.wav`;
    currentFile = new File([blob], safeName, { type: "audio/wav" });
    setAudioSource(currentFile);
    if (sample.is_baseline && !userInput.value.trim()) {
      userInput.value = "user_phuoc";
    }
    setMessage(
      sample.is_baseline
        ? `Đã nạp mẫu Baseline: ${sample.name}. Bấm "Đăng ký Baseline" để lưu hồ sơ giọng nền.`
        : `Đã nạp mẫu thử: ${sample.name}. Bạn có thể nghe lại hoặc bấm "Phân tích Audio".`
    );
    window.scrollTo({ top: 0, behavior: "smooth" });
  } catch (err) {
    setMessage(`Lỗi tải mẫu thử: ${err.message}`, true);
  }
}

async function runSingleSuiteSample(sample, renderImmediately = false) {
  suiteResultsMap.set(sample.id, { running: true });
  const existingRow = suiteTbody?.querySelector(`tr[data-sample-id="${CSS.escape(sample.id)}"]`);
  if (existingRow) updateSuiteRowResultCells(existingRow, sample);

  const formData = new FormData();
  const uid = userInput?.value.trim();
  if (uid) formData.append("user_id", uid);
  if (!uid && identifyCheckbox?.checked) formData.append("identify_speaker", "true");

  try {
    const base = getBaseUrl();
    const res = await fetch(`${base}/api/v1/analyze-sample/${encodeURIComponent(sample.id)}`, {
      method: "POST",
      headers: getAuthHeaders(),
      body: formData,
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || `HTTP ${res.status}`);
    }
    const { stressMatch, emoMatch, textEmoMatch } = evaluateSampleMatch(sample, data);
    suiteResultsMap.set(sample.id, { data, stressMatch, emoMatch, textEmoMatch, error: null, running: false });
    if (existingRow) updateSuiteRowResultCells(existingRow, sample);
    if (renderImmediately) {
      renderResult(data);
    }
    return { ok: true, stressMatch, emoMatch, textEmoMatch, data };
  } catch (err) {
    suiteResultsMap.set(sample.id, { error: err.message, running: false });
    if (existingRow) updateSuiteRowResultCells(existingRow, sample);
    return { ok: false, error: err.message };
  }
}

function renderSuiteTable() {
  if (!suiteTbody) return;
  suiteTbody.replaceChildren();

  if (suiteFilteredSamples.length === 0) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 9;
    td.style.textAlign = "center";
    td.style.padding = "24px";
    td.style.color = "#64748b";
    td.textContent = "Không có mẫu thử nào phù hợp với bộ lọc hiện tại.";
    tr.appendChild(td);
    suiteTbody.appendChild(tr);
    updateSuiteSelectionUI();
    return;
  }

  const fragment = document.createDocumentFragment();
  for (const sample of suiteFilteredSamples) {
    const tr = document.createElement("tr");
    tr.setAttribute("data-sample-id", sample.id);

    // 1. Checkbox
    const tdCheck = document.createElement("td");
    tdCheck.className = "col-check";
    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.className = "suite-row-checkbox";
    cb.checked = suiteSelectedIds.has(sample.id);
    cb.setAttribute("aria-label", `Chọn mẫu ${sample.name}`);
    cb.addEventListener("change", () => {
      if (cb.checked) {
        suiteSelectedIds.add(sample.id);
      } else {
        suiteSelectedIds.delete(sample.id);
      }
      updateSuiteSelectionUI();
    });
    tdCheck.appendChild(cb);

    // 2. Name + metadata pills
    const tdName = document.createElement("td");
    const nameDiv = document.createElement("div");
    nameDiv.className = "suite-sample-name";
    nameDiv.textContent = sample.name;
    const metaDiv = document.createElement("div");
    metaDiv.className = "suite-sample-meta";
    const catPill = document.createElement("span");
    catPill.className = `suite-cat-pill ${sample.language || ""}`;
    catPill.textContent = sample.category_label || sample.category;
    metaDiv.appendChild(catPill);
    if (sample.speaker_id) {
      const spkSpan = document.createElement("span");
      spkSpan.textContent = sample.speaker_id;
      metaDiv.appendChild(spkSpan);
    }
    if (sample.is_baseline) {
      const basePill = document.createElement("span");
      basePill.className = "suite-cat-pill vi";
      basePill.textContent = "BASELINE";
      metaDiv.appendChild(basePill);
    }
    tdName.append(nameDiv, metaDiv);

    // 3. Ground Truth labels
    const tdGt = document.createElement("td");
    const gtWrap = document.createElement("div");
    gtWrap.className = "suite-gt-badges";
    if (sample.expected_stress) {
      const stressLabel = sample.expected_stress === "stress" ? "STRESS" : "NORMAL";
      gtWrap.appendChild(
        createBadgeEl(stressLabel, sample.expected_stress === "stress" ? "danger" : "calm")
      );
    }
    if (sample.expected_emotion) {
      const emoLabel = EMO_SHORT_VN[sample.expected_emotion] || sample.expected_emotion;
      gtWrap.appendChild(createBadgeEl(emoLabel, "neutral"));
    }
    tdGt.appendChild(gtWrap);

    // 4. Duration
    const tdDur = document.createElement("td");
    tdDur.textContent = typeof sample.duration === "number" ? `${sample.duration.toFixed(1)}s` : "--";

    // 5-8. Result cells
    const tdStress = document.createElement("td");
    tdStress.className = "cell-stress";
    const tdEmotion = document.createElement("td");
    tdEmotion.className = "cell-emotion";
    const tdTextStt = document.createElement("td");
    tdTextStt.className = "cell-text-stt";
    const tdVerdict = document.createElement("td");
    tdVerdict.className = "cell-verdict";

    // 9. Row actions
    const tdActions = document.createElement("td");
    const actWrap = document.createElement("div");
    actWrap.className = "suite-row-actions";

    const btnPlay = document.createElement("button");
    btnPlay.type = "button";
    btnPlay.className = "suite-action-btn";
    btnPlay.textContent = "🎧 Nghe";
    btnPlay.title = "Nạp vào trình phát âm thanh phía trên";
    btnPlay.addEventListener("click", () => previewSuiteSample(sample));

    const btnRunOne = document.createElement("button");
    btnRunOne.type = "button";
    btnRunOne.className = "suite-action-btn";
    btnRunOne.textContent = "▶ Test";
    btnRunOne.title = "Chạy phân tích nhanh mẫu này";
    btnRunOne.addEventListener("click", async () => {
      if (suiteIsRunning) return;
      btnRunOne.disabled = true;
      await runSingleSuiteSample(sample, true);
      btnRunOne.disabled = false;
    });

    const btnView = document.createElement("button");
    btnView.type = "button";
    btnView.className = "suite-action-btn btn-view-result";
    btnView.textContent = "🔍 Xem";
    btnView.title = "Xem chi tiết Gauge, Cảm xúc, Lời nói, XAI & Âm học";
    btnView.disabled = true;
    btnView.addEventListener("click", () => {
      const entry = suiteResultsMap.get(sample.id);
      if (entry?.data) {
        renderResult(entry.data);
        window.scrollTo({ top: 0, behavior: "smooth" });
      }
    });

    actWrap.append(btnPlay, btnRunOne, btnView);
    tdActions.appendChild(actWrap);

    tr.append(tdCheck, tdName, tdGt, tdDur, tdStress, tdEmotion, tdTextStt, tdVerdict, tdActions);
    updateSuiteRowResultCells(tr, sample);
    fragment.appendChild(tr);
  }

  suiteTbody.appendChild(fragment);
  updateSuiteSelectionUI();
}

function rebuildSuiteCategoryOptions() {
  if (!suiteCategorySelect) return;
  const prevCat = suiteCategorySelect.value;
  suiteCategorySelect.replaceChildren();

  const matchingSamples =
    suiteActiveLang === "all"
      ? suiteAllSamples
      : suiteAllSamples.filter((s) => (s.language || "").toLowerCase() === suiteActiveLang);

  const optAll = document.createElement("option");
  optAll.value = "all";
  if (suiteActiveLang === "vi") {
    optAll.textContent = `Tất cả nguồn Tiếng Việt (${matchingSamples.length})`;
  } else if (suiteActiveLang === "en") {
    optAll.textContent = `Tất cả nguồn Tiếng Anh (${matchingSamples.length})`;
  } else {
    optAll.textContent = `Tất cả nguồn dữ liệu (${matchingSamples.length})`;
  }
  suiteCategorySelect.appendChild(optAll);

  const visibleCats = suiteAllCategories.filter((c) => {
    if (suiteActiveLang === "all") return true;
    return (c.language || "").toLowerCase() === suiteActiveLang;
  });

  for (const c of visibleCats) {
    const opt = document.createElement("option");
    opt.value = c.id;
    opt.textContent = `${c.label} (${c.count})`;
    suiteCategorySelect.appendChild(opt);
  }

  if ([...suiteCategorySelect.options].some((o) => o.value === prevCat)) {
    suiteCategorySelect.value = prevCat;
  } else {
    suiteCategorySelect.value = "all";
  }
}

function applySuiteFilters() {
  const cat = suiteCategorySelect?.value || "all";
  const lbl = (suiteLabelSelect?.value || "all").toLowerCase();
  const q = (suiteSearchInput?.value || "").trim().toLowerCase();

  suiteFilteredSamples = suiteAllSamples.filter((s) => {
    if (suiteActiveLang !== "all" && (s.language || "").toLowerCase() !== suiteActiveLang) {
      return false;
    }
    if (cat !== "all" && s.category !== cat) return false;
    if (lbl !== "all") {
      if (lbl === "normal" || lbl === "stress") {
        if (s.expected_stress !== lbl) return false;
      } else if (["neu", "ang", "hap", "sad"].includes(lbl)) {
        if (s.expected_emotion !== lbl) return false;
      }
    }
    if (q) {
      const hay = `${s.id} ${s.name} ${s.speaker_id || ""} ${s.sub_label || ""} ${s.category_label || ""}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  const langTag =
    suiteActiveLang === "vi"
      ? " [Chỉ Tiếng Việt]"
      : suiteActiveLang === "en"
        ? " [Chỉ Tiếng Anh]"
        : "";
  setSuiteStatus(
    `Đang hiển thị ${suiteFilteredSamples.length} / ${suiteAllSamples.length} mẫu thử${langTag}. Tích chọn các mẫu muốn test rồi nhấn "Chạy Test".`
  );
  renderSuiteTable();
}

async function loadAllSuiteSamples() {
  if (!suiteTbody) return;
  setSuiteStatus("Đang tải danh sách tất cả mẫu thử từ API...");
  if (suiteTotalBadge) suiteTotalBadge.textContent = "Đang tải...";

  try {
    const base = getBaseUrl();
    const res = await fetch(`${base}/api/v1/samples`, { headers: getAuthHeaders() });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || `HTTP ${res.status}`);
    }

    suiteAllSamples = Array.isArray(data.samples) ? data.samples : [];
    suiteAllCategories = Array.isArray(data.categories) ? data.categories : [];

    // Compute VI / EN counts
    const viCount = suiteAllSamples.filter((s) => (s.language || "").toLowerCase() === "vi").length;
    const enCount = suiteAllSamples.filter((s) => (s.language || "").toLowerCase() === "en").length;
    if (langCountAll) langCountAll.textContent = String(suiteAllSamples.length);
    if (langCountVi) langCountVi.textContent = String(viCount);
    if (langCountEn) langCountEn.textContent = String(enCount);

    if (suiteTotalBadge) {
      suiteTotalBadge.textContent = `${suiteAllSamples.length} mẫu thử`;
      suiteTotalBadge.className = "badge verified";
    }

    rebuildSuiteCategoryOptions();
    applySuiteFilters();
  } catch (err) {
    if (suiteTotalBadge) {
      suiteTotalBadge.textContent = "Lỗi tải mẫu";
      suiteTotalBadge.className = "badge danger";
    }
    setSuiteStatus(`Không thể tải danh sách mẫu thử: ${err.message}`, true);
  }
}

// Language switcher tabs (All / VI only / EN only)
suiteLangButtons.forEach((btn) => {
  btn.addEventListener("click", () => {
    const nextLang = btn.getAttribute("data-lang") || "all";
    if (nextLang === suiteActiveLang) return;
    suiteActiveLang = nextLang;
    suiteLangButtons.forEach((b) => {
      const active = b === btn;
      b.classList.toggle("active", active);
      b.setAttribute("aria-selected", active ? "true" : "false");
    });
    // Clear selection when switching dataset language so user tests one dataset cleanly at a time
    suiteSelectedIds.clear();
    rebuildSuiteCategoryOptions();
    applySuiteFilters();
  });
});

// Selection & Filter events
suiteCategorySelect?.addEventListener("change", applySuiteFilters);
suiteLabelSelect?.addEventListener("change", applySuiteFilters);
suiteSearchInput?.addEventListener("input", applySuiteFilters);
suiteReloadBtn?.addEventListener("click", loadAllSuiteSamples);

suiteSelectAllCheckbox?.addEventListener("change", () => {
  const checked = suiteSelectAllCheckbox.checked;
  for (const s of suiteFilteredSamples) {
    if (checked) {
      suiteSelectedIds.add(s.id);
    } else {
      suiteSelectedIds.delete(s.id);
    }
  }
  renderSuiteTable();
});

suiteSelect10Btn?.addEventListener("click", () => {
  let added = 0;
  for (const s of suiteFilteredSamples) {
    if (s.is_baseline) continue;
    if (!suiteSelectedIds.has(s.id)) {
      suiteSelectedIds.add(s.id);
      added += 1;
      if (added >= 10) break;
    }
  }
  renderSuiteTable();
});

suiteClearSelectionBtn?.addEventListener("click", () => {
  suiteSelectedIds.clear();
  renderSuiteTable();
});

suiteStopBtn?.addEventListener("click", () => {
  suiteStopRequested = true;
  suiteStopBtn.disabled = true;
  if (suiteProgressText) {
    suiteProgressText.textContent = "Đang dừng sau mẫu hiện tại...";
  }
});

suiteRunBtn?.addEventListener("click", async () => {
  if (suiteIsRunning || suiteSelectedIds.size === 0) return;

  const queue = suiteAllSamples.filter((s) => suiteSelectedIds.has(s.id));
  if (queue.length === 0) return;

  if (suiteScopeBadge) {
    const langs = new Set(queue.map((s) => (s.language || "").toLowerCase()).filter(Boolean));
    if (langs.size === 1 && langs.has("vi")) {
      suiteScopeBadge.textContent = "🇻🇳 Chỉ Tiếng Việt (VI)";
    } else if (langs.size === 1 && langs.has("en")) {
      suiteScopeBadge.textContent = "🇬🇧 Chỉ Tiếng Anh (EN)";
    } else {
      suiteScopeBadge.textContent = "🌐 Song ngữ (VI + EN)";
    }
    suiteScopeBadge.classList.remove("hidden");
  }

  suiteIsRunning = true;
  suiteStopRequested = false;
  updateSuiteSelectionUI();
  suiteStopBtn?.classList.remove("hidden");
  if (suiteStopBtn) suiteStopBtn.disabled = false;
  suiteSummary?.classList.remove("hidden");

  let done = 0;
  let stressCorrect = 0;
  let stressTotal = 0;
  let emoCorrect = 0;
  let emoTotal = 0;
  let textEmoCorrect = 0;
  let textEmoTotal = 0;
  let errors = 0;

  const updateSummaryStats = () => {
    const pct = queue.length > 0 ? Math.round((done / queue.length) * 100) : 0;
    if (suiteProgressBar) suiteProgressBar.style.width = `${pct}%`;
    if (suiteStatDone) suiteStatDone.textContent = `${done} / ${queue.length}`;
    if (suiteStatStress) {
      suiteStatStress.textContent =
        stressTotal > 0 ? `${stressCorrect}/${stressTotal} (${((stressCorrect / stressTotal) * 100).toFixed(1)}%)` : "--";
    }
    if (suiteStatEmotion) {
      suiteStatEmotion.textContent =
        emoTotal > 0 ? `${emoCorrect}/${emoTotal} (${((emoCorrect / emoTotal) * 100).toFixed(1)}%)` : "--";
    }
    if (suiteStatTextEmotion) {
      suiteStatTextEmotion.textContent =
        textEmoTotal > 0
          ? `${textEmoCorrect}/${textEmoTotal} (${((textEmoCorrect / textEmoTotal) * 100).toFixed(1)}%)`
          : "--";
    }
    if (suiteStatErrors) suiteStatErrors.textContent = String(errors);
  };

  updateSummaryStats();

  for (const sample of queue) {
    if (suiteStopRequested) break;
    if (suiteProgressText) {
      suiteProgressText.textContent = `Đang kiểm thử ${done + 1} / ${queue.length}: ${sample.name}...`;
    }
    const outcome = await runSingleSuiteSample(sample, true);
    done += 1;
    if (!outcome.ok) {
      errors += 1;
    } else {
      if (outcome.stressMatch !== null) {
        stressTotal += 1;
        if (outcome.stressMatch) stressCorrect += 1;
      }
      if (outcome.emoMatch !== null) {
        emoTotal += 1;
        if (outcome.emoMatch) emoCorrect += 1;
      }
      if (outcome.textEmoMatch !== null) {
        textEmoTotal += 1;
        if (outcome.textEmoMatch) textEmoCorrect += 1;
      }
    }
    updateSummaryStats();
  }

  suiteIsRunning = false;
  suiteStopBtn?.classList.add("hidden");
  updateSuiteSelectionUI();
  if (suiteProgressText) {
    suiteProgressText.textContent = suiteStopRequested
      ? `Đã dừng kiểm thử (${done}/${queue.length} mẫu hoàn tất).`
      : `Hoàn tất kiểm thử ${done}/${queue.length} mẫu! Bấm "🔍 Xem" trên từng dòng để xem chi tiết.`;
  }
});

apiInput.addEventListener("change", () => {
  checkHealth();
  loadAllSuiteSamples();
});
apiKeyInput?.addEventListener("change", () => {
  checkHealth();
  loadAllSuiteSamples();
});

// Initial boot
checkHealth();
loadAllSuiteSamples();
