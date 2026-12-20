const state = {
  mode: "image",
  view: "boxes",
  file: null,
  payload: null,
  frameIndex: 0,
};

const els = {
  status: document.getElementById("model-status"),
  dropzone: document.getElementById("dropzone"),
  fileInput: document.getElementById("file-input"),
  dropTitle: document.getElementById("drop-title"),
  dropHint: document.getElementById("drop-hint"),
  fileName: document.getElementById("file-name"),
  conf: document.getElementById("conf"),
  confLabel: document.getElementById("conf-label"),
  maxFrames: document.getElementById("max-frames"),
  framesLabel: document.getElementById("frames-label"),
  runBtn: document.getElementById("run-btn"),
  setupHint: document.getElementById("setup-hint"),
  empty: document.getElementById("empty-state"),
  resultBody: document.getElementById("result-body"),
  loader: document.getElementById("loader"),
  loaderText: document.getElementById("loader-text"),
  stats: document.getElementById("stats"),
  preview: document.getElementById("preview-image"),
  detList: document.getElementById("det-list"),
  frameNav: document.getElementById("frame-nav"),
  frameCaption: document.getElementById("frame-caption"),
};

function imageAccept() {
  return "image/jpeg,image/png,image/webp,image/bmp,.jpg,.jpeg,.png,.webp,.bmp";
}
function videoAccept() {
  return "video/mp4,video/avi,video/quicktime,video/webm,.mp4,.avi,.mov,.mkv,.webm,.m4v";
}

function setMode(mode) {
  state.mode = mode;
  document.querySelectorAll(".controls .seg").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.mode === mode);
  });
  document.querySelectorAll(".video-only").forEach((node) => {
    node.classList.toggle("hidden", mode !== "video");
  });
  els.fileInput.accept = mode === "video" ? videoAccept() : imageAccept();
  els.dropTitle.textContent = mode === "video" ? "Drop a video here" : "Drop an image here";
  els.dropHint.textContent =
    mode === "video"
      ? "MP4, AVI, MOV, MKV, WEBM · OpenCV extracts frames"
      : "JPG, PNG, BMP, WEBP · or click to browse";
  resetFile();
}

function resetFile() {
  state.file = null;
  els.fileInput.value = "";
  els.fileName.textContent = "";
  els.runBtn.disabled = !window.__modelReady;
}

async function health() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    window.__modelReady = Boolean(data.model_loaded);
    els.status.textContent = data.model_loaded ? "Model ready" : "Model missing";
    els.status.className = `pill ${data.model_loaded ? "ok" : "bad"}`;
    els.setupHint.textContent = data.model_loaded
      ? ""
      : "Copy your trained weights to web_application/models/best.pt, then restart the app.";
    els.runBtn.disabled = !data.model_loaded || !state.file;
  } catch {
    els.status.textContent = "Backend offline";
    els.status.className = "pill bad";
  }
}

function currentItem() {
  if (!state.payload) return null;
  if (state.payload.media_type === "video") {
    return state.payload.frames[state.frameIndex];
  }
  return state.payload;
}

function render() {
  const item = currentItem();
  if (!item) return;
  const summary = state.payload.summary;
  els.stats.innerHTML = `
    <div class="stat"><b>${summary.total}</b><span>Detections</span></div>
    <div class="stat wear"><b>${summary.wear}</b><span>Helmet on</span></div>
    <div class="stat not_wear"><b>${summary.not_wear}</b><span>No helmet</span></div>
  `;
  els.preview.src = state.view === "cam" ? item.gradcam_image : item.annotated_image;
  els.detList.innerHTML = (item.detections || [])
    .map((det) => {
      const pct = Math.round(det.confidence * 100);
      const [x1, y1, x2, y2] = det.bbox.map((n) => Math.round(n));
      return `<li>
        <span class="tag ${det.label}">${det.label}</span>
        <div>
          <div class="bar"><i style="width:${pct}%"></i></div>
        </div>
        <span class="bbox">${pct}% · [${x1},${y1}]–[${x2},${y2}]</span>
      </li>`;
    })
    .join("") || `<li><span class="bbox">No objects above the confidence threshold.</span></li>`;

  const isVideo = state.payload.media_type === "video";
  els.frameNav.classList.toggle("hidden", !isVideo);
  if (isVideo) {
    const frame = state.payload.frames[state.frameIndex];
    els.frameCaption.textContent = `Frame ${state.frameIndex + 1}/${state.payload.frames.length} · ${frame.timestamp_sec}s`;
  }
}

function showLoading(on, text) {
  els.loader.classList.toggle("hidden", !on);
  els.empty.classList.toggle("hidden", on || Boolean(state.payload));
  els.resultBody.classList.toggle("hidden", on || !state.payload);
  if (text) els.loaderText.textContent = text;
}

async function run() {
  if (!state.file) return;
  showLoading(true, state.mode === "video" ? "Extracting frames and running detection…" : "Running inference…");
  const body = new FormData();
  body.append("file", state.file);
  body.append("conf", els.conf.value);
  if (state.mode === "video") body.append("max_frames", els.maxFrames.value);
  try {
    const res = await fetch(state.mode === "video" ? "/api/predict/video" : "/api/predict/image", {
      method: "POST",
      body,
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Prediction failed");
    state.payload = data;
    state.frameIndex = 0;
    showLoading(false);
    els.empty.classList.add("hidden");
    els.resultBody.classList.remove("hidden");
    render();
  } catch (err) {
    showLoading(false);
    els.setupHint.textContent = err.message;
  }
}

document.querySelectorAll(".controls .seg").forEach((btn) => {
  btn.addEventListener("click", () => setMode(btn.dataset.mode));
});
document.querySelectorAll("#view-toggle .seg").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.view = btn.dataset.view;
    document.querySelectorAll("#view-toggle .seg").forEach((b) => b.classList.toggle("active", b === btn));
    render();
  });
});
els.conf.addEventListener("input", () => {
  els.confLabel.textContent = Number(els.conf.value).toFixed(2);
});
els.maxFrames.addEventListener("input", () => {
  els.framesLabel.textContent = els.maxFrames.value;
});
els.dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  els.dropzone.classList.add("drag");
});
els.dropzone.addEventListener("dragleave", () => els.dropzone.classList.remove("drag"));
els.dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  els.dropzone.classList.remove("drag");
  if (e.dataTransfer.files[0]) takeFile(e.dataTransfer.files[0]);
});
els.fileInput.addEventListener("change", () => {
  if (els.fileInput.files[0]) takeFile(els.fileInput.files[0]);
});
function takeFile(file) {
  state.file = file;
  els.fileName.textContent = file.name;
  els.runBtn.disabled = !window.__modelReady;
}
els.runBtn.addEventListener("click", run);
document.getElementById("prev-frame").addEventListener("click", () => {
  if (!state.payload?.frames) return;
  state.frameIndex = (state.frameIndex - 1 + state.payload.frames.length) % state.payload.frames.length;
  render();
});
document.getElementById("next-frame").addEventListener("click", () => {
  if (!state.payload?.frames) return;
  state.frameIndex = (state.frameIndex + 1) % state.payload.frames.length;
  render();
});

setMode("image");
health();
