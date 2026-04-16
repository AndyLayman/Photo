import {
  PoseLandmarker,
  FilesetResolver,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

// ---------- DOM ----------
const video = document.getElementById("video");
const overlay = document.getElementById("overlay");
const ctx = overlay.getContext("2d");
const fileInput = document.getElementById("videoFile");
const webcamBtn = document.getElementById("webcamBtn");
const playPauseBtn = document.getElementById("playPauseBtn");
const resetBtn = document.getElementById("resetPathBtn");
const recordBtn = document.getElementById("recordBtn");
const handedness = document.getElementById("handedness");
const trackBatCb = document.getElementById("trackBat");
const statusEl = document.getElementById("status");
const cuesEl = document.getElementById("cues");
const reviewSection = document.getElementById("review");
const reviewVideo = document.getElementById("reviewVideo");
const downloadLink = document.getElementById("downloadLink");
const closeReviewBtn = document.getElementById("closeReviewBtn");

const m = {
  head: document.getElementById("m-head"),
  shoulder: document.getElementById("m-shoulder"),
  hip: document.getElementById("m-hip"),
  xfactor: document.getElementById("m-xfactor"),
  plane: document.getElementById("m-plane"),
  speed: document.getElementById("m-speed"),
  stride: document.getElementById("m-stride"),
  bat: document.getElementById("m-bat"),
};

// ---------- Pose landmarker ----------
let landmarker;
let running = false;
let lastVideoTime = -1;
let stream = null;

// BlazePose landmark indices
const LM = {
  NOSE: 0,
  L_SHOULDER: 11, R_SHOULDER: 12,
  L_ELBOW: 13,    R_ELBOW: 14,
  L_WRIST: 15,    R_WRIST: 16,
  L_HIP: 23,      R_HIP: 24,
  L_KNEE: 25,     R_KNEE: 26,
  L_ANKLE: 27,    R_ANKLE: 28,
};

function loadScript(src) {
  return new Promise((resolve, reject) => {
    const s = document.createElement("script");
    s.src = src;
    s.onload = resolve;
    s.onerror = () => reject(new Error(`Failed to load ${src}`));
    document.head.appendChild(s);
  });
}

async function loadBatDetector() {
  if (batDetector || batLoading) return;
  batLoading = true;
  setStatus("Loading bat detector (first time ~5MB)…");
  try {
    if (!window.tf) await loadScript("https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.20.0/dist/tf.min.js");
    if (!window.cocoSsd) await loadScript("https://cdn.jsdelivr.net/npm/@tensorflow-models/coco-ssd@2.2.3/dist/coco-ssd.min.js");
    batDetector = await window.cocoSsd.load({ base: "lite_mobilenet_v2" });
    setStatus("Bat detector ready.");
  } catch (e) {
    setStatus(`Bat detector failed: ${e.message}`);
    trackBatCb.checked = false;
  } finally {
    batLoading = false;
  }
}

trackBatCb.addEventListener("change", () => {
  if (trackBatCb.checked) loadBatDetector();
  else { latestBat = null; batTrail = []; m.bat.textContent = "—"; }
});

async function detectBat() {
  if (!batDetector || !trackBatCb.checked) return;
  if (batDetectBusy) return;
  if (video.readyState < 2) return;
  const now = performance.now();
  if (now - lastBatDetectTime < 80) return; // throttle ~12 fps
  lastBatDetectTime = now;
  batDetectBusy = true;
  try {
    const preds = await batDetector.detect(video, 10, 0.25);
    const bat = preds.find((p) => p.class === "baseball bat");
    if (bat) {
      const [x, y, w, h] = bat.bbox;
      // Tip = whichever end of the bat's long axis is farther from the hands.
      const handMid = midHandPx();
      const longHorizontal = w >= h;
      const ends = longHorizontal
        ? [{ x, y: y + h / 2 }, { x: x + w, y: y + h / 2 }]
        : [{ x: x + w / 2, y }, { x: x + w / 2, y: y + h }];
      const tip = handMid
        ? ends.reduce((far, e) =>
            dist(e, handMid) > dist(far, handMid) ? e : far, ends[0])
        : ends[0];
      latestBat = { box: [x, y, w, h], tip, score: bat.score };
      batTrail.push({ x: tip.x, y: tip.y, t: now });
      if (batTrail.length > 240) batTrail.shift();
      m.bat.textContent = `yes (${(bat.score * 100).toFixed(0)}%)`;
    } else {
      m.bat.textContent = "searching…";
    }
  } catch (e) {
    // keep quiet; transient errors possible during seek
  } finally {
    batDetectBusy = false;
  }
}

function midHandPx() {
  if (!latestLandmarks) return null;
  const lw = latestLandmarks[LM.L_WRIST], rw = latestLandmarks[LM.R_WRIST];
  if (!lw || !rw) return null;
  return { x: ((lw.x + rw.x) / 2) * overlay.width, y: ((lw.y + rw.y) / 2) * overlay.height };
}

function dist(a, b) { return Math.hypot(a.x - b.x, a.y - b.y); }

async function initLandmarker() {
  setStatus("Loading pose model…");
  const filesetResolver = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
  );
  landmarker = await PoseLandmarker.createFromOptions(filesetResolver, {
    baseOptions: {
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
      delegate: "GPU",
    },
    runningMode: "VIDEO",
    numPoses: 1,
    minPoseDetectionConfidence: 0.5,
    minPosePresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
    outputSegmentationMasks: false,
  });
  setStatus("Model ready. Load a video or start webcam.");
}

// ---------- State ----------
const history = []; // per-frame { t, mid, handSpeed, shoulderAng, hipAng, xfactor, headY }
let peakSpeed = 0;
let handTrail = []; // for swing path viz
let latestLandmarks = null;

// Bat tracking state
let batDetector = null;
let batLoading = false;
let latestBat = null;       // { box: [x,y,w,h], tip: {x,y}, score }
let batTrail = [];          // recent tip positions (px)
let batDetectBusy = false;
let lastBatDetectTime = 0;

// Recording state
const recordCanvas = document.createElement("canvas");
const recordCtx = recordCanvas.getContext("2d");
let recorder = null;
let recordedChunks = [];
let currentRecordingUrl = null;
let recordRafId = null;

function resetSession() {
  history.length = 0;
  handTrail = [];
  batTrail = [];
  latestBat = null;
  peakSpeed = 0;
  latestLandmarks = null;
  Object.values(m).forEach((el) => (el.textContent = "—"));
  renderCues([{ level: "muted", text: "Awaiting swing data…" }]);
}

// ---------- Input handlers ----------
fileInput.addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  await stopWebcam();
  resetSession();
  video.srcObject = null;
  video.src = URL.createObjectURL(file);
  video.loop = false;
  video.controls = false;
  await video.play().catch(() => {});
  playPauseBtn.disabled = false;
  resetBtn.disabled = false;
  recordBtn.disabled = false;
  playPauseBtn.textContent = video.paused ? "Play" : "Pause";
  startLoop();
});

webcamBtn.addEventListener("click", async () => {
  if (stream) {
    await stopWebcam();
    setStatus("Webcam stopped.");
    return;
  }
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 1280, height: 720 },
      audio: false,
    });
    video.srcObject = stream;
    video.src = "";
    await video.play();
    resetSession();
    playPauseBtn.disabled = true; // webcam is always live
    resetBtn.disabled = false;
    recordBtn.disabled = false;
    webcamBtn.textContent = "Stop Webcam";
    startLoop();
  } catch (err) {
    setStatus(`Webcam error: ${err.message}`);
  }
});

playPauseBtn.addEventListener("click", () => {
  if (video.paused) { video.play(); playPauseBtn.textContent = "Pause"; }
  else { video.pause(); playPauseBtn.textContent = "Play"; }
});

resetBtn.addEventListener("click", resetSession);

recordBtn.addEventListener("click", () => {
  if (recorder && recorder.state === "recording") stopRecording();
  else startRecording();
});

closeReviewBtn.addEventListener("click", () => {
  reviewSection.classList.add("hidden");
  reviewVideo.pause();
  reviewVideo.removeAttribute("src");
  reviewVideo.load();
  if (currentRecordingUrl) {
    URL.revokeObjectURL(currentRecordingUrl);
    currentRecordingUrl = null;
  }
});

function startRecording() {
  const w = video.videoWidth, h = video.videoHeight;
  if (!w || !h) { setStatus("Video not ready yet."); return; }
  recordCanvas.width = w;
  recordCanvas.height = h;
  recordedChunks = [];

  // Prime a first frame so the stream is non-empty immediately.
  drawRecordFrame();

  let stream;
  try {
    stream = recordCanvas.captureStream(30);
  } catch (e) {
    setStatus(`captureStream failed: ${e.message}`);
    return;
  }

  const mime = pickMime();
  if (!mime) { setStatus("MediaRecorder not supported in this browser."); return; }

  try {
    recorder = new MediaRecorder(stream, { mimeType: mime });
  } catch (e) {
    setStatus(`MediaRecorder init failed: ${e.message}`);
    return;
  }

  recorder.ondataavailable = (e) => {
    if (e.data && e.data.size > 0) recordedChunks.push(e.data);
  };
  recorder.onerror = (e) => setStatus(`Recorder error: ${e.error?.message || e}`);
  recorder.onstop = () => {
    if (recordedChunks.length === 0) {
      setStatus("Recording produced no data — try again (make sure the video is playing).");
      return;
    }
    const blob = new Blob(recordedChunks, { type: recorder.mimeType || "video/webm" });
    if (currentRecordingUrl) URL.revokeObjectURL(currentRecordingUrl);
    currentRecordingUrl = URL.createObjectURL(blob);
    reviewVideo.src = currentRecordingUrl;
    downloadLink.href = currentRecordingUrl;
    downloadLink.download = `swing-${new Date().toISOString().replace(/[:.]/g, "-")}.webm`;
    reviewSection.classList.remove("hidden");
    reviewSection.scrollIntoView({ behavior: "smooth", block: "start" });
    setStatus(`Recording saved (${(blob.size / 1024).toFixed(0)} KB).`);
  };

  // Request a chunk every 500ms so data accumulates even on short clips.
  recorder.start(500);
  recordBtn.textContent = "■ Stop";
  recordBtn.classList.add("recording");
  setStatus("Recording…");

  // Independent draw loop so frames land in the stream even if pose detection lags.
  const drawLoop = () => {
    if (!recorder || recorder.state !== "recording") return;
    drawRecordFrame();
    recordRafId = requestAnimationFrame(drawLoop);
  };
  recordRafId = requestAnimationFrame(drawLoop);
}

function stopRecording() {
  if (!recorder) return;
  if (recordRafId) { cancelAnimationFrame(recordRafId); recordRafId = null; }
  try { recorder.requestData(); } catch {}
  recorder.stop();
  recordBtn.textContent = "● Record";
  recordBtn.classList.remove("recording");
}

function drawRecordFrame() {
  const w = recordCanvas.width, h = recordCanvas.height;
  if (!w || !h) return;
  if (video.readyState >= 2) {
    recordCtx.drawImage(video, 0, 0, w, h);
  } else {
    recordCtx.fillStyle = "#000";
    recordCtx.fillRect(0, 0, w, h);
  }
  if (overlay.width && overlay.height) {
    recordCtx.drawImage(overlay, 0, 0, w, h);
  }
}

function pickMime() {
  const candidates = [
    "video/webm;codecs=vp9",
    "video/webm;codecs=vp8",
    "video/webm",
    "video/mp4",
  ];
  for (const m of candidates) {
    if (window.MediaRecorder && MediaRecorder.isTypeSupported(m)) return m;
  }
  return null;
}


async function stopWebcam() {
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
    stream = null;
    webcamBtn.textContent = "Use Webcam";
  }
}

// ---------- Main loop ----------
function startLoop() {
  if (running) return;
  running = true;
  requestAnimationFrame(loop);
}

async function loop() {
  if (!landmarker) { requestAnimationFrame(loop); return; }
  if (video.readyState < 2) { requestAnimationFrame(loop); return; }

  syncCanvasSize();

  const t = performance.now();
  if (video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    const result = landmarker.detectForVideo(video, t);
    handleResult(result, t);
  }
  requestAnimationFrame(loop);
}

function syncCanvasSize() {
  const w = video.videoWidth || video.clientWidth;
  const h = video.videoHeight || video.clientHeight;
  if (overlay.width !== w || overlay.height !== h) {
    overlay.width = w;
    overlay.height = h;
  }
}

// ---------- Frame analysis ----------
function handleResult(result, t) {
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  if (!result.landmarks?.length) return;
  const lms = result.landmarks[0];
  latestLandmarks = lms;

  drawSkeleton(lms);
  drawHead(lms);
  drawBat();
  detectBat();

  const leadWristIdx = handedness.checked ? LM.R_WRIST : LM.L_WRIST;
  const back = handedness.checked ? LM.L_WRIST : LM.R_WRIST;
  const leadHand = lms[leadWristIdx];
  const backHand = lms[back];
  const midHand = {
    x: (leadHand.x + backHand.x) / 2,
    y: (leadHand.y + backHand.y) / 2,
  };

  const trailPx = {
    x: midHand.x * overlay.width,
    y: midHand.y * overlay.height,
    t,
  };
  handTrail.push(trailPx);
  if (handTrail.length > 240) handTrail.shift();
  drawHandTrail();

  // --- Metrics per frame ---
  const shoulderAng = angleDeg(lms[LM.L_SHOULDER], lms[LM.R_SHOULDER]);
  const hipAng = angleDeg(lms[LM.L_HIP], lms[LM.R_HIP]);
  const xfactor = Math.abs(normalizeAngle(shoulderAng - hipAng));
  const headY = lms[LM.NOSE].y;

  let handSpeed = 0;
  if (history.length > 0) {
    const prev = history[history.length - 1];
    const dt = (t - prev.t) / 1000;
    if (dt > 0) {
      const dx = (midHand.x - prev.mid.x) * overlay.width;
      const dy = (midHand.y - prev.mid.y) * overlay.height;
      handSpeed = Math.hypot(dx, dy) / dt; // px/sec
    }
  }
  if (handSpeed > peakSpeed) peakSpeed = handSpeed;

  history.push({ t, mid: midHand, shoulderAng, hipAng, xfactor, headY, handSpeed });
  if (history.length > 600) history.shift();

  updateMetrics();
  updateCues();
}

// ---------- Drawing ----------
const SKELETON = [
  [LM.L_SHOULDER, LM.R_SHOULDER],
  [LM.L_SHOULDER, LM.L_ELBOW], [LM.L_ELBOW, LM.L_WRIST],
  [LM.R_SHOULDER, LM.R_ELBOW], [LM.R_ELBOW, LM.R_WRIST],
  [LM.L_SHOULDER, LM.L_HIP], [LM.R_SHOULDER, LM.R_HIP],
  [LM.L_HIP, LM.R_HIP],
  [LM.L_HIP, LM.L_KNEE], [LM.L_KNEE, LM.L_ANKLE],
  [LM.R_HIP, LM.R_KNEE], [LM.R_KNEE, LM.R_ANKLE],
];

function drawSkeleton(lms) {
  const W = overlay.width, H = overlay.height;
  ctx.lineWidth = 3;
  ctx.strokeStyle = "rgba(247, 129, 102, 0.9)";
  for (const [a, b] of SKELETON) {
    const p1 = lms[a], p2 = lms[b];
    if (!p1 || !p2) continue;
    ctx.beginPath();
    ctx.moveTo(p1.x * W, p1.y * H);
    ctx.lineTo(p2.x * W, p2.y * H);
    ctx.stroke();
  }
  ctx.fillStyle = "#3fb950";
  for (let i = 11; i <= 28; i++) {
    const p = lms[i];
    if (!p) continue;
    ctx.beginPath();
    ctx.arc(p.x * W, p.y * H, 4, 0, Math.PI * 2);
    ctx.fill();
  }
}

function drawHead(lms) {
  const W = overlay.width, H = overlay.height;
  const nose = lms[LM.NOSE];
  if (!nose) return;
  ctx.strokeStyle = "#d29922";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(nose.x * W, nose.y * H, 18, 0, Math.PI * 2);
  ctx.stroke();
  // stillness reference line
  if (history.length > 0) {
    const baseY = history[0].headY * H;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(0, baseY);
    ctx.lineTo(W, baseY);
    ctx.stroke();
    ctx.setLineDash([]);
  }
}

function drawBat() {
  if (!latestBat) return;
  const [x, y, w, h] = latestBat.box;
  ctx.strokeStyle = "#58a6ff";
  ctx.lineWidth = 2;
  ctx.strokeRect(x, y, w, h);
  ctx.fillStyle = "#58a6ff";
  ctx.beginPath();
  ctx.arc(latestBat.tip.x, latestBat.tip.y, 6, 0, Math.PI * 2);
  ctx.fill();
  // Bat-tip trail (replaces the hand trail visually when present)
  if (batTrail.length > 1) {
    ctx.lineWidth = 3;
    for (let i = 1; i < batTrail.length; i++) {
      const a = batTrail[i - 1], b = batTrail[i];
      const alpha = i / batTrail.length;
      ctx.strokeStyle = `rgba(63, 185, 80, ${alpha.toFixed(2)})`;
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.stroke();
    }
  }
}

function drawHandTrail() {
  if (handTrail.length < 2) return;
  ctx.lineWidth = 3;
  for (let i = 1; i < handTrail.length; i++) {
    const a = handTrail[i - 1], b = handTrail[i];
    const alpha = i / handTrail.length;
    ctx.strokeStyle = `rgba(88, 166, 255, ${alpha.toFixed(2)})`;
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.stroke();
  }
}

// ---------- Math helpers ----------
function angleDeg(a, b) {
  return Math.atan2(b.y - a.y, b.x - a.x) * 180 / Math.PI;
}
function normalizeAngle(a) {
  let x = a % 360;
  if (x > 180) x -= 360;
  if (x < -180) x += 360;
  return x;
}

// ---------- Metrics / cues ----------
function updateMetrics() {
  if (history.length < 2) return;
  const first = history[0];
  const last = history[history.length - 1];

  const headDisp = Math.abs(last.headY - first.headY) * overlay.height;
  m.head.textContent = `${headDisp.toFixed(0)} px`;

  const shoulderRange = range(history.map((h) => h.shoulderAng));
  const hipRange = range(history.map((h) => h.hipAng));
  m.shoulder.textContent = `${shoulderRange.toFixed(0)}°`;
  m.hip.textContent = `${hipRange.toFixed(0)}°`;
  m.xfactor.textContent = `${Math.max(...history.map((h) => h.xfactor)).toFixed(0)}°`;

  m.plane.textContent = `${estimateSwingPlane().toFixed(0)}°`;
  m.speed.textContent = `${peakSpeed.toFixed(0)} px/s`;

  const stride = computeStrideWidth();
  m.stride.textContent = stride != null ? `${stride.toFixed(0)} px` : "—";
}

function range(arr) {
  return Math.max(...arr) - Math.min(...arr);
}

function estimateSwingPlane() {
  // Prefer the bat-tip trail when available; fall back to the hand trail.
  const source = batTrail.length >= 10 ? batTrail : handTrail;
  if (source.length < 10) return 0;
  const pts = source.slice(-60);
  const n = pts.length;
  const meanX = pts.reduce((s, p) => s + p.x, 0) / n;
  const meanY = pts.reduce((s, p) => s + p.y, 0) / n;
  let num = 0, den = 0;
  for (const p of pts) {
    num += (p.x - meanX) * (p.y - meanY);
    den += (p.x - meanX) ** 2;
  }
  if (den === 0) return 0;
  const slope = num / den;
  return Math.atan(slope) * 180 / Math.PI;
}

function computeStrideWidth() {
  if (!latestLandmarks) return null;
  const la = latestLandmarks[LM.L_ANKLE];
  const ra = latestLandmarks[LM.R_ANKLE];
  if (!la || !ra) return null;
  const dx = (la.x - ra.x) * overlay.width;
  const dy = (la.y - ra.y) * overlay.height;
  return Math.hypot(dx, dy);
}

function updateCues() {
  const cues = [];
  if (history.length < 10) {
    cues.push({ level: "muted", text: "Gathering frames…" });
    renderCues(cues);
    return;
  }
  const headDispPx = Math.abs(history.at(-1).headY - history[0].headY) * overlay.height;
  const headPctHeight = (headDispPx / overlay.height) * 100;
  if (headPctHeight > 6) {
    cues.push({ level: "bad", text: `Head moved ~${headPctHeight.toFixed(1)}% of frame — keep the head still through contact.` });
  } else if (headPctHeight > 3) {
    cues.push({ level: "warn", text: "Slight head drift — work on a quieter head through the zone." });
  } else {
    cues.push({ level: "good", text: "Nice stable head through the swing." });
  }

  const xf = Math.max(...history.map((h) => h.xfactor));
  if (xf < 20) {
    cues.push({ level: "warn", text: `Low hip/shoulder separation (${xf.toFixed(0)}°). Load the hips before firing the shoulders.` });
  } else if (xf > 60) {
    cues.push({ level: "good", text: `Strong separation (${xf.toFixed(0)}°) — good torque.` });
  } else {
    cues.push({ level: "good", text: `Separation at ${xf.toFixed(0)}° — in a healthy range.` });
  }

  const plane = estimateSwingPlane();
  if (Math.abs(plane) < 5) {
    cues.push({ level: "warn", text: "Swing plane very flat — may struggle with elevated pitches." });
  } else if (plane > 25) {
    cues.push({ level: "warn", text: `Swing plane steep upward (${plane.toFixed(0)}°) — watch for uppercut/pop-ups.` });
  } else if (plane < -10) {
    cues.push({ level: "warn", text: `Downward plane (${plane.toFixed(0)}°) — ground balls likely.` });
  } else {
    cues.push({ level: "good", text: `Swing plane ~${plane.toFixed(0)}° — solid attack angle.` });
  }

  if (peakSpeed < 200) {
    cues.push({ level: "muted", text: "Bat speed data thin — record a full cut at higher resolution for better readings." });
  } else {
    cues.push({ level: "good", text: `Peak hand speed: ${peakSpeed.toFixed(0)} px/s.` });
  }

  renderCues(cues);
}

function renderCues(cues) {
  cuesEl.innerHTML = "";
  for (const c of cues) {
    const li = document.createElement("li");
    li.className = c.level;
    li.textContent = c.text;
    cuesEl.appendChild(li);
  }
}

function setStatus(msg) { statusEl.textContent = msg; }

// ---------- Boot ----------
initLandmarker().catch((e) => setStatus(`Model load failed: ${e.message}`));
