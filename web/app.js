import { ROAD_H, ROAD_W, resizeRoad } from "./resize.js";

const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
const $ = (id) => document.getElementById(id);
const stage = $("stage"), frame = $("frame"), video = $("video");
const context = frame.getContext("2d");
const strip = document.createElement("canvas");
const stripContext = strip.getContext("2d", { willReadFrequently: true });

let ort, session, card;
let band = { top: 0.44, bottom: 0.6533 };
let cameraBand = null;   // the band to return to after showing a sample
let source = null;      // what is on screen: an ImageBitmap or the <video>
let stream = null;      // live camera, if any
let latest = null;      // { probability, patches, rows, columns }
let log = [];           // [{ time, probability }] for video and camera
let busy = false, again = false;
let generation = 0;     // bumped whenever the source changes, to drop stale results

const threshold = () => Number($("threshold").value);
const isVideo = () => source === video;

async function loadModel() {
  ort = await import(`${ORT}ort.wasm.min.mjs`);
  ort.env.wasm.wasmPaths = ORT;
  card = await (await fetch("../models/pothole.json")).json();
  session = await ort.InferenceSession.create("../models/pothole.onnx");
  if (cameraBand) cameraBand = { ...card.road_band }; else band = { ...card.road_band };
  $("threshold").value = card.threshold;
  $("model-info").textContent = `Model: ${card.backbone}, ${card.parameters_millions} M parameters, ${card.file_mb} MB.`;
  updateThreshold();
  setVerdict("idle", "Ready");
  if (source) analyse();
}

function setVerdict(state, text, score = "") {
  $("verdict").dataset.state = state;
  $("verdict-text").textContent = text;
  $("score").textContent = score;
}

function sourceSize() {
  return isVideo() ? [video.videoWidth, video.videoHeight] : [source.width, source.height];
}

function drawFrame() {
  if (!source) return;
  const [w, h] = sourceSize();
  const scale = Math.min(1, 1280 / w);
  const width = Math.round(w * scale), height = Math.round(h * scale);
  if (frame.width !== width || frame.height !== height) Object.assign(frame, { width, height });
  context.drawImage(source, 0, 0, width, height);
  if (latest && $("heat").checked) drawEvidence();
}

function drawEvidence() {
  // exp(logit) is each patch's weight in the model's log-mean-exp pooling.
  const { probability, patches, rows, columns } = latest;
  const peak = Math.max(...patches);
  const strength = 165 * Math.min(1, probability / threshold());
  const map = new ImageData(columns, rows);
  patches.forEach((logit, i) => map.data.set([255, 60, 0, strength * Math.exp((logit - peak) / 2)], i * 4));
  const small = Object.assign(document.createElement("canvas"), { width: columns, height: rows });
  small.getContext("2d").putImageData(map, 0, 0);
  context.imageSmoothingQuality = "high";
  context.drawImage(small, 0, band.top * frame.height, frame.width, (band.bottom - band.top) * frame.height);
}

function placeBand() {
  $("band").hidden = !source;
  $("band").style.top = `${band.top * 100}%`;
  $("band").style.height = `${(band.bottom - band.top) * 100}%`;
  for (const edge of ["top", "bottom"]) $(`edge-${edge}`).setAttribute("aria-valuenow", Math.round(band[edge] * 100));
}

function readStrip() {
  const [w, h] = sourceSize();
  const top = Math.floor(band.top * h), bottom = Math.min(h, Math.ceil(band.bottom * h));
  if (strip.width !== w || strip.height !== bottom - top) Object.assign(strip, { width: w, height: bottom - top });
  stripContext.drawImage(source, 0, top, w, bottom - top, 0, 0, w, bottom - top);
  const { data } = stripContext.getImageData(0, 0, w, bottom - top);
  const x = resizeRoad(data, w, bottom - top, band.top * h - top, band.bottom * h - top);
  return new ort.Tensor("float32", x, [1, 3, ROAD_H, ROAD_W]);
}

async function analyse() {
  if (!session || !source) return;
  if (busy) { again = true; return; }
  busy = true;
  const mine = generation;
  const time = isVideo() ? video.currentTime : 0;
  try {
    const out = await session.run({ image: readStrip() });
    if (mine === generation) {
      const [, rows, columns] = out.patches.dims;
      latest = { probability: out.probability.data[0], patches: Array.from(out.patches.data), rows, columns };
      if (isVideo()) record(time);
      render();
    }
  } catch (error) {
    setVerdict("idle", `Could not analyse this frame: ${error.message}`);
  } finally {
    busy = false;
    if (again) { again = false; analyse(); }
  }
}

function render() {
  drawFrame();
  if (!latest) return;
  const flagged = latest.probability >= threshold();
  setVerdict(flagged ? "pothole" : "clear", flagged ? "Pothole likely" : "No pothole seen", `score ${Math.round(latest.probability * 100)}%`);
  $("fill").style.width = `${latest.probability * 100}%`;
  drawTimeline();
}

function updateThreshold() {
  $("threshold-out").textContent = `${Math.round(threshold() * 100)}%`;
  $("mark").style.left = `${threshold() * 100}%`;
  render();
}

function record(time) {
  // Seeking backwards or replaying overwrites the stretch being seen again.
  log = log.filter((e) => e.time < time - 0.001);
  log.push({ time, probability: latest.probability });
}

function events() {
  // Frames above the threshold less than a second apart count as one sighting.
  const out = [];
  for (const { time, probability } of log) {
    if (probability < threshold()) continue;
    const last = out.at(-1);
    if (last && time - last.end < 1) last.end = time;
    else out.push({ start: time, end: time });
  }
  return out;
}

function drawTimeline() {
  $("log").hidden = !isVideo() || log.length < 2;
  if ($("log").hidden) return;
  const c = $("timeline"), g = c.getContext("2d"), pad = 6;
  const end = Math.max(log.at(-1).time, Number.isFinite(video.duration) ? video.duration : 0);
  const start = Number.isFinite(video.duration) ? 0 : log[0].time;
  const x = (t) => pad + ((t - start) / (end - start || 1)) * (c.width - 2 * pad);
  const y = (p) => c.height - pad - p * (c.height - 2 * pad);
  g.clearRect(0, 0, c.width, c.height);
  g.fillStyle = "rgba(179,52,28,.18)";
  for (const e of events()) g.fillRect(x(e.start) - 2, pad, x(e.end) - x(e.start) + 4, c.height - 2 * pad);
  g.strokeStyle = "#c9992a"; g.lineWidth = 2; g.setLineDash([12, 8]);
  g.beginPath(); g.moveTo(pad, y(threshold())); g.lineTo(c.width - pad, y(threshold())); g.stroke();
  g.setLineDash([]); g.strokeStyle = "#23272a"; g.lineWidth = 2.5; g.lineJoin = "round";
  g.beginPath(); log.forEach((e, i) => (i ? g.lineTo(x(e.time), y(e.probability)) : g.moveTo(x(e.time), y(e.probability)))); g.stroke();
  const n = events().length;
  $("summary").textContent = `${n} ${n === 1 ? "sighting" : "sightings"} in ${log.length} analysed frames.`;
}

function reset() {
  generation++;
  latest = null; log = [];
  video.pause();
  if (stream) { stream.getTracks().forEach((t) => t.stop()); stream = null; }
  video.srcObject = null;
  if (video.src) { URL.revokeObjectURL(video.src); video.removeAttribute("src"); }
  $("play").hidden = true; $("log").hidden = true; $("credit").hidden = true;
  $("fill").style.width = "0";
}

function leaveSample() {
  if (cameraBand) band = cameraBand;
  cameraBand = null;
}

function show(next) {
  source = next;
  stage.classList.remove("empty");
  placeBand();
  drawFrame();
  if (session) analyse(); else setVerdict("idle", "Loading model…");
}

async function openFile(file) {
  if (!file) return;
  reset();
  leaveSample();
  if (file.type.startsWith("video/")) {
    video.src = URL.createObjectURL(file);
    await startVideo("This browser cannot play that video format. Try MP4 (H.264).");
    return;
  }
  try {
    show(await createImageBitmap(file, { imageOrientation: "from-image" }));
  } catch {
    setVerdict("idle", "That file is not a photo or video this browser can read.");
  }
}

async function startVideo(failure) {
  const mine = generation;
  try {
    await video.play();
  } catch {
    if (mine === generation) setVerdict("idle", failure);
    return;
  }
  if (mine !== generation) return;
  $("play").hidden = false;
  $("play").textContent = "Pause";
  show(video);
  const step = () => {
    if (mine !== generation) return;
    if (!video.paused) { drawFrame(); if (!busy) analyse(); }
    requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

$("file").addEventListener("change", (e) => { openFile(e.target.files[0]); e.target.value = ""; });
$("camera").addEventListener("click", async () => {
  reset();
  leaveSample();
  const mine = generation;
  try {
    const opened = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment", width: { ideal: 1280 } } });
    if (mine !== generation) { opened.getTracks().forEach((t) => t.stop()); return; }
    stream = opened;
    video.srcObject = stream;
    await startVideo("The camera could not be started.");
  } catch {
    setVerdict("idle", "No camera access. Allow it in the browser, or open a file.");
  }
});

let samples, nextSample = 0;
$("sample").addEventListener("click", async () => {
  reset();
  const mine = generation;
  samples ??= await (await fetch("samples/samples.json")).json();
  const sample = samples[nextSample++ % samples.length];
  const bitmap = await createImageBitmap(await (await fetch(`samples/${sample.file}`)).blob());
  if (mine !== generation) return;
  cameraBand ??= band;
  band = { ...sample.band };
  const link = Object.assign(document.createElement("a"), { href: sample.source, textContent: sample.title });
  $("credit").replaceChildren("Sample photo: ", link, ` by ${sample.author}, ${sample.licence}, resized.`);
  $("credit").hidden = false;
  show(bitmap);
});

$("play").addEventListener("click", () => {
  if (video.ended || video.paused) { video.play(); $("play").textContent = "Pause"; }
  else { video.pause(); $("play").textContent = "Play"; }
});
video.addEventListener("ended", () => { $("play").textContent = "Replay"; });
$("threshold").addEventListener("input", updateThreshold);
$("heat").addEventListener("change", render);

$("export").addEventListener("click", () => {
  const rows = log.map((e) => `${e.time.toFixed(2)},${e.probability.toFixed(4)},${Number(e.probability >= threshold())}`);
  const url = URL.createObjectURL(new Blob([["time_s,probability,pothole", ...rows].join("\n") + "\n"], { type: "text/csv" }));
  Object.assign(document.createElement("a"), { href: url, download: "potholes.csv" }).click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

function moveEdge(edge, value) {
  const gap = 0.05;
  band[edge] = edge === "top" ? Math.min(Math.max(0, value), band.bottom - gap) : Math.max(Math.min(1, value), band.top + gap);
  placeBand();
  drawFrame();
  analyse();
}
for (const edge of ["top", "bottom"]) {
  const handle = $(`edge-${edge}`);
  handle.addEventListener("pointerdown", (e) => handle.setPointerCapture(e.pointerId));
  handle.addEventListener("pointermove", (e) => {
    if (!handle.hasPointerCapture(e.pointerId)) return;
    const box = stage.getBoundingClientRect();
    moveEdge(edge, (e.clientY - box.top) / box.height);
  });
  handle.addEventListener("keydown", (e) => {
    const step = { ArrowUp: -0.01, ArrowDown: 0.01 }[e.key];
    if (step) { e.preventDefault(); moveEdge(edge, band[edge] + step); }
  });
}

for (const type of ["dragenter", "dragover"]) stage.addEventListener(type, (e) => { e.preventDefault(); stage.classList.add("drag"); });
for (const type of ["dragleave", "drop"]) stage.addEventListener(type, (e) => { e.preventDefault(); stage.classList.remove("drag"); });
stage.addEventListener("drop", (e) => openFile(e.dataTransfer.files[0]));

placeBand();
loadModel().catch((error) => setVerdict("idle", `Model failed to load: ${error.message}`));
