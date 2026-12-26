const $ = (id) => document.getElementById(id);
const state = { file: null, line: [0.5, 0.06, 0.5, 0.94], img: null, job: null, timer: null, lastEvents: 0 };

const canvas = $("frame");
const ctx = canvas.getContext("2d");

function showError(msg) {
  $("error").textContent = msg;
  $("error").hidden = !msg;
}

// ---------- first frame + line drawing ----------
async function loadFile(file) {
  state.file = file;
  $("dropText").innerHTML = `<strong>${escapeHtml(file.name)}</strong> · ${(file.size / 1e6).toFixed(1)} MB`;
  const video = document.createElement("video");
  video.muted = true;
  video.preload = "auto";
  video.src = URL.createObjectURL(file);
  await new Promise((ok, fail) => {
    video.onloadeddata = ok;
    video.onerror = () => fail(new Error("This browser cannot preview that video. It can still be counted."));
  }).catch((e) => showError(e.message));
  if (video.videoWidth) {
    video.currentTime = Math.min(0.2, video.duration / 2 || 0);
    await new Promise((ok) => (video.onseeked = ok));
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const shot = document.createElement("canvas");
    shot.width = canvas.width;
    shot.height = canvas.height;
    shot.getContext("2d").drawImage(video, 0, 0);
    state.img = shot;
    $("stage").hidden = false;
    draw();
  }
  $("start").disabled = false;
}

function draw() {
  if (!state.img) return;
  const { width: w, height: h } = canvas;
  ctx.drawImage(state.img, 0, 0);
  const [x1, y1, x2, y2] = state.line;
  const a = [x1 * w, y1 * h], b = [x2 * w, y2 * h];
  const lw = Math.max(2, w / 400);
  ctx.lineWidth = lw * 1.5;
  ctx.strokeStyle = "#e2481d";
  ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(...b); ctx.stroke();
  // arrow toward the "in" side: left of a->b when walking from a to b on screen
  const dx = b[0] - a[0], dy = b[1] - a[1], len = Math.hypot(dx, dy) || 1;
  const nx = dy / len, ny = -dx / len, mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2;
  const s = Math.max(24, w / 30);
  ctx.fillStyle = "#e2481d";
  ctx.beginPath();
  ctx.moveTo(mx + nx * s * 1.6, my + ny * s * 1.6);
  ctx.lineTo(mx + nx * s * 0.5 + (dx / len) * s * 0.55, my + ny * s * 0.5 + (dy / len) * s * 0.55);
  ctx.lineTo(mx + nx * s * 0.5 - (dx / len) * s * 0.55, my + ny * s * 0.5 - (dy / len) * s * 0.55);
  ctx.closePath(); ctx.fill();
  ctx.font = `600 ${Math.round(s * 0.55)}px Inter, system-ui, sans-serif`;
  ctx.fillText("in", mx + nx * s * 2.1 - s * 0.25, my + ny * s * 2.1 + s * 0.2);
  for (const p of [a, b]) { ctx.beginPath(); ctx.arc(...p, lw * 3, 0, Math.PI * 2); ctx.fill(); }
}

function toFrac(ev) {
  const r = canvas.getBoundingClientRect();
  return [Math.min(1, Math.max(0, (ev.clientX - r.left) / r.width)), Math.min(1, Math.max(0, (ev.clientY - r.top) / r.height))];
}
let dragStart = null;
canvas.addEventListener("pointerdown", (ev) => { dragStart = toFrac(ev); canvas.setPointerCapture(ev.pointerId); });
canvas.addEventListener("pointermove", (ev) => {
  if (!dragStart) return;
  const p = toFrac(ev);
  if (Math.hypot(p[0] - dragStart[0], p[1] - dragStart[1]) > 0.02) { state.line = [...dragStart, ...p]; draw(); }
});
canvas.addEventListener("pointerup", () => (dragStart = null));

const drop = $("drop");
$("file").addEventListener("change", (e) => e.target.files[0] && loadFile(e.target.files[0]));
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (e) => {
  e.preventDefault(); drop.classList.remove("over");
  if (e.dataTransfer.files[0]) loadFile(e.dataTransfer.files[0]);
});

// ---------- jobs ----------
async function api(path, opts) {
  const r = await fetch(path, opts);
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof body.detail === "string" ? body.detail : `Request failed (${r.status})`);
  return body;
}

$("start").addEventListener("click", async () => {
  showError("");
  const fd = new FormData();
  fd.append("file", state.file);
  fd.append("line", state.line.map((v) => v.toFixed(4)).join(","));
  if ($("expected").value) fd.append("expected", $("expected").value);
  if ($("prompts").value.trim()) fd.append("prompts", $("prompts").value.trim());
  $("start").disabled = true;
  try { follow(await api("/api/jobs", { method: "POST", body: fd })); }
  catch (e) { showError(e.message); }
  finally { $("start").disabled = false; }
});

$("demo").addEventListener("click", async () => {
  showError("");
  try { follow(await api("/api/demo?sacks=12", { method: "POST" })); } catch (e) { showError(e.message); }
});

$("stop").addEventListener("click", () => state.job && api(`/api/jobs/${state.job}/stop`, { method: "POST" }));

function follow(job) {
  state.job = job.id;
  state.lastEvents = 0;
  $("events").innerHTML = "";
  $("report").hidden = true;
  $("live").hidden = false;
  clearInterval(state.timer);
  render(job);
  state.timer = setInterval(poll, 600);
}

async function poll() {
  try {
    const job = await api(`/api/jobs/${state.job}`);
    render(job);
    if (["done", "failed", "stopped"].includes(job.status)) { clearInterval(state.timer); loadJobs(); }
  } catch (e) { showError(e.message); clearInterval(state.timer); }
}

function setNum(id, v) {
  const el = $(id);
  if (el.textContent !== String(v)) { el.textContent = v; el.classList.remove("bump"); void el.offsetWidth; el.classList.add("bump"); }
}

function render(job) {
  $("jobName").textContent = job.name;
  const pct = job.progress != null ? Math.round(job.progress * 100) : null;
  const label = { queued: "Waiting", running: !job.connected ? "Camera lost, reconnecting" : pct != null ? `Counting · ${pct}%` : "Counting live", done: "Finished", stopped: job.error ? `Stopped: ${job.error}` : "Stopped", failed: `Failed: ${job.error}` }[job.status];
  $("status").textContent = label + (job.truth != null ? ` · generated with ${job.truth} sacks` : "");
  $("status").classList.toggle("lost", job.status === "running" && !job.connected);
  $("bar").style.width = `${job.status === "done" ? 100 : pct || 0}%`;
  $("stop").hidden = job.status !== "running";
  if (job.frame > 0) $("preview").src = `/api/jobs/${job.id}/preview.jpg?f=${job.frame}`;
  setNum("net", job.counts.net); setNum("in", job.counts.in); setNum("out", job.counts.out);

  if (job.expected != null) {
    const diff = job.counts.net - job.expected;
    $("recBox").hidden = false;
    $("rec").textContent = `${job.counts.net} / ${job.expected}`;
    const done = ["done", "stopped"].includes(job.status);
    $("rec").className = done ? (diff === 0 ? "matched" : diff < 0 ? "short" : "over") : "";
    $("recLabel").textContent = !done ? "against dispatch note" : diff === 0 ? "matches dispatch note" : `${Math.abs(diff)} ${diff < 0 ? "short" : "over"}`;
    if (done && job.report?.outages.length) $("recLabel").textContent += ", camera was away";
  } else $("recBox").hidden = true;

  const list = $("events");
  for (const e of job.recent.slice(Math.max(0, job.recent.length - (job.counts.total - state.lastEvents)))) {
    const li = document.createElement("li");
    li.innerHTML = `<span>${fmtTime(e.time_s)}</span><span class="dir-${e.direction}">${e.direction}</span><span class="muted">bag #${e.track_id}</span><span class="muted">${Math.round(e.conf * 100)}%</span>`;
    list.prepend(li);
  }
  state.lastEvents = job.counts.total;
  if (job.report) showReport(job);
}

function showReport(job) {
  const r = job.report;
  $("report").hidden = false;
  const pace = r.pace.counts, span = r.pace.bucket_s;
  const max = Math.max(1, ...pace);
  $("paceTitle").textContent = span === 60 ? "Pace, bags per minute" : `Pace, bags per ${span} seconds`;
  $("minutes").innerHTML = pace.map((v, i) => `<i style="height:${(Math.max(0, v) / max) * 100}%" title="${fmtTime(i * span)}: ${v} bags"></i>`).join("");
  $("paceNote").textContent = r.rate_per_min != null ? `${r.rate_per_min} bags per minute over ${fmtTime(r.video.duration_s)}; processed at ${r.processing.fps} frames a second.` : "";
  $("gaps").innerHTML = r.idle_gaps.length ? r.idle_gaps.map((g) => `<li>${fmtTime(g.from_s)} to ${fmtTime(g.to_s)} · ${Math.round(g.length_s)} s idle</li>`).join("") : "<li>No pause longer than 20 s</li>";
  $("outageBox").hidden = !r.outages.length;
  $("outages").innerHTML = r.outages.map((o) => `<li>${fmtTime(o.from_s)} to ${fmtTime(o.to_s)} · ${Math.round(o.length_s)} s not watched</li>`).join("");
  $("doubt").innerHTML = r.low_confidence.length ? r.low_confidence.map((e) => `<li>${fmtTime(e.time_s)} · bag #${e.track_id} · ${Math.round(e.conf * 100)}%</li>`).join("") : "<li>Every count was confident</li>";
  $("downloads").innerHTML = ["events.csv", "report.json", "annotated.mp4"].map((f) => `<a href="/api/jobs/${job.id}/files/${f}">${f}</a>`).join("");
}

async function loadJobs() {
  const jobs = await api("/api/jobs").catch(() => []);
  $("jobs").innerHTML = jobs.length ? jobs.map((j) => `<tr data-id="${j.id}"><td>${escapeHtml(j.name)}</td><td>${j.status}</td><td class="num">${j.counts.net}</td><td class="num">${j.expected ?? "-"}</td></tr>`).join("") : `<tr><td colspan="4" class="muted">Nothing counted yet</td></tr>`;
  for (const tr of $("jobs").querySelectorAll("tr[data-id]")) tr.onclick = async () => follow(await api(`/api/jobs/${tr.dataset.id}`));
}

const fmtTime = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const escapeHtml = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

loadJobs();
