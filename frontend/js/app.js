(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const api = async (path, opts = {}) => {
    const res = await fetch(path, opts);
    if (!res.ok) {
      let detail = res.statusText;
      try { detail = (await res.json()).detail || detail; } catch (_) {}
      throw new Error(detail);
    }
    return res.json();
  };

  const TEXT = {
    idle:      ["Starting", "Connecting to the scanner."],
    no_camera: ["No camera", "Connect the Pi camera ribbon cable, then restart the service."],
    paused:    ["Paused", "Scanning is paused. Press Resume scan to continue."],
    no_face:   ["No face", "Point the camera at one face, about 30 to 100 cm away, in even light."],
    warming:   ["Reading", "Collecting a few frames before giving a result."],
    authentic: ["Authentic", "This face looks like a real camera capture."],
    synthetic: ["Synthetic", "This face shows signs of manipulation or generation."],
    uncertain: ["Unsure", "The score is close to the threshold. Hold still and add light for a clearer reading."],
  };

  const el = {
    viewport: $("viewport"), feed: $("feed"), overlay: $("overlay"), msg: $("viewport-msg"), tag: $("viewport-tag"),
    word: $("verdict-word"), note: $("verdict-note"), track: $("ruler-track"), marker: $("marker"), markerVal: $("marker-val"),
    notch: $("notch"), notchLabel: $("notch-label"), zoneReal: $("zone-real"), zoneFake: $("zone-fake"), ticks: $("ruler-ticks"),
    trace: $("trace"), faceImg: $("face-img"), heatImg: $("heat-img"),
    scan: $("btn-scan"), snap: $("btn-snap"), modeAuto: $("mode-auto"), modeFrame: $("mode-frame"), notice: $("notice"),
    shotsList: $("shots-list"), shotsEmpty: $("shots-empty"), shotsCount: $("shots-count"),
    modal: $("modal"),
  };

  let state = null, threshold = 0.5, draggingNotch = false, lastReading = -1, online = true, streamUp = false;

  /* ---------- ruler ticks (built once) ---------- */
  for (let i = 0; i <= 50; i++) {
    const t = document.createElement("i");
    const major = i % 5 === 0;
    t.style.cssText = `position:absolute;bottom:0;left:${i * 2}%;width:1px;height:${major ? 12 : 6}px;background:currentColor;opacity:${major ? 0.6 : 0.35}`;
    el.ticks.appendChild(t);
  }
  el.ticks.style.color = "var(--ink-2)";
  el.ticks.style.background = "none";

  /* ---------- feed ---------- */
  function startStream() {
    el.feed.src = "/api/stream?t=" + Date.now();
    streamUp = true;
  }
  el.feed.addEventListener("error", () => {
    streamUp = false;
    setTimeout(startStream, 2000);
  });

  /* ---------- rendering ---------- */
  const pct = (v) => Math.round(v * 100);

  function setThresholdUI(t) {
    threshold = t;
    const p = t * 100;
    el.notch.style.left = p + "%";
    el.notchLabel.textContent = pct(t);
    el.notch.setAttribute("aria-valuenow", pct(t));
    el.zoneReal.style.width = p + "%";
    el.zoneFake.style.width = 100 - p + "%";
  }

  function render(s) {
    state = s;
    const verdict = s.verdict in TEXT ? s.verdict : "idle";
    const [word, note] = TEXT[verdict];
    if (el.word.textContent !== word) el.word.textContent = word;
    el.word.dataset.verdict = verdict;
    el.note.textContent = note;
    el.viewport.dataset.state = verdict;

    if (!draggingNotch && s.settings) setThresholdUI(s.settings.threshold);

    const live = s.score != null && ["authentic", "synthetic", "uncertain", "warming"].includes(verdict);
    el.marker.hidden = !live;
    if (live) {
      el.marker.style.left = pct(s.score) + "%";
      el.marker.dataset.verdict = verdict;
      el.markerVal.textContent = pct(s.score);
    }

    if (s.settings) {
      el.scan.textContent = s.settings.scanning ? "Pause scan" : "Resume scan";
      const auto = s.settings.face_mode === "auto";
      el.modeAuto.setAttribute("aria-pressed", auto);
      el.modeFrame.setAttribute("aria-pressed", !auto);
    }

    if (s.reading_id !== lastReading && s.face_img) {
      el.faceImg.src = "data:image/jpeg;base64," + s.face_img;
      el.heatImg.src = "data:image/jpeg;base64," + s.heat_img;
    }
    lastReading = s.reading_id;
    if (!s.face_img) { el.faceImg.removeAttribute("src"); el.heatImg.removeAttribute("src"); }

    el.tag.hidden = !(s.settings && s.settings.face_mode === "frame");
    el.tag.textContent = "Scanning the whole frame";
    drawOverlay();
    drawTrace();
  }

  /* ---------- face brackets over the video ---------- */
  function fitCanvas(c) {
    const r = c.getBoundingClientRect(), d = window.devicePixelRatio || 1;
    const w = Math.round(r.width * d), h = Math.round(r.height * d);
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
    const ctx = c.getContext("2d");
    ctx.setTransform(d, 0, 0, d, 0, 0);
    return [ctx, r.width, r.height];
  }

  function drawOverlay() {
    const [ctx, W, H] = fitCanvas(el.overlay);
    ctx.clearRect(0, 0, W, H);
    if (!state || !state.face) return;
    const fw = state.frame.w, fh = state.frame.h;
    const scale = Math.min(W / fw, H / fh), ox = (W - fw * scale) / 2, oy = (H - fh * scale) / 2;
    const [x, y, w, h] = state.face;
    const X = ox + x * fw * scale, Y = oy + y * fh * scale, WW = w * fw * scale, HH = h * fh * scale;
    const color = { authentic: "#35c9c0", synthetic: "#ff4d79", uncertain: "#f2b23c" }[state.verdict] || "#e6ebf0";
    const L = Math.min(WW, HH) * 0.22;
    ctx.lineWidth = 4; ctx.lineCap = "round"; ctx.strokeStyle = color;
    ctx.beginPath();
    [[X, Y, 1, 1], [X + WW, Y, -1, 1], [X, Y + HH, 1, -1], [X + WW, Y + HH, -1, -1]].forEach(([cx, cy, dx, dy]) => {
      ctx.moveTo(cx, cy + dy * L); ctx.lineTo(cx, cy); ctx.lineTo(cx + dx * L, cy);
    });
    ctx.stroke();
  }

  /* ---------- 20 second trace ---------- */
  function drawTrace() {
    const [ctx, W, H] = fitCanvas(el.trace);
    ctx.clearRect(0, 0, W, H);
    const css = getComputedStyle(document.documentElement);
    const line = css.getPropertyValue("--line").trim(), ink = css.getPropertyValue("--ink").trim();
    const y = (v) => H - 4 - v * (H - 8);
    ctx.strokeStyle = line; ctx.lineWidth = 1;
    [0, 0.5, 1].forEach((g) => { ctx.beginPath(); ctx.moveTo(0, y(g)); ctx.lineTo(W, y(g)); ctx.stroke(); });
    ctx.strokeStyle = ink; ctx.setLineDash([5, 4]); ctx.beginPath(); ctx.moveTo(0, y(threshold)); ctx.lineTo(W, y(threshold)); ctx.stroke(); ctx.setLineDash([]);
    if (!state || !state.history || state.history.length < 2) return;
    const now = state.now, span = 20;
    const x = (t) => W - ((now - t) / span) * W;
    const draw = (idx, color, width) => {
      ctx.strokeStyle = color; ctx.lineWidth = width; ctx.lineJoin = "round"; ctx.beginPath();
      let started = false;
      state.history.forEach((h) => {
        const px = x(h[0]);
        if (px < 0) return;
        started ? ctx.lineTo(px, y(h[idx])) : (ctx.moveTo(px, y(h[idx])), started = true);
      });
      ctx.stroke();
    };
    draw(1, "#9aa5b1", 1.5);
    draw(2, ink, 2.5);
  }

  /* ---------- vitals ---------- */
  function renderStatus(s) {
    $("v-cam").textContent = s.camera.ok ? `${s.camera.width}×${s.camera.height} · ${s.camera.fps.toFixed(0)} fps` : "Not found";
    $("v-cam").classList.toggle("warn", !s.camera.ok);
    const t = s.system.cpu_temp_c;
    $("v-temp").textContent = t == null ? "–" : `${t.toFixed(0)} °C`;
    $("v-temp").classList.toggle("warn", t != null && t >= 80);
    $("v-mem").textContent = s.system.mem_pct == null ? "–" : `${Math.round(s.system.mem_pct)}%`;
    if (s.camera.message) showNotice(s.camera.message, s.camera.ok ? "" : "error");
    else if (s.system.throttled) showNotice("The Pi reports low voltage or throttling. Use the official 27 W power supply and check the cooler.", "");
    else if (online) showNotice("");
    el.viewport.dataset.camera = s.camera.ok ? "ok" : "none";
    if (!s.camera.ok) {
      el.msg.hidden = false;
      el.msg.innerHTML = "<div><strong>No camera found</strong>Check the camera ribbon cable and run <code>vcgencmd get_camera</code> or <code>rpicam-hello</code>, then restart the service.</div>";
    } else el.msg.hidden = true;
  }

  function showNotice(text, kind) {
    el.notice.hidden = !text;
    el.notice.textContent = text || "";
    el.notice.className = "notice" + (kind ? " " + kind : "");
  }

  /* ---------- polling ---------- */
  async function pollState() {
    try {
      render(await api("/api/state"));
      if (!online) { online = true; showNotice(""); if (!streamUp) startStream(); }
    } catch (e) {
      online = false;
      showNotice("Lost connection to the scanner. Retrying…", "error");
    }
    setTimeout(pollState, 250);
  }
  async function pollStatus() {
    try {
      const s = await api("/api/status");
      renderStatus(s);
      if (state) { $("v-fps").textContent = `${state.infer_fps ?? 0}/s`; $("v-lat").textContent = `${Math.round(state.latency_ms ?? 0)} ms`; }
    } catch (_) {}
    setTimeout(pollStatus, 2000);
  }

  /* ---------- controls ---------- */
  const post = (body) => api("/api/settings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const safe = (p) => p.catch((e) => showNotice(e.message, "error"));

  el.scan.addEventListener("click", () => safe(post({ scanning: !(state && state.settings.scanning) })));
  el.modeAuto.addEventListener("click", () => safe(post({ face_mode: "auto" })));
  el.modeFrame.addEventListener("click", () => safe(post({ face_mode: "frame" })));
  $("btn-full").addEventListener("click", () => {
    document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen().catch(() => {});
  });

  /* draggable threshold notch */
  function notchFromEvent(e) {
    const r = el.track.getBoundingClientRect();
    return Math.min(0.95, Math.max(0.05, (e.clientX - r.left) / r.width));
  }
  el.notch.addEventListener("pointerdown", (e) => { draggingNotch = true; el.notch.setPointerCapture(e.pointerId); });
  el.notch.addEventListener("pointermove", (e) => { if (draggingNotch) setThresholdUI(notchFromEvent(e)); });
  const endDrag = () => { if (draggingNotch) { draggingNotch = false; safe(post({ threshold })); } };
  el.notch.addEventListener("pointerup", endDrag);
  el.notch.addEventListener("pointercancel", endDrag);
  el.notch.addEventListener("keydown", (e) => {
    const step = e.shiftKey ? 0.1 : 0.01;
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      setThresholdUI(Math.min(0.95, Math.max(0.05, threshold + (e.key === "ArrowRight" ? step : -step))));
      clearTimeout(el.notch._t); el.notch._t = setTimeout(() => safe(post({ threshold })), 250);
    }
  });

  /* ---------- snapshots ---------- */
  const LABEL = { authentic: "Authentic", synthetic: "Synthetic", uncertain: "Unsure", warming: "Reading", no_face: "No face" };
  let shots = [];

  async function loadShots() {
    try { shots = await api("/api/captures"); } catch (_) { shots = []; }
    el.shotsList.replaceChildren();
    shots.forEach((m) => {
      const li = document.createElement("li");
      const b = document.createElement("button");
      b.type = "button"; b.className = "shot"; b.dataset.verdict = m.verdict;
      b.innerHTML = `<img alt="" loading="lazy" src="/api/captures/${m.id}.jpg"><span>${LABEL[m.verdict] || m.verdict}${m.score != null ? " " + pct(m.score) : ""}</span>`;
      b.setAttribute("aria-label", `Open snapshot from ${m.time}`);
      b.addEventListener("click", () => openShot(m));
      li.appendChild(b); el.shotsList.appendChild(li);
    });
    el.shotsEmpty.hidden = shots.length > 0;
    el.shotsCount.textContent = shots.length ? `${shots.length} saved` : "";
  }

  el.snap.addEventListener("click", async () => {
    el.snap.disabled = true;
    try { await api("/api/captures", { method: "POST" }); el.snap.textContent = "Saved"; await loadShots(); }
    catch (e) { showNotice(e.message, "error"); }
    setTimeout(() => { el.snap.textContent = "Save snapshot"; el.snap.disabled = false; }, 900);
  });

  let openId = null;
  function openShot(m) {
    openId = m.id;
    $("modal-img").src = `/api/captures/${m.id}.jpg`;
    $("modal-verdict").textContent = `${LABEL[m.verdict] || m.verdict}${m.score != null ? ", score " + pct(m.score) : ""}`;
    $("modal-detail").textContent = `Saved ${m.time}. Threshold ${pct(m.threshold)}.${m.has_face ? "" : " No face was found in this frame."}`;
    $("modal-dl").href = `/api/captures/${m.id}.jpg`;
    el.modal.showModal();
  }
  $("modal-del").addEventListener("click", async () => {
    try { await api(`/api/captures/${openId}`, { method: "DELETE" }); el.modal.close(); loadShots(); }
    catch (e) { showNotice(e.message, "error"); }
  });
  el.modal.addEventListener("click", (e) => { if (e.target === el.modal) el.modal.close(); });

  /* ---------- go ---------- */
  window.addEventListener("resize", () => { drawOverlay(); drawTrace(); });
  setThresholdUI(0.5);
  startStream(); pollState(); pollStatus(); loadShots();
})();
