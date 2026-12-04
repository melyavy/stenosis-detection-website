(function () {
  const data = JSON.parse(document.getElementById("frameData").textContent);
  const n = data.n;
  const scores = data.ssim;
  const suggestedFrames = data.suggested.map((s) => s.frame);

  const slider = document.getElementById("frameSlider");
  const numberInput = document.getElementById("frameNumber");
  const frameLabel = document.getElementById("frameLabel");
  const btnFrame = document.getElementById("btnFrame");
  const frameInfo = document.getElementById("frameInfo");
  const preview = document.getElementById("previewImg");
  const chart = document.getElementById("ssimChart");
  const hint = document.getElementById("chartHint");
  const detectBtn = document.getElementById("detectBtn");
  const runError = document.getElementById("runError");
  const candidates = Array.from(document.querySelectorAll(".candidate"));
  const progress = StenosisProgress.create(
    document.getElementById("progressBox"),
  );

  let selected = suggestedFrames.length ? suggestedFrames[0] : 1;
  let busy = false;

  const pad = (k) => String(k).padStart(4, "0");
  const clamp = (v) => Math.max(1, Math.min(n, v));

  function describe(frame) {
    const s = scores[frame - 1];
    let text = "SSIM vs frame 1: " + s.toFixed(3);
    if (frame === 1) text = "Frame 1 is the reference frame (SSIM = 1.000).";
    else if (frame === suggestedFrames[0]) text += " — recommended frame";
    else if (suggestedFrames.includes(frame)) text += " — suggested frame";
    return text;
  }

  function select(frame) {
    selected = clamp(Math.round(frame));
    slider.value = selected;
    numberInput.value = selected;
    frameLabel.textContent = selected;
    btnFrame.textContent = selected;
    frameInfo.textContent = describe(selected);
    preview.src = data.previewBase + pad(selected) + ".jpg";
    candidates.forEach((c) =>
      c.classList.toggle("selected", Number(c.dataset.frame) === selected),
    );
    drawChart();
  }

  /* ---------- SSIM chart (plain canvas, no external library) ---------- */
  const M = { l: 46, r: 14, t: 14, b: 34 };
  let hoverFrame = null;

  function geometry() {
    const w = chart.clientWidth;
    const h = chart.clientHeight;
    const lo = Math.min.apply(null, scores);
    const yMin = Math.max(0, Math.floor((lo - 0.02) * 20) / 20);
    return { w, h, yMin, yMax: 1.0, pw: w - M.l - M.r, ph: h - M.t - M.b };
  }
  const xOf = (g, f) => M.l + (n === 1 ? 0 : ((f - 1) / (n - 1)) * g.pw);
  const yOf = (g, v) => M.t + (1 - (v - g.yMin) / (g.yMax - g.yMin)) * g.ph;

  function drawChart() {
    const dpr = window.devicePixelRatio || 1;
    const w = chart.clientWidth;
    const h = chart.clientHeight;
    if (!w || !h) return;
    chart.width = w * dpr;
    chart.height = h * dpr;
    const ctx = chart.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const g = geometry();

    ctx.font = "12px Arial, sans-serif";
    ctx.fillStyle = "#666";
    ctx.strokeStyle = "#e3e3e3";
    ctx.lineWidth = 1;

    // y grid + labels
    const steps = 4;
    for (let i = 0; i <= steps; i++) {
      const v = g.yMin + ((g.yMax - g.yMin) * i) / steps;
      const y = yOf(g, v);
      ctx.beginPath();
      ctx.moveTo(M.l, y);
      ctx.lineTo(w - M.r, y);
      ctx.stroke();
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(v.toFixed(2), M.l - 6, y);
    }
    // x labels
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    const ticks = Math.min(8, n);
    for (let i = 0; i < ticks; i++) {
      const f = ticks === 1 ? 1 : Math.round(1 + ((n - 1) * i) / (ticks - 1));
      ctx.fillText(String(f), xOf(g, f), h - M.b + 8);
    }
    ctx.fillText("Frame", M.l + g.pw / 2, h - 14);

    // line
    ctx.strokeStyle = "#6d56d6";
    ctx.lineWidth = 2;
    ctx.beginPath();
    scores.forEach((s, i) => {
      const x = xOf(g, i + 1),
        y = yOf(g, s);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // suggested dots
    ctx.fillStyle = "#2e9e5b";
    suggestedFrames.forEach((f) => {
      ctx.beginPath();
      ctx.arc(xOf(g, f), yOf(g, scores[f - 1]), 5, 0, Math.PI * 2);
      ctx.fill();
    });

    // hover + selected markers
    if (hoverFrame) {
      ctx.strokeStyle = "rgba(0,0,0,0.25)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(xOf(g, hoverFrame), M.t);
      ctx.lineTo(xOf(g, hoverFrame), M.t + g.ph);
      ctx.stroke();
    }
    const sx = xOf(g, selected),
      sy = yOf(g, scores[selected - 1]);
    ctx.strokeStyle = "#111";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(sx, M.t);
    ctx.lineTo(sx, M.t + g.ph);
    ctx.stroke();
    ctx.fillStyle = "#111";
    ctx.beginPath();
    ctx.arc(sx, sy, 5, 0, Math.PI * 2);
    ctx.fill();
  }

  function frameAt(ev) {
    const rect = chart.getBoundingClientRect();
    const g = geometry();
    const x = ev.clientX - rect.left;
    const frac = (x - M.l) / g.pw;
    return clamp(Math.round(1 + frac * (n - 1)));
  }

  chart.addEventListener("click", (ev) => {
    if (!busy) select(frameAt(ev));
  });
  chart.addEventListener("mousemove", (ev) => {
    hoverFrame = frameAt(ev);
    hint.textContent =
      "Frame " +
      hoverFrame +
      " — SSIM " +
      scores[hoverFrame - 1].toFixed(3) +
      " (click to select)";
    drawChart();
  });
  chart.addEventListener("mouseleave", () => {
    hoverFrame = null;
    hint.textContent =
      "Click the chart to select a frame. Green dots are suggestions.";
    drawChart();
  });
  window.addEventListener("resize", drawChart);

  /* ---------- controls ---------- */
  slider.addEventListener("input", () => {
    if (!busy) select(Number(slider.value));
  });
  numberInput.addEventListener("change", () => {
    const v = Number(numberInput.value);
    select(Number.isFinite(v) && v >= 1 ? v : selected);
  });
  candidates.forEach((c) =>
    c.addEventListener("click", () => {
      if (!busy) select(Number(c.dataset.frame));
    }),
  );

  function setBusy(on) {
    busy = on;
    detectBtn.disabled = on;
    slider.disabled = on;
    numberInput.disabled = on;
    candidates.forEach((c) => (c.disabled = on));
  }

  detectBtn.addEventListener("click", async () => {
    runError.textContent = "";
    setBusy(true);
    progress.show();
    progress.set(0, "Starting detection…");
    try {
      const res = await fetch("/run/" + data.jobId, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ frame: selected }),
      });
      const body = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(body.error || "Could not start detection.");
      const s = await progress.poll(data.jobId, 0, 1);
      window.location.href = s.redirect;
    } catch (err) {
      progress.hide();
      setBusy(false);
      runError.textContent = err.message;
    }
  });

  window.addEventListener("pageshow", () => {
    progress.hide();
    setBusy(false);
  });

  select(selected);
})();
