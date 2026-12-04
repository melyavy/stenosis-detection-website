(function () {
  const data = JSON.parse(document.getElementById("resultData").textContent);
  const dets = data.detections; // already sorted by score, high to low

  const origImg = document.getElementById("origImg");
  const canvas = document.getElementById("resultCanvas");
  const slider = document.getElementById("thrSlider");
  const thrValue = document.getElementById("thrValue");
  const showLabels = document.getElementById("showLabels");
  const summary = document.getElementById("thrSummary");
  const body = document.getElementById("detBody");
  const emptyMsg = document.getElementById("emptyMsg");
  const banner = document.getElementById("frameBanner");
  const anotherFrame = document.getElementById("anotherFrame");
  const expiryNote = document.getElementById("expiryNote");

  slider.min = data.minScore;
  slider.max = 0.95;
  slider.value = data.defaultThreshold;

  const img = new Image();
  let ready = false;

  function threshold() {
    return Number(slider.value);
  }
  function visible() {
    return dets.filter((d) => d.score >= threshold() - 1e-9);
  }

  /* ---------- image + boxes ---------- */
  function draw() {
    if (!ready) return;
    const ctx = canvas.getContext("2d");
    const W = canvas.width,
      H = canvas.height;
    ctx.drawImage(img, 0, 0, W, H);

    const sx = W / data.width,
      sy = H / data.height;
    const lw = Math.max(2, Math.round(W / 300));
    const fs = Math.max(14, Math.round(W / 45));
    ctx.lineWidth = lw;
    ctx.font = "bold " + fs + "px Arial, sans-serif";
    ctx.textBaseline = "alphabetic";

    visible().forEach((d) => {
      const x1 = d.box[0] * sx,
        y1 = d.box[1] * sy;
      const x2 = d.box[2] * sx,
        y2 = d.box[3] * sy;
      ctx.strokeStyle = "#ff2d2d";
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

      if (showLabels.checked) {
        const label = "Stenosis " + d.score.toFixed(2);
        const tw = ctx.measureText(label).width;
        const ty = y1 - 6 < fs ? y2 + fs + 4 : y1 - 6;
        ctx.fillStyle = "rgba(0,0,0,0.65)";
        ctx.fillRect(x1, ty - fs, tw + 8, fs + 6);
        ctx.fillStyle = "#ffe600";
        ctx.fillText(label, x1 + 4, ty);
      }
    });
  }

  /* ---------- table + summary ---------- */
  function renderTable() {
    const vis = visible();
    body.innerHTML = "";
    vis.forEach((d, i) => {
      const tr = document.createElement("tr");
      const w = d.box[2] - d.box[0],
        h = d.box[3] - d.box[1];
      [
        String(i + 1),
        "(" +
          d.box[0] +
          ", " +
          d.box[1] +
          ") – (" +
          d.box[2] +
          ", " +
          d.box[3] +
          ")",
        w + " × " + h,
        (d.score * 100).toFixed(1) + "%",
      ].forEach((text) => {
        const td = document.createElement("td");
        td.textContent = text;
        tr.appendChild(td);
      });
      body.appendChild(tr);
    });

    thrValue.textContent = threshold().toFixed(2);
    summary.textContent =
      "Showing " +
      vis.length +
      " of " +
      dets.length +
      " candidate detection" +
      (dets.length === 1 ? "" : "s") +
      " at threshold " +
      threshold().toFixed(2) +
      ".";

    if (vis.length === 0) {
      emptyMsg.hidden = false;
      emptyMsg.textContent = dets.length
        ? "No stenosis detected at this threshold. Lower the slider to see lower-confidence candidates."
        : "No stenosis detected in this image.";
    } else {
      emptyMsg.hidden = true;
    }
  }

  function refresh() {
    renderTable();
    draw();
  }

  slider.addEventListener("input", refresh);
  showLabels.addEventListener("change", draw);

  /* ---------- frame info (IMA) ---------- */
  if (data.frame && data.frame.n_frames && data.frame.n_frames > 1) {
    const f = data.frame;
    let text = "Frame " + f.frame + " of " + f.n_frames;
    if (f.ssim !== null && f.ssim !== undefined)
      text += " • SSIM vs frame 1: " + f.ssim.toFixed(3);
    text += f.recommended
      ? " • recommended frame"
      : f.suggested
        ? " • suggested frame"
        : " • selected manually";
    banner.textContent = text;
    banner.hidden = false;
  }
  if (data.framesUrl) {
    anotherFrame.href = data.framesUrl;
    anotherFrame.hidden = false;
  }

  /* ---------- downloads ---------- */
  function download(blob, name) {
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = name;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  document.getElementById("dlImage").addEventListener("click", () => {
    canvas.toBlob(
      (blob) => blob && download(blob, "stenosis_result.png"),
      "image/png",
    );
  });

  document.getElementById("dlReport").addEventListener("click", () => {
    const report = {
      generated_at: new Date().toISOString(),
      disclaimer: "Research prototype output. Not a medical diagnosis.",
      model: data.model,
      confidence_threshold: threshold(),
      image: { width: data.width, height: data.height },
      frame: data.frame && data.frame.n_frames > 1 ? data.frame : null,
      detections: visible().map((d, i) => ({
        id: i + 1,
        box_xyxy: d.box,
        confidence: d.score,
      })),
    };
    download(
      new Blob([JSON.stringify(report, null, 2)], { type: "application/json" }),
      "stenosis_report.json",
    );
  });

  /* ---------- expiry notice ---------- */
  if (data.expiresAt) {
    const t = new Date(data.expiresAt * 1000);
    expiryNote.textContent =
      "Your files are deleted automatically at " +
      t.toLocaleString([], { dateStyle: "medium", timeStyle: "short" }) +
      ".";
  }

  /* ---------- load image, then render ---------- */
  img.onload = () => {
    origImg.src = data.imageUrl;
    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;
    ready = true;
    refresh();
  };
  img.onerror = () => {
    emptyMsg.hidden = false;
    emptyMsg.textContent =
      "The image could not be loaded. It may have been deleted.";
  };
  img.src = data.imageUrl;
  renderTable();
})();
