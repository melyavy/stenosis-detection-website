/* Progress bar helper. Uses real values: upload bytes from XHR and server-side
   stage/percent polled from /status/<job_id>. */
(function () {
  function create(root) {
    const fill = root.querySelector("#progressFill");
    const pct = root.querySelector("#progressPct");
    const stage = root.querySelector("#progressStage");
    const track = root.querySelector("#progressTrack");
    const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

    return {
      show() {
        root.hidden = false;
      },
      hide() {
        root.hidden = true;
      },
      set(percent, text) {
        const p = Math.max(0, Math.min(100, percent));
        fill.style.width = p + "%";
        pct.textContent = Math.round(p) + "%";
        track.setAttribute("aria-valuenow", String(Math.round(p)));
        if (text) stage.textContent = text;
      },
      /* Poll the job until it is done. The server percent (0-100) is mapped to
         base + scale * percent so it can follow an upload phase. */
      async poll(jobId, base, scale) {
        base = base || 0;
        scale = scale === undefined ? 1 : scale;
        for (;;) {
          const res = await fetch("/status/" + jobId, { cache: "no-store" });
          if (!res.ok)
            throw new Error(
              "Session expired or job not found. Please upload again.",
            );
          const s = await res.json();
          if (s.state === "error")
            throw new Error(s.error || "Processing failed.");
          this.set(base + scale * s.percent, s.stage);
          if (s.state === "done") {
            this.set(100, "Done");
            return s;
          }
          await sleep(500);
        }
      },
    };
  }

  window.StenosisProgress = { create: create };
})();
