(function () {
  const input = document.getElementById("imageInput");
  const chooseBtn = document.getElementById("chooseBtn");
  const startBtn = document.getElementById("startBtn");
  const form = document.getElementById("uploadForm");
  const nameEl = document.getElementById("selectedFileName");
  const warning = document.getElementById("uploadWarning");
  const progress = StenosisProgress.create(
    document.getElementById("progressBox"),
  );

  const ALLOWED = ["jpg", "jpeg", "png", "ima"];
  const UPLOAD_SHARE = 30; // upload = first 30% of the bar, server processing = the rest

  const ext = (name) =>
    name.includes(".") ? name.split(".").pop().toLowerCase() : "";

  chooseBtn.addEventListener("click", () => input.click());

  input.addEventListener("change", () => {
    warning.textContent = "";
    nameEl.textContent = input.files.length
      ? input.files[0].name
      : "No file selected";
  });

  function lock(on) {
    startBtn.disabled = on;
    chooseBtn.disabled = on;
    startBtn.textContent = on ? "Processing…" : "Start";
  }

  function fail(message) {
    progress.hide();
    lock(false);
    warning.textContent = message;
  }

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    warning.textContent = "";

    const file = input.files[0];
    if (!file) return fail("Please choose an image file first.");
    if (!ALLOWED.includes(ext(file.name)))
      return fail("File format must be JPG, JPEG, PNG, or IMA.");

    lock(true);
    progress.show();
    progress.set(0, "Uploading file…");

    const fd = new FormData();
    fd.append("image", file);

    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/upload");

    xhr.upload.onprogress = (ev) => {
      if (!ev.lengthComputable) return;
      const frac = ev.loaded / ev.total;
      progress.set(
        UPLOAD_SHARE * frac,
        "Uploading file… " + Math.round(frac * 100) + "%",
      );
    };

    xhr.onload = async () => {
      let data = {};
      try {
        data = JSON.parse(xhr.responseText);
      } catch (_) {}
      if (xhr.status !== 200) return fail(data.error || "Upload failed.");

      try {
        const s = await progress.poll(
          data.job_id,
          UPLOAD_SHARE,
          (100 - UPLOAD_SHARE) / 100,
        );
        window.location.href = s.redirect;
      } catch (err) {
        fail(err.message);
      }
    };
    xhr.onerror = () => fail("Network error during upload. Please try again.");
    xhr.send(fd);
  });

  // Restore the form when the page is shown again via the Back button
  window.addEventListener("pageshow", () => {
    progress.hide();
    lock(false);
  });
})();
