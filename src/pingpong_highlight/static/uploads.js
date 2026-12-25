// Classic deferred feature module; shared session bindings are declared in core.js.
function encodeMetadata(value) {
  const bytes = new TextEncoder().encode(value);
  let binary = "";
  for (const byte of bytes) binary += String.fromCharCode(byte);
  return btoa(binary);
}

function resumeKeyHash(value) {
  const text = String(value);
  let first = 0xdeadbeef ^ text.length;
  let second = 0x41c6ce57 ^ text.length;
  for (let index = 0; index < text.length; index += 1) {
    const code = text.charCodeAt(index);
    first = Math.imul(first ^ code, 2654435761);
    second = Math.imul(second ^ code, 1597334677);
  }
  first = Math.imul(first ^ (first >>> 16), 2246822507) ^
    Math.imul(second ^ (second >>> 13), 3266489909);
  second = Math.imul(second ^ (second >>> 16), 2246822507) ^
    Math.imul(first ^ (first >>> 13), 3266489909);
  return `${(first >>> 0).toString(16).padStart(8, "0")}${(second >>> 0)
    .toString(16)
    .padStart(8, "0")}`;
}

function resumeStoragePrefix(userId = currentUser?.id) {
  return `pingpong-upload:v2:${HC.root ? `${resumeKeyHash(HC.root)}:` : ""}${resumeKeyHash(userId || "anonymous")}:`;
}

function fingerprint(file, userId = currentUser?.id) {
  const privateFingerprint = resumeKeyHash(
    `${file.name}\u0000${file.size}\u0000${file.lastModified}`,
  );
  return `${resumeStoragePrefix(userId)}${privateFingerprint}`;
}

function localStorageKeys() {
  try {
    return Array.from({ length: localStorage.length }, (_, index) => localStorage.key(index))
      .filter(Boolean);
  } catch (_) {
    return [];
  }
}

function readLocalStorage(key) {
  try {
    return localStorage.getItem(key);
  } catch (_) {
    return null;
  }
}

function writeLocalStorage(key, value) {
  try {
    localStorage.setItem(key, value);
  } catch (_) {
    // Uploading still works; only browser-side resume discovery is unavailable.
  }
}

function removeLocalStorage(key) {
  try {
    localStorage.removeItem(key);
  } catch (_) {
    // Nothing to remove when browser storage is unavailable.
  }
}

function purgeLegacyResumeKeys() {
  if (HC.root) return;
  const staleKeys = localStorageKeys().filter(
    (key) => key.startsWith("pingpong-upload:") && !key.startsWith("pingpong-upload:v2:"),
  );
  for (const key of staleKeys) removeLocalStorage(key);
  removeLocalStorage("pingpong-upload-token");
}

async function createSession(
  file,
  { signal = requestController.signal, userId = currentUser?.id } = {},
) {
  const metadata = [
    `filename ${encodeMetadata(file.name)}`,
    `workflow ${encodeMetadata("review")}`,
    `filetype ${encodeMetadata(file.type || "application/octet-stream")}`,
  ].join(",");
  const response = await apiFetch("/api/uploads", {
    method: "POST",
    signal,
    headers: {
      "Tus-Resumable": "1.0.0",
      "Upload-Length": String(file.size),
      "Upload-Metadata": metadata,
    },
  });
  const location = response.headers.get("Location");
  if (!location) throw new Error(t("upload.errorLocation"));
  writeLocalStorage(fingerprint(file, userId), location);
  return { location, offset: 0, jobId: null };
}

async function inspectSession(location, file, { signal = requestController.signal } = {}) {
  const response = await apiFetch(location, {
    method: "HEAD",
    signal,
    headers: { "Tus-Resumable": "1.0.0" },
  });
  const length = Number(response.headers.get("Upload-Length"));
  if (length !== file.size) throw new Error(t("upload.errorSize"));
  const value = response.headers.get("Upload-Offset");
  const offset = Number(value);
  if (!/^\d+$/.test(value) || !Number.isSafeInteger(offset) || offset > file.size) {
    throw new Error(t("upload.errorOffset"));
  }
  return { location, offset, jobId: null };
}

async function findOrCreateSession(
  file,
  { signal = requestController.signal, userId = currentUser?.id } = {},
) {
  const fileFingerprint = fingerprint(file, userId);
  const saved = readLocalStorage(fileFingerprint);
  if (saved) {
    try {
      return await inspectSession(saved, file, { signal });
    } catch (error) {
      if (error.status !== 404) throw error;
      removeLocalStorage(fileFingerprint);
    }
  }

  const response = await apiFetch("/api/uploads", { signal });
  const { uploads } = await response.json();
  const matches = uploads.filter(
    (upload) => upload.filename === file.name && upload.size === file.size,
  );
  if (matches.length > 1) {
    throw new Error(t("upload.errorDuplicates", { count: matches.length }));
  }
  if (matches.length === 1) {
    const location = `/api/uploads/${matches[0].id}`;
    const session = await inspectSession(location, file, { signal });
    writeLocalStorage(fileFingerprint, location);
    return session;
  }
  return createSession(file, { signal, userId });
}

async function checksumHeader(blob) {
  if (!globalThis.crypto?.subtle) return null;
  const digest = await crypto.subtle.digest("SHA-256", await blob.arrayBuffer());
  const bytes = new Uint8Array(digest);
  let binary = "";
  for (const byte of bytes) binary += String.fromCharCode(byte);
  return `sha256 ${btoa(binary)}`;
}

// XHR reports bytes handed to the network. Only a PATCH response or HEAD confirms storage.
function patchChunk(location, offset, blob, checksum, signal, onProgress) {
  return new Promise((resolve, reject) => {
    signal.throwIfAborted();
    const request = new XMLHttpRequest();
    request.open("PATCH", HC.url(location));
    request.responseType = "json";
    request.setRequestHeader("Tus-Resumable", "1.0.0");
    request.setRequestHeader("Upload-Offset", String(offset));
    request.setRequestHeader("Content-Type", "application/offset+octet-stream");
    if (checksum) request.setRequestHeader("Upload-Checksum", checksum);
    request.upload.onprogress = ({ loaded }) => onProgress(Math.min(loaded, blob.size));
    request.onload = () => {
      if (request.status !== 204) {
        const error = new Error(request.response?.detail || `${request.status} ${request.statusText}`);
        error.status = request.status;
        reject(error);
        return;
      }
      resolve({
        offset: Number(request.getResponseHeader("Upload-Offset")),
        jobId: request.getResponseHeader("Upload-Job-Id"),
      });
    };
    request.onerror = () => reject(new Error(t("upload.errorChunks")));
    request.onabort = () => reject(new DOMException("Upload cancelled", "AbortError"));
    const abort = () => request.abort();
    signal.addEventListener("abort", abort, { once: true });
    request.onloadend = () => signal.removeEventListener("abort", abort);
    request.send(blob);
  });
}

async function sendChunk(location, offset, file, end, { signal, onProgress }) {
  const blob = file.slice(offset, end);
  const checksum = await checksumHeader(blob);
  let lastError;
  for (const delay of [0, 700, 1800, 4000]) {
    if (delay) await new Promise((resolve) => setTimeout(resolve, delay));
    signal.throwIfAborted();
    try {
      // If a response was lost, reconcile first. A failed HEAD must never trigger a blind PATCH.
      if (lastError) {
        const recovered = await inspectSession(location, file, { signal });
        if (recovered.offset !== offset) return recovered;
      }
      return await patchChunk(location, offset, blob, checksum, signal, onProgress);
    } catch (error) {
      if (isAborted(error)) throw error;
      onProgress(0);
      if (error.status === 401 || error.status === 403 || error.status === 404) throw error;
      lastError = error;
    }
  }
  const recovered = await inspectSession(location, file, { signal });
  if (recovered.offset === offset) throw lastError;
  return recovered;
}

function transferBytes(bytes) {
  return bytes < 1024 ** 2 ? formatBytes(bytes) : `${(bytes / 1024 ** 2).toFixed(1)} MiB`;
}

function setTransferProgress({ sent, confirmed, total, resumedAt, startedAt }) {
  const percent = total && confirmed === total ? 100 : Math.min(99, Math.floor(100 * sent / (total || 1)));
  const elapsed = Math.max(0.001, (performance.now() - startedAt) / 1000);
  elements.transferPercent.textContent = `${percent}%`;
  elements.transferBar.style.width = `${percent}%`;
  const pending = sent === total && confirmed < total;
  setText(elements.transferDetail, pending ? "upload.confirming" : "upload.progress", {
    sent: transferBytes(sent),
    total: transferBytes(total),
    confirmed: transferBytes(confirmed),
    speed: transferBytes((sent - resumedAt) / elapsed),
  });
}

async function acquireWakeLock() {
  try {
    wakeLock = await navigator.wakeLock?.request("screen");
  } catch (_) {
    wakeLock = null;
  }
  return wakeLock;
}

async function releaseWakeLock(lock = wakeLock) {
  try {
    await lock?.release();
  } catch (_) {
    // The browser may already have released it when the tab lost focus.
  }
  if (wakeLock === lock) wakeLock = null;
}

async function uploadSelectedFile(file, { generation, userId, signal }) {
  elements.transferPercent.textContent = "0%";
  elements.transferBar.style.width = "0%";
  setText(elements.transferDetail, "transfer.creatingSession");
  setText(elements.transferLabel, "upload.creatingConnection");
  const session = await findOrCreateSession(file, { signal, userId });
  if (!sessionIsCurrent(generation, userId)) return false;
  let offset = session.offset;
  let jobId = session.jobId;
  let startedAt = performance.now();
  const updateProgress = (loaded = 0) => {
    if (!sessionIsCurrent(generation, userId) || signal.aborted) return;
    setTransferProgress({
      sent: offset + loaded, confirmed: offset, total: file.size, resumedAt: session.offset, startedAt,
    });
  };
  updateProgress();
  setText(elements.transferLabel, offset ? "upload.continuing" : "upload.sending");

  while (offset < file.size) {
    while (paused && sessionIsCurrent(generation, userId)) {
      const pauseStart = performance.now();
      await new Promise((resolve) => setTimeout(resolve, 250));
      startedAt += performance.now() - pauseStart;
    }
    if (!sessionIsCurrent(generation, userId)) return false;
    const end = Math.min(offset + chunkSize, file.size);
    const result = await sendChunk(session.location, offset, file, end, {
      signal, onProgress: updateProgress,
    });
    if (!sessionIsCurrent(generation, userId)) return false;
    if (result.offset !== end) {
      updateProgress();
      throw new Error(t("upload.errorOffset"));
    }
    offset = result.offset;
    jobId = result.jobId || jobId;
    updateProgress();
  }

  if (!jobId) {
    const response = await apiFetch(session.location, { signal });
    await response.json();
  }
  return sessionIsCurrent(generation, userId);
}

async function startUpload() {
  if (!selectedFiles.length || uploadRunning || !authReady) return;
  const generation = authGeneration;
  const userId = currentUser.id;
  const signal = requestController.signal;
  const total = selectedFiles.length;
  const transferFile = document.querySelector("#transferFile");
  uploadRunning = true;
  paused = false;
  renderUploadSelection();
  elements.videoInput.disabled = true;
  elements.transferPanel.hidden = false;
  elements.pauseButton.hidden = false;
  setText(elements.pauseButton, "transfer.pause");
  setText(elements.transferLabel, "upload.creatingConnection");
  const uploadWakeLock = await acquireWakeLock();

  try {
    for (let current = 1; current <= total && sessionIsCurrent(generation, userId); current += 1) {
      const file = selectedFiles[0];
      setText(transferFile, "desktop.batchCurrent", { current, total, file: file.name });
      if (!await uploadSelectedFile(file, { generation, userId, signal })) return;
      selectedFiles.shift();
      renderUploadSelection();
      await loadActivity();
    }
    if (!sessionIsCurrent(generation, userId)) return;
    setText(elements.transferLabel, total === 1 ? "upload.delivered" : "desktop.batchDone", { count: total });
    setText(elements.transferDetail, "upload.queuedDetail");
  } catch (error) {
    if (!isAborted(error) && sessionIsCurrent(generation, userId) &&
        !(await handleAuthorizationError(error, generation))) {
      setText(elements.transferLabel, "upload.paused");
      setText(elements.transferDetail, "upload.pausedDetail", { error: error.message });
    }
  } finally {
    await releaseWakeLock(uploadWakeLock);
    if (sessionIsCurrent(generation, userId)) {
      uploadRunning = false;
      elements.videoInput.disabled = false;
      elements.pauseButton.hidden = true;
      renderUploadSelection();
    }
  }
}
