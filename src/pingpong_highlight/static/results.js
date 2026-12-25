// Classic deferred feature module; shared session bindings are declared in core.js.
function jobStage(job) {
  if (job.stage?.startsWith("exporting-point-")) {
    return t("stage.exportingPoint", { number: job.stage.split("-").at(-1) });
  }
  return stageKeys[job.stage] ? t(stageKeys[job.stage]) : job.stage || t("stage.waiting");
}

function triggerDownload(url, filename) {
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
}

async function shareOrSave(button) {
  const generation = authGeneration;
  const userId = currentUser?.id;
  const signal = requestController.signal;
  const path = button.dataset.url;
  const filename = button.dataset.filename || `${t("recording.reelFile")}.mp4`;
  const fallbackUrl = fileAccessUrl(path, { download: true });
  if (!navigator.share) {
    triggerDownload(fallbackUrl, filename);
    return;
  }

  const releaseLanguageSwitch = lockLanguageSwitch();
  button.disabled = true;
  setText(button, "result.preparingShare");
  try {
    const response = await apiFetch(path, { signal });
    const blob = await response.blob();
    if (!sessionIsCurrent(generation, userId)) return;
    const file = new File([blob], filename, { type: blob.type || "video/mp4" });
    if (navigator.canShare && !navigator.canShare({ files: [file] })) {
      triggerDownload(fallbackUrl, filename);
      return;
    }
    await navigator.share({
      files: [file],
      title: t("result.shareTitle"),
    });
  } catch (error) {
    if (!isAborted(error) && sessionIsCurrent(generation, userId)) {
      if (!(await handleAuthorizationError(error, generation))) {
        triggerDownload(fallbackUrl, filename);
      }
    }
  } finally {
    releaseLanguageSwitch();
    if (sessionIsCurrent(generation, userId) && button.isConnected) {
      button.disabled = false;
      setText(button, "result.shareSave");
    }
  }
}

function candidateTimestamp(value) {
  if (!Number.isFinite(value) || value < 0) return t("candidate.unknown");
  const ms = Math.round(value * 1000);
  return `${Math.floor(ms / 60000)}:${(ms % 60000 / 1000).toFixed(3).padStart(6, "0")}`;
}

function candidateRange(start, end) {
  return Number.isFinite(start) && Number.isFinite(end) && start >= 0 && end > start
    ? `${candidateTimestamp(start)}–${candidateTimestamp(end)}`
    : t("candidate.unknown");
}

function pointFileNumber(file) {
  const match = /^(?:(?:point|highlight)_(\d+)_rank_\d+|clip_(\d+))\.mp4$/i.exec(file.name);
  return match ? Number(match[1] || match[2]) : null;
}

function pointResultFiles(files) {
  return files.filter((file) => file.kind === "point" || file.kind === "clip" ||
    (file.kind == null && pointFileNumber(file) !== null));
}

function renderCandidateReview(result, jobId) {
  const points = Array.isArray(result.points) ? result.points : [];
  const candidates = Array.isArray(result.candidates) ? result.candidates : [];
  const files = pointResultFiles(Array.isArray(result.files) ? result.files : []);
  const rallyKey = (point) => Number.isFinite(point.rally_start) && Number.isFinite(point.rally_end)
    ? `${Math.round(point.rally_start * 1000)}:${Math.round(point.rally_end * 1000)}`
    : null;
  const selectedRallies = new Set(points.map(rallyKey).filter((key) => key !== null));
  const byNumber = new Map(files.map((file, index) => [pointFileNumber(file) || index + 1, file]));
  const numbers = [...new Set([...points.map((_, index) => index + 1), ...byNumber.keys()])]
    .sort((left, right) => left - right);
  const rows = [
    ...numbers.map((number) => ({ point: points[number - 1] || {}, number, file: byNumber.get(number) })),
    ...candidates.flatMap((candidate, index) =>
      candidate.selection !== "selected" || !selectedRallies.has(rallyKey(candidate))
        ? [{ point: {}, candidate, number: index + 1 }]
        : []),
  ];
  if (!rows.length) return "";
  const seconds = (value) => Number.isFinite(value) && value >= 0
    ? t("candidate.seconds", { value: value.toFixed(3) })
    : t("candidate.unknown");
  const rowData = rows.map(({ point, candidate, number, file }) => {
    const rawStart = point.clip_start ?? point.start;
    const rawEnd = point.clip_end ?? point.end;
    const rallyStart = candidate?.rally_start ?? point.rally_start;
    const rallyEnd = candidate?.rally_end ?? point.rally_end;
    const cut = candidateRange(rawStart, rawEnd);
    const rally = candidateRange(rallyStart, rallyEnd);
    const hasBounds = cut !== t("candidate.unknown") && rally !== t("candidate.unknown")
      && rawStart <= rallyStart && rallyEnd <= rawEnd;
    const params = {
      before: seconds(point.pre_context_seconds ?? (hasBounds ? rallyStart - rawStart : null)),
      after: seconds(point.post_context_seconds ?? (hasBounds ? rawEnd - rallyEnd : null)),
    };
    const sourceRange = cut !== t("candidate.unknown");
    const rallyRange = rally !== t("candidate.unknown");
    const url = file?.url || ((sourceRange || rallyRange) ? `/api/jobs/${encodeURIComponent(jobId)}/source` : null);
    const label = t(candidate ? "candidate.entry" : "result.pointDownload", { number });
    const marked = !candidate && result.garmin?.markers?.some(
      mark => mark.status === "selected" && mark.rank === point.rank
    );
    return {
      label: marked ? t("watch.rally", { label }) : label,
      cut, rally, padding: t("candidate.paddingValues", params),
      url: url ? fileAccessUrl(url) : "",
      download: file?.url ? fileAccessUrl(file.url, { download: true }) : "",
      from: file ? null : sourceRange ? rawStart : rallyRange ? rallyStart : null,
      to: file ? null : sourceRange ? rawEnd : rallyRange ? rallyEnd : null,
      sourceOnly: !file && !sourceRange && rallyRange,
    };
  });
  return `<details class="candidate-review">
    <summary>${t("candidate.heading", { count: rows.length })}</summary>
    <div class="candidate-body">
      <ul class="candidate-list" aria-label="${t("candidate.select")}">${rowData.map((entry, index) =>
        `<li><button type="button" data-candidate-pick="${index}" aria-pressed="false">
          <strong>${entry.label}</strong>
          <span><small>${t("candidate.sourceRange")}</small>${entry.cut}</span>
          <span><small>${t("candidate.rallyRange")}</small>${entry.rally}</span>
          <span><small>${t("candidate.padding")}</small>${entry.padding}</span>
        </button></li>`).join("")}</ul>
      <dl class="candidate-facts">
        <div><dt>${t("candidate.sourceRange")}</dt><dd data-candidate-cut></dd></div>
        <div><dt>${t("candidate.rallyRange")}</dt><dd data-candidate-rally></dd></div>
        <div><dt>${t("candidate.padding")}</dt><dd data-candidate-padding></dd></div>
      </dl>
      <p class="candidate-note" data-candidate-note hidden>${t("candidate.noCut")}</p>
      <div class="candidate-actions">
        <button type="button" class="candidate-play secondary" hidden>${t("candidate.open")}</button>
        <a class="candidate-download button" download hidden>${t("candidate.download")}</a>
      </div>
      <video controls preload="metadata" playsinline hidden></video>
      <p class="candidate-note" data-candidate-error role="status" hidden>${t("candidate.videoError")}</p>
      <template data-candidate-data>${escapeHtml(JSON.stringify(rowData))}</template>
    </div>
  </details>`;
}

function bindCandidateReview(job) {
  const panel = job.querySelector(".candidate-review");
  if (!panel) return;
  const data = JSON.parse(panel.querySelector("[data-candidate-data]").content.textContent);
  const list = panel.querySelector(".candidate-list");
  const note = panel.querySelector("[data-candidate-note]");
  const error = panel.querySelector("[data-candidate-error]");
  const video = panel.querySelector("video");
  const play = panel.querySelector(".candidate-play");
  const download = panel.querySelector(".candidate-download");
  let selected;
  const stop = () => {
    if (video.hasAttribute("src")) {
      video.pause();
      video.removeAttribute("src");
      video.load();
    }
    video.hidden = true;
    error.hidden = true;
  };
  const select = (button) => {
    stop();
    selected = data[Number(button.dataset.candidatePick)];
    list.querySelector('[aria-pressed="true"]')?.setAttribute("aria-pressed", "false");
    button.setAttribute("aria-pressed", "true");
    for (const key of ["cut", "rally", "padding"]) {
      panel.querySelector(`[data-candidate-${key}]`).textContent = selected[key];
    }
    note.hidden = !selected.sourceOnly;
    play.hidden = !selected.url;
    download.hidden = !selected.download;
    if (selected.download) download.href = selected.download;
    else download.removeAttribute("href");
    video.setAttribute("aria-label", selected.label);
  };
  list.addEventListener("click", (event) => {
    const button = event.target.closest("[data-candidate-pick]");
    if (button) select(button);
  });
  panel.addEventListener("toggle", () => { if (!panel.open) stop(); });
  play.addEventListener("click", () => {
    error.hidden = true;
    video.hidden = false;
    job.querySelector(".result-panel video")?.pause();
    if (video.getAttribute("src") !== selected.url || video.error) video.src = selected.url;
    if (video.readyState >= 1 && selected.from !== null) video.currentTime = selected.from;
    video.play().catch((failure) => {
      if (failure.name !== "AbortError") error.hidden = false;
    });
  });
  video.addEventListener("loadedmetadata", () => {
    if (selected.from !== null) video.currentTime = selected.from;
  });
  video.addEventListener("timeupdate", () => {
    if (selected.to !== null && video.currentTime >= selected.to && !video.paused) video.pause();
  });
  video.addEventListener("error", () => { if (video.hasAttribute("src")) error.hidden = false; });
  select(list.querySelector("button"));
}

function renderResultPanel(result, jobId, sourceName) {
  const files = Array.isArray(result?.files) ? result.files : [];
  const reel = files.find((file) => file.kind === "reel");
  const pointFiles = pointResultFiles(files);
  const analysis = files.find((file) => file.kind === "analysis");
  const pointLinks = pointFiles
    .map((file, index) => {
      const url = fileAccessUrl(file.url, { download: true });
      return `<a href="${escapeHtml(url)}" download>${t("result.pointDownload", { number: pointFileNumber(file) || index + 1 })}</a>`;
    })
    .join("");
  const analysisLink = analysis
    ? `<a href="${escapeHtml(fileAccessUrl(analysis.url, { download: true }))}" download>${t("result.analysis")}</a>`
    : "";

  if (!reel) {
    return pointLinks || analysisLink ? `<div class="downloads">${pointLinks}${analysisLink}</div>` : "";
  }

  const previewUrl = fileAccessUrl(reel.url);
  const downloadUrl = fileAccessUrl(reel.url, { download: true });
  const webShareAvailable = typeof navigator.share === "function";
  const shareAction = webShareAvailable
    ? `<button class="share-button" type="button" data-url="${escapeHtml(reel.url)}" data-filename="${escapeHtml(reel.download_name || "")}">${t("result.shareSave")}</button>`
    : "";
  const saveHint = webShareAvailable
    ? t("result.mobileSaveHint")
    : t("result.downloadSaveHint");
  const open = expandedResultJobIds.has(jobId) ? " open" : "";
  return `<div class="job-reel"><a class="quick-download" href="${escapeHtml(downloadUrl)}" download>${t("result.downloadMp4")}</a><details class="result-panel" data-result-job-id="${escapeHtml(jobId)}"${open}>
    <summary class="reel-heading">
      <span class="sr-only">${escapeHtml(t("result.srLabel", { source: sourceName }))}</span>
      <span class="reel-toggle-label"><span class="reel-toggle-closed">${t("workspace.play")}</span><span class="reel-toggle-open">${t("result.collapse")}</span></span>
      <i class="reel-toggle-icon" aria-hidden="true"></i>
    </summary>
    <div class="result-panel-body">
      <video controls playsinline preload="metadata" aria-label="${escapeHtml(t("result.previewLabel", { source: sourceName }))}">
        <source data-src="${escapeHtml(previewUrl)}" type="video/mp4" />
      </video>
      <div class="result-actions">
        <a class="result-primary" href="${escapeHtml(downloadUrl)}" download>${t("result.downloadMp4")}</a>
        ${shareAction}
      </div>
      <p class="save-hint">${saveHint}</p>
      <details class="more-files">
        <summary>${t("result.moreFiles")}</summary>
        <div class="downloads">${pointLinks}${analysisLink}</div>
      </details>
    </div>
  </details></div>`;
}


function jobOwnerName(job) {
  return (
    job.owner?.display_name ||
    job.owner?.username ||
    job.owner_username ||
    job.username ||
    job.user?.display_name ||
    job.user?.username ||
    job.user_id ||
    t("common.unknownUser")
  );
}

function jobSourceName(job) {
  const source = job.source_type || job.source_kind || job.source;
  if (typeof source === "string") {
    if (source.toLowerCase().includes("drive")) return "Google Drive";
    if (source.toLowerCase().includes("upload")) return t("common.deviceUpload");
    return source;
  }
  return job.drive_import_id ? "Google Drive" : t("common.deviceUpload");
}

function formatDateTime(value) {
  const date = new Date(value);
  if (!Number.isFinite(date.getTime())) return "";
  return date.toLocaleString(i18n.locale(), {
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function renderJobControls(job, { admin = false } = {}) {
  const jobId = escapeHtml(job.id);
  const canRetry = job.status === "failed";
  const canReprocess = job.status === "completed" || job.status === "failed";
  const canDelete = job.status !== "processing";
  return `<div class="admin-job-meta">
    ${admin ? `<span><b>${escapeHtml(jobOwnerName(job))}</b><small>${escapeHtml(jobSourceName(job))}${job.created_at ? ` · ${escapeHtml(formatDateTime(job.created_at))}` : ""}</small></span>` : ""}
    <span class="admin-job-actions">
      <a href="${escapeHtml(fileAccessUrl(`/api/jobs/${jobId}/source`, { download: true }))}" download>${t("job.downloadSource")}</a>
      ${canRetry ? `<button type="button" data-job-action="retry" data-job-id="${jobId}">${t("job.retry")}</button>` : ""}
      ${canReprocess ? `<button type="button" data-job-action="reprocess" data-job-id="${jobId}">${t("job.reprocess")}</button>` : ""}
      ${canDelete ? `<button class="danger" type="button" data-job-action="delete" data-job-id="${jobId}">${t("job.delete")}</button>` : ""}
    </span>
  </div>`;
}

const driveArchiveStatus = {
  queued: "desktop.archiveQueued",
  archiving: "desktop.archiveArchiving",
  archived: "desktop.archiveArchived",
  failed: "desktop.archiveFailed",
};

function renderDriveArchive(job) {
  const archive = job.drive_archive;
  if (!archive || !Object.hasOwn(driveArchiveStatus, archive.status)) return "";
  const retry = archive.status === "failed" && job.upload_id
    ? `<button class="text-button" type="button" data-retry-drive-archive="${escapeHtml(job.upload_id)}">${t("desktop.archiveRetry")}</button>`
    : "";
  const error = archive.status === "failed" && archive.error
    ? `<span class="job-archive-error">${escapeHtml(archive.error)}</span>` : "";
  const receipt = archive.status === "archived" &&
    /^https:\/\/drive\.google\.com\/file\/d\/[A-Za-z0-9_-]{5,160}\/view$/.test(archive.web_view_link) &&
    archive.filename
    ? `<span class="job-archive-receipt"><span>${escapeHtml(archive.filename)}</span>
        <a href="${escapeHtml(archive.web_view_link)}" target="_blank" rel="noopener noreferrer">${t("desktop.archiveLink")}</a></span>`
    : "";
  return `<div class="job-archive" data-state="${archive.status}">
    <span>${t(driveArchiveStatus[archive.status])}</span>${retry}${error}${receipt}
    <span class="archive-feedback" role="status" hidden></span>
  </div>`;
}

function workflowState(job, hasPreview, pointCount) {
  const archive = job.drive_archive?.status;
  let current = "queued";
  let failure = false;
  let skipPreview = false;
  if (job.status === "failed") {
    current = job.stage === "editing-point-reel" ? "preview" : "failed";
    failure = true;
  } else if (job.status === "processing") {
    current = ["editing-point-reel", "completed"].includes(job.stage) ? "preview" : "editing";
  } else if (job.status === "completed") {
    skipPreview = !hasPreview && pointCount === 0;
    failure = !hasPreview && !skipPreview;
    if (failure) current = "preview";
    else if (!archive || archive === "archived") current = "done";
    else {
      current = "archive";
      failure = archive === "failed";
    }
  }
  return { current, failure, skipPreview };
}

function renderJobWorkflow(job, phase) {
  const steps = ["queued", "editing", "preview"];
  if (job.drive_archive) steps.push("archive");
  steps.push("done");
  const activeIndex = steps.indexOf(phase.current);
  return `<ol class="job-workflow" aria-label="${t("workflow.label")}">${steps.map((step, index) => {
    const state = index === activeIndex ? (phase.failure ? "failed" : "current")
      : index < activeIndex ? "complete" : "pending";
    const label = step === "preview" && phase.skipPreview ? "workflow.skipped"
      : step === "preview" && state === "failed" ? "workflow.previewFailed"
      : `workflow.${step}`;
    return `<li data-state="${state}"${index === activeIndex ? ' aria-current="step"' : ""}>
      ${state === "complete" && !(step === "preview" && phase.skipPreview)
        ? `<span class="sr-only">${t("workflow.doneMarker")} </span>` : ""}
      ${t(label)}
    </li>`;
  }).join("")}</ol>`;
}

async function retryDriveArchive(button) {
  const generation = authGeneration;
  const message = button.closest(".job-archive").querySelector(".archive-feedback");
  button.disabled = true;
  message.hidden = true;
  try {
    const response = await apiFetch(`/api/uploads/${encodeURIComponent(button.dataset.retryDriveArchive)}/drive-archive/retry`, {
      method: "POST",
    });
    const archive = await response.json();
    if (!sessionIsCurrent(generation)) return;
    const key = driveArchiveStatus[archive.status];
    if (key) {
      setText(message, key);
      message.hidden = false;
    }
    await loadActivity();
    if (button.isConnected) button.disabled = false;
  } catch (error) {
    if (!(await handleAuthorizationError(error, generation)) && sessionIsCurrent(generation)) {
      setText(message, "desktop.archiveRetryError");
      message.hidden = false;
      button.disabled = false;
    }
  }
}

function jobDisplayTitle(job) {
  const name = job.display_title || t("recording.title");
  if (!job.recording_date) return job.recording_time && !job.display_title
    ? t("recording.titleWithTime", { time: job.recording_time }) : name;
  const day = job.recording_date.replaceAll("-", "/");
  return job.recording_time ? `${day} ${job.recording_time}` : `${day} · ${name}`;
}

// Studio exports fast-start MP4s. Decode a single frame from a bounded prefix,
// never attach the full video to a collapsed player.
async function drawJobThumbnail(canvas, signal) {
  const maxBytes = 512 * 1024;
  const response = await apiFetch(canvas.dataset.preview, {
    headers: { Range: `bytes=0-${maxBytes - 1}` }, signal, redirect: "error",
  });
  const length = Number(response.headers.get("Content-Length"));
  if (response.status !== 206 || !(length > 0 && length <= maxBytes) ||
      !response.headers.get("Content-Range")?.startsWith(`bytes 0-${length - 1}/`) ||
      !response.headers.get("Content-Type")?.startsWith("video/")) {
    await response.body?.cancel();
    throw new Error("Invalid thumbnail range");
  }
  const bytes = await response.blob();
  if (signal.aborted || !canvas.isConnected) return;
  const video = document.createElement("video");
  const url = URL.createObjectURL(bytes);
  video.muted = true;
  video.playsInline = true;
  try {
    const loaded = await new Promise(resolve => {
      const finish = (event) => {
        clearTimeout(timer);
        signal.removeEventListener("abort", finish);
        resolve(event?.type === "seeked");
      };
      const timer = setTimeout(finish, 6000);
      signal.addEventListener("abort", finish, { once: true });
      // Chromium can still draw transparent pixels at loadeddata. Wait for the first seek.
      video.onloadeddata = () => { video.currentTime = 0.001; };
      video.onseeked = video.onerror = finish;
      video.src = url;
    });
    if (!loaded || signal.aborted || !canvas.isConnected) {
      canvas.remove();
      return;
    }
    const scale = Math.max(canvas.width / video.videoWidth, canvas.height / video.videoHeight);
    const w = video.videoWidth * scale, h = video.videoHeight * scale;
    canvas.getContext("2d").drawImage(video, (canvas.width - w) / 2, (canvas.height - h) / 2, w, h);
    canvas.dataset.ready = "true";
  } finally {
    video.removeAttribute("src");
    video.load();
    URL.revokeObjectURL(url);
  }
}

let jobThumbnailObserver;
function observeJobThumbnails() {
  if (!window.IntersectionObserver) return;
  if (!jobThumbnailObserver) {
    const signal = requestController.signal;
    const waiting = new Set();
    let active = 0;
    function pump() {
      while (active < 2 && waiting.size && !signal.aborted) {
        const canvas = waiting.values().next().value;
        waiting.delete(canvas);
        observer.unobserve(canvas);
        if (!canvas.isConnected) continue;
        active++;
        drawJobThumbnail(canvas, signal).catch(() => {
          // Keep the normal play and download actions available on preview failure.
          canvas.remove();
        }).finally(() => {
          active--;
          pump();
        });
      }
    }
    const observer = new IntersectionObserver(entries => {
      for (const entry of entries) {
        if (entry.isIntersecting) waiting.add(entry.target);
        else waiting.delete(entry.target);
      }
      pump();
    });
    jobThumbnailObserver = observer;
    signal.addEventListener("abort", () => {
      observer.disconnect();
      waiting.clear();
      jobThumbnailObserver = null;
    }, { once: true });
  }
  for (const canvas of elements.jobList.querySelectorAll(".job-thumbnail:not([data-observed])")) {
    canvas.dataset.observed = "true";
    jobThumbnailObserver.observe(canvas);
  }
}

function recordingGroupLabel(day) {
  if (!day) return t("recording.unknownDate");
  const date = new Date(`${day}T00:00:00Z`);
  const value = new Intl.DateTimeFormat(i18n.locale(), { dateStyle: "long", timeZone: "UTC" })
    .format(date);
  return t("recording.date", { date: value });
}

function watchSummary(garmin) {
  if (!garmin) return "";
  if (garmin.clock_conflict) return t("watch.conflict");
  const marks = garmin.markers || [];
  const pending = marks.filter(mark => mark.status !== "selected");
  const selected = t("watch.selected", { selected: marks.length - pending.length, total: marks.length });
  const times = pending.map(mark => formatDuration(mark.offset)).join(", ");
  return times ? selected + " · " + t("watch.review", { times }) : selected;
}

function renderJob(job, { admin = false } = {}) {
  const jobId = String(job.id);
  const result = job.result;
  const title = jobDisplayTitle(job);
  const progress = Math.round((Number(job.progress) || 0) * 100);
  const summary = result?.summary || {};
  const rawPointCount = Number(summary?.point_count ?? summary?.highlight_count ?? 0);
  const pointCount = Number.isFinite(rawPointCount) ? Math.max(0, Math.round(rawPointCount)) : 0;
  const files = Array.isArray(result?.files) ? result.files : [];
  const reel = files.find((file) => file.kind === "reel");
  const hasPreview = Boolean(reel);
  const preview = !admin && job.status === "completed" && (reel || pointResultFiles(files)[0]);
  const thumbnail = preview?.url && window.IntersectionObserver
    ? `<canvas class="job-thumbnail" width="192" height="108" aria-hidden="true" data-preview="${escapeHtml(fileAccessUrl(preview.url))}"></canvas>` : "";
  const caption = job.recording_date && job.recording_time && job.display_title
    ? `<small>${escapeHtml(job.display_title)}</small>` : "";
  const phase = workflowState(admin ? { ...job, drive_archive: null } : job, hasPreview, pointCount);
  const canCut = !admin && result && ["completed", "failed"].includes(job.status)
    && Number.isInteger(job.candidate_count);
  const waiting = canCut && !hasPreview && job.status === "completed";
  const statusText = waiting ? t("cuts.waiting") : phase.current === "archive"
    ? t(phase.failure ? "desktop.archiveFailed" : job.drive_archive.status === "queued"
      ? "desktop.archiveQueued" : "workflow.archiving")
    : phase.failure
      ? t(job.status !== "failed" ? "workflow.previewFailed" : "job.statusFailed")
      : t({ done: "job.statusComplete", queued: "job.statusQueued", editing: "job.statusProcessing",
        preview: "workflow.preview" }[phase.current]);
  const statusClass = phase.failure ? "failed" : phase.current === "done" ? "completed"
    : phase.current === "queued" ? "queued" : "processing";
  const details = job.error || (phase.current === "preview" && phase.failure ? result?.warnings?.join(" · ") : "")
    || (waiting ? t("cuts.hint") : result && !pointCount ? t("job.summaryNoPoints") : "");
  const stats = waiting ? "" : result
    ? `<div class="job-stats"><span>${t(pointCount === 1 ? "job.statPoints.one" : "job.statPoints.other", { count: `<b>${pointCount}</b>` })}</span>${summary.reel_duration ? `<span>${t("job.statReel", { duration: `<b>${formatDuration(summary.reel_duration)}</b>` })}</span>` : ""}<span>${t("job.statSource", { duration: `<b>${formatDuration(result.media?.duration)}</b>` })}</span></div>`
    : "";
  const archive = admin ? "" : renderDriveArchive(job);
  const review = !admin && isAdmin() && job.status === "completed"
    ? `<div class="result-actions review-actions"><button class="text-button" type="button" data-annotation-launch data-job-id="${escapeHtml(jobId)}" data-source-name="${escapeHtml(title)}">${t("annotation.open")}</button><a href="${HC.url(`/static/review/index.html?job=${encodeURIComponent(jobId)}`)}">${t("annotation.assistedReview")}</a></div>`
    : "";
  const resultPanel = result ? renderResultPanel(result, jobId, title) : "";
  const automated = result?.files?.find(f => f.kind === "reference" && f.name.endsWith("_points_reel.mp4"));
  const candidateReview = canCut
    ? `<div class="cut-launch">
         <button type="button" data-review-cuts="${escapeHtml(jobId)}" data-rendered="${Number(result.cut_revision || 0)}">${t("cuts.open", { n: job.candidate_count })}</button>
         <a href="${fileAccessUrl(`/api/jobs/${encodeURIComponent(jobId)}/cuts/export`)}" download>${t("cuts.export")}</a>
         ${automated ? `<a href="${escapeHtml(fileAccessUrl(automated.url, { download: true }))}" download>${t("cuts.auto")}</a>` : ""}
       </div>` + (!result.review_first && !result.cut_revision ? renderCandidateReview(result, jobId) : "")
    : result && !admin ? renderCandidateReview(result, jobId) : "";
  const workflow = admin || waiting ? "" : renderJobWorkflow(job, phase);
  const progressBar =
    job.status === "processing" || job.status === "queued"
      ? `<div class="job-progress-meta"><span>${escapeHtml(jobStage(job))}</span><b>${progress}%</b></div><div class="job-progress"><span style="width:${progress}%"></span></div>`
      : "";
  return `<article class="job ${escapeHtml(job.status)}" data-job-id="${escapeHtml(jobId)}" data-workflow-state="${phase.failure ? "failed" : phase.current === "done" ? "ready" : "active"}">
    <div class="job-title"><div class="job-heading"><strong>${escapeHtml(title)}</strong>${caption}</div><span class="status ${statusClass}">${statusText}</span>${thumbnail}</div>
    <div class="job-facts">${workflow}${details ? `<p class="job-detail">${escapeHtml(details)}</p>` : ""}${progressBar}${stats}<div class="job-archive-slot" hidden>${archive}</div></div>
    ${result?.garmin ? `<p class="watch-summary">${escapeHtml(watchSummary(result.garmin))}</p>` : ""}
    ${resultPanel}
    ${candidateReview}
    <div class="job-tools">
      ${review}
      ${job.status === "failed" ? `<button type="button" data-job-action="retry" data-job-id="${escapeHtml(jobId)}">${t("job.retry")}</button>` : ""}
      <details class="job-more"><summary>${t("workspace.more")}</summary>${renderJobControls(job, { admin })}</details>
    </div>
  </article>`;
}

function createJobElement(job) {
  const template = document.createElement("template");
  template.innerHTML = renderJob(job).trim();
  const element = template.content.firstElementChild;
  const archiveSlot = element.querySelector(".job-archive-slot");
  archiveSlot.hidden = !archiveSlot.firstElementChild;
  bindCandidateReview(element);
  return element;
}

function hydrateResultPanel(panel) {
  const video = panel.querySelector(".result-panel-body > video");
  const source = video?.querySelector("source[data-src]");
  if (!video || !source || source.hasAttribute("src")) return;
  source.src = source.dataset.src;
  video.load();
}

function dehydrateResultPanel(panel) {
  const video = panel.querySelector(".result-panel-body > video");
  const source = video?.querySelector("source[src]");
  if (!video || !source) return;
  video.pause();
  source.removeAttribute("src");
  video.load();
}

function captureResultPanelState(container) {
  return new Map(
    [...container.querySelectorAll(".result-panel[data-result-job-id]")]
      .filter((panel) => panel.open)
      .map((panel) => {
        const video = panel.querySelector(".result-panel-body > video");
        return [panel.dataset.resultJobId, {
          currentTime: Number(video?.currentTime) || 0,
          muted: video?.muted || false,
          paused: video?.paused ?? true,
          playbackRate: Number(video?.playbackRate ?? 1),
          volume: Number(video?.volume ?? 1),
        }];
      }),
  );
}

function restoreResultPanelState(container, states) {
  for (const [jobId, state] of states) {
    const panel = [...container.querySelectorAll(".result-panel[data-result-job-id]")]
      .find((candidate) => candidate.dataset.resultJobId === jobId);
    if (!panel) continue;
    panel.open = true;
    hydrateResultPanel(panel);
    const video = panel.querySelector(".result-panel-body > video");
    if (!video) continue;
    const restorePlayback = () => {
      video.currentTime = state.currentTime;
      video.muted = state.muted;
      video.playbackRate = state.playbackRate;
      video.volume = state.volume;
      if (!state.paused) video.play().catch(() => {});
    };
    if (video.readyState >= 1) restorePlayback();
    else video.addEventListener("loadedmetadata", restorePlayback, { once: true });
  }
}

function renderJobs(jobs) {
  const existingNodes = new Map(
    [...elements.jobList.querySelectorAll(".job[data-job-id]")].map((node) => [node.dataset.jobId, node]),
  );
  const liveJobIds = new Set();
  const expandableJobIds = new Set();

  const groups = new Map(jobs.map((job) => [job.recording_date || "", []]));
  for (const job of jobs) groups.get(job.recording_date || "").push(job);

  const existingGroups = new Map(
    [...elements.jobList.children].map((group) => [group.dataset.recordingDay, group]),
  );
  const days = [...groups.keys()].sort().reverse();
  for (const [groupIndex, day] of days.entries()) {
    const key = day || "unknown";
    const group = existingGroups.get(day) || document.createElement("section");
    let heading = group.firstElementChild;
    if (!heading) {
      group.className = "recording-group";
      group.dataset.recordingDay = day;
      group.setAttribute("aria-labelledby", `recordings-${key}`);
      heading = document.createElement("h4");
      heading.id = `recordings-${key}`;
      group.append(heading);
    }
    const name = recordingGroupLabel(day);
    if (heading.textContent !== name) heading.textContent = name;
    const groupAtIndex = elements.jobList.children[groupIndex];
    if (groupAtIndex !== group) elements.jobList.insertBefore(group, groupAtIndex || null);

    groups.get(day).forEach((job, index) => {
      const jobId = String(job.id);
      const signature = JSON.stringify([i18n.language, isAdmin(), job]);
      liveJobIds.add(jobId);
      if (job.status === "completed" && job.result) expandableJobIds.add(jobId);

      let node = existingNodes.get(jobId);
      if (!node || jobRenderSignatures.get(jobId) !== signature) {
        const replacement = createJobElement(job);
        const previous = jobRenderSignatures.get(jobId);
        if (node && previous) {
          const [language, admin, oldJob] = JSON.parse(previous);
          if (language === i18n.language && admin === isAdmin() &&
              JSON.stringify({ ...oldJob, drive_archive: null }) === JSON.stringify({ ...job, drive_archive: null })) {
            // Polling Drive must not restart a video the owner is already reviewing.
            node.dataset.workflowState = replacement.dataset.workflowState;
            for (const selector of [".status", ".job-workflow", ".job-archive-slot"]) {
              node.querySelector(selector).replaceWith(replacement.querySelector(selector));
            }
          } else {
            node.replaceWith(replacement);
            node = replacement;
          }
        } else {
          node = replacement;
        }
        jobRenderSignatures.set(jobId, signature);
      }

      const nodeAtIndex = group.children[index + 1];
      if (nodeAtIndex !== node) group.insertBefore(node, nodeAtIndex || null);

      const resultPanel = node.querySelector(".result-panel[data-result-job-id]");
      if (resultPanel?.open) hydrateResultPanel(resultPanel);
    });
  }
  for (const [day, group] of existingGroups) if (!groups.has(day)) group.remove();

  existingNodes.forEach((node, jobId) => {
    if (!liveJobIds.has(jobId)) node.remove();
  });
  jobRenderSignatures.forEach((_, jobId) => {
    if (!liveJobIds.has(jobId)) jobRenderSignatures.delete(jobId);
  });
  expandedResultJobIds.forEach((jobId) => {
    if (!expandableJobIds.has(jobId)) expandedResultJobIds.delete(jobId);
  });
  observeJobThumbnails();
}
