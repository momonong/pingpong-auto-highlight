function renderUploadSelection() {
  const list = document.querySelector("#uploadSelection");
  const count = selectedFiles.length;
  list.hidden = count === 0;
  list.replaceChildren();
  selectedFiles.forEach((file, index) => {
    const row = document.createElement("li");
    const name = document.createElement("span");
    name.textContent = file.name;
    name.title = file.name;
    const size = document.createElement("small");
    size.textContent = formatBytes(file.size);
    const remove = document.createElement("button");
    remove.type = "button";
    remove.dataset.removeSource = String(index);
    remove.className = "icon-button";
    remove.textContent = "×";
    remove.setAttribute("aria-label", t("desktop.removeSource", { file: file.name }));
    remove.disabled = uploadRunning;
    row.append(name, size, remove);
    list.append(row);
  });
  setText(elements.filePrompt, "upload.filePrompt");
  setText(elements.fileMeta, count ? "desktop.batchReady" : "upload.fileMeta", {
    count, size: formatBytes(selectedFiles.reduce((total, file) => total + file.size, 0)),
  });
  setText(elements.uploadButton.querySelector("span"),
    count > 1 ? "desktop.batchUpload" : count === 1 ? "file.uploadThis" : "upload.start", { count },
  );
  elements.uploadButton.disabled = !count || !authReady || uploadRunning;
  elements.dropZone.classList.toggle("selected", count > 0);
}

function selectVideos(files) {
  if (uploadRunning || !files?.length) return;
  openAddFootage();
  const candidates = [...files];
  selectedFiles = candidates.filter((file) => file.size > 0 && (
    file.type.startsWith("video/") || /\.(mp4|mov|m4v|mkv|avi|webm|hevc)$/i.test(file.name)
  ));
  elements.videoInput.value = "";
  const rejected = candidates.length - selectedFiles.length;
  const message = document.querySelector("#uploadSelectionMessage");
  message.hidden = rejected === 0;
  if (rejected) setText(message, "desktop.batchRejected", { count: rejected });
  elements.transferPanel.hidden = true;
  renderUploadSelection();
}

elements.videoInput.addEventListener("change", () => selectVideos(elements.videoInput.files));
document.querySelector("#uploadSelection").addEventListener("click", (event) => {
  const remove = event.target.closest("[data-remove-source]");
  if (!remove || uploadRunning) return;
  const index = Number(remove.dataset.removeSource);
  selectedFiles.splice(index, 1);
  renderUploadSelection();
  const next = document.querySelectorAll("[data-remove-source]")[index] ||
    document.querySelector("[data-remove-source]") || elements.videoInput;
  next.focus();
});

for (const eventName of ["dragenter", "dragover"]) {
  elements.dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    if (!uploadRunning) elements.dropZone.classList.add("dragging");
  });
}

elements.dropZone.addEventListener("dragleave", () => {
  elements.dropZone.classList.remove("dragging");
});

elements.dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  elements.dropZone.classList.remove("dragging");
  selectVideos(event.dataTransfer?.files);
});

elements.uploadButton.addEventListener("click", startUpload);
elements.driveForm.addEventListener("submit", submitDriveLink);
elements.driveUrl.addEventListener("input", updateDriveButton);
elements.pauseButton.addEventListener("click", () => {
  paused = !paused;
  setText(elements.pauseButton, paused ? "transfer.resume" : "transfer.pause");
  setText(elements.transferLabel, paused ? "upload.pausedRetained" : "upload.sending");
});
elements.jobList.addEventListener("click", (event) => {
  const reviewButton = event.target.closest("[data-annotation-launch]");
  if (reviewButton) {
    openAnnotationWorkspace(reviewButton);
    return;
  }
  const archiveButton = event.target.closest("[data-retry-drive-archive]");
  if (archiveButton) {
    retryDriveArchive(archiveButton);
    return;
  }
  const actionButton = event.target.closest("button[data-job-action]");
  if (actionButton) {
    runJobAction(actionButton);
    return;
  }
  const shareButton = event.target.closest(".share-button");
  if (shareButton) shareOrSave(shareButton);
});
elements.jobList.addEventListener(
  "toggle",
  (event) => {
    const panel = event.target;
    if (!panel.matches?.(".result-panel[data-result-job-id]")) return;
    const jobId = panel.dataset.resultJobId;
    if (panel.open) {
      expandedResultJobIds.add(jobId);
      hydrateResultPanel(panel);
    } else {
      expandedResultJobIds.delete(jobId);
      dehydrateResultPanel(panel);
    }
  },
  true,
);
elements.annotationDevList.addEventListener("click", (event) => {
  const workspaceButton = event.target.closest(".open-annotation-workspace");
  if (workspaceButton) openAnnotationWorkspace(workspaceButton);
});
elements.annotationWorkspaceClose.addEventListener("click", closeAnnotationWorkspace);
elements.annotationWorkspaceMarkStart.addEventListener("click", () => {
  markAnnotationWorkspaceBoundary("start");
});
elements.annotationWorkspaceMarkEnd.addEventListener("click", () => {
  markAnnotationWorkspaceBoundary("end");
});
elements.annotationWorkspaceNoteOtherToggle.addEventListener(
  "change",
  updateAnnotationWorkspaceNoteOther,
);
elements.annotationWorkspaceForm.addEventListener("submit", (event) => {
  event.preventDefault();
  saveAnnotationWorkspace();
});
elements.annotationWorkspace.addEventListener("compositionstart", () => {
  annotationWorkspaceComposing = true;
});
elements.annotationWorkspace.addEventListener("compositionend", () => {
  annotationWorkspaceComposing = false;
});
elements.annotationWorkspace.addEventListener("click", (event) => {
  const seekButton = event.target.closest("button[data-workspace-seek]");
  if (seekButton) {
    seekAnnotationWorkspace(Number(seekButton.dataset.workspaceSeek));
    return;
  }
  const previewButton = event.target.closest(".annotation-workspace-preview");
  if (previewButton) {
    const video = elements.annotationWorkspaceVideo;
    video.currentTime = Number(previewButton.dataset.start);
    video.dataset.stopAt = previewButton.dataset.end;
    video
      .play()
      .catch(() => showAnnotationWorkspaceMessageKey("annotation.playbackError", {}, true));
    return;
  }
  const deleteButton = event.target.closest(".annotation-workspace-delete");
  if (deleteButton) deleteAnnotationWorkspaceItem(deleteButton);
});
elements.annotationWorkspaceVideo.addEventListener(
  "pointerup",
  () => {
    window.setTimeout(() => {
      if (annotationWorkspaceIsOpen()) {
        elements.annotationWorkspace.focus({ preventScroll: true });
      }
    }, 0);
  },
  { capture: true },
);
elements.annotationWorkspaceVideo.addEventListener("timeupdate", () => {
  const video = elements.annotationWorkspaceVideo;
  elements.annotationWorkspaceCurrent.textContent = formatTimestamp(video.currentTime);
  const stopAt = Number(video.dataset.stopAt);
  if (Number.isFinite(stopAt) && video.currentTime >= stopAt) {
    video.pause();
    delete video.dataset.stopAt;
  }
});
elements.annotationWorkspaceVideo.addEventListener("error", () => {
  showAnnotationWorkspaceMessageKey("annotation.playbackError", {}, true);
});
document.addEventListener(
  "keydown",
  (event) => {
    if (!annotationWorkspaceIsOpen()) return;
    if (annotationWorkspaceComposing || event.isComposing || event.keyCode === 229) return;
    if (event.key === "Escape") {
      event.preventDefault();
      event.stopPropagation();
      closeAnnotationWorkspace();
      return;
    }
    if (event.target.matches('input[type="text"], textarea')) {
      if (event.key === "Enter") {
        event.preventDefault();
        event.stopPropagation();
        elements.annotationWorkspaceForm.requestSubmit();
      }
      return;
    }
    if (event.target.matches('input[type="checkbox"][name^="annotation-note-tag"]')) {
      if (event.key === "Enter") {
        event.preventDefault();
        event.stopPropagation();
        elements.annotationWorkspaceForm.requestSubmit();
      }
      return;
    }
    if (
      event.target.matches(
        'input, select, textarea, button, a, [contenteditable="true"]',
      )
    ) {
      return;
    }
    if (event.code === "Space") {
      event.preventDefault();
      event.stopPropagation();
      toggleAnnotationWorkspacePlayback();
      return;
    }
    if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
      event.preventDefault();
      event.stopPropagation();
      const direction = event.key === "ArrowLeft" ? -1 : 1;
      seekAnnotationWorkspace(direction * (event.shiftKey ? 5 : 1));
      return;
    }
    if (event.code === "KeyI") {
      event.preventDefault();
      event.stopPropagation();
      markAnnotationWorkspaceBoundary("start");
      return;
    }
    if (event.code === "KeyO") {
      event.preventDefault();
      event.stopPropagation();
      markAnnotationWorkspaceBoundary("end");
      return;
    }
    if (event.key === "Enter") {
      event.preventDefault();
      event.stopPropagation();
      saveAnnotationWorkspace();
    }
  },
  { capture: true },
);
elements.uploadList.addEventListener("click", (event) => {
  if (event.target.closest(".resume-upload-button")) {
    openAddFootage();
    elements.videoInput.click();
    return;
  }
  const button = event.target.closest(".delete-upload-button");
  if (button) deleteUploadSession(button);
});
elements.importList.addEventListener("click", (event) => {
  const retryButton = event.target.closest(".retry-import-button");
  if (retryButton) {
    retryDriveImport(retryButton);
    return;
  }
  const deleteButton = event.target.closest(".delete-import-button");
  if (deleteButton) deleteDriveImport(deleteButton);
});
elements.refreshButton.addEventListener("click", loadActivity);
elements.guideButton.addEventListener("click", () => {
  elements.quickGuide.open = true;
  elements.quickGuide.scrollIntoView({ behavior: "smooth", block: "center" });
  elements.quickGuide.querySelector("summary")?.focus({ preventScroll: true });
});
elements.changePasswordForm.addEventListener("submit", changeOwnPassword);

const watchForm = document.querySelector("#watchForm");
const unlinkWatch = document.querySelector("#unlinkWatch");
let watchRequest = 0;

async function manageWatch(action = "status") {
  if (!currentUser) return;
  const generation = authGeneration;
  const userId = currentUser.id;
  const request = ++watchRequest;
  const status = document.querySelector("#watchStatus");
  const error = document.querySelector("#watchError");
  const current = () => request === watchRequest && sessionIsCurrent(generation, userId);
  const controls = [...watchForm.querySelectorAll("button")];
  controls.forEach(button => button.disabled = true);
  error.hidden = true;
  try {
    if (action !== "status") {
      const link = action === "approve";
      await apiFetch("/api/garmin/" + action, {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-HighlightCraft-Watch": link ? "approve" : userId },
        body: link ? JSON.stringify({ user_id: userId, code: document.querySelector("#watchCode").value }) : undefined,
      });
      if (!current()) return;
      watchForm.reset();
    }
    const state = await (await apiFetch("/api/garmin")).json();
    if (!current()) return;
    unlinkWatch.hidden = !state.linked;
    status.hidden = false;
    setText(status, !state.linked ? "watch.unlinked" : state.last_mark ? "watch.last" : "watch.ready", {
      time: new Date(state.last_mark * 1000).toLocaleString(i18n.locale(), { hour12: false }),
    });
  } catch (failure) {
    if (!current()) return;
    error.hidden = false;
    setText(error, failure.status === 410 ? "watch.invalid" : "phone.retry");
  } finally {
    if (request === watchRequest) controls.forEach(button => button.disabled = false);
  }
}

elements.accountSecurity.addEventListener("toggle", () => {
  if (elements.accountSecurity.open) manageWatch();
});
document.querySelector("#checkWatch").addEventListener("click", () => manageWatch());
watchForm.addEventListener("submit", event => {
  event.preventDefault();
  if (unlinkWatch.hidden || window.confirm(t("watch.replace"))) manageWatch("approve");
});
unlinkWatch.addEventListener("click", () => {
  if (window.confirm(t("watch.confirm"))) manageWatch("revoke");
});
elements.adminPasswordForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const password = elements.adminResetPassword.value;
  if (password.length < 8) {
    setText(elements.adminPasswordMessage, "adminPassword.lengthError");
    elements.adminPasswordMessage.hidden = false;
    elements.adminResetPassword.focus();
    return;
  }
  finishAdminPassword(password);
});
elements.adminPasswordCancel.addEventListener("click", () => finishAdminPassword(null));
elements.adminPasswordDialog.addEventListener("cancel", (event) => {
  event.preventDefault();
  finishAdminPassword(null);
});
elements.adminPasswordDialog.addEventListener("close", () => {
  if (adminPasswordResolver) finishAdminPassword(null);
});
elements.createUserForm.addEventListener("submit", createUser);
elements.adminRefreshButton.addEventListener("click", loadAdminDashboard);
elements.adminUserList.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-user-action]");
  if (button) patchAdminUser(button);
});
elements.adminPendingList.addEventListener("click", (event) => {
  const retryButton = event.target.closest(".retry-import-button");
  if (retryButton) {
    retryDriveImport(retryButton);
    return;
  }
  const importDeleteButton = event.target.closest(".delete-import-button");
  if (importDeleteButton) {
    deleteDriveImport(importDeleteButton);
    return;
  }
  const uploadDeleteButton = event.target.closest(".delete-upload-button");
  if (uploadDeleteButton) deleteUploadSession(uploadDeleteButton);
});
elements.adminJobList.addEventListener("click", (event) => {
  const actionButton = event.target.closest("button[data-job-action]");
  if (actionButton) {
    runJobAction(actionButton);
    return;
  }
  const shareButton = event.target.closest(".share-button");
  if (shareButton) shareOrSave(shareButton);
});
elements.adminJobList.addEventListener(
  "toggle",
  (event) => {
    const panel = event.target;
    if (!panel.matches?.(".result-panel[data-result-job-id]")) return;
    if (panel.open) hydrateResultPanel(panel);
    else dehydrateResultPanel(panel);
  },
  true,
);
elements.adminPrevButton.addEventListener("click", () => {
  adminOffset = Math.max(0, adminOffset - adminLimit);
  loadAdminDashboard();
});
elements.adminNextButton.addEventListener("click", () => {
  if (adminOffset + adminLimit >= adminTotal) return;
  adminOffset += adminLimit;
  loadAdminDashboard();
});

window.addEventListener("beforeunload", (event) => {
  if (!uploadRunning) return;
  event.preventDefault();
  event.returnValue = "";
});

const phoneLink = /^#link-phone=([a-f0-9]{32})$/;
if (phoneLink.test(window.location.hash)) {
  setText(document.querySelector("#loginTitle"), "phone.linkTitle");
  setText(document.querySelector(".login-intro p"), "phone.linkIntro");
  document.querySelector(".login-intro .mobile-release").hidden = true;
}

function offerPhoneLink(user, generation) {
  const match = phoneLink.exec(window.location.hash);
  if (!match) return;
  history.replaceState(null, "", window.location.pathname + window.location.search);
  setText(document.querySelector("#loginTitle"), "desktop.signInTitle");
  setText(document.querySelector(".login-intro p"), "desktop.signInLead");
  document.querySelector(".login-intro .mobile-release").hidden = false;
  const dialog = document.querySelector("#phoneDialog");
  const allow = document.querySelector("#approvePhone");
  const notice = document.querySelector("#phoneNotice");
  setText(document.querySelector("#phoneOwner"), "phone.account", { username: user.username });
  document.querySelector("#phoneMatch").textContent = match[1].slice(-6).toUpperCase();
  setText(notice, "phone.notice");
  setText(dialog.querySelector("button[type=submit]"), "common.cancel");
  allow.disabled = false;
  allow.hidden = false;
  allow.onclick = async () => {
    if (!sessionIsCurrent(generation, user.id)) return dialog.close();
    allow.disabled = true;
    try {
      await apiFetch("/api/auth/phone/approve", {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-HighlightCraft-Phone": "approve" },
        body: JSON.stringify({ approval: match[1], user_id: user.id }),
      });
      setText(notice, "phone.done");
    } catch {
      setText(notice, "phone.error");
    }
    allow.hidden = true;
    setText(dialog.querySelector("button[type=submit]"), "common.close");
  };
  dialog.showModal();
}

window.addEventListener("hashchange", () => {
  if (currentUser) offerPhoneLink(currentUser, authGeneration);
});

document.querySelector("#forgetPhones").addEventListener("click", async () => {
  if (!window.confirm(t("phone.confirm"))) return;
  try {
    await apiFetch("/api/auth/phone/revoke", {
      method: "POST", headers: { "X-HighlightCraft-Phone": "revoke" },
    });
    window.alert(t("phone.revoked"));
  } catch {
    window.alert(t("phone.retry"));
  }
});

async function initializeApplication(user) {
  if (!user?.id || !user?.username) {
    showLogin("error.loginPayload");
    return;
  }
  const next = new URLSearchParams(window.location.search).get("next");
  if (next === "experiment" || next === "experiment-recut") {
    window.location.replace(HC.url(next === "experiment" ? "/experiment" : "/experiment/recut"));
    return;
  }
  const generation = resetUserState(user);
  const userId = user.id;
  showApplication(user, { reveal: false });
  authReady = true;
  try {
    const configResponse = await apiFetch("/api/config");
    const config = await configResponse.json();
    if (!sessionIsCurrent(generation, userId)) return;
    chunkSize = config.chunk_size || chunkSize;
    setText(document.querySelector("#archiveDestination"),
      config.drive_archive_enabled ? "desktop.archiveEnabled" : "desktop.archiveLocal",
    );
  } catch (error) {
    if (await handleAuthorizationError(error, generation)) return;
  }
  if (!sessionIsCurrent(generation, userId)) return;
  renderUploadSelection();
  updateDriveButton();
  await loadActivity();
  if (!sessionIsCurrent(generation, userId)) return;
  showApplication(currentUser);
  offerPhoneLink(user, generation);
  if (!activityTimer) {
    activityTimer = setInterval(loadActivity, 2500);
  }
}

async function login(event) {
  event.preventDefault();
  const username = elements.loginUsername.value.trim();
  const password = elements.loginPassword.value;
  if (!username || !password) return;
  elements.loginButton.disabled = true;
  setText(elements.loginButton.querySelector("span"), "login.loading");
  elements.loginMessage.hidden = true;
  try {
    const response = await apiFetch("/api/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username, password }),
    });
    let user = userFromPayload(await response.json());
    if (!user?.username) {
      const meResponse = await apiFetch("/api/auth/me");
      user = userFromPayload(await meResponse.json());
    }
    elements.loginPassword.value = "";
    await initializeApplication(user);
  } catch (error) {
    setText(
      elements.loginMessage,
      isUnauthorized(error) ? "error.loginInvalid" : "error.loginFailed",
      { error: error.message },
    );
    elements.loginMessage.hidden = false;
    elements.loginPassword.select();
  } finally {
    elements.loginButton.disabled = false;
    setText(elements.loginButton.querySelector("span"), "login.submit");
  }
}

async function logout() {
  elements.logoutButton.disabled = true;
  let serverLogoutSucceeded = false;
  try {
    await apiFetch("/api/auth/logout", { method: "POST" });
    serverLogoutSucceeded = true;
  } catch (_) {
    // Always clear this page below, but do not claim the server session was revoked.
  } finally {
    elements.logoutButton.disabled = false;
    showLogin(
      serverLogoutSucceeded
        ? "logout.success"
        : "logout.uncertain",
    );
  }
}

function switchLanguage() {
  const libraryResultState = captureResultPanelState(elements.jobList);
  const adminResultState = captureResultPanelState(elements.adminJobList);
  i18n.toggle();
  renderUploadSelection();
  renderConnectionStatus();
  lastImportsSignature = "";
  lastUploadsSignature = "";
  lastJobsSignature = "";
  lastAnnotationDevSignature = "";
  jobRenderSignatures.clear();
  if (latestActivityPayload) {
    renderActivity(
      latestActivityPayload.imports,
      latestActivityPayload.uploads,
      latestActivityPayload.jobs,
    );
  }
  if (latestAdminPayload && isAdmin()) renderAdminDashboard(latestAdminPayload);
  if (latestAnnotationPayload) renderAnnotationWorkspaceList(latestAnnotationPayload);
  renderAnnotationWorkspaceBoundaries();
  restoreResultPanelState(elements.jobList, libraryResultState);
  restoreResultPanelState(elements.adminJobList, adminResultState);
}

async function initialize() {
  i18n.apply();
  purgeLegacyResumeKeys();
  try {
    const response = await apiFetch("/api/auth/me");
    await initializeApplication(userFromPayload(await response.json()));
  } catch (error) {
    showLogin(isUnauthorized(error) ? "" : "error.connection");
  }
}

elements.languageToggle.addEventListener("click", switchLanguage);
elements.loginForm.addEventListener("submit", login);
elements.logoutButton.addEventListener("click", logout);
initialize();
