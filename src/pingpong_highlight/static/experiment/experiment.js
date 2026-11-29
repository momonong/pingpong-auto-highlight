"use strict";

(() => {
  const i18n = window.HighlightCraftI18n;
  const { t, setText, clear } = i18n;
  const byId = (id) => document.getElementById(id);
  const video = byId("experimentVideo");
  const review = byId("experimentReview");
  const pageState = byId("reviewState");
  const playReel = byId("playReel");
  const logout = byId("experimentLogout");
  const filters = byId("clipFilters");
  const filterSelect = byId("clipFilterSelect");
  const clipList = byId("clipList");
  const chapterSelect = byId("reelChapterSelect");
  const groups = ["all", "high", "middle", "surprise", "filtered", "v2_high_reference"];
  const missing = "—";
  const metricGroups = {
    coverageMetrics: [
      ["videos", "videos"], ["candidates", "candidates"], ["reviewed_candidates", "reviewedCandidates"],
      ["high_count", "highCount"], ["spend_usd", "spend"],
    ],
    blindMetrics: [
      ["blind_points", "blindPoints"], ["outside_points", "outsidePoints"],
      ["outside_classified", "outsideClassified"], ["misses", "misses"],
    ],
    modelMetrics: [["train", "train"], ["val", "val"]],
  };

  let dataset = null;
  let filter = "all";
  let selection = null;
  let chapterIndex = -1;
  let pendingChapter = null;
  let loadController = null;
  let mediaGeneration = 0;
  let signingOut = false;

  function groupLabel(group) {
    return t(`experiment.group.${group}`);
  }

  function clock(seconds, precision = 0) {
    if (!Number.isFinite(seconds) || seconds < 0) return missing;
    const milliseconds = Math.round(seconds * 1000);
    const minutes = Math.floor(milliseconds / 60000);
    const remainder = Math.floor(milliseconds / 1000) % 60;
    const fraction = precision ? `.${String(milliseconds % 1000).padStart(3, "0").slice(0, precision)}` : "";
    return `${String(minutes).padStart(2, "0")}:${String(remainder).padStart(2, "0")}${fraction}`;
  }

  function quantity(value, decimals = 2) {
    if (!Number.isFinite(value)) return missing;
    return new Intl.NumberFormat(i18n.locale(), { maximumFractionDigits: decimals }).format(value);
  }

  function element(tag, text, className) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (className) node.className = className;
    return node;
  }

  function definition(label, value, className) {
    const row = element("div", undefined, className);
    row.append(element("dt", label), element("dd", value, value === missing ? "is-missing" : ""));
    return row;
  }

  function mediaPath(value) {
    if (typeof value !== "string" || !value.trim()) return "";
    try {
      return window.HC.url(value);
    } catch (_) {
      return "";
    }
  }

  function showState(key, { signIn = false, retry = false, status } = {}) {
    setText(byId("reviewStateTitle"), key);
    const detail = byId("reviewStateDetail");
    detail.hidden = status === undefined;
    if (status !== undefined) setText(detail, "experiment.requestStatus", { status });
    byId("experimentSignIn").hidden = !signIn;
    byId("retryReview").hidden = !retry;
    pageState.hidden = false;
  }

  function setMediaMessage(key) {
    byId("mediaMessage").hidden = !key;
    if (key) setText(byId("mediaMessage"), key);
  }

  function makeFilters() {
    const buttons = [];
    const options = [];
    for (const group of groups) {
      const count = group === "all" ? dataset.clips.length : dataset.clips.filter((clip) => clip.group === group).length;
      const label = groupLabel(group);
      const countText = quantity(count, 0);
      const button = element("button");
      button.type = "button";
      button.dataset.group = group;
      button.setAttribute("aria-pressed", String(group === filter));
      button.append(element("span", label), element("span", countText, "filter-count"));
      buttons.push(button);
      options.push(new Option(`${label} · ${countText}`, group));
    }
    filters.replaceChildren(...buttons);
    filterSelect.replaceChildren(...options);
    filterSelect.value = filter;
  }

  function renderClipList() {
    const visible = filter === "all" ? dataset.clips : dataset.clips.filter((clip) => clip.group === filter);
    setText(byId("clipCount"), "experiment.clipCount", { count: quantity(visible.length, 0) });
    byId("emptyClips").hidden = visible.length !== 0;

    const rows = visible.map((clip) => {
      const title = clip.title || groupLabel(clip.group);
      const source = [clip.source, clock(clip.start)].filter(Boolean).join(" · ");
      const row = element("li");
      const button = element("button", undefined, "clip-row");
      const glyph = element("span", undefined, "play-glyph");
      glyph.setAttribute("aria-hidden", "true");
      const label = element("span");
      label.append(element("span", title, "clip-row-label"), element("span", source, "clip-source"));
      const score = element("span", quantity(clip.score), "clip-score");
      score.classList.toggle("is-missing", !Number.isFinite(clip.score));
      button.type = "button";
      button.dataset.clip = clip.id;
      button.setAttribute("aria-pressed", String(selection === clip));
      button.append(glyph, label, element("span", t("experiment.scoreLabel"), "sr-only"), score);
      row.append(button);
      return row;
    });
    clipList.replaceChildren(...rows);
    clipList.scrollTop = 0;
  }

  function updateFilter(value) {
    if (!groups.includes(value) || filter === value) return;
    filter = value;
    filterSelect.value = filter;
    for (const button of filters.querySelectorAll("button")) {
      button.setAttribute("aria-pressed", String(button.dataset.group === filter));
    }
    renderClipList();
  }

  function renderSummary() {
    for (const [id, metrics] of Object.entries(metricGroups)) {
      byId(id).replaceChildren(...metrics.map(([field, label]) => {
        const value = dataset.summary[field];
        const formatted = field === "spend_usd" && Number.isFinite(value)
          ? new Intl.NumberFormat(i18n.locale(), { minimumFractionDigits: 2, maximumFractionDigits: 2 }).format(value)
          : quantity(value, 0);
        return definition(t(`experiment.${label}`), formatted);
      }));
    }
    const status = byId("modelStatus");
    status.hidden = dataset.model.status !== "labels_ready";
    if (!status.hidden) setText(status, "experiment.labelsReady");
    byId("modelDescription").textContent = dataset.model.description || "";
  }

  function sourceWindow(clip) {
    if (!Number.isFinite(clip.start) || !Number.isFinite(clip.end)) return missing;
    return `${clock(clip.start, 3)} – ${clock(clip.end, 3)}`;
  }

  function renderClipContext(clip) {
    const reason = byId("clipReason");
    clear(reason);
    if (clip.reason) reason.textContent = clip.reason;
    else setText(reason, "experiment.reasonMissing");
    const rule = clip.group === "surprise" && !Number.isFinite(clip.point_sec) ? "reversal" : clip.group;
    setText(byId("clipRule"), `experiment.rule.${rule}`);

    const rows = [
      definition(t("experiment.source"), clip.source || missing, "source-detail"),
      definition(t("experiment.sourceTime"), sourceWindow(clip)),
      definition(t("experiment.scoreLabel"), quantity(clip.score)),
    ];
    if (Number.isFinite(clip.point_sec)) {
      rows.push(definition(t("experiment.point"), clock(clip.point_sec, 3)));
    }
    if (Number.isFinite(clip.sol_score) || Number.isFinite(clip.astra_score)) {
      rows.push(definition("Sol / Astra", `${quantity(clip.sol_score)} / ${quantity(clip.astra_score)}`));
    }
    byId("clipDetails").replaceChildren(...rows);
  }

  function makeChapters() {
    const chapters = dataset.reel?.chapters || [];
    byId("reelChapters").hidden = chapters.length === 0;
    byId("reelIntro").hidden = chapters.length > 0;
    const options = chapters.map((chapter, index) => {
      const name = chapter.title || t("experiment.chapterName", { rank: chapter.rank ?? index + 1 });
      return new Option(`${clock(chapter.start)} · ${name}`, String(index));
    });
    chapterSelect.replaceChildren(new Option(t("experiment.chaptersPrompt"), ""), ...options);
  }

  function renderChapter(nextIndex, force = false) {
    if (nextIndex === chapterIndex && !force) return;
    chapterIndex = nextIndex;
    const chapter = dataset?.reel?.chapters?.[chapterIndex];
    byId("chapterEvidence").hidden = !chapter;
    chapterSelect.value = chapter ? String(chapterIndex) : "";
    if (!chapter) return;
    const score = Number.isFinite(chapter.score) ? `${t("experiment.scoreLabel")} ${quantity(chapter.score)}` : "";
    const sourceTime = sourceWindow({ start: chapter.source_start, end: chapter.source_end });
    byId("chapterInfo").textContent = [chapter.source, sourceTime !== missing ? sourceTime : "", score].filter(Boolean).join(" · ");
    const reason = byId("chapterReason");
    reason.textContent = chapter.reason || "";
    reason.hidden = !chapter.reason;
  }

  function renderNowPlaying() {
    const isReel = selection === dataset.reel;
    const clip = isReel ? null : selection;
    const title = byId("watchTitle");
    if (clip?.title) {
      clear(title);
      title.textContent = clip.title;
    } else {
      setText(title, clip ? `experiment.group.${clip.group}` : "experiment.reel");
    }
    byId("watchGroup").hidden = !clip;
    if (clip) setText(byId("watchGroup"), `experiment.group.${clip.group}`);
    const duration = clip ? clip.end - clip.start : dataset.reel?.duration_sec;
    byId("watchDuration").textContent = clock(duration);
    byId("reelContext").hidden = !isReel;
    byId("clipContext").hidden = !clip;
    byId("backToClips").hidden = !clip;
    if (clip) renderClipContext(clip);
    if (isReel) renderChapter(chapterIndex, true);
    for (const button of clipList.querySelectorAll("button[data-clip]")) {
      button.setAttribute("aria-pressed", String(clip?.id === button.dataset.clip));
    }
  }

  async function startPlayback(generation) {
    try {
      await video.play();
    } catch (error) {
      if (generation !== mediaGeneration || ["AbortError", "NotAllowedError"].includes(error.name)) return;
      setMediaMessage("experiment.mediaFailed");
    }
  }

  function selectMedia(item, { autoplay = false, refocus = false, at = null } = {}) {
    mediaGeneration += 1;
    const sameMedia = item === selection && !video.error && video.hasAttribute("src");
    selection = item;
    pendingChapter = null;
    const url = mediaPath(item?.media_url);
    setMediaMessage(url ? null : "experiment.noMedia");
    if (!sameMedia) {
      video.pause();
      if (url) video.setAttribute("src", url);
      else video.removeAttribute("src");
      video.load();
    }
    video.defaultPlaybackRate = 1;
    video.playbackRate = 1;
    if (at !== null && url) {
      if (video.readyState >= 1) video.currentTime = at;
      else pendingChapter = at;
    }
    if (item === dataset.reel) renderChapter(-1);
    renderNowPlaying();
    if (autoplay && url) void startPlayback(mediaGeneration);
    if (refocus) {
      const title = byId("watchTitle");
      title.scrollIntoView({ block: "nearest" });
      title.focus({ preventScroll: true });
    }
  }

  function renderDataset() {
    const title = byId("experimentTitle");
    if (dataset.title && i18n.language === "zh-Hant") {
      clear(title);
      title.textContent = dataset.title;
    } else {
      setText(title, "experiment.pageTitle");
    }
    makeFilters();
    renderClipList();
    makeChapters();
    renderNowPlaying();
    renderSummary();
    playReel.hidden = !mediaPath(dataset.reel?.media_url);
  }

  function clearReview() {
    dataset = null;
    selection = null;
    chapterIndex = -1;
    pendingChapter = null;
    filter = "all";
    mediaGeneration += 1;
    video.pause();
    video.removeAttribute("src");
    video.load();
    review.hidden = true;
    playReel.hidden = true;
    setText(byId("experimentTitle"), "experiment.pageTitle");
    setText(byId("watchTitle"), "experiment.reel");
    for (const id of [
      "watchGroup", "watchDuration", "clipCount", "clipFilters", "clipFilterSelect", "clipList", "clipReason",
      "clipRule", "clipDetails", "coverageMetrics", "blindMetrics", "modelMetrics", "modelStatus", "modelDescription",
      "reelChapterSelect", "chapterInfo", "chapterReason",
    ]) {
      const node = byId(id);
      clear(node);
      node.replaceChildren();
    }
  }

  async function loadReview() {
    loadController?.abort();
    const controller = new AbortController();
    loadController = controller;
    clearReview();
    logout.hidden = true;
    showState("experiment.loading");
    const timeout = window.setTimeout(() => controller.abort(), 15000);
    try {
      const response = await fetch(window.HC.url("/api/experiment-review"), {
        credentials: "same-origin", cache: "no-store", signal: controller.signal,
      });
      if (loadController !== controller) return;
      if (response.status === 401) {
        showState("experiment.signInRequired", { signIn: true });
        return;
      }
      if (response.status === 403 || response.status === 404) {
        logout.hidden = false;
        showState(response.status === 403 ? "experiment.private" : "experiment.unpublished");
        return;
      }
      if (!response.ok) {
        showState("experiment.loadFailed", { retry: true, status: response.status });
        return;
      }
      const data = await response.json();
      if (loadController !== controller) return;
      if (!data || !data.summary || !data.model || !Array.isArray(data.clips)) throw new TypeError("Invalid review data");
      dataset = data;
      logout.hidden = false;
      const firstMedia = mediaPath(dataset.reel?.media_url)
        ? dataset.reel : dataset.clips.find((clip) => mediaPath(clip.media_url));
      selectMedia(firstMedia || null);
      renderDataset();
      pageState.hidden = true;
      review.hidden = false;
    } catch (_) {
      if (loadController === controller) {
        clearReview();
        showState("experiment.loadFailed", { retry: true });
      }
    } finally {
      window.clearTimeout(timeout);
    }
  }

  byId("languageToggle").addEventListener("click", () => {
    i18n.toggle();
    if (dataset) renderDataset();
  });
  byId("retryReview").addEventListener("click", loadReview);
  filters.addEventListener("click", (event) => {
    const button = event.target.closest("button[data-group]");
    if (button && dataset) updateFilter(button.dataset.group);
  });
  filterSelect.addEventListener("change", () => {
    if (dataset) updateFilter(filterSelect.value);
  });
  clipList.addEventListener("click", (event) => {
    const button = event.target.closest("button[data-clip]");
    const clip = dataset?.clips.find((item) => item.id === button?.dataset.clip);
    if (clip) selectMedia(clip, { autoplay: true, refocus: matchMedia("(max-width: 860px)").matches, at: 0 });
  });
  playReel.addEventListener("click", () => {
    if (dataset?.reel) selectMedia(dataset.reel, { autoplay: true, refocus: true, at: 0 });
  });
  chapterSelect.addEventListener("change", () => {
    if (!chapterSelect.value) return;
    const index = Number(chapterSelect.value);
    const chapter = dataset?.reel?.chapters?.[index];
    if (chapter) {
      selectMedia(dataset.reel, { autoplay: true, at: chapter.start });
      renderChapter(index);
    }
  });
  video.addEventListener("loadedmetadata", () => {
    if (pendingChapter !== null) {
      video.currentTime = pendingChapter;
      pendingChapter = null;
    }
  });
  video.addEventListener("timeupdate", () => {
    if (selection !== dataset?.reel || !dataset?.reel?.chapters) return;
    const index = dataset.reel.chapters.findIndex((chapter) =>
      chapter.start <= video.currentTime && video.currentTime < chapter.end);
    renderChapter(index);
  });
  video.addEventListener("ratechange", () => {
    if (video.playbackRate !== 1) video.playbackRate = 1;
  });
  video.addEventListener("error", () => {
    if (video.hasAttribute("src") && video.error) setMediaMessage("experiment.mediaFailed");
  });
  logout.addEventListener("click", async () => {
    if (signingOut) return;
    signingOut = true;
    logout.disabled = true;
    loadController?.abort();
    loadController = null;
    clearReview();
    showState("experiment.loading");
    try {
      const response = await fetch(window.HC.url("/api/auth/logout"), {
        method: "POST", credentials: "same-origin",
      });
      if (!response.ok && response.status !== 401) throw new Error("Logout failed");
      window.location.replace(window.HC.url("/"));
    } catch (_) {
      signingOut = false;
      logout.disabled = false;
      showState("logout.uncertain");
    }
  });
  window.addEventListener("pagehide", (event) => {
    if (event.persisted) {
      loadController?.abort();
      loadController = null;
      clearReview();
      showState("experiment.loading");
    }
  });
  window.addEventListener("pageshow", (event) => {
    if (event.persisted) void loadReview();
  });
  void loadReview();
})();
