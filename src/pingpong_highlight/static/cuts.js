// A review is a private, versioned draft. Only an explicit confirmation produces files.
(() => {
  const stamp = ms => candidateTimestamp(ms / 1000).slice(0, -2);
  const seconds = ms => (ms / 1000).toFixed(1);
  const label = decision => t({pending:"cuts.review",keep:"cuts.keep",reject:"cuts.reject"}[decision]);
  function reason(row) {
    if (row.garmin) return t("cuts.watch");
    if (!row.model) return t("cuts.manual");
    const key = {
      "selected":"cuts.recommended", "below-score-threshold":"cuts.low",
      "duration-budget":"cuts.budget", "point-cap":"cuts.cap",
      "scene-filtered":({"warm_up_drill":"cuts.warm",idle:"cuts.idle"})[row.model.scene?.type] || "cuts.filter",
    }[row.model.selection];
    return t(key || "cuts.unknown");
  }
  const edgeControl = (edge, key) => `
    <div class="cut-edge" data-edge="${edge}">
      <strong>${t(key)} <output></output></strong>
      <div>${[-1000,-100,100,1000].map(step => {
        const delta = (step > 0 ? "+" : "") + step / 1000;
        return `<button data-step="${step}" aria-label="${t("cuts.shift",{edge:t(key),delta})}">${delta}</button>`;
      }).join("")}</div>
      <button data-action="here">${t("cuts.set",{edge:t(key)})}</button>
    </div>`;
  const controls = () => `
    <header>
      <div><h2 id="cut-heading">${t("cuts.title")}</h2><small data-title></small></div>
      <div><b data-summary></b><small data-saved role="status"></small></div>
      <button data-action="render" class="cut-primary" disabled>${t("cuts.render")}</button>
      <button data-action="close" aria-label="${t("common.close")}">×</button>
    </header>
    <div class="cut-error" role="alert" hidden><span></span><button data-action="reload">${t("cuts.reload")}</button></div>
    <div class="cut-body">
      <aside>
        <div class="cut-filters">
          <select aria-label="${t("candidate.select")}">
            <option value="all"></option><option value="pending"></option>
            <option value="recommended"></option><option value="keep"></option>
          </select>
          <button data-action="add">＋ ${t("cuts.add")}</button>
        </div>
        <form hidden>
          <label>${t("cuts.time")}<input name="clock" type="text" placeholder="40:21" maxlength="12" required></label>
          <button type="submit">${t("cuts.add")}</button>
        </form>
        <div class="cut-list" aria-label="${t("candidate.select")}" role="region"></div>
      </aside>
      <section class="cut-stage">
        <div class="cut-screen">
          <video playsinline preload="auto" aria-label="${t("cuts.title")}"></video>
          <div data-loading role="status">${t("cuts.loading")}</div>
          <button data-action="retry" hidden>${t("cuts.retry")}</button>
        </div>
        <div class="cut-tools" hidden>
          <div class="cut-seek">
            <output data-at></output>
            <input type="range" step="10" aria-label="${t("cuts.timeline")}">
            <output data-until></output>
          </div>
          <div class="cut-transport">
            <button data-action="toggle">${t("cuts.play")}</button>
            <button data-action="replay">${t("cuts.replay")}</button>
            <button data-action="speed" aria-label="${t("cuts.speed")}">1×</button>
            <button data-action="loop" aria-pressed="false">${t("cuts.loop")}</button>
          </div>
          <div class="cut-details"><div><b></b><small></small></div>
            <button data-action="trim" aria-expanded="false">${t("cuts.trim")}</button>
          </div>
          <div class="cut-trim" hidden>
            ${edgeControl("start_ms","cuts.in")}${edgeControl("end_ms","cuts.out")}
            <div class="cut-reset"><button data-action="reset">${t("cuts.reset")}</button>
              <button data-action="save">${t("cuts.save")}</button></div>
          </div>
          <div class="cut-decisions">
            <button data-action="prev">${t("cuts.previous")}</button>
            <button data-action="reject">${t("cuts.reject")}</button>
            <button data-action="keep" class="cut-primary">${t("cuts.keep")}</button>
            <button data-action="next">${t("cuts.next")}</button>
          </div>
          <button data-action="pending" hidden>${t("cuts.resetLabel")}</button>
        </div>
      </section>
    </div>`;

  function open(button) {
    const job = button.dataset.reviewCuts;
    const endpoint = `/api/jobs/${encodeURIComponent(job)}/cuts`;
    const rendered = Number(button.dataset.rendered);
    const auth = authGeneration;
    const dialog = document.createElement("dialog");
    dialog.id = "cutEditor";
    dialog.setAttribute("aria-labelledby","cut-heading");
    dialog.innerHTML = controls();
    const el = selector => dialog.querySelector(selector);
    const action = name => el(`[data-action="${name}"]`);
    const video = el("video"), slider = el("input[type=range]"), list = el(".cut-list");
    const form = el("form"), filters = el("select");
    el("[data-title]").textContent = button.closest(".job").querySelector(".job-title strong").textContent;
    document.querySelectorAll("video").forEach(player => player.pause());
    document.body.append(dialog);
    dialog.showModal();
    const release = lockLanguageSwitch();
    let sheet, row, edit, busy = false, range, source, pending, tick, timer;
    let looping = false, speed = 1, playingIntent = false;
    const live = () => dialog.open && sessionIsCurrent(auth);
    const dirty = () => row && (edit.start_ms !== row.start_ms || edit.end_ms !== row.end_ms);
    const matches = (entry, filter = filters.value) => filter === "all" || filter === entry.decision ||
      (filter === "recommended" && (entry.garmin || entry.model?.selection === "selected"));
    const rows = () => sheet.clips.filter(item => item.id === row?.id || matches(item));
    const selected = () => sheet.clips.map(r => r.id === edit?.id ? edit : r).filter(r => r.decision === "keep");
    const version = () => ({generation:sheet.generation, revision:sheet.revision});
    function enablePlayback(ready) {
      slider.disabled = !ready;
      action("toggle").disabled = action("replay").disabled = !ready;
      for (const button of dialog.querySelectorAll('[data-action="here"]')) button.disabled = !ready;
    }
    function close() {
      if (busy) return;
      if (!el(".cut-error").hidden && dirty()) {
        if (window.confirm(t("cuts.discard"))) dialog.close();
      } else navigate(() => dialog.close());
    }
    function cleanup() {
      enablePlayback(false);
      clearTimeout(timer);
      cancelAnimationFrame(tick);
      pending?.abort();
      pending = null;
      video.pause();
      video.removeAttribute("src");
      video.load();
      if (source) URL.revokeObjectURL(source);
      range = source = null;
    }
    const observer = new ResizeObserver(revealCurrent);
    observer.observe(list);
    dialog.addEventListener("close", () => {
      observer.disconnect();
      cleanup();
      release();
      dialog.remove();
    }, {once:true});
    dialog.addEventListener("cancel", e => {
      e.preventDefault();
      close();
    });
    function showError(error) {
      if (!live()) return;
      video.pause();
      el(".cut-error").hidden = false;
      el(".cut-error span").textContent = t(error.status === 409 ? "cuts.conflict" : "cuts.error");
      handleAuthorizationError(error, auth);
    }
    function summary() {
      if (!sheet) return;
      const kept = selected();
      el("[data-summary]").textContent = t("cuts.summary", {
        n:kept.length, time:seconds(kept.reduce((sum,c) => sum + c.end_ms - c.start_ms, 0)),
      });
      const done = rendered > 0 && sheet.revision === rendered && !dirty();
      action("render").disabled = busy || kept.length === 0 || done;
      action("render").textContent = t(done ? "cuts.rendered" : "cuts.render");
      action("save").disabled = busy || !dirty();
      el("[data-saved]").textContent = busy ? t("cuts.saving") : dirty() ? t("cuts.dirty") : sheet.revision ? t("cuts.saved") : "";
    }
    function drawList() {
      const types = ["cuts.all","cuts.review","cuts.featured","cuts.onlyKept"];
      Array.from(filters.options).forEach((opt,i) => {
        opt.textContent = t(types[i]) + " · " + sheet.clips.filter(c => matches(c,opt.value)).length;
      });
      const visible = rows();
      const index = visible.findIndex(c => c.id === row?.id);
      action("prev").disabled = index <= 0;
      action("next").disabled = index < 0 || index === visible.length - 1;
      list.innerHTML = visible.map(c => `<button data-clip="${escapeHtml(c.id)}"
          aria-current="${c.id === row?.id}" data-choice="${c.decision}">
          <span><b>${t("cuts.label",{n:c.number})}</b><small>${reason(c)}</small></span>
          <span>${stamp(c.start_ms)} – ${stamp(c.end_ms)}<small>${label(c.decision)}</small></span>
        </button>`).join("");
      revealCurrent();
      summary();
    }
    function revealCurrent() {
      const picked = list.querySelector('[aria-current="true"]');
      if (picked) {
        const { top, bottom } = picked.getBoundingClientRect(), box = list.getBoundingClientRect();
        if (top < box.top || bottom > box.bottom) list.scrollTop += top - box.top - box.height / 3;
      }
    }
    function sync() {
      if (!edit || !range) return;
      const ms = Math.max(edit.start_ms,Math.min(edit.end_ms, Math.round(video.currentTime * 1000) + range.start));
      slider.value = ms;
      el("[data-at]").textContent = stamp(ms);
      slider.setAttribute("aria-valuetext",stamp(ms));
      if (!video.paused && ms >= edit.end_ms) {
        if (looping) video.currentTime = (edit.start_ms - range.start) / 1000;
        else video.pause();
      }
    }
    function advance() {
      sync();
      if (!video.paused) tick = requestAnimationFrame(advance);
    }
    function seek(ms) {
      if (!range || video.readyState < 1) return;
      video.currentTime = (Math.max(edit.start_ms,Math.min(ms,edit.end_ms)) - range.start) / 1000;
      sync();
    }
    function play() {
      if (!range || video.readyState < 1 || slider.disabled) return;
      if (Number(slider.value) >= edit.end_ms - 35 || video.ended) seek(edit.start_ms);
      video.play().catch(error => {
        if (error.name !== "NotAllowedError" && !isAborted(error)) failedPreview();
      });
    }
    function failedPreview() {
      if (!live() || !edit || !pending) return;
      el("[data-loading]").hidden = false;
      enablePlayback(false);
      el("[data-loading]").textContent = t("cuts.failed");
      action("retry").hidden = false;
    }
    video.onplay = () => {
      action("toggle").textContent = t("cuts.stop");
      cancelAnimationFrame(tick);
      advance();
    };
    video.onpause = () => { action("toggle").textContent = t("cuts.play"); cancelAnimationFrame(tick); };
    video.onended = () => { if (looping && edit && range) { seek(edit.start_ms); play(); } };
    video.ontimeupdate = sync;
    video.onerror = failedPreview;
    video.onclick = () => { if (video.paused) play(); else video.pause(); };
    slider.oninput = () => { video.pause(); seek(Number(slider.value)); };
    async function preview(at = edit.start_ms) {
      if (pending || range) cleanup();
      const controller = new AbortController();
      pending = controller;
      const start = Math.max(0,edit.start_ms - 6000), end = Math.min(sheet.duration_ms,edit.end_ms + 6000);
      const url = endpoint + "/preview?" + new URLSearchParams({generation:sheet.generation,start_ms:start,end_ms:end});
      el("[data-loading]").hidden = false;
      el("[data-loading]").textContent = t("cuts.loading");
      action("retry").hidden = true;
      const timeout = setTimeout(() => controller.abort(), 95000);
      try {
        const response = await fetch(HC.url(url), {credentials:"same-origin", signal:controller.signal});
        if (!response.ok) throw Object.assign(new Error(), {status:response.status});
        const blob = await response.blob();
        if (!live() || controller !== pending) return;
        range = {start,end};
        source = URL.createObjectURL(blob);
        video.onloadedmetadata = () => {
          if (!live() || controller !== pending) return;
          el("[data-loading]").hidden = true;
          enablePlayback(true);
          video.playbackRate = speed;
          seek(at);
          if (playingIntent) play();
        };
        video.src = source;
      } catch (error) {
        if (!live() || controller !== pending) return;
        if (error.status === 401 || error.status === 409) showError(error);
        else failedPreview();
      } finally { clearTimeout(timeout); }
    }
    function update() {
      summary();
      if (!edit) return;
      slider.min = edit.start_ms;
      slider.max = edit.end_ms;
      el("[data-until]").textContent = stamp(edit.end_ms);
      el(".cut-details b").textContent = t("cuts.label",{n:edit.number}) + " · " + label(edit.decision) + " · " +
        seconds(edit.end_ms - edit.start_ms) + "s";
      const score = edit.model?.score;
      el(".cut-details small").textContent = reason(edit) + (Number.isFinite(score) ?
        " · " + t("cuts.score",{score:score.toFixed(2)}) : "");
      if (edit.model) {
        const core = candidateRange(edit.model.rally_start, edit.model.rally_end);
        el(".cut-details small").textContent += " · " + t("cuts.core", { core });
      }
      for (const edge of dialog.querySelectorAll("[data-edge]")) {
        edge.querySelector("output").textContent = stamp(edit[edge.dataset.edge]);
      }
      action("pending").hidden = edit.decision === "pending";
      sync();
    }
    function choose(next, autoplay = true) {
      if (row && row.id !== next?.id) {
        el(".cut-trim").hidden = true;
        action("trim").setAttribute("aria-expanded","false");
        el(".cut-stage").scrollTop = 0;
        el(".cut-body").scrollTop = 0;
      }
      cleanup();
      row = next;
      edit = next && {...next};
      drawList();
      el(".cut-tools").hidden = !row;
      if (!row) {
        el("[data-loading]").hidden = false;
        el("[data-loading]").textContent = t("cuts.none");
        action("retry").hidden = true;
        return;
      }
      playingIntent = autoplay;
      update();
      slider.value = row.start_ms;
      el("[data-at]").textContent = stamp(row.start_ms);
      preview();
    }
    function shift(edge, value) {
      if (!edit) return;
      if (edge === "start_ms") {
        edit.start_ms = Math.max(0,edit.end_ms-sheet.max_ms,Math.min(value,edit.end_ms-sheet.min_ms));
      } else {
        edit.end_ms = Math.min(sheet.duration_ms,edit.start_ms+sheet.max_ms,Math.max(value,edit.start_ms+sheet.min_ms));
      }
      reviewTrim(edge);
    }
    function reviewTrim(edge) {
      video.pause();
      update();
      const at = edge === "end_ms" ? Math.max(edit.start_ms,edit.end_ms-1250) : edit.start_ms;
      clearTimeout(timer);
      if (!range || edit.start_ms < range.start || edit.end_ms > range.end) {
        cleanup();
        slider.value = at;
        el("[data-at]").textContent = stamp(at);
        el("[data-loading]").hidden = false;
        el("[data-loading]").textContent = t("cuts.loading");
        playingIntent = false;
        timer = setTimeout(() => preview(at),200);
      } else seek(at);
    }

    async function persist(change) {
      const response = await apiFetch(endpoint,{method:"POST",headers:{"Content-Type":"application/json"},
        body:JSON.stringify({...version(), ...change})});
      const saved = await response.json();
      if (!live()) return;
      sheet = saved;
      row = sheet.clips.find(c => c.id === row?.id);
      edit = row && {...row};
      drawList();
      update();
    }
    function save(decision = edit.decision) {
      return persist({id:edit.id,start_ms:edit.start_ms,end_ms:edit.end_ms,decision});
    }
    async function operation(task) {
      if (busy || !live()) return;
      busy = true;
      el(".cut-body").inert = true;
      el(".cut-error").hidden = true;
      summary();
      try {
        await task();
      } catch (error) { showError(error); }
      finally {
        busy = false;
        el(".cut-body").inert = false;
        summary();
      }
    }
    function navigate(then) {
      return operation(async () => {
        if (dirty()) await save();
        if (live()) await then();
      });
    }
    const load = () => operation(async () => {
      const data = await (await apiFetch(endpoint)).json();
      if (!live()) return;
      sheet = data;
      choose(sheet.clips.find(c => matches(c) && c.decision === "pending") || sheet.clips.find(c => matches(c)),false);
    });
    filters.onchange = () => sheet && navigate(() => choose(sheet.clips.find(c => matches(c)),false));
    form.onsubmit = event => {
      event.preventDefault();
      const input = form.elements.clock;
      const parsed = /^(\d{1,5})[:：]([0-5]\d)(\.\d{1,3})?$/.exec(input.value.trim());
      const ms = parsed && Math.round((Number(parsed[1])*60 + Number(parsed[2]) + Number(parsed[3] || 0))*1000);
      if (ms == null || ms >= sheet.duration_ms) {
        input.setCustomValidity(t("cuts.invalid"));
        input.reportValidity();
        return;
      }
      navigate(async () => {
        await persist({start_ms:Math.max(0,ms-5000),end_ms:Math.min(sheet.duration_ms,ms+3000),decision:"pending"});
        if (!live()) return;
        form.hidden = true;
        input.value = "";
        filters.value = "all";
        choose(sheet.clips.find(c => c.number === sheet.clips.length));
        el(".cut-trim").hidden = false;
        action("trim").setAttribute("aria-expanded","true");
      });
    };
    form.elements.clock.oninput = () => form.elements.clock.setCustomValidity("");
    dialog.onclick = event => {
      const target = event.target.closest("button");
      if (!target || busy) return;
      const command = target.dataset.action;
      if (command === "close") return close();
      if (command === "reload") {
        if (!dirty() || window.confirm(t("cuts.discard"))) { loadActivity(); load(); }
        return;
      }
      if (!sheet) return;
      if (command === "add") {
        form.hidden = !form.hidden;
        if (!form.hidden) form.elements.clock.focus();
        return;
      }
      if (command === "render") return navigate(async () => {
        const chosen = selected().sort((a,b) => a.start_ms - b.start_ms);
        const overlap = chosen.some((r,i) => i > 0 && chosen[i-1].end_ms > r.start_ms);
        const message = [t("cuts.confirm",{n:chosen.length}), overlap && t("cuts.overlap"),
          rendered && t("cuts.replace")].filter(Boolean).join("\n");
        if (!chosen.length || !window.confirm(message)) return;
        video.pause();
        await apiFetch(endpoint + "/render",{method:"POST",headers:{"Content-Type":"application/json"},
          body:JSON.stringify(version())});
        if (live()) { dialog.close(); loadActivity(); }
      });
      if (target.dataset.clip) return navigate(() => choose(sheet.clips.find(c => c.id === target.dataset.clip)));
      if (!edit) return;
      const visible = rows(), index = visible.findIndex(c => c.id === edit.id);
      if (command === "next" || command === "prev") {
        const next = visible[index+(command === "next" ? 1 : -1)];
        if (next) navigate(() => choose(sheet.clips.find(c => c.id === next.id)));
      } else if (["keep","reject","pending"].includes(command)) {
        operation(async () => {
          const next = visible[index+1];
          await save(command);
          if (live() && next && command !== "pending") choose(sheet.clips.find(c => c.id === next.id));
        });
      } else if (command === "save") operation(() => save());
      else if (command === "toggle") video.onclick();
      else if (command === "replay") { seek(edit.start_ms); play(); }
      else if (command === "retry") { playingIntent = true; preview(); }
      else if (command === "loop") {
        looping = !looping;
        target.setAttribute("aria-pressed",String(looping));
      } else if (command === "speed") {
        speed = speed === 1 ? .5 : 1;
        video.playbackRate = speed;
        target.textContent = speed+"×";
      } else if (command === "trim") {
        const panel = el(".cut-trim");
        panel.hidden = !panel.hidden;
        target.setAttribute("aria-expanded", String(!panel.hidden));
      } else if (command === "reset") {
        edit.start_ms = row.initial_start_ms;
        edit.end_ms = row.initial_end_ms;
        reviewTrim("start_ms");
      } else if (command === "here" || target.dataset.step) {
        const edge = target.closest("[data-edge]").dataset.edge;
        if (command === "here" && !range) return;
        shift(edge, command === "here" ? Math.round(video.currentTime*1000)+range.start :
          edit[edge]+Number(target.dataset.step));
      }
    };
    dialog.onkeydown = event => {
      if (busy || !edit || event.target.matches("input,select,a") || event.metaKey || event.ctrlKey || event.altKey) return;
      if (event.key === " " && event.target.matches("button")) return;
      const shortcut = {ArrowLeft:"prev", ArrowRight:"next", " ":"toggle"}[event.key];
      if (shortcut) { event.preventDefault(); action(shortcut).click(); }
    };
    load();
  }
  elements.jobList.addEventListener("click", event => {
    const button = event.target.closest("[data-review-cuts]");
    if (button && !document.querySelector("#cutEditor")) open(button);
  });
})();
