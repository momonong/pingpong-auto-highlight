// Workspace navigation never changes account scope or restarts transfers.
let workspaceView = "library";
let libraryFilter = "all";
const workspaceNav = document.querySelector("#workspaceNav");
const addFootage = document.querySelector("#addFootage");
const addVideoButton = document.querySelector("#addVideoButton");
const openDriveButton = document.querySelector("#openDriveButton");
const activityNotice = document.querySelector("#activityNotice");

function setActivityNotice(key) {
  activityNotice.hidden = !key;
  if (key) setText(activityNotice, key);
}

function resetWorkspace() {
  workspaceView = "library";
  libraryFilter = "all";
  addFootage.hidden = true;
  addVideoButton.setAttribute("aria-expanded", "false");
  setActivityNotice("workspace.loading");
  applyLibraryFilter();
}

function openAddFootage(focus = null) {
  if (workspaceView !== "library") setWorkspaceView("library");
  addFootage.hidden = false;
  addVideoButton.setAttribute("aria-expanded", "true");
  if (focus) {
    focus.focus({ preventScroll: true });
    addFootage.scrollIntoView({ block: "nearest" });
  }
}

function closeAddFootage() {
  addFootage.hidden = true;
  addVideoButton.setAttribute("aria-expanded", "false");
  addVideoButton.focus({ preventScroll: true });
}

function updateWorkspaceAccess() {
  if (!isAdmin()) workspaceView = "library";
  for (const button of workspaceNav.querySelectorAll("[data-view]")) {
    button.hidden = button.dataset.view !== "library" && !isAdmin();
    button.setAttribute("aria-pressed", String(button.dataset.view === workspaceView));
  }
  document.querySelector(".workspace").hidden = workspaceView !== "library";
  document.querySelector(".workspace-actions").hidden = workspaceView !== "library";
  document.querySelector("#workspaceLead").hidden = workspaceView !== "library";
  setText(document.querySelector("#workspaceTitle"), {
    library: "workspace.title", annotations: "workspace.annotate", admin: "workspace.admin",
  }[workspaceView]);
  elements.adminPanel.hidden = workspaceView !== "admin" || !isAdmin();
  elements.annotationDevBlock.hidden = workspaceView !== "annotations" || !isAdmin();
}

function setWorkspaceView(view) {
  workspaceView = view;
  for (const video of elements.appShell.querySelectorAll("video")) video.pause();
  updateWorkspaceAccess();
  if (workspaceView === "admin") loadAdminDashboard();
}

function applyLibraryFilter() {
  for (const button of document.querySelectorAll("[data-filter]")) {
    button.setAttribute("aria-pressed", String(button.dataset.filter === libraryFilter));
  }
  const lists = [elements.importList, elements.uploadList, elements.jobList];
  let visible = 0;
  let total = 0;
  for (const list of lists) {
    let groupVisible = false;
    const cards = list === elements.jobList ? list.querySelectorAll(".recording-group > .job") : list.children;
    for (const card of cards) {
      total += 1;
      const workflow = card.dataset.workflowState;
      const failed = workflow === "failed" || card.classList.contains("failed");
      const ready = workflow === "ready";
      card.hidden = !(libraryFilter === "all" ||
        (libraryFilter === "failed" && failed) ||
        (libraryFilter === "ready" && ready) ||
        (libraryFilter === "active" && !failed && !ready));
      if (!card.hidden) {
        visible += 1;
        groupVisible = true;
      }
    }
    for (const group of list.querySelectorAll(".recording-group")) {
      group.hidden = !group.querySelector(".job:not([hidden])");
    }
    list.closest(".library-group").hidden = !groupVisible;
  }
  document.querySelector("#filterEmpty").hidden = !total || visible > 0;
}

addVideoButton.addEventListener("click", () => {
  if (addFootage.hidden) openAddFootage(addFootage);
  else closeAddFootage();
});
openDriveButton.addEventListener("click", () => openAddFootage(elements.driveUrl));
document.querySelector("#closeIntakeButton").addEventListener("click", closeAddFootage);
document.querySelector("#accountSettingsButton").addEventListener("click", () => {
  elements.accountSecurity.open = true;
  elements.accountSecurity.scrollIntoView({ block: "nearest" });
  elements.currentPassword.focus({ preventScroll: true });
});
workspaceNav.addEventListener("click", (event) => {
  const button = event.target.closest("[data-view]");
  if (button) setWorkspaceView(button.dataset.view);
});
document.querySelector("#libraryFilters").addEventListener("click", (event) => {
  const button = event.target.closest("[data-filter]");
  if (!button) return;
  libraryFilter = button.dataset.filter;
  applyLibraryFilter();
});
