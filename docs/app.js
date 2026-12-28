(() => {
  "use strict";

  const PAGE_SIZE = 50;
  const THEME_KEY = "rust-build123d-theme";

  let apiItems = [];
  let filteredItems = [];
  let renderedCount = 0;
  let activeParent = "";
  let projectsData = [];
  let activeTag = "all";

  const $ = (id) => document.getElementById(id);

  // Theme
  function initTheme() {
    const saved = localStorage.getItem(THEME_KEY);
    const theme = saved === "light" || saved === "dark" ? saved : "dark";
    document.documentElement.dataset.theme = theme;
    const btn = $("theme-toggle");
    if (btn) {
      btn.textContent = theme === "dark" ? "Light" : "Dark";
      btn.addEventListener("click", () => {
        const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
        document.documentElement.dataset.theme = next;
        localStorage.setItem(THEME_KEY, next);
        btn.textContent = next === "dark" ? "Light" : "Dark";
      });
    }
  }

  // Tabs
  const TAB_NAMES = ["lookup", "quickstart", "showcase"];

  function switchTab(name, updateHash = true) {
    const tab = TAB_NAMES.includes(name) ? name : "lookup";
    for (const t of TAB_NAMES) {
      const btn = $(`tab-${t}`);
      const panel = $(`panel-${t}`);
      const active = t === tab;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
      panel.classList.toggle("active", active);
    }
    if (updateHash && location.hash !== `#${tab}`) {
      history.replaceState(null, "", `#${tab}`);
    }
  }

  function initTabs() {
    document.querySelectorAll(".tab").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });
    document.querySelectorAll(".lookup-jump").forEach((link) => {
      link.addEventListener("click", (e) => {
        e.preventDefault();
        switchTab("lookup");
        activeParent = "";
        updateParentPill();
        $("crate-filter").value = "all";
        $("kind-filter").value = "all";
        $("api-search").value = link.dataset.q || "";
        applyFilters();
        $("api-search").focus();
      });
    });
    window.addEventListener("hashchange", () => {
      switchTab(location.hash.slice(1), false);
    });
    if (location.hash) {
      switchTab(location.hash.slice(1), false);
    }
  }

  // Safe DOM helpers
  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = text;
    return node;
  }

  function updateParentPill() {
    const wrap = $("parent-filter-wrap");
    const pill = $("parent-filter-pill");
    if (activeParent) {
      wrap.classList.remove("hidden");
      pill.textContent = `${activeParent} ×`;
    } else {
      wrap.classList.add("hidden");
      pill.textContent = "";
    }
  }

  function scoreItem(item, queryLower, tokens) {
    if (!queryLower) return 0;
    const name = item.name.toLowerCase();
    const full = item._hay;
    if (name === queryLower) return 1000;
    if (item.parent && `${item.parent.toLowerCase()}::${name}` === queryLower) return 950;
    if (name.startsWith(queryLower)) return 500;
    if (name.includes(queryLower)) return 260;
    if (item.parent && item.parent.toLowerCase().startsWith(queryLower)) return 180;
    let score = 0;
    for (const tok of tokens) {
      if (name.includes(tok)) score += 60;
      else if (item.parent && item.parent.toLowerCase().includes(tok)) score += 35;
      else if (full.includes(tok)) score += 10;
      else return -1;
    }
    // Slight preference for top-level types & methods over internal FFI items
    if (item.crate === "build123d") score += 6;
    else if (item.crate !== "b123d_occt_sys") score += 2;
    return score;
  }

  function renderResultsChunk() {
    const list = $("results-list");
    const end = Math.min(renderedCount + PAGE_SIZE, filteredItems.length);
    const frag = document.createDocumentFragment();

    for (let i = renderedCount; i < end; i++) {
      const item = filteredItems[i];
      const card = el("article", "result-card");

      const head = el("div", "result-head");
      const titleWrap = el("div", "result-title-wrap");

      const kindBadge = el("span", `badge badge-kind badge-kind-${item.kind}`, item.kind);
      titleWrap.appendChild(kindBadge);

      const displayName = item.parent ? `${item.parent}::${item.name}` : item.name;
      const link = el("a", "result-name", displayName);
      link.href = `./api/${item.url}`;
      titleWrap.appendChild(link);

      if (item.parent) {
        const parentBtn = el("button", "pill", `filter: ${item.parent}`);
        parentBtn.type = "button";
        parentBtn.addEventListener("click", () => {
          activeParent = item.parent;
          updateParentPill();
          applyFilters();
        });
        titleWrap.appendChild(parentBtn);
      }

      const pathText = item.module ? `${item.crate}::${item.module}` : item.crate;
      titleWrap.appendChild(el("span", "result-path", pathText));

      head.appendChild(titleWrap);

      const actions = el("div", "result-actions");
      const copyBtn = el("button", "btn btn-sm btn-outline", "Copy");
      copyBtn.type = "button";
      const copyTarget = item.parent
        ? `${item.crate}::${item.module ? item.module + "::" : ""}${item.parent}::${item.name}`
        : `${item.crate}::${item.module ? item.module + "::" : ""}${item.name}`;
      copyBtn.title = `Copy ${copyTarget}`;
      copyBtn.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(copyTarget);
          copyBtn.textContent = "Copied!";
          setTimeout(() => { copyBtn.textContent = "Copy"; }, 1200);
        } catch {
          copyBtn.textContent = "Failed";
          setTimeout(() => { copyBtn.textContent = "Copy"; }, 1200);
        }
      });
      actions.appendChild(copyBtn);

      const docLink = el("a", "btn btn-sm btn-outline", "Docs →");
      docLink.href = `./api/${item.url}`;
      actions.appendChild(docLink);

      head.appendChild(actions);
      card.appendChild(head);

      if (item.sig) {
        card.appendChild(el("div", "result-sig", item.sig));
      }
      if (item.doc) {
        card.appendChild(el("p", "result-doc", item.doc));
      }
      frag.appendChild(card);
    }

    list.appendChild(frag);
    renderedCount = end;

    const loadMore = $("load-more");
    if (renderedCount < filteredItems.length) {
      loadMore.classList.remove("hidden");
      loadMore.textContent = `Load more (${filteredItems.length - renderedCount} remaining)`;
    } else {
      loadMore.classList.add("hidden");
    }
  }

  function applyFilters() {
    const raw = $("api-search").value.trim();
    const queryLower = raw.toLowerCase();
    const tokens = queryLower ? queryLower.split(/\s+/).filter(Boolean) : [];
    const crateVal = $("crate-filter").value;
    const kindVal = $("kind-filter").value;

    const scored = [];
    for (const item of apiItems) {
      if (crateVal !== "all" && item.crate !== crateVal) continue;
      if (kindVal !== "all" && item.kind !== kindVal) continue;
      if (activeParent && item.parent !== activeParent) continue;
      const sc = scoreItem(item, queryLower, tokens);
      if (sc < 0) continue;
      scored.push([sc, item]);
    }

    if (queryLower) {
      scored.sort((a, b) => b[0] - a[0] || a[1].name.length - b[1].name.length || a[1].name.localeCompare(b[1].name));
    } else {
      const kindRank = { struct: 0, enum: 1, trait: 2, fn: 3, method: 4, type: 5, const: 6, mod: 7 };
      scored.sort((a, b) => (kindRank[a[1].kind] ?? 9) - (kindRank[b[1].kind] ?? 9) || a[1].name.localeCompare(b[1].name));
    }

    filteredItems = scored.map((pair) => pair[1]);
    renderedCount = 0;
    const list = $("results-list");
    list.innerHTML = "";

    const stats = $("search-stats");
    stats.textContent = `${filteredItems.length.toLocaleString()} / ${apiItems.length.toLocaleString()} items`;

    if (filteredItems.length === 0) {
      list.appendChild(el("div", "card muted", "No matching items found. Try broader keywords or reset filters."));
      $("load-more").classList.add("hidden");
      return;
    }

    renderResultsChunk();
  }

  async function loadApiIndex() {
    const errBox = $("lookup-error");
    try {
      const res = await fetch("./api-index.json");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      const rawItems = Array.isArray(data) ? data : (data.items || []);
      apiItems = rawItems.map((it) => ({
        ...it,
        _hay: `${it.name} ${it.parent || ""} ${it.module || ""} ${it.crate} ${it.sig || ""} ${it.doc || ""}`.toLowerCase(),
      }));
      applyFilters();
    } catch (err) {
      errBox.classList.remove("hidden");
      errBox.textContent = `Could not load api-index.json (${err.message}). If running locally, serve docs via HTTP after building the site.`;
      $("search-stats").textContent = "Index unavailable";
    }
  }

  function initSearch() {
    let debounceTimer = null;
    $("api-search").addEventListener("input", () => {
      clearTimeout(debounceTimer);
      debounceTimer = setTimeout(applyFilters, 80);
    });
    $("crate-filter").addEventListener("change", applyFilters);
    $("kind-filter").addEventListener("change", applyFilters);
    $("parent-filter-pill").addEventListener("click", () => {
      activeParent = "";
      updateParentPill();
      applyFilters();
    });
    $("clear-filters").addEventListener("click", () => {
      $("api-search").value = "";
      $("crate-filter").value = "all";
      $("kind-filter").value = "all";
      activeParent = "";
      updateParentPill();
      applyFilters();
    });
    $("load-more").addEventListener("click", renderResultsChunk);

    document.addEventListener("keydown", (e) => {
      const activeTagName = document.activeElement?.tagName;
      const typing = activeTagName === "INPUT" || activeTagName === "TEXTAREA" || activeTagName === "SELECT";
      if (e.key === "/" && !typing && !e.ctrlKey && !e.metaKey) {
        e.preventDefault();
        switchTab("lookup");
        $("api-search").focus();
      } else if (e.key === "Escape" && document.activeElement === $("api-search")) {
        $("api-search").value = "";
        applyFilters();
      }
    });
  }

  // Showcase
  function renderShowcaseTags() {
    const bar = $("showcase-tags");
    bar.innerHTML = "";
    const tags = new Set(["all"]);
    for (const proj of projectsData) {
      for (const t of proj.tags || []) tags.add(t);
    }
    for (const tag of tags) {
      const btn = el("button", `pill ${activeTag === tag ? "pill-active" : ""}`, tag);
      btn.type = "button";
      btn.addEventListener("click", () => {
        activeTag = tag;
        renderShowcaseTags();
        renderShowcaseProjects();
      });
      bar.appendChild(btn);
    }
  }

  function renderShowcaseProjects() {
    const grid = $("showcase-grid");
    grid.innerHTML = "";
    const list = activeTag === "all"
      ? projectsData
      : projectsData.filter((p) => (p.tags || []).includes(activeTag));

    if (list.length === 0) {
      grid.appendChild(el("div", "card muted", "No showcase projects match this tag yet."));
      return;
    }

    for (const proj of list) {
      const card = el("article", "project-card");
      const meta = el("div", "project-meta");
      const status = proj.status === "built-in" ? "built-in" : "community";
      meta.appendChild(el("span", `badge badge-${status}`, status));
      if (proj.author) meta.appendChild(el("span", "", `by ${proj.author}`));
      card.appendChild(meta);

      const title = el("h3");
      const a = el("a", "", proj.title);
      a.href = proj.url;
      a.target = "_blank";
      a.rel = "noopener";
      title.appendChild(a);
      card.appendChild(title);

      card.appendChild(el("p", "", proj.description || ""));

      if (Array.isArray(proj.tags) && proj.tags.length > 0) {
        const tagsWrap = el("div", "project-tags");
        for (const t of proj.tags) {
          const pill = el("button", "pill", t);
          pill.type = "button";
          pill.addEventListener("click", () => {
            activeTag = t;
            renderShowcaseTags();
            renderShowcaseProjects();
          });
          tagsWrap.appendChild(pill);
        }
        card.appendChild(tagsWrap);
      }

      const openLink = el("a", "btn btn-sm btn-outline", "View Project →");
      openLink.href = proj.url;
      openLink.target = "_blank";
      openLink.rel = "noopener";
      card.appendChild(openLink);

      grid.appendChild(card);
    }
  }

  async function loadShowcase() {
    const errBox = $("showcase-error");
    try {
      const res = await fetch("./projects.json");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      projectsData = await res.json();
      renderShowcaseTags();
      renderShowcaseProjects();
    } catch (err) {
      errBox.classList.remove("hidden");
      errBox.textContent = `Could not load projects.json (${err.message}).`;
    }
  }

  initTheme();
  initTabs();
  initSearch();
  loadApiIndex();
  loadShowcase();
})();
