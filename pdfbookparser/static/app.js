/* ============================================================
   PDFBookParser · 项目展示与解析演示
   数据来源：内置 data/sample.json；本地服务可用时调用 /api/parse。
   结构见 pdfbookparser/pipeline.py。 */
(function () {
  "use strict";

  document.documentElement.classList.add("js");

  const $ = (selector, root) => (root || document).querySelector(selector);
  const ESC_MAP = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };

  function esc(value) {
    return String(value == null ? "" : value).replace(/[&<>"']/g, (ch) => ESC_MAP[ch]);
  }

  function escapeCode(value) {
    return String(value == null ? "" : value).replace(/[&<>]/g, (ch) => ESC_MAP[ch]);
  }

  function numOrNull(value) {
    const number = Number(value);
    return Number.isFinite(number) ? number : null;
  }

  function pad2(number) {
    return String(number).padStart(2, "0");
  }

  function basename(path) {
    if (!path) return "—";
    return String(path).split(/[\\/]/).pop() || String(path);
  }

  function formatBytes(bytes) {
    if (!Number.isFinite(bytes)) return "—";
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
    return (bytes / 1024 / 1024).toFixed(1) + " MB";
  }

  function pageText(start, end) {
    if (start == null) return "—";
    if (end == null || end === start) return String(start + 1);
    return String(start + 1) + "–" + String(end + 1);
  }

  function compressPages(pages) {
    const sorted = Array.from(new Set(pages.map(Number).filter(Number.isFinite))).sort((a, b) => a - b);
    if (!sorted.length) return "";
    const groups = [];
    let start = sorted[0];
    let previous = sorted[0];
    for (let index = 1; index < sorted.length; index += 1) {
      const current = sorted[index];
      if (current === previous + 1) {
        previous = current;
        continue;
      }
      groups.push([start, previous]);
      start = previous = current;
    }
    groups.push([start, previous]);
    return groups
      .map(([from, to]) => (from === to ? String(from + 1) : String(from + 1) + "–" + String(to + 1)))
      .join("、");
  }

  function modeLabel(mode) {
    switch (mode) {
      case "mineru_artifact":
        return "MinerU 产物";
      case "mineru_cache":
        return "MinerU 中间缓存";
      case "result_cache":
        return "完整结果缓存";
      case "mineru_api":
        return "MinerU 云端解析";
      case "mineru_json":
        return "MinerU JSON";
      case "parsed_result":
        return "结构化 JSON";
      case "pdf_text_fallback":
        return "PDF 文本兜底";
      case "sample":
        return "内置示例";
      default:
        return mode ? String(mode) : "本地解析";
    }
  }

  function tocSourceLabel(source) {
    switch (source) {
      case "fallback":
        return "离线规则";
      case "llm_merged":
        return "模型融合";
      case "fallback_direct_structure":
        return "正文直构";
      case "none":
        return "未识别";
      default:
        return source ? String(source) : "未知";
    }
  }

  function reasonText(reason) {
    if (!reason || typeof reason !== "string") return "";
    const match = /heuristic:\{([\s\S]*)\}/.exec(reason);
    if (!match) return reason;
    const labels = {
      lines: "行数",
      avg_len: "平均行长",
      title_hit: "命中目录标题",
      leader_lines: "引导点行",
      trailing_num_lines: "尾页码行",
      short_lines: "短行",
    };
    return match[1]
      .split(",")
      .map((item) => item.trim())
      .filter(Boolean)
      .map((pair) => {
        const index = pair.indexOf(":");
        if (index < 0) return pair;
        const key = pair.slice(0, index).trim().replace(/^'|'$/g, "");
        const value = pair.slice(index + 1).trim().replace(/^'|'$/g, "");
        return (labels[key] || key) + " " + value;
      })
      .join(" · ");
  }

  function matchInfo(node) {
    if (node.kind === "section") {
      return { tone: "none", label: "未编入目录", detail: "正文存在，目录中无对应条目" };
    }
    if (node.kind === "front") {
      return { tone: "muted", label: "卷首", detail: "首个正文标题之前的内容" };
    }
    if (node.inferred) {
      return { tone: "inferred", label: "补目", detail: "原目录无此条，按正文位置补入目录骨架" };
    }
    if (!node.matched) {
      return { tone: "none", label: "未匹配", detail: "目录条目暂未找到对应正文标题" };
    }
    if (node.matchKind === "weak") {
      return { tone: "weak", label: "弱匹配", detail: "前后已匹配区间内降阈值匹配" };
    }
    if (node.matchKind === "direct") {
      return { tone: "jade", label: "正文直配", detail: "未识别到目录页，按正文标题直接构建" };
    }
    return { tone: "jade", label: "强匹配", detail: "顺序前向强匹配" };
  }

  function matchChip(node) {
    if (node.kind === "section") {
      return '<span class="match-chip" data-tone="none">未编入目录</span>';
    }
    if (node.kind === "front") {
      return '<span class="match-chip" data-tone="muted">卷首</span>';
    }
    if (node.inferred) {
      return '<span class="match-chip" data-tone="inferred">补目</span>';
    }
    if (!node.matched) {
      return '<span class="match-chip" data-tone="none">未匹配</span>';
    }
    const kind = node.matchKind === "weak" ? "弱" : node.matchKind === "direct" ? "直配" : "强";
    const tone = node.matchKind === "weak" ? "weak" : "jade";
    const score = node.score != null ? " · " + node.score.toFixed(3) : "";
    return '<span class="match-chip" data-tone="' + tone + '">' + kind + score + "</span>";
  }

  const state = {
    doc: null,
    model: null,
    source: "sample",
    sample: true,
    elapsed: 0,
    backend: {
      available: false,
      checked: false,
      offline: true,
      llm_ready: false,
      vlm_ready: false,
      embedding_ready: false,
      key_configured: false,
      mineru_api_configured: false,
    },
    apiBase: "api/",
    pendingFiles: [],
    busy: false,
    stageTimer: null,
    tab: "overview",
    expanded: new Set(),
    treeQuery: "",
    treeKeep: null,
    activeNodeId: null,
    readerNodeId: null,
    jsonMode: "structure",
    jsonFull: "",
    jsonStructure: "",
    revealObserver: null,
    pdf: {
      libReady: false,
      doc: null,
      available: false,
      status: "idle",
      reason: "",
      name: "",
      token: 0,
      cMapUrl: "",
      standardFontDataUrl: "",
      observer: null,
    },
    compare: {
      nodeId: null,
      page: null,
      syncing: false,
      syncTimer: null,
      scrollRaf: false,
      scrollSource: null,
      view: "pdf",
    },
  };

  const dom = {};
  let toastTimer = null;
  let searchTimer = null;

  document.addEventListener("DOMContentLoaded", init);

  function init() {
    setupWorkspaceNav();
    setupReveal();
    cacheDom();
    bindEvents();
    deriveGithubLink();
    configurePdfJs();
    renderLoading();
    probeBackend();
    loadSample(false);
  }

  function setupWorkspaceNav() {
    const screens = {
      workbench: ["demo"],
      compare: ["compare"],
      about: ["hero", "stats", "idea", "pipeline", "limits", "deploy"],
    };
    const sections = Array.from(document.querySelectorAll("main > section"));
    const footer = document.querySelector(".site-footer");
    function show(name) {
      const visible = new Set(screens[name] || screens.workbench);
      sections.forEach((section) => { section.hidden = !visible.has(section.id); });
      if (footer) footer.hidden = name !== "about";
      document.querySelectorAll("[data-workspace]").forEach((button) => {
        const active = button.dataset.workspace === name;
        button.classList.toggle("is-active", active);
        button.setAttribute("aria-current", active ? "page" : "false");
      });
      document.body.dataset.workspace = name;
      window.scrollTo({ top: 0, behavior: "auto" });
    }
    document.querySelectorAll("[data-workspace]").forEach((button) => {
      button.addEventListener("click", () => show(button.dataset.workspace));
    });
    document.addEventListener("click", (event) => {
      const link = event.target.closest('a[href^="#"]');
      if (!link) return;
      const target = link.getAttribute("href").slice(1);
      if (["idea", "pipeline", "limits", "deploy"].includes(target)) show("about");
      if (target === "compare") show("compare");
      if (target === "demo") show("workbench");
    });
    show("workbench");
  }

  function cacheDom() {
    [
      "backendPill", "backendPillText", "githubLink",
      "proofPages", "proofToc", "proofEntries", "proofMatch", "plateMatch",
      "pipeFact0", "pipeFact1", "pipeFact2", "pipeFact3", "pipeFact4",
      "modeBanner", "modeBannerTitle", "modeBannerText", "modeBannerAction",
      "dropZone", "fileInput", "dropTitle", "dropHint", "dropStatic", "fileList", "forceMineru", "parseBtn", "parseBtnText",
      "sampleBtn", "parseStatus", "modeLineOnline", "modeLineOffline", "configHelpBtn",
      "docTitle", "docMeta", "tabNote", "openReaderBtn", "downloadBtn",
      "tocPagesBadge", "overviewStats", "tocPageList", "pageTimeline", "timelineLegend",
      "matchSummary", "matchMini", "matchBadge", "runChain",
      "treeSearch", "expandAllBtn", "collapseAllBtn", "tocTree",
      "jsonMeta", "jsonView", "copyJsonBtn",
      "readerLayer", "readerBook", "readerTitle", "readerPrev", "readerNext",
      "readerScroll", "readerContent", "readerTocList", "readerProgress", "runningChapter", "runningHead", "readerTop",
      "noticeLayer", "noticeTitle", "noticeBody", "toast", "demoOutput",
      "compareStatusWrap", "compareStatus", "compareSelect", "comparePrev", "compareNext",
      "comparePageIndicator", "compareReaderBtn", "comparePdfName", "compareParsedMeta",
      "comparePdfScroll", "comparePdfPages", "compareParsedScroll", "compareArticle", "compareBody",
    ].forEach((id) => {
      dom[id] = document.getElementById(id);
    });
  }

  /* ---------------------------------------------------------------- events */

  function bindEvents() {
    dom.dropZone.addEventListener("click", (event) => {
      if (event.target === dom.fileInput) return;
      if (!state.backend.available) {
        openNotice("static");
        return;
      }
      dom.fileInput.click();
    });

    dom.dropZone.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        dom.dropZone.click();
      }
    });

    ["dragenter", "dragover"].forEach((type) => {
      dom.dropZone.addEventListener(type, (event) => {
        event.preventDefault();
        if (state.backend.available) dom.dropZone.classList.add("is-dragover");
      });
    });

    ["dragleave", "dragend"].forEach((type) => {
      dom.dropZone.addEventListener(type, () => dom.dropZone.classList.remove("is-dragover"));
    });

    dom.dropZone.addEventListener("drop", (event) => {
      event.preventDefault();
      dom.dropZone.classList.remove("is-dragover");
      if (!state.backend.available) {
        openNotice("static");
        return;
      }
      handleFiles(event.dataTransfer.files);
    });

    dom.fileInput.addEventListener("change", () => {
      handleFiles(dom.fileInput.files);
      dom.fileInput.value = "";
    });

    dom.fileList.addEventListener("click", (event) => {
      const button = event.target.closest("[data-remove-file]");
      if (!button) return;
      state.pendingFiles.splice(Number(button.dataset.removeFile), 1);
      renderFileList();
      updateParseButton();
    });

    dom.parseBtn.addEventListener("click", startParse);
    dom.sampleBtn.addEventListener("click", () => loadSample(true));
    dom.configHelpBtn.addEventListener("click", () => openNotice("config"));
    dom.downloadBtn.addEventListener("click", downloadJSON);

    document.querySelectorAll(".result-tab").forEach((button) => {
      button.addEventListener("click", () => selectTab(button.dataset.tab));
    });

    document.querySelectorAll("[data-json-mode]").forEach((button) => {
      button.addEventListener("click", () => renderJsonView(button.dataset.jsonMode));
    });

    dom.copyJsonBtn.addEventListener("click", () => copyText(state.jsonFull, "完整 JSON 已复制。"));

    dom.treeSearch.addEventListener("input", () => {
      window.clearTimeout(searchTimer);
      searchTimer = window.setTimeout(() => {
        state.treeQuery = dom.treeSearch.value.trim();
        renderTree();
      }, 120);
    });

    dom.expandAllBtn.addEventListener("click", () => {
      if (!state.model) return;
      state.model.catalog.forEach((node) => {
        if (node.children.length) state.expanded.add(node.id);
      });
      renderTree();
    });

    dom.collapseAllBtn.addEventListener("click", () => {
      state.expanded.clear();
      renderTree();
    });

    dom.tocTree.addEventListener("click", (event) => {
      const caret = event.target.closest("[data-toggle-id]");
      if (caret) {
        if (state.treeQuery) return;
        const id = caret.dataset.toggleId;
        if (state.expanded.has(id)) state.expanded.delete(id);
        else state.expanded.add(id);
        renderTree();
        return;
      }
    });

    dom.pageTimeline.addEventListener("click", (event) => {
      const tick = event.target.closest("[data-page]");
      if (!tick || !state.model) return;
      const page = Number(tick.dataset.page);
      const node = nodeForPage(page);
      if (node) {
        if (state.pdf.available) focusCompare(node.id);
        else openReader(node.id);
      } else {
        toast("这一页暂未归入任何章节。", true);
      }
    });

    dom.openReaderBtn.addEventListener("click", () => openReader(null));
    dom.readerPrev.addEventListener("click", () => moveReader(-1));
    dom.readerNext.addEventListener("click", () => moveReader(1));
    dom.readerScroll.addEventListener("scroll", updateReaderProgress);
    dom.readerTop.addEventListener("click", () => {
      dom.readerScroll.scrollTo({ top: 0, behavior: "smooth" });
    });

    dom.readerTocList.addEventListener("click", (event) => {
      const row = event.target.closest("[data-reader-id]");
      if (row) openReader(row.dataset.readerId);
    });

    dom.compareSelect.addEventListener("change", () => focusCompare(dom.compareSelect.value, false));
    dom.comparePrev.addEventListener("click", () => moveCompare(-1));
    dom.compareNext.addEventListener("click", () => moveCompare(1));
    dom.compareReaderBtn.addEventListener("click", () => openReader(state.compare.nodeId));
    dom.comparePdfScroll.addEventListener("scroll", () => scheduleCompareScroll("pdf"));
    dom.compareParsedScroll.addEventListener("scroll", () => scheduleCompareScroll("parsed"));
    dom.compareArticle.addEventListener("click", (event) => {
      const pageButton = event.target.closest("[data-compare-page]");
      if (!pageButton) return;
      const page = Number(pageButton.dataset.comparePage);
      if (Number.isFinite(page)) scrollCompareToPage(page);
    });
    document.querySelectorAll("[data-compare-view]").forEach((button) => {
      button.addEventListener("click", () => {
        state.compare.view = button.dataset.compareView === "parsed" ? "parsed" : "pdf";
        dom.compareBody.dataset.view = state.compare.view;
        document.querySelectorAll("[data-compare-view]").forEach((item) => {
          item.classList.toggle("is-active", item.dataset.compareView === state.compare.view);
        });
      });
    });

    document.addEventListener("click", (event) => {
      if (event.target.closest("[data-close-reader]")) {
        closeReader();
        return;
      }
      if (event.target.closest("[data-close-notice]")) {
        closeNotice();
        return;
      }
      const copyButton = event.target.closest("[data-copy]");
      if (copyButton) {
        const pre = copyButton.closest("pre");
        const code = pre && pre.querySelector("code");
        if (code) copyText(code.textContent, "命令已复制。");
        return;
      }
      const noticeButton = event.target.closest("[data-notice]");
      if (noticeButton) {
        openNotice(noticeButton.dataset.notice);
        return;
      }
      const focusTarget = event.target.closest("[data-focus-id]");
      if (focusTarget) {
        focusCompare(focusTarget.dataset.focusId);
        return;
      }
      const readTarget = event.target.closest("[data-read-id]");
      if (readTarget) {
        openReader(readTarget.dataset.readId);
      }
    });

    document.addEventListener("keydown", (event) => {
      if (event.key !== "Escape") return;
      if (!dom.noticeLayer.hidden) {
        closeNotice();
      } else if (!dom.readerLayer.hidden) {
        closeReader();
      }
    });
  }

  function deriveGithubLink() {
    const meta = document.querySelector('meta[name="github-repo"]');
    let url = meta ? meta.getAttribute("content").trim() : "";
    if (!url && /\.github\.io$/i.test(location.hostname)) {
      const owner = location.hostname.split(".")[0];
      const repo = location.pathname.split("/").filter(Boolean)[0];
      url = repo ? "https://github.com/" + owner + "/" + repo : "https://github.com/" + owner;
    }
    if (url) {
      dom.githubLink.href = url;
      dom.githubLink.hidden = false;
    }
  }

  /* ---------------------------------------------------------------- backend */

  function fetchWithTimeout(url, milliseconds) {
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), milliseconds);
    return fetch(url, { cache: "no-store", signal: controller.signal }).finally(() => {
      window.clearTimeout(timer);
    });
  }

  async function probeBackend() {
    if (location.protocol === "file:" || /\.github\.io$/i.test(location.hostname)) {
      state.backend = {
        available: false,
        checked: true,
        offline: true,
        llm_ready: false,
        vlm_ready: false,
        embedding_ready: false,
        key_configured: false,
        mineru_api_configured: false,
      };
      renderBackendStatus();
      return;
    }
    const candidates = [
      { path: "api/health", base: "api/" },
      { path: "/api/health", base: "/api/" },
    ];
    for (const candidate of candidates) {
      try {
        const response = await fetchWithTimeout(candidate.path, 1600);
        if (!response.ok) continue;
        const data = await response.json();
        if (!data || !data.ok) continue;
        state.apiBase = candidate.base;
        state.backend = {
          available: true,
          checked: true,
          offline: Boolean(data.offline),
          llm_ready: Boolean(data.llm_ready),
          vlm_ready: Boolean(data.vlm_ready),
          embedding_ready: Boolean(data.embedding_ready),
          key_configured: Boolean(data.key_configured),
          mineru_api_configured: Boolean(data.mineru_api_configured),
        };
        renderBackendStatus();
        return;
      } catch (error) {
        /* 继续尝试下一个候选地址 */
      }
    }
    state.backend = {
      available: false,
      checked: true,
      offline: true,
      llm_ready: false,
      vlm_ready: false,
      embedding_ready: false,
      key_configured: false,
      mineru_api_configured: false,
    };
    state.apiBase = "api/";
    renderBackendStatus();
  }

  function renderBackendStatus() {
    const backend = state.backend;
    dom.forceMineru.disabled = !backend.available || !backend.mineru_api_configured;
    const forceHint = dom.forceMineru.closest("label").querySelector("small");
    if (forceHint) {
      forceHint.textContent = backend.mineru_api_configured
        ? "默认按 PDF 内容自动复用缓存；勾选后强制调用 MinerU 并重新运行全流程。"
        : "缓存会自动复用；强制重新解析需配置 MinerU API Token。";
    }
    dom.backendPill.className = "backend-pill " + (backend.available ? "is-backend" : "is-static");
    dom.backendPillText.textContent = backend.available
      ? backend.offline
        ? "本地服务 · 离线模式"
        : "本地服务 · 在线模式"
      : "静态示例模式";

    dom.modeLineOnline.classList.toggle("is-current", backend.available && !backend.offline);
    dom.modeLineOffline.classList.toggle("is-current", !backend.available || backend.offline);

    if (!backend.available) {
      dom.modeBanner.dataset.mode = "static";
      dom.modeBannerTitle.textContent = "静态示例模式 · 当前展示内置数据";
      dom.modeBannerText.textContent =
        "当前是纯静态页面，正在展示《史记·人物列传选》的预解析结果。克隆仓库并启动本地服务后，即可上传自己的 PDF 或 MinerU content_list JSON。";
      setModeAction("如何启用上传");
      dom.dropTitle.textContent = "静态页面不能上传";
      dom.dropHint.textContent = "示例结果已加载；启动本地服务即可解析自己的书";
      dom.dropStatic.textContent = "当前：内置示例数据 · 上传需启动本地服务";
    } else if (backend.offline) {
      dom.modeBanner.dataset.mode = "offline";
      dom.modeBannerTitle.textContent = "本地服务已连接 · 离线规则模式";
      dom.modeBannerText.textContent = backend.key_configured
        ? "服务以离线模式启动，但已检测到 API Key。使用 --online 重启服务即可启用 LLM / VLM / Embedding。"
        : "未配置完整模型参数，上传后将使用版面启发式、文本规则与字符相似度；输出结构不变。";
      setModeAction("配置在线模式");
      dom.dropTitle.textContent = "拖入 PDF 或 content_list.json";
      dom.dropHint.textContent = "或点击选择文件 · 可同时上传 PDF + JSON";
    } else {
      dom.modeBanner.dataset.mode = "online";
      dom.modeBannerTitle.textContent = "本地服务已连接 · 在线模式";
      const ready = [
        backend.llm_ready ? "LLM" : "",
        backend.vlm_ready ? "VLM" : "",
        backend.embedding_ready ? "Embedding" : "",
      ].filter(Boolean);
      dom.modeBannerText.textContent = ready.length
        ? "已就绪：" + ready.join(" / ") + "。不可用的通道会自动降级，不影响离线规则参与。"
        : "在线模式已启动，但暂未检测到完整模型配置；实际解析会自动降级。";
      setModeAction("查看运行方式");
      dom.dropTitle.textContent = "拖入 PDF 或 content_list.json";
      dom.dropHint.textContent = "或点击选择文件 · 可同时上传 PDF + JSON";
    }

    dom.dropZone.classList.toggle("is-static", !backend.available);
    dom.dropZone.setAttribute("aria-disabled", String(!backend.available));
    updateParseButton();
  }

  function setModeAction(text) {
    dom.modeBannerAction.innerHTML = esc(text) + ' <svg class="icon"><use href="#i-arrow-right"></use></svg>';
  }

  function updateParseButton() {
    if (state.busy) {
      dom.parseBtn.disabled = true;
      dom.parseBtnText.textContent = "正在解析…";
    } else if (!state.backend.available) {
      dom.parseBtn.disabled = true;
      dom.parseBtnText.textContent = "静态页面不可上传";
    } else if (!state.pendingFiles.length) {
      dom.parseBtn.disabled = true;
      dom.parseBtnText.textContent = "开始解析";
    } else {
      dom.parseBtn.disabled = false;
      dom.parseBtnText.textContent = "开始解析";
    }
    dom.sampleBtn.disabled = state.busy;
  }

  /* ---------------------------------------------------------------- upload */

  function handleFiles(fileList) {
    if (!state.backend.available) {
      openNotice("static");
      return;
    }
    const accepted = [];
    Array.from(fileList || []).forEach((file) => {
      const lower = file.name.toLowerCase();
      if (!lower.endsWith(".pdf") && !lower.endsWith(".json")) {
        toast("只支持 PDF 或 JSON 文件：" + file.name, true);
        return;
      }
      if (file.size > 200 * 1024 * 1024) {
        toast("文件过大（上限 200 MB）：" + file.name, true);
        return;
      }
      accepted.push(file);
    });
    if (!accepted.length) return;
    const merged = state.pendingFiles.concat(accepted);
    const seen = new Set();
    state.pendingFiles = merged
      .filter((file) => {
        const key = file.name + ":" + file.size;
        if (seen.has(key)) return false;
        seen.add(key);
        return true;
      })
      .slice(0, 4);
    if (merged.length > 4) toast("一次最多放入 4 个文件，已保留前 4 个。", true);
    renderFileList();
    updateParseButton();
  }

  function renderFileList() {
    if (!state.pendingFiles.length) {
      dom.fileList.hidden = true;
      dom.fileList.innerHTML = "";
      return;
    }
    dom.fileList.hidden = false;
    dom.fileList.innerHTML = state.pendingFiles
      .map((file, index) => {
        const icon = file.name.toLowerCase().endsWith(".pdf") ? "i-pdf" : "i-json";
        return (
          '<div class="file-chip"><svg class="icon"><use href="#' + icon + '"></use></svg>' +
          "<span>" + esc(file.name) + "</span>" +
          "<small>" + formatBytes(file.size) + "</small>" +
          '<button type="button" data-remove-file="' + index + '" aria-label="移除 ' + esc(file.name) + '">' +
          '<svg class="icon"><use href="#i-close"></use></svg></button></div>'
        );
      })
      .join("");
  }

  async function startParse() {
    if (!state.backend.available) {
      openNotice("static");
      return;
    }
    if (!state.pendingFiles.length || state.busy) return;

    state.busy = true;
    updateParseButton();
    setStatus("is-busy", "正在读取文件…");
    const stages = dom.forceMineru.checked
      ? ["正在上传至 MinerU…", "等待 MinerU 解析完成…", "正在归一化页面…", "正在识别目录页…", "正在抽取目录树…", "正在匹配标题…", "正在回填正文…"]
      : ["正在归一化页面…", "正在识别目录页…", "正在抽取目录树…", "正在匹配标题…", "正在回填正文…"];
    let stage = 0;
    state.stageTimer = window.setInterval(() => {
      stage = (stage + 1) % stages.length;
      setStatus("is-busy", stages[stage]);
    }, 850);

    const form = new FormData();
    state.pendingFiles.forEach((file) => form.append("files", file, file.name));
    if (dom.forceMineru.checked) form.append("force_mineru", "true");
    const pdfFiles = state.pendingFiles.filter((file) => /\.pdf$/i.test(file.name));
    const pdfFile = pdfFiles.length ? pdfFiles[pdfFiles.length - 1] : null;

    try {
      const response = await fetch(state.apiBase + "parse", { method: "POST", body: form });
      let payload = null;
      try {
        payload = await response.json();
      } catch (error) {
        payload = null;
      }
      if (!response.ok || !payload || !payload.ok) {
        throw new Error((payload && payload.error) || "本地服务返回 HTTP " + response.status);
      }
      if (payload.job_id) {
        setStatus("is-busy", "任务已进入解析队列…");
        while (true) {
          await new Promise((resolve) => window.setTimeout(resolve, 1200));
          const jobResponse = await fetchWithTimeout(
            state.apiBase + "jobs/" + encodeURIComponent(payload.job_id), 10000
          );
          let job = null;
          try { job = await jobResponse.json(); } catch (error) { job = null; }
          if (!jobResponse.ok || !job || !job.ok) {
            throw new Error((job && job.error) || "查询解析任务失败。");
          }
          if (job.status === "done") {
            payload = job;
            break;
          }
          if (job.status === "failed") {
            throw new Error(job.error || "解析任务失败。");
          }
        }
      }
      if (!payload.document) throw new Error("解析结果为空。");
      loadDocument(payload.document, {
        source: payload.source || "local",
        elapsed: payload.elapsed_ms,
        sample: false,
        pdfFile,
      });
      state.pendingFiles = [];
      renderFileList();
      setStatus("is-done", "解析完成" + (payload.elapsed_ms ? " · " + payload.elapsed_ms + " ms" : "") + "。");
      toast("解析完成，已切换到结果概览。");
      if (window.matchMedia("(max-width: 900px)").matches) {
        dom.demoOutput.scrollIntoView({ behavior: "smooth", block: "start" });
      }
    } catch (error) {
      const message = error && error.message ? error.message : "解析失败。";
      setStatus("is-error", "解析失败：" + message + "。请确认本地服务仍在运行。");
      toast("解析失败：" + message, true);
    } finally {
      window.clearInterval(state.stageTimer);
      state.stageTimer = null;
      state.busy = false;
      updateParseButton();
    }
  }

  function setStatus(className, message) {
    dom.parseStatus.className = "parse-status " + (className || "");
    dom.parseStatus.innerHTML =
      esc(message) + (className === "is-busy" ? '<span class="spinner-dots" aria-hidden="true"></span>' : "");
  }

  /* ---------------------------------------------------------------- document */

  async function loadSample(showMessage) {
    try {
      let response = await fetchWithTimeout("data/sample.json", 5000);
      let payload = null;
      if (response.ok) {
        payload = await response.json();
      } else {
        response = await fetchWithTimeout(state.apiBase + "sample", 5000);
        if (!response.ok) throw new Error("示例数据返回 HTTP " + response.status);
        payload = await response.json();
      }
      const document = payload && payload.document ? payload.document : payload;
      if (!document || typeof document !== "object") throw new Error("示例数据格式不正确。");
      if (!showMessage && state.doc && state.source !== "sample") return;
      loadDocument(document, { source: "sample", sample: true, elapsed: 0 });
      if (showMessage) toast("已重新载入内置示例书卷。");
    } catch (error) {
      if (!showMessage && state.doc && state.source !== "sample") return;
      renderLoadError(error);
    }
  }

  function loadDocument(document, meta) {
    if (!document || typeof document !== "object") {
      throw new Error("解析结果为空。");
    }
    if (!dom.readerLayer.hidden) closeReader();
    state.doc = document;
    state.model = buildModel(document);
    state.source = (meta && meta.source) || "local";
    state.sample = Boolean(meta && meta.sample);
    state.elapsed = Number(meta && meta.elapsed) || 0;
    state.tab = "overview";
    state.treeQuery = "";
    state.activeNodeId = null;
    state.readerNodeId = null;
    state.compare.nodeId = null;
    state.compare.page = null;
    state.expanded.clear();
    state.model.catalog.forEach((node) => {
      if (node.children.length && node.depth <= 1) state.expanded.add(node.id);
    });
    state.pendingFiles = [];
    renderFileList();
    if (dom.treeSearch) dom.treeSearch.value = "";

    const title = document.title || "未命名书卷";
    dom.docTitle.textContent = title;
    dom.docTitle.title = title;
    dom.docMeta.innerHTML = renderDocMeta(meta);
    dom.tabNote.textContent = state.sample
      ? "内置示例"
      : modeLabel(state.source) + (state.elapsed ? " · " + state.elapsed + " ms" : "");
    dom.openReaderBtn.disabled = !(state.model.readOrder.length);
    dom.downloadBtn.disabled = false;
    dom.copyJsonBtn.disabled = false;

    renderMetrics();
    renderOverview();
    renderTree();
    prepareJson();
    selectTab("overview");

    if (state.sample) {
      clearPdf("sample");
      renderCompare();
      loadPdfSource({ url: "data/sample.pdf", name: "史记·人物列传选.pdf" });
    } else if (meta && meta.pdfFile) {
      clearPdf("no-pdf");
      renderCompare();
      loadPdfSource({ file: meta.pdfFile, name: meta.pdfFile.name });
    } else {
      clearPdf("no-pdf");
      renderCompare();
    }

    renderBackendStatus();
    window.setTimeout(focusPageFromHash, 0);
  }

  function focusPageFromHash() {
    if (!state.model) return;
    const match = /^#pdf-page=(\d+)$/.exec(window.location.hash || "");
    if (!match) return;
    const page = Math.max(0, Number(match[1]) - 1);
    const node = nodeForPage(page);
    const compareButton = document.querySelector('[data-workspace="compare"]');
    if (compareButton) compareButton.click();
    if (node) focusCompare(node.id);
  }

  function renderDocMeta(meta) {
    const doc = state.doc;
    const metadata = doc.metadata || {};
    const source = metadata.source || {};
    const mineru = source.mineru || {};
    const modelMeta = metadata.model || {};
    const stats = state.model.stats;
    const tocRange = compressPages(state.model.tocPages);
    const parts = [];
    if (state.sample || (meta && meta.sample)) parts.push('<span class="is-sample">内置示例</span>');
    if (mineru.format) parts.push("<span>MinerU " + esc(mineru.format) + "</span>");
    parts.push("<span>" + esc(state.model.pageCount) + " 页</span>");
    if (mineru.block_count != null) parts.push("<span>" + esc(mineru.block_count) + " 块</span>");
    parts.push("<span>目录页 " + esc(tocRange || "未识别") + "</span>");
    parts.push(
      "<span>" + stats.catalogCount + " 条目录 · " + stats.matchedCount + "/" + stats.catalogCount + " 匹配" +
      (stats.inferredCount ? " · 补目 " + stats.inferredCount : "") + "</span>"
    );
    parts.push("<span>" + esc(modelMeta.offline ? "离线规则" : "模型路径") + "</span>");
    if (modelMeta.calls) {
      parts.push(
        "<span>LLM " + (modelMeta.calls.llm || 0) + " 次 · VLM " +
        (modelMeta.calls.vlm || 0) + " 次 · Embedding " +
        (modelMeta.calls.embedding || 0) + " 批</span>"
      );
    }
    if (state.elapsed) parts.push("<span>" + state.elapsed + " ms</span>");
    return parts.join("");
  }

  function buildModel(doc) {
    const byId = Object.create(null);
    const catalog = [];
    let counter = 0;
    let maxPage = -1;

    function walk(raw, parentId, depth) {
      const id = "c" + counter;
      counter += 1;
      const metadata = raw.metadata && typeof raw.metadata === "object" ? raw.metadata : {};
      const contentIndex = metadata.content_index;
      const matched =
        contentIndex !== undefined &&
        contentIndex !== null &&
        Number.isFinite(Number(contentIndex)) &&
        Number(contentIndex) >= 0;
      const inferred = metadata.source === "inferred" || metadata.inferred === true;

      const item = {
        id,
        raw,
        parentId,
        depth,
        kind: "catalog",
        title: String(raw.title || "未命名章节"),
        level: numOrNull(raw.level),
        pageStart: numOrNull(raw.page_start),
        pageEnd: numOrNull(raw.page_end),
        content: Array.isArray(raw.content) ? raw.content : [],
        metadata,
        children: [],
        matched,
        inferred,
        matchKind: inferred ? "inferred" : matched ? String(metadata.match_kind || "strong") : "none",
        score: typeof metadata.match_score === "number" ? metadata.match_score : null,
        tocPageNo: typeof metadata.toc_page_no === "number" ? metadata.toc_page_no : null,
        index: catalog.length + 1,
      };

      if (item.pageStart != null) maxPage = Math.max(maxPage, item.pageStart);
      if (item.pageEnd != null) maxPage = Math.max(maxPage, item.pageEnd);
      byId[id] = item;
      catalog.push(item);

      (Array.isArray(raw.children) ? raw.children : []).forEach((child) => {
        if (!child || typeof child !== "object") return;
        const childId = walk(child, id, depth + 1);
        item.children.push(childId);
      });
      return id;
    }

    (Array.isArray(doc.children) ? doc.children : []).forEach((child) => {
      if (child && typeof child === "object") walk(child, null, 0);
    });

    const front = [];
    if (Array.isArray(doc.front_matter) && doc.front_matter.length) {
      const item = {
        id: "front",
        parentId: null,
        depth: 0,
        kind: "front",
        title: "卷首 · 前置内容",
        level: 0,
        pageStart: 0,
        pageEnd: 0,
        content: doc.front_matter,
        metadata: {},
        children: [],
        matched: false,
        matchKind: "none",
        score: null,
        tocPageNo: null,
        index: null,
      };
      byId[item.id] = item;
      front.push(item);
    }

    const sections = [];
    (Array.isArray(doc.unmatched_sections) ? doc.unmatched_sections : []).forEach((raw, index) => {
      if (!raw || typeof raw !== "object") return;
      const item = {
        id: "s" + index,
        parentId: null,
        depth: 0,
        kind: "section",
        title: String(raw.title || "未命名正文"),
        level: numOrNull(raw.level),
        pageStart: numOrNull(raw.page_start),
        pageEnd: numOrNull(raw.page_end),
        content: Array.isArray(raw.content) ? raw.content : [],
        metadata: {},
        children: [],
        matched: false,
        matchKind: "none",
        score: null,
        tocPageNo: null,
        index: null,
      };
      if (item.pageStart != null) maxPage = Math.max(maxPage, item.pageStart);
      if (item.pageEnd != null) maxPage = Math.max(maxPage, item.pageEnd);
      byId[item.id] = item;
      sections.push(item);
    });

    const pageCount = Math.max(
      Number.isFinite(Number(doc.page_count)) ? Number(doc.page_count) : 0,
      maxPage + 1,
      1
    );
    const tocPages = Array.isArray(doc.toc_pages)
      ? doc.toc_pages.map(Number).filter(Number.isFinite)
      : [];

    const originalCatalog = catalog.filter((node) => !node.inferred);
    const inferredCatalog = catalog.filter((node) => node.inferred);
    const matchedCount = originalCatalog.filter((node) => node.matched).length;
    const strongCount = originalCatalog.filter(
      (node) => node.matched && (node.matchKind === "strong" || node.matchKind === "direct")
    ).length;
    const weakCount = originalCatalog.filter((node) => node.matched && node.matchKind === "weak").length;

    const ordered = catalog
      .concat(sections)
      .sort((left, right) => {
        const leftPage = left.pageStart == null ? Number.MAX_SAFE_INTEGER : left.pageStart;
        const rightPage = right.pageStart == null ? Number.MAX_SAFE_INTEGER : right.pageStart;
        if (leftPage !== rightPage) return leftPage - rightPage;
        return (left.index || 0) - (right.index || 0);
      });

    const contentBlocks = front.concat(catalog, sections).reduce((sum, node) => sum + node.content.length, 0);

    return {
      byId,
      catalog,
      sections,
      front,
      readOrder: front.concat(ordered),
      pageCount,
      tocPages,
      maxPage,
      stats: {
        catalogCount: originalCatalog.length,
        inferredCount: inferredCatalog.length,
        totalCatalogCount: catalog.length,
        matchedCount,
        unmatchedCount: originalCatalog.length - matchedCount,
        strongCount,
        weakCount,
        sectionCount: sections.length,
        matchRate: originalCatalog.length
          ? Math.round((matchedCount / originalCatalog.length) * 100)
          : 0,
        contentBlocks,
      },
    };
  }

  function renderMetrics() {
    const doc = state.doc;
    const model = state.model;
    const metadata = doc.metadata || {};
    const source = metadata.source || {};
    const mineru = source.mineru || {};
    const matching = metadata.matching || {};
    const backfill = metadata.backfill || {};
    const tocMeta = metadata.toc || {};
    const stats = model.stats;
    const tocRange = compressPages(model.tocPages);
    const format = mineru.format ? "MinerU " + mineru.format : "结构化 JSON";
    const blocks = mineru.block_count != null ? mineru.block_count : stats.contentBlocks;

    // 页面顶部的 proof strip 与五步链路是“内置示例”的固定说明；
    // 上传后的真实计数只更新演示区，避免把示例指标误当成当前文件指标。
    if (state.sample) {
      dom.proofPages.textContent = String(model.pageCount);
      dom.proofToc.textContent = model.tocPages.length ? String(model.tocPages.length) : "0";
      dom.proofEntries.textContent = String(stats.catalogCount);
      dom.proofMatch.textContent = stats.catalogCount ? stats.matchRate + "%" : "—";
      dom.plateMatch.textContent = stats.matchedCount + " / " + stats.catalogCount + " MATCHED";

      dom.pipeFact0.textContent = format + " · " + model.pageCount + " 页 · " + blocks + " 块";
      dom.pipeFact1.textContent = model.tocPages.length
        ? "第 " + tocRange + " 页 · " + model.tocPages.length + " 页"
        : "未识别到目录页";
      dom.pipeFact2.textContent =
        stats.catalogCount + " 条" + (tocMeta.refined_levels != null ? " · 层级修正 " + tocMeta.refined_levels : "");
      dom.pipeFact3.textContent =
        stats.matchedCount + "/" + stats.catalogCount + " · 强 " + stats.strongCount + " / 弱 " + stats.weakCount;
      dom.pipeFact4.textContent =
        (backfill.section_count != null ? backfill.section_count : stats.sectionCount) +
        " 节 · " +
        (backfill.content_blocks != null ? backfill.content_blocks : stats.contentBlocks) +
        " 块";
    }

    const ledger = [
      ["PDF 页数", model.pageCount, format],
      ["目录页", model.tocPages.length || "—", model.tocPages.length ? "第 " + tocRange + " 页" : "未识别"],
      [
        "原目录条目",
        stats.catalogCount,
        "已匹配 " + stats.matchedCount + " · 未匹配 " + stats.unmatchedCount +
          (stats.inferredCount ? " · 补目 " + stats.inferredCount : ""),
      ],
      [
        "匹配率",
        stats.catalogCount ? stats.matchRate + "%" : "—",
        "强 " + stats.strongCount + " · 弱 " + stats.weakCount,
      ],
    ];
    dom.overviewStats.innerHTML = ledger
      .map(
        ([label, value, note]) =>
          '<div class="ledger"><span>' + esc(label) + "</span><strong>" + esc(value) +
          "</strong><small>" + esc(note) + "</small></div>"
      )
      .join("");

    const chain = [
      ["01", "归一化", format + " · " + blocks + " 块"],
      ["02", "目录页", model.tocPages.length ? "第 " + tocRange + " 页" : "未识别"],
      ["03", "目录树", stats.catalogCount + " 条原目录" + (stats.inferredCount ? " · 补目 " + stats.inferredCount : "")],
      ["04", "匹配", stats.matchedCount + "/" + stats.catalogCount],
      [
        "05",
        "回填",
        (backfill.section_count != null ? backfill.section_count : stats.sectionCount) + " 节",
      ],
    ];
    dom.runChain.innerHTML = chain
      .map(
        ([no, label, value]) =>
          '<div class="run-step"><span>' + no + "</span><b>" + esc(label) +
          "</b><small>" + esc(value) + "</small></div>"
      )
      .join("");
  }

  function renderOverview() {
    if (!state.doc || !state.model) return;
    const model = state.model;
    const doc = state.doc;
    const metadata = doc.metadata || {};
    const modelMeta = metadata.model || {};
    const tocRange = compressPages(model.tocPages);
    const stats = model.stats;

    dom.tocPagesBadge.textContent = model.tocPages.length
      ? "第 " + tocRange + " 页 · " + model.tocPages.length + " 页"
      : "未识别到目录页";
    dom.matchBadge.textContent = stats.catalogCount
      ? stats.matchedCount + " / " + stats.catalogCount + " 匹配 · " + stats.matchRate + "%" +
        (stats.inferredCount ? " · 补目 " + stats.inferredCount : "")
      : "未识别到目录条目";

    renderTocPageList();
    renderTimeline();
    renderMatchSummary();
  }

  function renderTocPageList() {
    const doc = state.doc;
    const model = state.model;
    const entries = (Array.isArray(doc.page_classification) ? doc.page_classification : []).filter(
      (entry) => entry && entry.final_type === "toc"
    );
    if (!entries.length && !model.tocPages.length) {
      dom.tocPageList.innerHTML =
        '<div class="toc-page-card"><div class="toc-page-no">—<small>PDF 页</small></div><div><p class="toc-page-evidence">这份结果没有识别到目录页。若正文标题清晰，流水线可能直接按正文标题构建结构。</p></div></div>';
      return;
    }

    const cards = (entries.length
      ? entries
      : model.tocPages.map((page) => ({ page_idx: page, llm_score: null, vlm_score: null, reason: "" }))
    )
      .map((entry) => {
        const llm = Number(entry.llm_score);
        const vlm = Number(entry.vlm_score);
        const llmPct = Number.isFinite(llm) ? Math.max(0, Math.min(1, llm)) * 100 : 0;
        const vlmPct = Number.isFinite(vlm) ? Math.max(0, Math.min(1, vlm)) * 100 : 0;
        const pageNo = Number.isFinite(Number(entry.page_idx)) ? Number(entry.page_idx) + 1 : "—";
        const evidence = reasonText(entry.reason);
        const tag = llmPct || vlmPct ? "双通道融合" : "启发式命中";
        return (
          '<div class="toc-page-card">' +
          '<div class="toc-page-no">' + pageNo + "<small>PDF 页</small></div>" +
          "<div>" +
          '<div class="meter-row"><span>LLM</span><span class="meter"><span style="width:' + llmPct.toFixed(1) + '%"></span></span><b>' +
          (Number.isFinite(llm) ? llm.toFixed(2) : "—") + "</b></div>" +
          '<div class="meter-row"><span>VLM</span><span class="meter"><span style="width:' + vlmPct.toFixed(1) + '%"></span></span><b>' +
          (Number.isFinite(vlm) ? vlm.toFixed(2) : "—") + "</b></div>" +
          (evidence ? '<p class="toc-page-evidence">' + esc(evidence) + "</p>" : "") +
          '<span class="toc-page-tag">' + esc(tag) + "</span>" +
          "</div></div>"
        );
      })
      .join("");

    const note = modelMetaOffline()
      ? '<p class="toc-page-note">当前结果来自离线规则路径。示例中的 LLM / VLM 分数为既有解析产物记录；实时离线解析不会发起模型请求。</p>'
      : '<p class="toc-page-note">目录页由文本与视觉双通道判断，再按连续区间与交集密度融合。</p>';
    dom.tocPageList.innerHTML = cards + note;
  }

  function modelMetaOffline() {
    const modelMeta = (state.doc && state.doc.metadata && state.doc.metadata.model) || {};
    return Boolean(modelMeta.offline);
  }

  function renderTimeline() {
    const model = state.model;
    const tocSet = new Set(model.tocPages);
    const chapterStarts = new Set(
      model.catalog.filter((node) => node.depth === 0 && node.pageStart != null).map((node) => node.pageStart)
    );
    const ticks = [];
    for (let page = 0; page < model.pageCount; page += 1) {
      const isToc = tocSet.has(page);
      const isChapter = chapterStarts.has(page);
      const showLabel = page === 0 || isToc || page % 10 === 0 || (isChapter && model.pageCount <= 140);
      const node = model.catalog.find((item) => item.pageStart === page && item.depth === 0);
      const title = "PDF 第 " + (page + 1) + " 页" + (isToc ? " · 目录页" : "") + (node ? " · " + node.title : "");
      ticks.push(
        '<button class="tick' + (isToc ? " is-toc" : "") + (isChapter ? " is-chapter" : "") +
          '" type="button" data-page="' + page + '" title="' + esc(title) + '" aria-label="' + esc(title) + '">' +
          (showLabel ? '<span class="tick-label">' + (page + 1) + "</span>" : "") +
          "</button>"
      );
    }
    dom.pageTimeline.innerHTML = ticks.join("");
    dom.timelineLegend.innerHTML =
      '<span><i class="toc"></i>目录页</span><span><i class="chapter"></i>章首</span><span><i></i>正文页</span>';
  }

  function renderMatchSummary() {
    const doc = state.doc;
    const model = state.model;
    const stats = model.stats;
    if (!stats.catalogCount) {
      dom.matchSummary.innerHTML = '<div class="match-legend">未识别到目录条目，无法进行标题匹配。</div>';
      dom.matchMini.innerHTML = "";
      return;
    }
    const total = stats.catalogCount;
    const strongPct = (stats.strongCount / total) * 100;
    const weakPct = (stats.weakCount / total) * 100;
    const nonePct = (stats.unmatchedCount / total) * 100;
    dom.matchSummary.innerHTML =
      '<div class="match-meter" aria-label="匹配状态比例">' +
      '<span class="strong" style="width:' + strongPct.toFixed(2) + '%"></span>' +
      '<span class="weak" style="width:' + weakPct.toFixed(2) + '%"></span>' +
      '<span class="none" style="width:' + nonePct.toFixed(2) + '%"></span></div>' +
      '<div class="match-legend">' +
      '<span><i class="strong"></i>强匹配 ' + stats.strongCount + "</span>" +
      '<span><i class="weak"></i>弱匹配 ' + stats.weakCount + "</span>" +
      '<span><i class="none"></i>未匹配 ' + stats.unmatchedCount + "</span>" +
      (stats.inferredCount ? '<span><i class="inferred"></i>补目 ' + stats.inferredCount + "</span>" : "") +
      '<span><i></i>卷外正文 ' + stats.sectionCount + "</span></div>";

    const rows = (Array.isArray(doc.match_table) ? doc.match_table : []).slice(0, 10);
    if (!rows.length) {
      dom.matchMini.innerHTML =
        '<div class="match-row"><span class="from">—</span><span class="arrow">→</span><span class="to">暂无匹配记录</span><span class="score-badge" data-kind="none">—</span></div>';
      return;
    }
    dom.matchMini.innerHTML = rows
      .map((row) => {
        const kind = row.kind === "weak" ? "weak" : row.kind === "none" ? "none" : "strong";
        const score = Number(row.score);
        return (
          '<div class="match-row">' +
          '<span class="from">' + esc(row.toc_title || "—") + "</span>" +
          '<span class="arrow">→</span>' +
          '<span class="to">' + esc(row.content_title || "—") + "</span>" +
          '<span class="score-badge" data-kind="' + kind + '">' +
          (Number.isFinite(score) ? score.toFixed(3) : "—") + "</span></div>"
        );
      })
      .join("");
  }

  function nodeForPage(page) {
    const model = state.model;
    const candidates = model.readOrder.filter(
      (node) => node.pageStart != null && node.pageEnd != null && page >= node.pageStart && page <= node.pageEnd
    );
    candidates.sort((left, right) => {
      const leftRange = left.pageEnd - left.pageStart;
      const rightRange = right.pageEnd - right.pageStart;
      if (leftRange !== rightRange) return leftRange - rightRange;
      return left.kind === "catalog" ? -1 : 1;
    });
    return candidates[0] || null;
  }

  /* ---------------------------------------------------------------- tree */

  function renderTree() {
    if (!state.model) return;
    const model = state.model;
    const query = state.treeQuery.trim();
    state.treeKeep = query ? computeTreeKeep(query.toLowerCase()) : null;

    const groups = [];
    if (model.front.length) {
      const rows = model.front.map((node) => renderTreeBranch(node, false)).join("");
      if (rows) {
        groups.push(
          '<div class="tree-group"><div class="tree-group-head"><span>卷首</span><b>' + model.front.length +
          " 项</b></div>" + rows + "</div>"
        );
      }
    }

    if (model.catalog.length) {
      const roots = model.catalog.filter((node) => node.parentId == null);
      const rows = roots.map((node) => renderTreeBranch(node, Boolean(query))).join("");
      if (rows) {
        groups.push(
          '<div class="tree-group"><div class="tree-group-head"><span>目录骨架</span><b>' + model.stats.catalogCount +
          " 条原目录" + (model.stats.inferredCount ? " · 补目 " + model.stats.inferredCount : "") +
          "</b></div>" + rows + "</div>"
        );
      }
    }

    if (model.sections.length) {
      const rows = model.sections.map((node) => renderTreeBranch(node, false)).join("");
      if (rows) {
        groups.push(
          '<div class="tree-group"><div class="tree-group-head"><span>卷外正文</span><b>' + model.sections.length +
          " 节</b></div>" + rows + "</div>"
        );
      }
    }

    dom.tocTree.innerHTML = groups.length
      ? groups.join("")
      : '<div class="tree-empty">没有找到匹配的目录标题。</div>';
  }

  function computeTreeKeep(query) {
    const model = state.model;
    const all = model.front.concat(model.catalog, model.sections);
    const matched = new Set();
    all.forEach((node) => {
      if (node.title.toLowerCase().includes(query)) matched.add(node.id);
    });
    const keep = new Set(matched);
    matched.forEach((id) => {
      let parentId = model.byId[id] && model.byId[id].parentId;
      while (parentId) {
        keep.add(parentId);
        parentId = model.byId[parentId] ? model.byId[parentId].parentId : null;
      }
    });
    function addDescendants(id) {
      const node = model.byId[id];
      if (!node) return;
      node.children.forEach((childId) => {
        keep.add(childId);
        addDescendants(childId);
      });
    }
    matched.forEach(addDescendants);
    return keep;
  }

  function renderTreeBranch(node, forceOpen) {
    const model = state.model;
    if (state.treeKeep && !state.treeKeep.has(node.id)) return "";
    const children = node.children.map((id) => model.byId[id]).filter(Boolean);
    const open = forceOpen || state.expanded.has(node.id);
    const hasChildren = children.length > 0;
    const page = node.pageStart == null ? "—" : pageText(node.pageStart, node.pageEnd);
    const index = node.kind === "catalog" ? pad2(node.index) : node.kind === "front" ? "卷" : "文";
    const title = highlightText(node.title, state.treeQuery);
    const row =
      '<div class="tree-row' + (state.activeNodeId === node.id ? " is-current" : "") +
      '" data-id="' + node.id + '" data-depth="' + node.depth + '" style="--depth:' + node.depth + '">' +
      '<button class="tree-caret' + (hasChildren ? "" : " is-leaf") + (open && hasChildren ? " is-open" : "") +
      '" type="button" data-toggle-id="' + node.id + '" aria-label="' + (open ? "收起" : "展开") +
      '" aria-expanded="' + String(open && hasChildren) + '"><svg class="icon"><use href="#i-chevron"></use></svg></button>' +
      '<button class="tree-link" type="button" data-focus-id="' + node.id + '" title="定位原文与解析结果">' +
      '<span class="tree-index">' + index + "</span>" +
      '<span class="tree-title">' + title + "</span>" +
      '<span class="tree-leader"></span>' +
      '<span class="tree-page">' + esc(page) + "</span>" +
      matchChip(node) +
      "</button></div>";
    if (!hasChildren) return '<div class="tree-branch">' + row + "</div>";
    return (
      '<div class="tree-branch">' + row +
      '<div class="tree-children"' + (open ? "" : " hidden") + ">" +
      children.map((child) => renderTreeBranch(child, forceOpen)).join("") +
      "</div></div>"
    );
  }

  function highlightText(text, query) {
    const source = String(text == null ? "" : text);
    const needle = String(query || "").trim();
    if (!needle) return esc(source);
    const index = source.toLowerCase().indexOf(needle.toLowerCase());
    if (index < 0) return esc(source);
    return (
      esc(source.slice(0, index)) +
      "<mark>" + esc(source.slice(index, index + needle.length)) + "</mark>" +
      esc(source.slice(index + needle.length))
    );
  }

  function markActiveTree() {
    if (!dom.tocTree) return;
    dom.tocTree.querySelectorAll(".tree-row").forEach((row) => {
      row.classList.toggle("is-current", row.dataset.id === state.activeNodeId);
    });
  }

  /* ---------------------------------------------------------------- reveal */

  function setupReveal() {
    const items = Array.from(document.querySelectorAll(".reveal"));
    if (!items.length) return;
    if (!("IntersectionObserver" in window)) {
      items.forEach((item) => item.classList.add("is-visible"));
      return;
    }
    state.revealObserver = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (!entry.isIntersecting) return;
          entry.target.classList.add("is-visible");
          state.revealObserver.unobserve(entry.target);
        });
      },
      { rootMargin: "0px 0px -6% 0px", threshold: 0.06 }
    );
    items.forEach((item) => state.revealObserver.observe(item));
  }

  /* ---------------------------------------------------------------- pdf.js */

  function configurePdfJs() {
    const lib = window.pdfjsLib;
    if (!lib || !lib.GlobalWorkerOptions) {
      state.pdf.libReady = false;
      return;
    }
    try {
      const base = document.baseURI;
      lib.GlobalWorkerOptions.workerSrc = new URL("vendor/pdfjs/build/pdf.worker.min.js", base).href;
      state.pdf.cMapUrl = new URL("vendor/pdfjs/cmaps/", base).href;
      state.pdf.standardFontDataUrl = new URL("vendor/pdfjs/standard_fonts/", base).href;
      state.pdf.libReady = true;
    } catch (error) {
      state.pdf.libReady = false;
    }
  }

  function clearPdf(reason) {
    state.pdf.token += 1;
    if (state.pdf.observer) {
      state.pdf.observer.disconnect();
      state.pdf.observer = null;
    }
    if (state.pdf.doc) {
      try {
        state.pdf.doc.destroy();
      } catch (error) {
        /* 已销毁 */
      }
    }
    state.pdf.doc = null;
    state.pdf.available = false;
    state.pdf.status = "idle";
    state.pdf.name = "";
    state.pdf.reason = reason || "";
  }

  async function loadPdfSource(source) {
    if (!state.pdf.libReady) {
      state.pdf.status = "error";
      state.pdf.reason = "pdf.js 资源未载入，请确认 static/vendor/pdfjs 已随页面发布。";
      renderCompare();
      return;
    }
    const token = state.pdf.token + 1;
    state.pdf.token = token;
    if (state.pdf.observer) {
      state.pdf.observer.disconnect();
      state.pdf.observer = null;
    }
    if (state.pdf.doc) {
      try {
        state.pdf.doc.destroy();
      } catch (error) {
        /* 已销毁 */
      }
      state.pdf.doc = null;
    }
    state.pdf.available = false;
    state.pdf.status = "loading";
    state.pdf.reason = "";
    state.pdf.name = (source && source.name) || "";
    renderCompare();

    try {
      let data = null;
      if (source && source.file) {
        data = new Uint8Array(await source.file.arrayBuffer());
      } else if (source && source.url) {
        const response = await fetch(source.url, { cache: "no-store" });
        if (!response.ok) throw new Error("原文 PDF 返回 HTTP " + response.status);
        data = new Uint8Array(await response.arrayBuffer());
      } else {
        throw new Error("没有可用的 PDF 文件。");
      }
      if (token !== state.pdf.token) return;
      const loadingTask = window.pdfjsLib.getDocument({
        data,
        cMapUrl: state.pdf.cMapUrl,
        cMapPacked: true,
        standardFontDataUrl: state.pdf.standardFontDataUrl,
      });
      const doc = await loadingTask.promise;
      if (token !== state.pdf.token) {
        doc.destroy();
        return;
      }
      state.pdf.doc = doc;
      state.pdf.available = true;
      state.pdf.status = "ready";
      state.pdf.name = state.pdf.name || "原始 PDF";
      renderCompare();
    } catch (error) {
      if (token !== state.pdf.token) return;
      state.pdf.available = false;
      if (state.sample) {
        state.pdf.status = "idle";
        state.pdf.reason = "sample-missing";
      } else {
        state.pdf.status = "error";
        state.pdf.reason =
          (error && error.message) || "PDF 载入失败，请确认文件是有效的 PDF。";
      }
      renderCompare();
    }
  }

  /* ---------------------------------------------------------------- compare */

  function pickCompareNode() {
    const model = state.model;
    if (!model) return null;
    return (
      model.catalog.find((node) => node.matched && node.content.length && node.pageStart != null) ||
      model.catalog.find((node) => node.content.length) ||
      model.front[0] ||
      model.sections[0] ||
      model.readOrder[0] ||
      null
    );
  }

  function nodePageRange(node) {
    if (!node) return null;
    let start = node.pageStart;
    let end = node.pageEnd;
    if (start == null) {
      let found = false;
      (node.content || []).forEach((block) => {
        const value = Number(block && block.page_idx);
        if (!Number.isFinite(value)) return;
        if (!found) {
          start = value;
          end = value;
          found = true;
        } else {
          start = Math.min(start, value);
          end = Math.max(end, value);
        }
      });
    }
    if (!Number.isFinite(start)) return null;
    start = Math.max(0, Math.floor(start));
    end = !Number.isFinite(end) || end < start ? start : Math.floor(end);
    if (state.pdf.doc && state.pdf.doc.numPages > 0) {
      const total = state.pdf.doc.numPages;
      start = Math.min(start, total - 1);
      end = Math.min(end, total - 1);
    }
    return { start, end };
  }

  function focusCompare(nodeId, shouldScroll) {
    if (!state.model) {
      toast("还没有可对照的解析结果。", true);
      return;
    }
    const node = state.model.byId[nodeId];
    if (!node) return;
    state.compare.nodeId = node.id;
    state.activeNodeId = node.id;
    markActiveTree();
    renderCompare();
    if (shouldScroll === false) return;
    const section = document.getElementById("compare");
    if (section) section.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function moveCompare(direction) {
    if (!state.model || !state.compare.nodeId) return;
    const order = state.model.readOrder;
    const index = order.findIndex((node) => node.id === state.compare.nodeId);
    const next = index + direction;
    if (next >= 0 && next < order.length) focusCompare(order[next].id, false);
  }

  function renderCompare() {
    if (!dom.compareSelect) return;
    if (!state.model) {
      dom.compareSelect.innerHTML = "";
      dom.compareStatusWrap.dataset.state = "idle";
      dom.compareStatus.textContent = "等待解析结果";
      dom.comparePageIndicator.textContent = "—";
      dom.comparePdfName.textContent = "未载入";
      dom.compareParsedMeta.textContent = "—";
      dom.comparePdfPages.innerHTML = renderPdfPlaceholder();
      dom.compareArticle.innerHTML =
        '<div class="empty-state">解析结果载入后，这里会显示与原文页对应的章节内容。</div>';
      dom.comparePrev.disabled = true;
      dom.compareNext.disabled = true;
      return;
    }

    const model = state.model;
    const order = model.readOrder;
    dom.compareSelect.innerHTML = order
      .map((node) => {
        const depth = node.kind === "catalog" ? node.depth : 0;
        const label = (depth ? "　".repeat(depth) : "") + (node.title || "未命名章节");
        return '<option value="' + node.id + '">' + esc(label) + "</option>";
      })
      .join("");

    let node = state.compare.nodeId ? model.byId[state.compare.nodeId] : null;
    if (!node) node = pickCompareNode();
    state.compare.nodeId = node ? node.id : null;
    if (node) dom.compareSelect.value = node.id;

    updateCompareStatus();
    updateCompareControls(node);
    dom.comparePdfName.textContent = state.pdf.available
      ? state.pdf.name || "原始 PDF"
      : state.sample
        ? "示例未附带"
        : "未载入";
    dom.compareParsedMeta.textContent = node
      ? node.content.length + " 段 · 第 " + pageText(node.pageStart, node.pageEnd) + " 页"
      : "—";

    renderComparePdf(node);
    renderCompareParsed(node);

    state.compare.syncing = true;
    window.clearTimeout(state.compare.syncTimer);
    state.compare.syncTimer = window.setTimeout(() => {
      state.compare.syncing = false;
    }, 140);
    window.requestAnimationFrame(() => {
      const range = node ? nodePageRange(node) : null;
      if (range) scrollCompareToPage(range.start, { silent: true });
      else updateComparePageIndicator(state.compare.page);
    });
  }

  function updateCompareStatus() {
    let stateName = "idle";
    let text = "等待载入 PDF";
    if (state.pdf.status === "loading") {
      stateName = "loading";
      text = "正在载入原文 PDF…";
    } else if (state.pdf.status === "error") {
      stateName = "error";
      text = "原文 PDF 载入失败";
    } else if (state.pdf.available) {
      stateName = "ready";
      text = "原文与解析结果已同步";
    } else if (state.sample) {
      text = "静态示例 · 未附带原文 PDF";
    } else if (state.pdf.reason === "no-pdf") {
      text = "本次解析未上传 PDF";
    }
    dom.compareStatusWrap.dataset.state = stateName;
    dom.compareStatus.textContent = text;
  }

  function updateCompareControls(node) {
    const order = state.model ? state.model.readOrder : [];
    const index = node ? order.findIndex((item) => item.id === node.id) : -1;
    dom.comparePrev.disabled = index <= 0;
    dom.compareNext.disabled = index < 0 || index >= order.length - 1;
    dom.comparePrev.title = index > 0 ? order[index - 1].title : "已经是第一章";
    dom.compareNext.title =
      index >= 0 && index < order.length - 1 ? order[index + 1].title : "已经是最后一章";
  }

  function renderComparePdf(node) {
    if (!state.pdf.available || !state.pdf.doc) {
      if (state.pdf.observer) {
        state.pdf.observer.disconnect();
        state.pdf.observer = null;
      }
      dom.comparePdfPages.innerHTML = renderPdfPlaceholder();
      return;
    }
    const total = state.pdf.doc.numPages;
    const range = nodePageRange(node) || { start: 0, end: Math.min(total - 1, 2) };
    const start = Math.max(0, Math.min(range.start, total - 1));
    const end = Math.max(start, Math.min(range.end, total - 1));
    const parts = [];
    for (let page = start; page <= end; page += 1) {
      parts.push(
        '<div class="pdf-page" data-page="' + page + '">' +
          '<div class="pdf-canvas" data-page="' + page + '" data-rendered="0">' +
          '<div class="pdf-skeleton"></div></div>' +
          '<span class="pdf-page-label">P. ' + (page + 1) + "</span></div>"
      );
    }
    dom.comparePdfPages.innerHTML = parts.join("");
    observePdfPages();
  }

  function renderPdfPlaceholder() {
    if (state.pdf.status === "loading") {
      return (
        '<div class="pdf-placeholder">' +
        '<div class="pdf-placeholder-icon"><svg class="icon"><use href="#i-pdf"></use></svg></div>' +
        "<h4>正在载入原文 PDF</h4>" +
        "<p>使用页面内置的 pdf.js 渲染，不依赖外部 CDN。</p></div>"
      );
    }
    if (state.pdf.status === "error") {
      return (
        '<div class="pdf-placeholder">' +
        '<div class="pdf-placeholder-icon" style="color:var(--danger)"><svg class="icon"><use href="#i-pdf"></use></svg></div>' +
        "<h4>原文 PDF 未能载入</h4>" +
        "<p>" + esc(state.pdf.reason || "请确认文件是有效的 PDF。") + "</p>" +
        "<p>右侧仍可查看解析出的章节内容。</p></div>"
      );
    }
    if (!state.pdf.libReady) {
      return (
        '<div class="pdf-placeholder">' +
        '<div class="pdf-placeholder-icon"><svg class="icon"><use href="#i-pdf"></use></svg></div>' +
        "<h4>pdf.js 资源未载入</h4>" +
        "<p>请确认 <code>static/vendor/pdfjs</code> 随页面一起发布，然后刷新页面。</p></div>"
      );
    }
    if (state.sample) {
      return (
        '<div class="pdf-placeholder">' +
        '<div class="pdf-placeholder-icon"><svg class="icon"><use href="#i-compare"></use></svg></div>' +
        "<h4>示例未附带原文 PDF</h4>" +
        "<p>内置示例只包含解析后的 JSON。克隆项目并启动本地服务，上传自己的 PDF 后即可在这里逐页对照。</p>" +
        '<button class="button small quiet" type="button" data-notice="static">如何启动本地服务</button></div>'
      );
    }
    return (
      '<div class="pdf-placeholder">' +
      '<div class="pdf-placeholder-icon"><svg class="icon"><use href="#i-upload"></use></svg></div>' +
      "<h4>本次解析没有上传 PDF</h4>" +
      "<p>同时上传 PDF 与 content_list JSON，或仅上传 PDF 使用文本层兜底，即可在左侧看到原始页面。</p></div>"
    );
  }

  function observePdfPages() {
    if (state.pdf.observer) {
      state.pdf.observer.disconnect();
      state.pdf.observer = null;
    }
    const holders = Array.from(dom.comparePdfPages.querySelectorAll(".pdf-canvas"));
    if (!holders.length) return;
    if (!("IntersectionObserver" in window)) {
      holders.forEach((holder) => renderPdfPage(Number(holder.dataset.page), holder));
      return;
    }
    state.pdf.observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (!entry.isIntersecting) return;
          state.pdf.observer.unobserve(entry.target);
          renderPdfPage(Number(entry.target.dataset.page), entry.target);
        });
      },
      { root: dom.comparePdfScroll, rootMargin: "800px 0px" }
    );
    holders.forEach((holder) => state.pdf.observer.observe(holder));
  }

  async function renderPdfPage(pageIndex, holder) {
    if (!Number.isFinite(pageIndex) || !state.pdf.doc) return;
    if (holder.dataset.rendered === "1") return;
    holder.dataset.rendered = "1";
    try {
      const page = await state.pdf.doc.getPage(pageIndex + 1);
      if (!holder.isConnected) return;
      const unscaled = page.getViewport({ scale: 1 });
      const width = Math.max(320, holder.clientWidth || 640);
      const scale = width / unscaled.width;
      const viewport = page.getViewport({ scale });
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const canvas = document.createElement("canvas");
      canvas.width = Math.max(1, Math.floor(viewport.width * dpr));
      canvas.height = Math.max(1, Math.floor(viewport.height * dpr));
      canvas.style.width = "100%";
      canvas.style.height = "auto";
      const context = canvas.getContext("2d", { alpha: false });
      const params = { canvasContext: context, viewport };
      if (dpr !== 1) params.transform = [dpr, 0, 0, dpr, 0, 0];
      await page.render(params).promise;
      if (!holder.isConnected) return;
      holder.innerHTML = "";
      holder.appendChild(canvas);
    } catch (error) {
      holder.dataset.rendered = "0";
      holder.innerHTML = '<div class="pdf-skeleton"></div>';
    }
  }

  function renderCompareParsed(node) {
    if (!node) {
      dom.compareArticle.innerHTML =
        '<div class="empty-state">没有可展示的章节内容。</div>';
      return;
    }
    const model = state.model;
    const info = matchInfo(node);
    const range = nodePageRange(node);
    const children = node.children.map((id) => model.byId[id]).filter(Boolean);
    const blocks = (node.content || []).filter((block) => block && typeof block === "object");

    const groups = [];
    let current = null;
    blocks.forEach((block) => {
      let page = Number(block.page_idx);
      if (!Number.isFinite(page)) page = node.pageStart;
      if (!current || current.page !== page) {
        current = { page, blocks: [] };
        groups.push(current);
      }
      current.blocks.push(block);
    });

    const eyebrow =
      node.kind === "section"
        ? "正文遗珠 · 未编入目录"
        : node.inferred
          ? "补目 · 原目录缺失"
          : node.kind === "front"
            ? "前置内容 · FRONT MATTER"
            : "章节 " + pad2(node.index) + " / " + pad2(model.catalog.length);

    const meta = [];
    if (range) meta.push("<span>PDF 第 " + esc(pageText(range.start, range.end)) + " 页</span>");
    if (node.tocPageNo != null) meta.push("<span>目录标注 P." + esc(node.tocPageNo) + "</span>");
    if (node.score != null) meta.push("<span>相似度 " + node.score.toFixed(3) + "</span>");
    if (children.length) meta.push("<span>含 " + children.length + " 节</span>");

    let note = "";
    if (node.inferred) {
      note = "该标题未出现在原目录中，已按正文位置补入目录骨架；节点 source=inferred，可通过 inferred_sections 追溯。";
    } else if (node.kind === "section") {
      note = "这一节存在于正文，但目录中没有对应条目。它仍会被保留，便于核对目录遗漏或标题写法差异。";
    } else if (node.kind === "catalog" && !node.matched) {
      note = "目录中有此条目，但正文标题未找到匹配项。若这一章有内容，通常会出现在「卷外正文」中。";
    }

    const body = groups.length
      ? groups
          .map((group) => {
            const page = group.page;
            const hasPage = Number.isFinite(page);
            return (
              '<section class="compare-page-block" data-page="' + (hasPage ? page : "") + '">' +
              '<div class="compare-page-head"><span>' +
              (hasPage ? "PDF 第 " + (page + 1) + " 页" : "页码未定") +
              "</span>" +
              (hasPage && state.pdf.available
                ? '<button type="button" data-compare-page="' + page + '">在原文中定位</button>'
                : "") +
              "</div>" +
              group.blocks.map(renderBlock).join("") +
              "</section>"
            );
          })
          .join("")
      : '<div class="empty-state">这一节暂无正文内容。可能是目录条目尚未匹配到正文标题，或原 PDF 该页没有文本层。</div>';

    const childrenHtml = children.length
      ? '<div class="article-section-title" style="margin-top:22px">本章分节 <span>' +
        children.length +
        " 节</span></div><div class=\"compare-child-list\">" +
        children
          .map(
            (child) =>
              '<button class="compare-child" type="button" data-focus-id="' + child.id + '">' +
              "<span>" + esc(child.title) + "</span><small>第 " +
              esc(pageText(child.pageStart, child.pageEnd)) + " 页</small></button>"
          )
          .join("") +
        "</div>"
      : "";

    dom.compareArticle.innerHTML =
      '<header class="compare-article-head">' +
      '<div class="compare-eyebrow">' + esc(eyebrow) + "</div>" +
      "<h3>" + esc(node.title) + "</h3>" +
      '<div class="compare-meta"><span class="match-chip" data-tone="' + info.tone + '">' +
      esc(info.label) + "</span>" + meta.join("") + "</div>" +
      (note ? '<div class="compare-note">' + esc(note) + "</div>" : "") +
      "</header>" +
      body +
      childrenHtml;
  }

  function scheduleCompareScroll(source) {
    state.compare.scrollSource = source;
    if (state.compare.scrollRaf) return;
    state.compare.scrollRaf = true;
    window.requestAnimationFrame(() => {
      state.compare.scrollRaf = false;
      const current = state.compare.scrollSource;
      state.compare.scrollSource = null;
      onCompareScroll(current);
    });
  }

  function onCompareScroll(source) {
    if (!state.model || state.compare.syncing) return;
    const container = source === "pdf" ? dom.comparePdfScroll : dom.compareParsedScroll;
    if (!container) return;
    const page = pageNearestTop(container);
    if (!Number.isFinite(page)) return;
    const changed = page !== state.compare.page;
    state.compare.page = page;
    if (changed) updateComparePageIndicator(page);
    if (window.matchMedia("(max-width: 900px)").matches) return;
    if (!changed) return;
    const other = source === "pdf" ? dom.compareParsedScroll : dom.comparePdfScroll;
    const selector = source === "pdf" ? ".compare-page-block" : ".pdf-page";
    const target = findNearestPageEl(other, page, selector);
    if (!target) return;
    state.compare.syncing = true;
    other.scrollTop = offsetWithin(target, other);
    window.clearTimeout(state.compare.syncTimer);
    state.compare.syncTimer = window.setTimeout(() => {
      state.compare.syncing = false;
    }, 120);
  }

  function pageNearestTop(container) {
    const top = container.getBoundingClientRect().top + 18;
    let best = null;
    let bestDistance = Infinity;
    container.querySelectorAll("[data-page]").forEach((element) => {
      const value = Number(element.dataset.page);
      if (!Number.isFinite(value)) return;
      const rect = element.getBoundingClientRect();
      if (rect.bottom < top - 40) return;
      const distance = Math.abs(rect.top - top);
      if (distance < bestDistance) {
        bestDistance = distance;
        best = value;
      }
    });
    return best;
  }

  function findNearestPageEl(container, page, selector) {
    const nodes = Array.from(container.querySelectorAll(selector || "[data-page]"));
    let best = null;
    let bestDistance = Infinity;
    nodes.forEach((element) => {
      const value = Number(element.dataset.page);
      if (!Number.isFinite(value)) return;
      const distance = Math.abs(value - page);
      if (distance < bestDistance) {
        bestDistance = distance;
        best = element;
      }
    });
    return best;
  }

  function offsetWithin(element, container) {
    return Math.max(0, element.offsetTop - 8);
  }

  function scrollCompareToPage(page, options) {
    const numeric = Number(page);
    if (!Number.isFinite(numeric)) return;
    const opts = options || {};
    state.compare.page = numeric;
    const pdfTarget = opts.parsedOnly
      ? null
      : findNearestPageEl(dom.comparePdfScroll, numeric, ".pdf-page");
    const parsedTarget = opts.pdfOnly
      ? null
      : findNearestPageEl(dom.compareParsedScroll, numeric, ".compare-page-block");
    if (pdfTarget) dom.comparePdfScroll.scrollTop = offsetWithin(pdfTarget, dom.comparePdfScroll);
    if (parsedTarget) {
      dom.compareParsedScroll.scrollTop = offsetWithin(parsedTarget, dom.compareParsedScroll);
    }
    updateComparePageIndicator(numeric);
    if (!opts.silent) {
      state.compare.syncing = true;
      window.clearTimeout(state.compare.syncTimer);
      state.compare.syncTimer = window.setTimeout(() => {
        state.compare.syncing = false;
      }, 120);
    }
  }

  function updateComparePageIndicator(page) {
    const value = Number.isFinite(Number(page)) ? Number(page) : state.compare.page;
    if (!Number.isFinite(value)) {
      dom.comparePageIndicator.textContent = "—";
      return;
    }
    let total = null;
    if (state.pdf.doc && state.pdf.doc.numPages) total = state.pdf.doc.numPages;
    else if (state.model) total = state.model.pageCount;
    dom.comparePageIndicator.textContent =
      "P. " + (value + 1) + (total ? " / " + total : "");
  }

  /* ---------------------------------------------------------------- json */

  function prepareJson() {
    state.jsonFull = JSON.stringify(state.doc, null, 2);
    state.jsonStructure = JSON.stringify(buildStructureView(state.doc), null, 2);
  }

  function buildStructureView(doc) {
    const clone = JSON.parse(JSON.stringify(doc));
    function fold(node) {
      if (!node || typeof node !== "object") return;
      if (Array.isArray(node.content)) node.content = "[" + node.content.length + " content blocks]";
      (Array.isArray(node.children) ? node.children : []).forEach(fold);
    }
    (Array.isArray(clone.children) ? clone.children : []).forEach(fold);
    if (Array.isArray(clone.front_matter)) clone.front_matter = "[" + clone.front_matter.length + " front-matter blocks]";
    if (Array.isArray(clone.unmatched_sections)) {
      clone.unmatched_sections.forEach((section) => {
        if (section && typeof section === "object" && Array.isArray(section.content)) {
          section.content = "[" + section.content.length + " content blocks]";
        }
      });
    }
    if (Array.isArray(clone.page_classification)) {
      clone.page_classification = "[" + clone.page_classification.length + " page classification records]";
    }
    if (clone.metadata && Array.isArray(clone.metadata.page_classification)) {
      clone.metadata.page_classification = "[" + clone.metadata.page_classification.length + " records]";
    }
    return clone;
  }

  function renderJsonView(mode) {
    if (!state.doc) return;
    state.jsonMode = mode === "full" ? "full" : "structure";
    const text = state.jsonMode === "full" ? state.jsonFull : state.jsonStructure;
    const bytes = new Blob([state.jsonFull]).size;
    dom.jsonMeta.textContent =
      (state.jsonMode === "full" ? "完整 JSON" : "结构视图 · 正文块已折叠") + " · 原始 " + formatBytes(bytes);
    document.querySelectorAll("[data-json-mode]").forEach((button) => {
      button.classList.toggle("is-active", button.dataset.jsonMode === state.jsonMode);
    });
    if (state.jsonMode === "full" && text.length > 80000) {
      dom.jsonView.innerHTML = "<code></code>";
      dom.jsonView.firstChild.textContent = text;
    } else {
      dom.jsonView.innerHTML = "<code>" + highlightJson(text) + "</code>";
    }
  }

  function highlightJson(text) {
    const escaped = escapeCode(text);
    return escaped.replace(
      /("(?:\\u[a-fA-F0-9]{4}|\\[^u]|[^\\"])*"(\s*:)?|\b(?:true|false|null)\b|-?\d+(?:\.\d*)?(?:[eE][+\-]?\d+)?)/g,
      (match) => {
        let cls = "json-number";
        if (/^"/.test(match)) {
          cls = /:$/.test(match) ? "json-key" : "json-string";
        } else if (/true|false/.test(match)) {
          cls = "json-boolean";
        } else if (/null/.test(match)) {
          cls = "json-null";
        }
        return '<span class="' + cls + '">' + match + "</span>";
      }
    );
  }

  function selectTab(name) {
    state.tab = name;
    document.querySelectorAll(".result-tab").forEach((button) => {
      const active = button.dataset.tab === name;
      button.classList.toggle("is-active", active);
      button.setAttribute("aria-selected", String(active));
    });
    document.querySelectorAll(".result-panel").forEach((panel) => {
      const active = panel.dataset.panel === name;
      panel.classList.toggle("is-active", active);
      panel.hidden = !active;
    });
    if (name === "json") renderJsonView(state.jsonMode);
    if (name === "tree") renderTree();
  }

  /* ---------------------------------------------------------------- reader */

  function openReader(nodeId) {
    if (!state.model) {
      toast("还没有可阅读的解析结果。", true);
      return;
    }
    const model = state.model;
    let node = nodeId ? model.byId[nodeId] : null;
    if (!node) {
      node =
        model.catalog.find((item) => item.matched && item.content.length) ||
        model.catalog[0] ||
        model.front[0] ||
        model.sections[0];
    }
    if (!node) {
      toast("这份结果没有可阅读的正文。", true);
      return;
    }
    state.readerNodeId = node.id;
    state.activeNodeId = node.id;
    dom.readerBook.textContent = state.doc.title || "书卷";
    dom.readerTitle.textContent = node.title;
    dom.runningChapter.textContent = node.title;
    dom.readerContent.innerHTML = renderArticle(node);
    renderReaderToc();
    updateReaderNav(node);
    dom.readerLayer.hidden = false;
    document.body.classList.add("is-locked");
    dom.readerScroll.scrollTop = 0;
    updateReaderProgress();
    markActiveTree();
    markReaderToc();
    const closeButton = dom.readerLayer.querySelector(".reader-close");
    if (closeButton) closeButton.focus();
  }

  function closeReader() {
    if (dom.readerLayer.hidden) return;
    dom.readerLayer.hidden = true;
    if (dom.noticeLayer.hidden) document.body.classList.remove("is-locked");
    state.readerNodeId = null;
  }

  function moveReader(direction) {
    if (!state.model || !state.readerNodeId) return;
    const order = state.model.readOrder;
    const index = order.findIndex((node) => node.id === state.readerNodeId);
    const next = index + direction;
    if (next >= 0 && next < order.length) openReader(order[next].id);
  }

  function updateReaderNav(node) {
    const order = state.model.readOrder;
    const index = order.findIndex((item) => item.id === node.id);
    dom.readerPrev.disabled = index <= 0;
    dom.readerNext.disabled = index < 0 || index >= order.length - 1;
    dom.readerPrev.title = index > 0 ? order[index - 1].title : "已经是第一章";
    dom.readerNext.title = index >= 0 && index < order.length - 1 ? order[index + 1].title : "已经是最后一章";
  }

  function renderReaderToc() {
    const model = state.model;
    dom.readerTocList.innerHTML = model.readOrder
      .map((node) => {
        const info = matchInfo(node);
        const depth = node.kind === "catalog" ? node.depth : 0;
        const page = node.pageStart == null ? "—" : pageText(node.pageStart, node.pageEnd);
        return (
          '<button class="reader-toc-row" type="button" data-reader-id="' + node.id + '" data-tone="' + info.tone +
          '" data-node-id="' + node.id + '" style="--depth:' + depth + '">' +
          '<span class="dot"></span><span>' + esc(node.title) + "</span><small>" + esc(page) + "</small></button>"
        );
      })
      .join("");
  }

  function markReaderToc() {
    dom.readerTocList.querySelectorAll(".reader-toc-row").forEach((row) => {
      row.classList.toggle("is-current", row.dataset.nodeId === state.readerNodeId);
    });
  }

  function updateReaderProgress() {
    const element = dom.readerScroll;
    const max = element.scrollHeight - element.clientHeight;
    const ratio = max > 0 ? Math.min(1, Math.max(0, element.scrollTop / max)) : 0;
    dom.readerProgress.style.transform = "scaleX(" + ratio.toFixed(4) + ")";
    dom.runningHead.classList.toggle("is-scrolled", element.scrollTop > 8);
    dom.readerTop.hidden = element.scrollTop < 360;
  }

  function renderArticle(node) {
    const model = state.model;
    const info = matchInfo(node);
    const index = node.kind === "catalog" ? node.index : null;
    const eyebrow =
      node.kind === "section"
        ? "正文遗珠 · 未编入目录"
        : node.inferred
          ? "补目 · 原目录缺失"
          : node.kind === "front"
            ? "前置内容 · FRONT MATTER"
            : "章节 " + pad2(index) + " / " + pad2(model.catalog.length);
    const pageLabel = node.pageStart == null ? "页码未定" : "第 " + pageText(node.pageStart, node.pageEnd) + " 页";
    const tocLabel = node.tocPageNo != null ? "目录标注 P." + node.tocPageNo : "";
    const scoreLabel = node.score != null ? "相似度 " + node.score.toFixed(3) : "";
    const children = node.children.map((childId) => model.byId[childId]).filter(Boolean);

    let note = "";
    if (node.inferred) {
      note =
        '<div class="article-note">该标题未出现在原目录中，已按正文位置补入目录骨架；节点 source=inferred，可通过 inferred_sections 追溯。</div>';
    } else if (node.kind === "section") {
      note =
        '<div class="article-note">这一节存在于正文，但目录中没有对应条目。它仍会被保留，便于核对目录遗漏或标题写法差异。</div>';
    } else if (node.kind === "catalog" && !node.matched) {
      note =
        '<div class="article-note">目录中有此条目，但正文标题未找到匹配项。若这一章有内容，通常会出现在「卷外正文」中。</div>';
    }

    const metaParts = [
      '<span class="meta-item">PDF 页 <b>' + esc(pageText(node.pageStart, node.pageEnd)) + "</b></span>",
    ];
    if (tocLabel) metaParts.push('<span class="meta-item">' + esc(tocLabel) + "</span>");
    if (scoreLabel) metaParts.push('<span class="meta-item">' + esc(scoreLabel) + "</span>");
    if (children.length) metaParts.push('<span class="meta-item">含 <b>' + children.length + "</b> 节</span>");

    const head =
      '<header class="article-head">' +
      '<div class="article-eyebrow">' + esc(eyebrow) + "</div>" +
      '<h1 class="article-title">' + esc(node.title) + "</h1>" +
      '<div class="article-meta">' +
      '<span class="match-stamp" data-tone="' + info.tone + '" title="' + esc(info.detail) + '">' +
      '<span class="status-dot"></span>' + esc(info.label) + "</span>" +
      metaParts.join("") +
      "</div>" + note + "</header>";

    const body = renderContent(node);
    const childBlock = renderChildren(node, children);
    const nav = renderNav(node);

    return (
      '<article class="article">' +
      head +
      '<div class="article-body">' + body + "</div>" +
      childBlock +
      nav +
      '<div class="article-foot"><button type="button" data-close-reader>返回演示页</button>' +
      "<span>" + esc(pageLabel) + " · " + esc(info.label) + "</span></div>" +
      "</article>"
    );
  }

  function renderContent(node) {
    const blocks = node.content.filter((block) => block && typeof block === "object");
    if (!blocks.length) {
      if (node.children.length) {
        return (
          '<div class="empty-state">本节作为章节标题存在，正文分见下列 ' + node.children.length + " 节。</div>"
        );
      }
      return (
        '<div class="empty-state">这一节暂无正文内容。<br>可能是目录条目尚未匹配到正文标题，或原 PDF 该页没有文本层。</div>'
      );
    }

    const groups = [];
    let current = null;
    blocks.forEach((block) => {
      const page = Number.isFinite(Number(block.page_idx)) ? Number(block.page_idx) : node.pageStart;
      if (!current || current.page !== page) {
        current = { page, blocks: [] };
        groups.push(current);
      }
      current.blocks.push(block);
    });

    return groups
      .map((group) => {
        const folio =
          group.page == null ? "" : '<div class="folio"><span>— 第 ' + (group.page + 1) + " 页 —</span></div>";
        return (
          '<section class="page-group"' +
          (group.page == null ? "" : ' data-page="' + group.page + '"') +
          ">" + folio + group.blocks.map(renderBlock).join("") + "</section>"
        );
      })
      .join("");
  }

  function renderBlock(block) {
    const type = String(block.type || "paragraph");
    if (["page_header", "page_footer", "page_number"].indexOf(type) >= 0) return "";
    const text = String(block.text == null ? "" : block.text);
    const safe = esc(text);

    if (type === "title") return '<h3 class="block-title">' + safe + "</h3>";
    if (type === "table") {
      return '<div class="block"><span class="block-label">表格 · TABLE</span>' + (safe || "表格内容未提供文字。") + "</div>";
    }
    if (type === "image") {
      if (text) {
        return (
          '<div class="block block-image"><svg class="icon"><use href="#i-book"></use></svg>' +
          '<span class="block-label">图像 · FIGURE</span>' + safe + "</div>"
        );
      }
      return (
        '<div class="block block-image"><svg class="icon"><use href="#i-book"></use></svg>' +
        "<span>图像内容 · MinerU 未提供文字说明</span></div>"
      );
    }
    if (type === "equation") {
      return (
        '<div class="block block-equation"><span class="block-label">公式 · EQUATION</span>' +
        (safe || "公式内容未提供文字。") + "</div>"
      );
    }
    if (type === "list") return '<div class="para block-list">' + safe + "</div>";
    if (!text) return "";
    return '<p class="para">' + safe + "</p>";
  }

  function renderChildren(node, children) {
    if (!children.length) return "";
    return (
      '<div class="article-section-title">本章分节 <span>' + children.length + " 节</span></div>" +
      '<div class="child-list">' +
      children
        .map((child, index) => {
          const info = matchInfo(child);
          return (
            '<button class="child-card" type="button" data-read-id="' + child.id + '">' +
            '<span class="child-index">' + pad2(index + 1) + "</span>" +
            '<span class="child-title">' + esc(child.title) + "</span>" +
            '<span class="child-meta">第 ' + esc(pageText(child.pageStart, child.pageEnd)) + " 页 · " +
            esc(info.label) + "</span></button>"
          );
        })
        .join("") +
      "</div>"
    );
  }

  function renderNav(node) {
    const order = state.model.readOrder;
    const index = order.findIndex((item) => item.id === node.id);
    const prev = index > 0 ? order[index - 1] : null;
    const next = index >= 0 && index < order.length - 1 ? order[index + 1] : null;
    if (!prev && !next) return "";
    return (
      '<nav class="article-nav" aria-label="章节导航">' +
      (prev
        ? '<button class="nav-card" type="button" data-read-id="' + prev.id + '">' +
          '<small><span class="nav-line"><svg class="icon"><use href="#i-arrow-left"></use></svg>上一章</span></small>' +
          "<span>" + esc(prev.title) + "</span></button>"
        : '<span aria-hidden="true"></span>') +
      (next
        ? '<button class="nav-card next" type="button" data-read-id="' + next.id + '">' +
          '<small><span class="nav-line">下一章<svg class="icon"><use href="#i-arrow-right"></use></svg></span></small>' +
          "<span>" + esc(next.title) + "</span></button>"
        : '<span aria-hidden="true"></span>') +
      "</nav>"
    );
  }

  /* ---------------------------------------------------------------- notices */

  function openNotice(kind) {
    if (kind === "static") {
      dom.noticeTitle.textContent = "上传需要本地解析服务";
      dom.noticeBody.innerHTML =
        "<p>当前页面是纯静态展示，没有 <code>/api/parse</code> 后端，因此不能真正上传文件。</p>" +
        "<p>在本地克隆仓库并启动服务后，页面会自动检测到后端，上传区即可使用：</p>" +
        '<pre class="code-block"><code>git clone &lt;your-repo&gt;\ncd PDFBookParser\npython3 -m pip install -e .\npython3 -m pdfbookparser.server\n# 打开 http://127.0.0.1:8765/</code></pre>' +
        "<p>启动后请访问 <code>http://127.0.0.1:8765/</code>。如果只想预览静态页面，也可以在 <code>pdfbookparser/static</code> 下运行 <code>python3 -m http.server 8000</code>，但上传仍需 8765 的本地服务。</p>";
    } else if (kind === "config") {
      dom.noticeTitle.textContent = "配置 API Key 与在线模式";
      dom.noticeBody.innerHTML =
        "<p>本地服务支持环境变量与 JSON 配置文件。配置 Key 后，用 <code>--online</code> 启动即可启用模型；不传该参数则强制离线规则路径。</p>" +
        '<pre class="code-block"><code>export PDFBP_LLM_BASE_URL="https://api.openai.com/v1"\nexport PDFBP_LLM_API_KEY="sk-..."\nexport PDFBP_LLM_MODEL="gpt-4o-mini"\nexport PDFBP_VLM_MODEL="gpt-4o-mini"\nexport PDFBP_EMBEDDING_MODEL="text-embedding-3-small"\n\npython3 -m pdfbookparser.server --online</code></pre>' +
        "<p>也可以复制 <code>config.example.json</code> 为 <code>config.json</code>，然后：</p>" +
        '<pre class="code-block"><code>python3 -m pdfbookparser.server --config config.json --online</code></pre>' +
        "<p>任一模型不可用时，流水线仍会逐级降级，不会中断解析。</p>";
    } else if (kind === "pages") {
      dom.noticeTitle.textContent = "发布到 GitHub Pages";
      dom.noticeBody.innerHTML =
        "<ol>" +
        "<li>把仓库推送到 GitHub。</li>" +
        "<li>进入 <strong>Settings → Pages → Build and deployment</strong>，Source 选择 <strong>GitHub Actions</strong>。</li>" +
        "<li>推送到 <code>main</code> 分支；附带的 workflow 会把 <code>pdfbookparser/static</code> 作为静态站点发布。</li>" +
        "</ol>" +
        "<p>发布后的页面没有后端，会自动读取 <code>data/sample.json</code> 作为示例；上传按钮会引导你回到本地服务。</p>" +
        "<p>如果使用自定义域名或用户主页仓库，页面仍然只依赖相对路径，无需修改前端代码。</p>";
    } else {
      dom.noticeTitle.textContent = "提示";
      dom.noticeBody.innerHTML = "<p>请稍后再试。</p>";
    }
    dom.noticeLayer.hidden = false;
    document.body.classList.add("is-locked");
  }

  function closeNotice() {
    dom.noticeLayer.hidden = true;
    if (dom.readerLayer.hidden) document.body.classList.remove("is-locked");
  }

  /* ---------------------------------------------------------------- misc */

  function downloadJSON() {
    if (!state.doc) {
      toast("还没有可导出的解析结果。", true);
      return;
    }
    const blob = new Blob([state.jsonFull || JSON.stringify(state.doc, null, 2)], {
      type: "application/json;charset=utf-8",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = safeFilename(state.doc.title || "pdfbookparser") + ".structured.json";
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    toast("结构化 JSON 已导出。");
  }

  function safeFilename(name) {
    return String(name || "pdfbookparser")
      .replace(/[\\/:*?"<>|]/g, "_")
      .replace(/\s+/g, " ")
      .trim()
      .slice(0, 80);
  }

  function copyText(text, message) {
    if (!text) return;
    const fallback = () => {
      const area = document.createElement("textarea");
      area.value = text;
      area.style.position = "fixed";
      area.style.opacity = "0";
      document.body.appendChild(area);
      area.select();
      try {
        document.execCommand("copy");
        toast(message || "已复制。");
      } catch (error) {
        toast("复制失败，请手动选择内容。", true);
      }
      area.remove();
    };
    if (navigator.clipboard && window.isSecureContext) {
      navigator.clipboard.writeText(text).then(
        () => toast(message || "已复制。"),
        fallback
      );
    } else {
      fallback();
    }
  }

  function toast(message, isError) {
    window.clearTimeout(toastTimer);
    dom.toast.textContent = message;
    dom.toast.className = "toast is-visible" + (isError ? " is-error" : "");
    toastTimer = window.setTimeout(() => {
      dom.toast.className = "toast";
    }, 3200);
  }

  function renderLoading() {
    dom.docTitle.textContent = "正在载入示例书卷…";
    dom.docMeta.textContent = "读取 data/sample.json";
    dom.tabNote.textContent = "载入中";
    dom.openReaderBtn.disabled = true;
    dom.downloadBtn.disabled = true;
    dom.copyJsonBtn.disabled = true;
    dom.overviewStats.innerHTML =
      '<div class="ledger"><span>状态</span><strong>…</strong><small>正在读取内置示例</small></div>';
    dom.tocPageList.innerHTML = '<div class="toc-page-card"><div class="toc-page-no">—<small>PDF 页</small></div><div><p class="toc-page-evidence">正在载入示例数据…</p></div></div>';
    dom.matchSummary.innerHTML = "";
    dom.matchMini.innerHTML = "";
    dom.runChain.innerHTML = "";
    dom.pageTimeline.innerHTML = "";
    dom.tocTree.innerHTML = '<div class="tree-empty">正在载入示例数据…</div>';
    dom.jsonView.innerHTML = "<code>正在载入…</code>";
    renderCompare();
  }

  function renderLoadError(error) {
    const message = error && error.message ? error.message : "未知错误";
    dom.docTitle.textContent = "示例数据未能载入";
    dom.docMeta.textContent = "请确认 data/sample.json 存在，或启动本地服务";
    dom.tabNote.textContent = "载入失败";
    dom.overviewStats.innerHTML =
      '<div class="ledger"><span>状态</span><strong>—</strong><small>' + esc(message) + "</small></div>";
    dom.tocPageList.innerHTML =
      '<div class="toc-page-card"><div class="toc-page-no">—<small>PDF 页</small></div><div><p class="toc-page-evidence">示例数据加载失败。静态预览请确认 pdfbookparser/static/data/sample.json 存在；本地服务请运行 python3 -m pdfbookparser.server。</p></div></div>';
    dom.matchSummary.innerHTML = "";
    dom.matchMini.innerHTML = "";
    dom.runChain.innerHTML = "";
    dom.pageTimeline.innerHTML = "";
    dom.tocTree.innerHTML = '<div class="tree-empty">没有可展示的数据。</div>';
    dom.jsonView.innerHTML = "<code>/* 示例数据加载失败 */</code>";
    dom.openReaderBtn.disabled = true;
    dom.downloadBtn.disabled = true;
    dom.copyJsonBtn.disabled = true;
    toast("示例数据加载失败：" + message, true);
  }
})();
