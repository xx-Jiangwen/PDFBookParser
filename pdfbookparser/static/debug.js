(function () {
  "use strict";

  const FILES = [
    "00_run.json", "01_page_classification.json", "01_page_classification.md",
    "02_toc_chunks.json", "02_toc_chunks.md", "03_toc_tree.json", "03_toc_tree.md",
    "04_matching.json", "04_matching.md", "05_backfill.json", "05_backfill.md",
    "llm_calls.jsonl", "summary.md",
  ];
  const TABS = ["概览", "页面分类", "目录抽取", "目录树", "标题匹配", "回填", "模型调用"];
  const state = {
    runs: [], current: null, currentId: "", localPdf: null, pdfDocument: null,
    activeTab: "概览", pageFilters: { toc: false, inconsistent: false, scanned: false },
    matchFilter: "all", callFilter: "all",
  };

  const $ = (selector, root) => (root || document).querySelector(selector);
  const el = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  };
  const append = (parent, tag, className, text) => {
    const node = el(tag, className, text);
    parent.appendChild(node);
    return node;
  };
  const get = (bundle, name) => bundle && bundle.files ? bundle.files[name] : null;
  const normalize = (text) => String(text || "").toLowerCase().replace(/[\s\p{P}\p{S}]/gu, "");
  const jsonText = (value) => JSON.stringify(value == null ? {} : value, null, 2);

  async function loadServerRuns() {
    const select = $("#runSelect");
    select.replaceChildren(el("option", "", "加载中…"));
    try {
      const response = await fetch("/api/artifacts", { cache: "no-store" });
      if (!response.ok) throw new Error("服务不可用");
      const payload = await response.json();
      state.runs = payload.runs || [];
      select.replaceChildren();
      state.runs.forEach((run) => {
        const option = el("option", "", run.name);
        option.value = run.id;
        select.appendChild(option);
      });
      fillCompareSelects();
      if (state.runs.length) {
        await loadServerRun(state.runs[0].id);
      } else {
        select.appendChild(el("option", "", "未找到 artifacts 运行"));
        showEmpty("服务目录中没有可用的 artifacts。");
      }
    } catch (error) {
      select.replaceChildren(el("option", "", "本地服务未连接"));
      showEmpty("本地服务未连接。也可直接选择 artifacts 文件夹。");
    }
  }

  function fillCompareSelects() {
    [$("#compareA"), $("#compareB")].forEach((select) => {
      const previous = select.value;
      select.replaceChildren();
      state.runs.forEach((run) => {
        const option = el("option", "", run.name);
        option.value = run.id;
        select.appendChild(option);
      });
      if (state.runs.some((run) => run.id === previous)) select.value = previous;
    });
    if (state.runs.length > 1) $("#compareB").selectedIndex = 1;
  }

  async function loadServerRun(id) {
    const run = state.runs.find((candidate) => candidate.id === id);
    if (!run) return;
    state.currentId = id;
    $("#runSelect").value = id;
    const files = {};
    await Promise.all(FILES.map(async (name) => {
      try {
        const response = await fetch("/api/artifacts/" + encodeURIComponent(id) + "/" + encodeURIComponent(name), { cache: "no-store" });
        if (!response.ok) return;
        const text = await response.text();
        if (name.endsWith(".json")) files[name] = JSON.parse(text);
        else if (name.endsWith(".jsonl")) files[name] = text.split(/\r?\n/).filter(Boolean).map((line) => JSON.parse(line));
        else files[name] = text;
      } catch (error) {
        files[name] = null;
      }
    }));
    state.current = { name: run.name, files, pdfUrl: "/api/artifacts/" + encodeURIComponent(id) + "/pdf" };
    state.pdfDocument = null;
    setRunHeader();
    renderActiveTab();
  }

  async function loadLocalFolder(fileList) {
    const files = {};
    Array.from(fileList).forEach((file) => {
      const basename = file.webkitRelativePath.split("/").pop();
      if (FILES.includes(basename)) files[basename] = file;
    });
    const loaded = {};
    await Promise.all(FILES.map(async (name) => {
      const file = files[name];
      if (!file) return;
      try {
        const text = await file.text();
        if (name.endsWith(".json")) loaded[name] = JSON.parse(text);
        else if (name.endsWith(".jsonl")) loaded[name] = text.split(/\r?\n/).filter(Boolean).map((line) => JSON.parse(line));
        else loaded[name] = text;
      } catch (error) {
        loaded[name] = null;
      }
    }));
    state.currentId = "";
    state.current = { name: fileList[0] ? fileList[0].webkitRelativePath.split("/")[0] : "本地 artifacts", files: loaded, pdfUrl: "" };
    state.pdfDocument = null;
    setRunHeader();
    renderActiveTab();
  }

  function setRunHeader() {
    $("#runName").textContent = state.current ? state.current.name : "尚未加载运行";
    const run = state.runs.find((candidate) => candidate.id === state.currentId);
    $("#runMeta").textContent = run
      ? "目录页 " + (run.toc_pages || []).map((page) => "PDF 第 " + page + " 页").join("、") + " · 条目 " + (run.entry_count == null ? "—" : run.entry_count) + " · 匹配 " + (run.matched_count == null ? "—" : run.matched_count)
      : "本地文件夹模式";
  }

  function showEmpty(message) {
    const view = $("#view");
    view.replaceChildren(el("p", "empty", message));
  }

  function renderTabs() {
    const tabs = $("#tabs");
    tabs.replaceChildren();
    TABS.forEach((name) => {
      const button = el("button", state.activeTab === name ? "active" : "", name);
      button.type = "button";
      button.addEventListener("click", () => {
        state.activeTab = name;
        renderActiveTab();
      });
      tabs.appendChild(button);
    });
  }

  function renderActiveTab() {
    renderTabs();
    const view = $("#view");
    view.replaceChildren();
    if (!state.current) return showEmpty("选择服务运行或本地 artifacts 文件夹。");
    const renderers = {
      "概览": renderOverview,
      "页面分类": renderPages,
      "目录抽取": renderChunks,
      "目录树": renderTree,
      "标题匹配": renderMatching,
      "回填": renderBackfill,
      "模型调用": renderCalls,
    };
    renderers[state.activeTab](view);
  }

  function noData(view, filename) {
    if (get(state.current, filename) != null) return false;
    view.appendChild(el("p", "empty", filename + "：无数据（旧版 artifacts 可能没有此文件）"));
    return true;
  }

  function metricCards(parent, rows) {
    const cards = append(parent, "div", "cards");
    rows.forEach(([label, value]) => {
      const card = append(cards, "div", "metric");
      append(card, "small", "", label);
      append(card, "strong", "", value == null ? "—" : value);
    });
  }

  function renderOverview(view) {
    const run = get(state.current, "00_run.json");
    const classification = get(state.current, "01_page_classification.json");
    const tree = get(state.current, "03_toc_tree.json");
    const match = get(state.current, "04_matching.json");
    const summary = get(state.current, "summary.md");
    if (!run && !summary) return noData(view, "00_run.json / summary.md");
    const tocPages = classification && classification.scan && classification.scan.toc_pdf_pages;
    const pageOffset = match && match.stats && match.stats.page_offset;
    metricCards(view, [
      ["目录页（PDF 页）", tocPages ? tocPages.map((page) => "第 " + page + " 页").join("、") : "—"],
      ["目录条目", tree && tree.items ? tree.items.length : "—"],
      ["匹配条目", match && match.stats ? match.stats.matched_count : "—"],
      ["页码覆盖", pageOffset ? pageOffset.with_page_no + " / " + pageOffset.total_items + "（" + (Number(pageOffset.coverage || 0) * 100).toFixed(1) + "%）" : "—"],
      ["强 / 弱 / 未匹配", match && match.stats ? [match.stats.strong_count, match.stats.weak_count, match.stats.unmatched_catalog_count].join(" / ") : "—"],
    ]);
    if (summary) {
      append(view, "h2", "", "运行摘要");
      append(view, "pre", "config-box", summary);
    }
    if (!run) return append(view, "p", "empty", "00_run.json 无数据");
    append(view, "h2", "", "阶段耗时");
    const stages = run.stage_elapsed_seconds || {};
    const maximum = Math.max(0.001, ...Object.values(stages).map(Number).filter(Number.isFinite));
    Object.entries(stages).forEach(([name, seconds]) => {
      const row = append(view, "div", "bar-row");
      append(row, "span", "", name);
      const track = append(row, "div", "bar-track");
      const fill = append(track, "div", "bar-fill");
      fill.style.width = Math.max(1, Number(seconds) / maximum * 100) + "%";
      append(row, "strong", "", Number(seconds).toFixed(3) + " s");
    });
    append(view, "h2", "", "模型调用与 Token");
    metricCards(view, [
      ["LLM", run.calls && run.calls.llm],
      ["VLM", run.calls && run.calls.vlm],
      ["Embedding", run.calls && run.calls.embedding],
      ["Token", run.token_usage && run.token_usage.total_tokens],
    ]);
    append(view, "pre", "config-box", jsonText(run.calls_by_channel_and_purpose || {}));
    append(view, "h2", "", "降级原因");
    append(view, "pre", "config-box", (run.degraded || []).join("\n") || "无");
    const details = append(view, "details", "");
    append(details, "summary", "", "生效配置（API Key 已脱敏）");
    append(details, "pre", "config-box", jsonText(run.config || {}));
  }

  function addPageButton(parent, page, label) {
    if (page == null || !Number.isFinite(Number(page))) {
      parent.appendChild(document.createTextNode(label || "—"));
      return;
    }
    const button = el("button", "page-link", label || ("PDF 第 " + page + " 页"));
    button.type = "button";
    button.dataset.pdfPage = String(page);
    parent.appendChild(button);
  }

  function table(parent, headings) {
    const wrap = append(parent, "div", "table-wrap");
    const node = append(wrap, "table", "");
    const head = append(node, "thead", "");
    const row = append(head, "tr", "");
    headings.forEach((heading) => append(row, "th", "", heading));
    return append(node, "tbody", "");
  }

  function renderPages(view) {
    const data = get(state.current, "01_page_classification.json");
    if (noData(view, "01_page_classification.json")) return;
    const filters = append(view, "div", "filter-row");
    const options = [
      ["toc", "只看目录页"], ["inconsistent", "只看通道不一致"], ["scanned", "只看已扫描页"],
    ];
    options.forEach(([key, label]) => {
      const wrapper = append(filters, "label", "");
      const input = append(wrapper, "input", "");
      input.type = "checkbox";
      input.checked = state.pageFilters[key];
      input.addEventListener("change", () => { state.pageFilters[key] = input.checked; renderActiveTab(); });
      wrapper.appendChild(document.createTextNode(" " + label));
    });
    const body = table(view, ["PDF 页", "启发式", "LLM", "VLM", "最终", "理由", "批次", "降级"]);
    (data.pages || []).forEach((page) => {
      const scan = new Set(data.scan && data.scan.scanned_pages || []);
      const scanned = scan.has(page.page_idx);
      const inconsistent = page.llm_type && page.vlm_type && page.llm_type !== page.vlm_type;
      if (state.pageFilters.toc && page.final_type !== "toc") return;
      if (state.pageFilters.inconsistent && !inconsistent) return;
      if (state.pageFilters.scanned && !scanned) return;
      const row = append(body, "tr", inconsistent ? "inconsistent" : "");
      const pageCell = append(row, "td", "");
      addPageButton(pageCell, page.pdf_page);
      append(row, "td", "", page.heuristic && page.heuristic.score != null ? page.heuristic.score : "—");
      append(row, "td", "", (page.llm_type || "—") + " / " + (page.llm_score == null ? "—" : page.llm_score));
      append(row, "td", "", (page.vlm_type || "—") + " / " + (page.vlm_score == null ? "—" : page.vlm_score));
      append(row, "td", "", page.final_type || "—");
      append(row, "td", "", (page.llm_reason || page.reason || "").slice(0, 90));
      append(row, "td", "", "LLM " + (page.llm_batch || "—") + " / VLM " + (page.vlm_batch || "—"));
      append(row, "td", "", (page.degraded || []).join("、") || "—");
    });
  }

  function titleKey(item) { return normalize(item && (item.title || item.name)); }
  function renderChunks(view) {
    const chunks = get(state.current, "02_toc_chunks.json");
    if (noData(view, "02_toc_chunks.json")) return;
    const dedupes = get(state.current, "03_toc_tree.json");
    chunks.forEach((chunk, index) => {
      const pages = chunk.pdf_pages || (chunk.pages || []).map((page) => page + 1);
      const section = append(view, "section", "chunk-section");
      append(section, "h2", "", "块 " + (index + 1) + " · PDF 第 " + pages[0] + "–" + pages[pages.length - 1] + " 页");
      append(section, "p", "muted", "前文上下文：" + jsonText(chunk.context || []));
      const pageSources = chunk.page_sources || {};
      append(section, "p", "muted", "页码来源：文本 " + (pageSources.text || 0) + " · 图像 " + (pageSources.image || 0) + " · 缺失 " + (pageSources.missing || 0));
      const sources = [
        ["LLM", chunk.text_items || []], ["VLM", chunk.vlm_items || []],
        ["规则", chunk.fallback_items || []], ["融合", chunk.merged_items || []],
      ];
      const keyCounts = new Map();
      sources.forEach(([, items]) => items.forEach((item) => keyCounts.set(titleKey(item), (keyCounts.get(titleKey(item)) || 0) + 1)));
      const grid = append(section, "div", "chunk-grid");
      sources.forEach(([label, items]) => {
        const column = append(grid, "div", "chunk-source");
        append(column, "h4", "", label + " · " + items.length + " 项");
        items.forEach((item) => {
          const onlyHere = keyCounts.get(titleKey(item)) === 1;
          const line = append(column, "p", onlyHere ? "only-source" : "", item.title + " · L" + item.level + " · 印刷页 " + (item.page_no == null ? "—" : item.page_no));
        });
      });
    });
    if (dedupes && dedupes.deduplicated && dedupes.deduplicated.length) {
      append(view, "h2", "", "跨块去重日志");
      dedupes.deduplicated.forEach((entry) => append(view, "p", "", "块 " + (entry.previous_chunk + 1) + " → " + (entry.current_chunk + 1) + "：" + (entry.item && entry.item.title)));
    }
  }

  function renderTree(view) {
    const data = get(state.current, "03_toc_tree.json");
    if (noData(view, "03_toc_tree.json")) return;
    const backfill = get(state.current, "05_backfill.json") || {};
    const changes = new Map((backfill.level_refinements || []).map((change) => [normalize(change.title), change]));
    const root = append(view, "ul", "toc-tree");
    function walk(node, parent) {
      (node.children || []).forEach((child) => {
        const item = append(parent, "li", "");
        const inferred = child.source === "inferred";
        const changed = changes.get(normalize(child.title));
        const displayTitle = child.title_prefix
          ? "[" + child.title_prefix + "] " + child.title
          : child.title;
        const details = append(item, "details", "");
        const summary = append(details, "summary", "toc-node" + (inferred ? " inferred" : "") + (changed ? " level-changed" : ""));
        append(summary, "span", "", "[L" + child.level + "] " + displayTitle + " · 印刷页 " + (child.page_no == null ? "—" : child.page_no) + " ");
        append(summary, "span", "badge" + (inferred ? " inferred" : ""), inferred ? "补目" : (child.source || "来源未知"));
        if (changed) append(summary, "span", "badge changed", "L" + changed.old_level + " → L" + changed.new_level);
        if (child.pdf_page != null) {
          summary.appendChild(document.createTextNode(" · "));
          addPageButton(summary, child.pdf_page);
        }
        if (child.children && child.children.length) walk(child, append(details, "ul", ""));
      });
    }
    walk(data.tree || {}, root);
  }

  function renderScore(cell, score) {
    const value = Math.max(0, Math.min(1, Number(score) || 0));
    const meter = append(cell, "span", "score-meter");
    const fill = append(meter, "i", "");
    fill.style.width = (value * 100) + "%";
    cell.appendChild(document.createTextNode(value.toFixed(3)));
  }

  function renderMatching(view) {
    const data = get(state.current, "04_matching.json");
    if (noData(view, "04_matching.json")) return;
    const filters = append(view, "div", "filter-row");
    const select = append(filters, "select", "");
    [["all", "全部匹配"], ["weak", "只看弱匹配"], ["none", "只看未匹配"]].forEach(([value, label]) => {
      const option = append(select, "option", "", label); option.value = value;
    });
    select.value = state.matchFilter;
    select.addEventListener("change", () => { state.matchFilter = select.value; renderActiveTab(); });
    const rows = table(view, ["目录项", "印刷页", "正文标题", "类型", "Fused", "Semantic", "Text", "正文 PDF 页", "偏移"]);
    const matches = new Map((data.matches || []).map((match) => [match.toc_index, match]));
    const candidates = data.unmatched_candidates || {};
    const pageOffset = data.stats && data.stats.page_offset || {};
    const outliers = new Set((pageOffset.outliers || []).map((item) => item.toc_index));
    (data.toc_titles || []).forEach((title, index) => {
      const match = matches.get(index);
      const kind = match ? match.kind : "none";
      if (state.matchFilter === "weak" && kind !== "weak") return;
      if (state.matchFilter === "none" && kind !== "none") return;
      const rowClass = [
        kind === "weak" ? "weak" : (kind === "none" ? "unmatched" : ""),
        outliers.has(index) ? "page-offset-outlier" : "",
      ].filter(Boolean).join(" ");
      const row = append(rows, "tr", rowClass);
      append(row, "td", "", title);
      append(row, "td", "", match && match.toc_page_no != null ? match.toc_page_no : "—");
      append(row, "td", "", match ? match.content_title : "未匹配（点此查看候选）");
      append(row, "td", "", kind === "strong" ? "✅ 强匹配" : (kind === "weak" ? "⚠️ 弱匹配" : "❌ 未匹配"));
      ["score", "semantic", "text"].forEach((field) => renderScore(append(row, "td", "score"), match ? match[field] : 0));
      const page = append(row, "td", "");
      if (match && match.content_pdf_page != null) addPageButton(page, match.content_pdf_page);
      else page.textContent = "—";
      append(row, "td", "", match && match.page_offset != null ? match.page_offset : "—");
      if (!match) {
        const candidateRow = append(rows, "tr", "unmatched");
        const cell = append(candidateRow, "td", "", "Top-3 候选：");
        cell.colSpan = 9;
        (candidates[String(index)] || []).forEach((candidate) => {
          const detail = append(cell, "p", "", candidate.title + " · Fused " + Number(candidate.fused).toFixed(3) + " · Semantic " + Number(candidate.semantic).toFixed(3) + " · Text " + Number(candidate.text).toFixed(3) + " · ");
          addPageButton(detail, candidate.pdf_page);
        });
      }
    });
    append(view, "h2", "", "页码 offset 诊断");
    append(view, "p", "", "覆盖率： " + (pageOffset.with_page_no || 0) + " / " + (pageOffset.total_items || 0) + " · 中位数：" + (pageOffset.median == null ? "—" : pageOffset.median) + " · 离群：" + (pageOffset.outlier_count || 0));
    append(view, "pre", "config-box", jsonText(pageOffset.distribution || {}));
    (pageOffset.outliers || []).forEach((item) => append(view, "p", "page-offset-outlier-line", item.title + " · 印刷页 " + item.page_no + " · PDF 第 " + item.pdf_page + " 页 · offset " + item.offset));
    append(view, "h2", "", "未匹配正文标题");
    (data.unmatched_body_titles || []).forEach((item) => {
      const line = append(view, "p", "", item.title + " · ");
      addPageButton(line, item.pdf_page);
    });
  }

  function renderBackfill(view) {
    const data = get(state.current, "05_backfill.json");
    if (noData(view, "05_backfill.json")) return;
    append(view, "h2", "", "层级修正");
    (data.level_refinements || []).forEach((item) => append(
      view,
      "p",
      "",
      item.title + "：L" + item.old_level + " → L" + item.new_level + " · " + (item.reason || "未记录原因")
    ));
    if (!(data.level_refinements || []).length) append(view, "p", "empty", "无层级修正");
    append(view, "h2", "", "补目插入");
    const gapFill = data.gap_fill || {};
    const inserted = gapFill.inserted || gapFill.items || [];
    inserted.forEach((item) => {
      const parent = item.catalog_parent ? "插入到「" + item.catalog_parent + "」之下" : "插入到根节点";
      const after = item.insert_after ? "，位于「" + item.insert_after + "」之后" : "";
      const range = item.page_start_pdf_page != null ? "PDF 第 " + item.page_start_pdf_page + "–" + item.page_end_pdf_page + " 页" : "PDF 页未知";
      append(view, "p", "", item.title + " · L" + item.level + " · " + parent + after + " · " + range);
    });
    if (!inserted.length) append(view, "p", "empty", "无补目");
    append(view, "h2", "", "并入上一节点的栏目");
    (gapFill.merged_recurring || []).forEach((item) => append(
      view,
      "p",
      "",
      item.title + " → 并入「" + item.merged_into + "」 · PDF 第 " + item.page_start_pdf_page + " 页"
    ));
    if (!(gapFill.merged_recurring || []).length) append(view, "p", "empty", "无栏目并入");
    append(view, "h2", "", "卷号前缀合并");
    (gapFill.merged_prefix || []).forEach((item) => append(
      view,
      "p",
      "",
      item.title + " → 「" + item.merged_into + "」的 title_prefix · PDF 第 " + item.page_start_pdf_page + " 页"
    ));
    if (!(gapFill.merged_prefix || []).length) append(view, "p", "empty", "无卷号前缀合并");
    append(view, "h2", "", "重复栏目统计");
    Object.entries(gapFill.recurring_titles || {}).forEach(([title, count]) => {
      append(view, "p", "", title + "：" + count + " 次");
    });
    if (!Object.keys(gapFill.recurring_titles || {}).length) append(view, "p", "empty", "无重复栏目");
  }

  function renderCalls(view) {
    const calls = get(state.current, "llm_calls.jsonl");
    if (noData(view, "llm_calls.jsonl")) return;
    const controls = append(view, "div", "filter-row");
    const select = append(controls, "select", "");
    [["all", "全部调用"], ["failed", "只看失败"], ["retry", "只看失败/重试"]].forEach(([value, label]) => {
      const option = append(select, "option", "", label); option.value = value;
    });
    select.value = state.callFilter;
    select.addEventListener("change", () => { state.callFilter = select.value; renderActiveTab(); });
    calls.forEach((call) => {
      const failed = Boolean(call.error) || call.parsed === false;
      const retried = Number(call.retries) > 0;
      if (state.callFilter === "failed" && !failed) return;
      if (state.callFilter === "retry" && !failed && !retried) return;
      const details = append(view, "details", "call-entry");
      const pages = (call.pages || []).map((page) => "PDF 第 " + page + " 页").join("、") || "—";
      append(details, "summary", "", call.purpose + " · " + pages + " · " + (call.elapsed_seconds == null ? "—" : call.elapsed_seconds + "s") + " · 重试 " + (call.retries || 0) + " · " + (call.parsed ? "JSON 正常" : "解析失败"));
      if (call.error) append(details, "p", "", "错误：" + call.error);
      append(details, "pre", "call-prompt", jsonText(call.prompt));
      append(details, "pre", "call-response", call.response || "（无回复）");
      append(details, "p", "muted", "Token：" + jsonText(call.usage || {}));
    });
  }

  async function showPdfPage(pageNumber) {
    const message = $("#previewMessage");
    const canvas = $("#pdfCanvas");
    const run = state.current;
    if (!run) return;
    let url = run.pdfUrl;
    if (!url && state.localPdf) url = URL.createObjectURL(state.localPdf);
    if (!url) {
      message.textContent = "PDF 不可用；本地文件夹模式可另外选择 PDF。";
      return;
    }
    try {
      if (!state.pdfDocument) {
        if (window.pdfjsLib && window.pdfjsLib.GlobalWorkerOptions) {
          window.pdfjsLib.GlobalWorkerOptions.workerSrc = "vendor/pdfjs/build/pdf.worker.min.js";
        }
        state.pdfDocument = await window.pdfjsLib.getDocument({ url }).promise;
      }
      const page = await state.pdfDocument.getPage(Number(pageNumber));
      const viewport = page.getViewport({ scale: 1.15 });
      const context = canvas.getContext("2d");
      canvas.width = viewport.width;
      canvas.height = viewport.height;
      await page.render({ canvasContext: context, viewport }).promise;
      $("#previewTitle").textContent = "PDF 第 " + pageNumber + " 页";
      message.textContent = state.pdfDocument.numPages + " 页 PDF";
    } catch (error) {
      message.textContent = "PDF 不可用：" + error.message;
    }
  }

  async function loadForCompare(id) {
    const run = state.runs.find((candidate) => candidate.id === id);
    if (!run) return null;
    const files = {};
    await Promise.all(["01_page_classification.json", "03_toc_tree.json", "04_matching.json", "00_run.json"].map(async (name) => {
      try {
        const response = await fetch("/api/artifacts/" + encodeURIComponent(id) + "/" + encodeURIComponent(name));
        if (response.ok) files[name] = await response.json();
      } catch (error) { files[name] = null; }
    }));
    return { name: run.name, files };
  }

  function renderCompare(a, b) {
    const target = $("#compareView");
    target.replaceChildren();
    if (!a || !b) return append(target, "p", "empty", "请选择两个服务运行进行对比。");
    append(target, "h3", "", "目录页差异");
    const pagesA = new Set((get(a, "01_page_classification.json") || {}).scan?.toc_pdf_pages || []);
    const pagesB = new Set((get(b, "01_page_classification.json") || {}).scan?.toc_pdf_pages || []);
    const onlyA = Array.from(pagesA).filter((page) => !pagesB.has(page));
    const onlyB = Array.from(pagesB).filter((page) => !pagesA.has(page));
    append(target, "p", "", "A 独有：" + (onlyA.length ? onlyA.join("、") : "无") + "；B 独有：" + (onlyB.length ? onlyB.join("、") : "无"));
    append(target, "h3", "", "目录条目差异");
    const itemsA = (get(a, "03_toc_tree.json") || {}).items || [];
    const itemsB = (get(b, "03_toc_tree.json") || {}).items || [];
    const groupedItems = (items) => {
      const grouped = new Map();
      items.forEach((item) => {
        const key = normalize(item.title);
        if (!grouped.has(key)) grouped.set(key, []);
        grouped.get(key).push(item);
      });
      return grouped;
    };
    const mapA = groupedItems(itemsA);
    const mapB = groupedItems(itemsB);
    const allKeys = new Set([...mapA.keys(), ...mapB.keys()]);
    Array.from(allKeys).forEach((key) => {
      const leftItems = mapA.get(key) || [];
      const rightItems = mapB.get(key) || [];
      const count = Math.max(leftItems.length, rightItems.length);
      for (let index = 0; index < count; index += 1) {
        const left = leftItems[index];
        const right = rightItems[index];
        if (!left) {
          append(target, "p", "diff-added", "新增 B：" + right.title + " · L" + right.level + " · 印刷页 " + right.page_no);
        } else if (!right) {
          append(target, "p", "diff-removed", "A 中删除：" + left.title + " · L" + left.level + " · 印刷页 " + left.page_no);
        } else if (left.level !== right.level || left.page_no !== right.page_no) {
          append(target, "p", "diff-changed", left.title + "：L" + left.level + " → L" + right.level + "；印刷页 " + left.page_no + " → " + right.page_no);
        }
      }
    });
    append(target, "h3", "", "匹配差异");
    const matchesA = new Map((((get(a, "04_matching.json") || {}).matches) || []).map((item) => [normalize(item.toc_title), item]));
    const matchesB = new Map((((get(b, "04_matching.json") || {}).matches) || []).map((item) => [normalize(item.toc_title), item]));
    new Set([...matchesA.keys(), ...matchesB.keys()]).forEach((key) => {
      const left = matchesA.get(key); const right = matchesB.get(key);
      if (!left || !right || left.content_title !== right.content_title || left.content_pdf_page !== right.content_pdf_page || left.kind !== right.kind) {
        append(target, "p", "diff-changed", (left && left.toc_title || right && right.toc_title || key) + "：" + (left ? left.content_title + " · PDF 第 " + left.content_pdf_page + " 页 · " + left.kind : "未匹配") + " → " + (right ? right.content_title + " · PDF 第 " + right.content_pdf_page + " 页 · " + right.kind : "未匹配"));
      }
    });
    append(target, "h3", "", "调用、Token 与耗时差值（B − A）");
    const runA = get(a, "00_run.json") || {}; const runB = get(b, "00_run.json") || {};
    const delta = (left, right) => (Number(right) || 0) - (Number(left) || 0);
    append(target, "p", "", "调用：LLM " + delta(runA.calls && runA.calls.llm, runB.calls && runB.calls.llm) + "，VLM " + delta(runA.calls && runA.calls.vlm, runB.calls && runB.calls.vlm) + "，Embedding " + delta(runA.calls && runA.calls.embedding, runB.calls && runB.calls.embedding));
    append(target, "p", "", "Token：" + delta(runA.token_usage && runA.token_usage.total_tokens, runB.token_usage && runB.token_usage.total_tokens));
    append(target, "pre", "config-box", jsonText(Object.keys(runB.stage_elapsed_seconds || {}).reduce((result, key) => { result[key] = delta(runA.stage_elapsed_seconds && runA.stage_elapsed_seconds[key], runB.stage_elapsed_seconds[key]); return result; }, {})));
  }

  $("#refreshRuns").addEventListener("click", loadServerRuns);
  $("#runSelect").addEventListener("change", (event) => loadServerRun(event.target.value));
  $("#folderInput").addEventListener("change", (event) => {
    if (event.target.files && event.target.files.length) loadLocalFolder(event.target.files);
  });
  $("#pdfInput").addEventListener("change", (event) => {
    state.localPdf = event.target.files && event.target.files[0] || null;
    state.pdfDocument = null;
    $("#previewMessage").textContent = state.localPdf ? "已选择本地 PDF" : "点击任意 PDF 页码";
  });
  $("#compareButton").addEventListener("click", async () => {
    const [a, b] = await Promise.all([loadForCompare($("#compareA").value), loadForCompare($("#compareB").value)]);
    renderCompare(a, b);
  });
  $("#view").addEventListener("click", (event) => {
    const button = event.target.closest("[data-pdf-page]");
    if (button) showPdfPage(button.dataset.pdfPage);
  });
  loadServerRuns();
}());
