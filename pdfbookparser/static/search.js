(function () {
  "use strict";

  const state = { books: [], scope: "", activeBook: "" };
  const $ = (selector) => document.querySelector(selector);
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

  async function loadLibrary() {
    try {
      const response = await fetch("/api/library", { cache: "no-store" });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "无法读取索引");
      state.books = data.books || [];
      const select = $("#bookSelect");
      state.books.forEach((book) => {
        const option = el("option", "", book.title + " · " + book.book_id);
        option.value = book.book_id;
        select.appendChild(option);
      });
      if (state.books.length === 1) {
        select.value = state.books[0].book_id;
        state.activeBook = state.books[0].book_id;
        await loadToc();
      }
    } catch (error) {
      $("#status").textContent = error.message;
    }
  }

  function nodeButton(title, nodeId) {
    const button = el("button", "node-link", title);
    button.type = "button";
    button.dataset.nodeId = nodeId;
    button.addEventListener("click", async () => {
      state.scope = nodeId;
      $("#scopeLabel").textContent = "范围：" + title;
      await showSection(nodeId);
      await loadToc();
    });
    return button;
  }

  function tocNodes(parent, nodes) {
    const list = append(parent, "ul", "toc-list");
    (nodes || []).forEach((node) => {
      const item = append(list, "li", "");
      append(item, "div", "toc-node-title").appendChild(nodeButton(node.title, node.node_id));
      append(item, "small", "muted", "PDF 页 " + (node.page_start == null ? "—" : node.page_start));
      if (node.children && node.children.length) tocNodes(item, node.children);
    });
  }

  async function loadToc() {
    const root = $("#toc");
    root.replaceChildren();
    if (!state.activeBook) {
      root.appendChild(el("p", "muted", "选择书籍后显示目录。"));
      return;
    }
    const params = new URLSearchParams({ book_id: state.activeBook });
    if (state.scope) params.set("node_id", state.scope);
    try {
      const response = await fetch("/api/toc?" + params.toString(), { cache: "no-store" });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "目录读取失败");
      const nodes = data.node ? [data.node] : data.nodes || [];
      tocNodes(root, nodes);
    } catch (error) {
      root.appendChild(el("p", "error", error.message));
    }
  }

  function highlighted(parent, text, terms) {
    const values = Array.from(new Set((terms || []).filter(Boolean)));
    if (!values.length) {
      parent.textContent = text;
      return;
    }
    const escaped = values
      .slice()
      .sort((a, b) => b.length - a.length)
      .map((value) => value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
    const regex = new RegExp("(" + escaped.join("|") + ")", "gi");
    let last = 0;
    text.replace(regex, (match, _group, offset) => {
      if (offset > last) parent.appendChild(document.createTextNode(text.slice(last, offset)));
      parent.appendChild(el("mark", "", match));
      last = offset + match.length;
      return match;
    });
    if (last < text.length) parent.appendChild(document.createTextNode(text.slice(last)));
  }

  function hierarchyLinks(parent, hierarchy) {
    const row = append(parent, "div", "hierarchy-row");
    const add = (label, node) => {
      if (!node) return;
      append(row, "span", "hierarchy-label", label);
      row.appendChild(nodeButton(node.title, node.node_id));
    };
    add("父级", hierarchy.parent);
    add("前节", hierarchy.prev);
    add("后节", hierarchy.next);
    (hierarchy.children || []).forEach((child) => add("子节", child));
  }

  function renderHit(hit) {
    const article = el("article", "hit");
    const head = append(article, "div", "hit-head");
    append(head, "span", "rank", "#" + hit.rank);
    head.appendChild(nodeButton(hit.location.breadcrumb, hit.location.node_id));
    append(
      head,
      "span",
      "page",
      "PDF 页 " + (hit.chunk.page_start == null ? "—" : hit.chunk.page_start) +
        (hit.location.printed_page == null ? "" : " · 印刷页 " + hit.location.printed_page)
    );
    const body = append(article, "p", "hit-text");
    highlighted(body, hit.chunk.text || "", hit.match && hit.match.terms);
    hierarchyLinks(article, hit.hierarchy || {});
    const context = hit.context || {};
    if ((context.before || []).length || (context.after || []).length) {
      const details = append(article, "details", "context-box");
      append(details, "summary", "", "前后文");
      (context.before || []).forEach((text) => append(details, "p", "before-text", text));
      (context.after || []).forEach((text) => append(details, "p", "after-text", text));
    }
    return article;
  }

  async function runSearch(event) {
    event.preventDefault();
    const query = $("#queryInput").value.trim();
    if (!query) return;
    const params = new URLSearchParams({
      q: query,
      mode: $("#modeSelect").value,
      top_k: $("#topSelect").value,
      expand: $("#expandSelect").value,
    });
    if (state.activeBook) params.set("book_id", state.activeBook);
    if (state.scope) params.set("scope", state.scope);
    const status = $("#status");
    const results = $("#results");
    status.textContent = "检索中…";
    results.replaceChildren();
    try {
      const response = await fetch("/api/search?" + params.toString(), { cache: "no-store" });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "检索失败");
      status.textContent = data.hits.length + " 条结果 · " + data.took_ms + " ms" +
        (data.truncated ? " · 已截断" : "");
      (data.warnings || []).forEach((warning) => append(results, "p", "warning", warning));
      data.hits.forEach((hit) => results.appendChild(renderHit(hit)));
    } catch (error) {
      status.textContent = error.message;
    }
  }

  async function showSection(nodeId) {
    try {
      const response = await fetch(
        "/api/section?" + new URLSearchParams({ node_id: nodeId }).toString(),
        { cache: "no-store" }
      );
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "章节读取失败");
      const results = $("#results");
      results.replaceChildren();
      const article = append(results, "article", "hit section-preview");
      append(article, "h2", "", data.node.breadcrumb);
      append(article, "p", "hit-text", data.text);
    } catch (error) {
      $("#status").textContent = error.message;
    }
  }

  $("#searchForm").addEventListener("submit", runSearch);
  $("#bookSelect").addEventListener("change", async (event) => {
    state.activeBook = event.target.value;
    state.scope = "";
    $("#scopeLabel").textContent = "尚未选择范围";
    await loadToc();
  });
  $("#clearScope").addEventListener("click", async () => {
    state.scope = "";
    $("#scopeLabel").textContent = "尚未选择范围";
    await loadToc();
  });
  loadLibrary();
}());
