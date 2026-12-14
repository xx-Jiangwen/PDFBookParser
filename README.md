# PDF Book Parser

[![CI](https://github.com/xx-Jiangwen/PDFBookParser/actions/workflows/ci.yml/badge.svg)](https://github.com/xx-Jiangwen/PDFBookParser/actions/workflows/ci.yml)

## 30 秒看懂

结构感知的长文档解析、检索与问答：MinerU → 目录树 → ES 混合检索 → MCP / 带引用 Agent。

```mermaid
flowchart LR
  subgraph Parse["解析链路"]
    P1[页分类] --> P2[目录抽取]
    P2 --> P3[标题匹配]
    P3 --> P4[内容回填]
  end
  subgraph Retrieval["检索与问答链路"]
    R1[ES BM25 + KNN] --> R2[客户端 RRF]
    R2 --> R3[层级上下文]
    R3 --> R4[MCP / Agent / HTTP]
  end
  P4 --> R1
```

| 项目 | 当前真实结果 |
|---|---|
| ES BM25 修复 | 史记节 R@3：0.185 → 0.926 |
| 检索测试集节 R@3 | BM25 0.878；vector 0.952；hybrid 0.942；hybrid_hier 0.942 |
| P3c 证据命中 | S1 0.867；S2 0.867；S3 0.900 |
| P3c 引用校验 | S3 verified 0.958，partial 0.021 |
| 强制结束修复 | S3 0.233 → 0.033 |
| 跨书拒答 | S1 / S2 / S3 均为 1.000 |
| P3d 重排 | 测试集共 40 题：R@3 0.950 → 1.000；MRR 0.875 → 0.975 |
| P3d 结构问答 | qwen3.5-omni-plus：S3 自动分/证据召回 0.8162/0.9167；S1 0.8696/0.9167，n=24 |

以上真实评测使用合成问答，均未完成人工审核；P3c 每本书只有 15 道测试题，
置信区间较宽。

### 评测诚实性

- 检索评测固定划分开发集与测试集，参数只在开发集选择。
- 章节层级重排和目录路由未带来稳定提升，已分别回退为等价 `hybrid` 与工具模式。
- P3c 路由结论来自 deepseek-v4.1-flash，主三系统结论来自 qwen3.8-27b，不能拼成同一模型结论。
- 结构问答（24 题）上 Agent 与单次 RAG 打平；把目录直接塞给模型同样没有帮助。

### 快速开始

```bash
python3 -m pdfbookparser --input content_list_v2.json --pdf book.pdf --output output/book.json
python3 -m pdfbookparser index --input output/book.json --book-id book --config config.local.json
python3 -m pdfbookparser retrieval ask "核心概念是什么" --book-id book --config config.local.json
```

更多配置、离线解析、Docker、检索和评测说明见下文与 [docs](docs/)。

## 项目说明

把 PDF 的 MinerU 解析结果还原成「以 PDF 为根节点、章节逐级嵌套」的结构化 JSON。

本项目围绕目录驱动的 PDF 书籍结构化持续开展工程探索与创新：结合版面信息、多模态模型和语义匹配，还原可追溯、可核验的章节结构，并为后续长文档检索提供结构基础。技术路线与实现细节见 [技术实现方案](docs/技术实现方案.md)，后续计划见 [开发路线图](docs/开发路线图.md)。

## 能力

- 仅适配 MinerU **v2 分页嵌套格式**，统一归一化为按页组织的待处理数据集。
- LLM 文本 + VLM 图像双通道页面分类，按并集最长连续、交集连续区间、交集密度、回退规则融合目录页范围。
- 目录页文本 LLM 抽取 + 页面图像 VLM 抽取，再交 LLM 融合为目录树。
- 目录标题与正文标题的「语义相似度 + 文本相似度」加权匹配，Forward-only 强匹配 + 区间弱匹配，一对一约束。
- 短行标题扩展：除 `type=title` 外，把“卷八十六 / 第七章 / 附录一 / 1.2”等独占短行纳入正文标题候选，并推断 `text_level`。
- 目录补目：强/弱匹配都失败的正文标题按位置补入目录骨架，节点标记 `source=inferred`，单独计数且不混同原目录。
- 按标题切分正文、跨页归属、`section_map`、标题使用计数器，输出嵌套结构。
- 原文对照：浏览器端用本地打包的 **pdf.js** 渲染原始 PDF，与解析出的章节内容左右分栏、按页码同步滚动；不依赖 CDN，也不需要前端构建。
- 模型、阈值、权重、数据路径均可配置；无 API Key 或模型不可用时自动走规则/相似度离线路径。

## 中间结果

默认会在输出 JSON 同目录生成 `<输出名>.artifacts/`，包括页面分类、目录分块与树、匹配和补目审阅文件，以及 `summary.md`。可用 `--artifacts-dir` 指定目录，或用 `--no-artifacts` 关闭。

## 快速开始

```bash
# 离线运行：不需要任何模型服务
python3 -m pdfbookparser \
  --input "/path/to/xxxx_content_list_v2.json" \
  --pdf "/path/to/xxxx_origin.pdf" \
  --output "output/structured.json" \
  --offline

# 使用模型：通过环境变量提供 OpenAI 兼容接口
export PDFBP_LLM_BASE_URL="https://api.openai.com/v1"
export PDFBP_LLM_API_KEY="sk-..."
export PDFBP_MINERU_API_TOKEN="your-mineru-token"
export PDFBP_LLM_MODEL="gpt-4o-mini"
export PDFBP_VLM_MODEL="gpt-4o-mini"
export PDFBP_EMBEDDING_MODEL="text-embedding-3-small"

python3 -m pdfbookparser \
  --input "/path/to/xxxx_content_list_v2.json" \
  --pdf "/path/to/xxxx_origin.pdf" \
  --output "output/structured.json"
```

也可以使用 JSON 配置：

```bash
cp config.example.json config.json
python3 -m pdfbookparser --config config.json
```

本地密钥建议放在 `config.local.json`（已被 `.gitignore` 排除），不要写入 `config.example.json` 或 README：

```bash
cp config.example.json config.local.json
chmod 600 config.local.json
python3 -m pdfbookparser --config config.local.json --input ... --output ...
```

MinerU 支持三种来源：

- `mineru_backend="cloud"`：使用 `mineru_api_token` 调用官方云端。
- `mineru_backend="local"`：使用 `mineru_local_url` 调用自部署服务。
- `mineru_backend="auto"`：默认值。优先探测本地服务，不可达时自动回退云端。

Windows 局域网示例（只写本地 `config.local.json`，不要提交）：

```json
{
  "mineru_backend": "auto",
  "mineru_local_url": "http://192.168.110.67:8000",
  "mineru_tier": "standard",
  "mineru_api_token": "仅云端 fallback 需要时填写"
}
```

对应环境变量为 `PDFBP_MINERU_BACKEND`、`PDFBP_MINERU_LOCAL_URL`、
`PDFBP_MINERU_TIER`、`PDFBP_MINERU_PAGE_RANGE`、
`PDFBP_MINERU_TIMEOUT`；云端 Token 仍使用 `PDFBP_MINERU_API_TOKEN`。
本地和私有网段会显式绕过系统代理，避免回环/LAN 请求被代理变成 502。
自部署 MinerU 4.x 的 ZIP 使用 `structured_content.json`/`middle_json.json`，
与官方云端的 `*_content_list_v2.json` 不同。适配层会统一标题、正文、目录、
页码与 bbox 表示后再进入解析流水线；两者产生的是同一个 v2 输入契约，
上层评测无需区分来源。`/api/parse` 的 `source` 会保留
`mineru_local` 或 `mineru_api` 以便审计。

`--pdf` 可省略，程序会在输入 JSON 所在目录自动寻找 `*_origin.pdf`，再退化为任意 PDF。没有 PDF 或未安装 PyMuPDF 时，VLM 通道自动降级。

## 项目展示页与本地解析服务

`pdfbookparser/static/` 是项目的门面：用「以目录为骨架」的叙事讲清五步解析链路、双模型识别、匹配策略与能力边界，并提供一个可操作的上传演示。没有前端框架，也不需要构建步骤。

### 启动本地服务

```bash
python3 -m pdfbookparser.server
# 打开 http://127.0.0.1:8765/

# 可选参数
python3 -m pdfbookparser.server --port 8877 --open
python3 -m pdfbookparser.server --mineru-dir /path/to/MinerU
python3 -m pdfbookparser.server --config config.json --online
```

本地服务接口：

- `GET /`：项目展示与演示页
- `GET /api/health`：服务状态、离线模式与模型就绪信息
- `GET /api/sample`：项目内置示例
- `POST /api/parse`：上传 PDF / MinerU content_list JSON / 已解析 JSON
- `GET /vendor/*`：随页面打包的第三方资源（pdf.js 的 build、cmaps、standard_fonts）

页面支持三种输入方式：

1. **MinerU v2 content_list JSON**：直接走 `parse_pdf_book` 流水线，旧版扁平格式会明确拒绝。
2. **PDF + JSON**：同时上传时，JSON 作为解析输入，PDF 用于页面图像与页码核对。
3. **仅 PDF**：
   - 自动计算 PDF SHA-256，先查完整结果缓存；相同 PDF 且解析配置未变时直接返回，不再调用 MinerU、LLM 或 Embedding；
   - 若完整结果缓存未命中，再查 MinerU v2 中间结果缓存，命中时跳过 MinerU 云端，但按当前配置重新运行目录识别与匹配；
   - 也会按 PDF SHA-256 精确查找 `~/MinerU`（或 `--mineru-dir` / `PDFBP_MINERU_DIR` 指定目录）中的本机 MinerU 产物；
   - 所有缓存都未命中时，按 `mineru_backend` 调用自部署或官方云端
     MinerU，并缓存中间结果和最终结构化结果。

缓存默认保存在 `~/.cache/pdfbookparser/`，可通过 `PDFBP_CACHE_DIR` 更改。完整结果缓存键包含 PDF 内容哈希、解析配置、模型配置及解析器版本；更改这些条件会自动使完整结果缓存失效，但仍可复用 MinerU 中间结果。上传页的「强制重新解析」仅作为手动覆盖选项，正常使用不需要勾选。

MinerU 云端解析采用官方 v4 本地文件批量上传接口，模型默认 `vlm`。自
部署服务使用 `/v1/tasks`。两端的 ZIP 包装和块类型不同，适配层会在进入
解析流水线前统一转换为项目支持的 v2 `content_list`，包括
`doc_title/paragraph_title/index` 映射、bbox 缩放和目录点线规范化。
Token 只由本地服务端读取，不会传给浏览器。

默认强制离线规则路径，不需要任何模型 Key；只有传入 `--online` 且模型配置完整时才允许调用 LLM / VLM / Embedding。`/api/parse` 返回的 `source` 字段会标明本次实际使用的是 `result_cache`、`mineru_cache`、`mineru_artifact`、`mineru_local`、`mineru_api`、`mineru_json` 或 `parsed_result`。

### 原文与解析结果对照

上传 PDF 后，演示页的「原文对照」区会用浏览器端 **pdf.js** 渲染原始页面，右侧显示同一章节的结构化内容：

- 点击「目录与匹配」里的标题，左右两侧会跳到该标题对应的页码，右侧定位到同一章节；
- 滚动任意一侧，另一侧会按 `page_idx` 对齐；顶部页码指示器显示当前页；
- 支持章节下拉切换、上一章 / 下一章，以及右侧「在原文中定位」反向定位；
- 窗口宽度小于 900px 时降级为「原文页 / 解析结果」切换式单栏。

pdf.js 已打包在 `pdfbookparser/static/vendor/pdfjs/`（`build/`、`cmaps/`、`standard_fonts/`），页面只使用相对路径，不请求 CDN，也不需要前端构建步骤；pdf.js 以 Apache-2.0 许可分发，许可证见 `vendor/pdfjs/LICENSE`。静态预览与 GitHub Pages 会自动加载随页面打包的 `static/data/sample.pdf`，因此没有后端也能体验对照；上传自己的 PDF 则需要启动本地服务。

### 配置 API Key

推荐使用环境变量（OpenAI 兼容接口）：

```bash
export PDFBP_LLM_BASE_URL="https://api.openai.com/v1"
export PDFBP_LLM_API_KEY="sk-..."
export PDFBP_LLM_MODEL="gpt-4o-mini"
export PDFBP_VLM_MODEL="gpt-4o-mini"
export PDFBP_EMBEDDING_MODEL="text-embedding-3-small"

# 允许在线模型；任一模型不可用时会逐级降级
python3 -m pdfbookparser.server --online
```

也可以使用 JSON 配置文件：

```bash
cp config.example.json config.local.json
# 编辑 config.local.json 中的 llm / vlm / embedding 字段
chmod 600 config.local.json
python3 -m pdfbookparser.server --config config.local.json --online
```

服务默认在终端以 `INFO` 级别输出解析阶段日志，包括逐页目录判断、目录抽取来源、Embedding 批次、逐项标题匹配分数与任务耗时。可用 `PDFBP_LOG_LEVEL=WARNING` 减少日志量；日志不包含 API Key 或正文段落。

`config.local.json`、`*.local.json`、`.env*` 均已写入 `.gitignore`，避免本地密钥进入仓库。环境变量优先于配置文件。页面会通过 `/api/health` 自动显示「本地服务 · 离线模式」或「本地服务 · 在线模式」，并在上传面板解释当前结果会走哪条路径。

新增开关（默认均开启）：

- `catalog_gap_fill` / `PDFBP_CATALOG_GAP_FILL`：关闭后未匹配正文标题不再补入目录树。
- `expand_title_candidates` / `PDFBP_EXPAND_TITLE_CANDIDATES`：关闭后只使用 `type=title` 的块作为正文标题。
- `embedding_batch_size` / `PDFBP_EMBEDDING_BATCH_SIZE`：单次 Embedding 请求的最大文本数，默认 `25`，适配 DashScope 等有批大小限制的接口。
- CLI 对应 `--no-catalog-gap-fill`、`--no-expand-title-candidates`、`--embedding-batch-size`。

模型流式输出：

- `llm_stream` / `PDFBP_LLM_STREAM`、`vlm_stream` / `PDFBP_VLM_STREAM`：取值为 `auto`、`true`、`false`，默认 `auto`。
- `auto` 对模型名包含 `omni` 的请求使用 SSE；其他模型仍走非流式。若接口错误明确要求流式，会在当前进程内切换并记住该模型。
- CLI 对应 `--llm-stream auto|true|false`、`--vlm-stream auto|true|false`。
- 配置文件关闭模型通道时，可用 `--llm` / `--vlm`（或 `--enable-vlm`）在单次命令中显式开启。
- VLM 目录抽取会读取目录页图像中的印刷页码；融合结果缺页码时按同名条目顺序从 VLM 结果回填。`02_toc_chunks` 记录文本、图像和缺失三种来源统计。
- 匹配后的印刷页与 PDF 页偏移诊断写入 `04_matching.*`，概览显示页码覆盖率。

### 本地预览静态页

```bash
cd pdfbookparser/static
python3 -m http.server 8000
# 打开 http://localhost:8000/
```

纯静态预览没有 `/api/parse` 后端，页面会自动读取 `pdfbookparser/static/data/sample.json`（内置《史记·人物列传选》解析结果）作为 mock 数据，并明确提示「静态示例模式」。上传区会引导你启动本地服务，不会真的发起解析。原文对照区会同时加载 `static/data/sample.pdf`，因此没有后端也可以体验左右对照。

### 发布到 GitHub Pages

仓库已附 GitHub Actions workflow（`.github/workflows/pages.yml`），它会直接将 `pdfbookparser/static` 发布为 Pages 站点，不执行前端构建：

1. 把仓库推送到 GitHub。
2. 进入仓库 **Settings → Pages → Build and deployment**，把 Source 设为 **GitHub Actions**。
3. 推送到 `main` 分支；workflow 会自动发布 `pdfbookparser/static`。

GitHub Pages 是纯静态环境，因此部署后的页面会自动使用内置示例数据与示例 PDF；要上传自己的文件，请克隆仓库并在本地启动服务。页面所有资源（包括 `vendor/pdfjs`）都使用相对路径，支持项目页、用户主页和自定义域名。

如果使用自定义域名，页面不会自动推断 GitHub 仓库地址。可在 `pdfbookparser/static/index.html` 的 `<meta name="github-repo" content="">` 中填入仓库 URL，页头会显示 GitHub 链接；部署在 `*.github.io` 时会自动推断，无需配置。

## 输入

- 仅支持 MinerU v2：顶层按页分组，`title` / `paragraph` 使用嵌套 `content`，标题层级在 `content.level`。
- 旧版扁平 JSON 会明确拒绝；目录印刷页码不直接换算为 PDF 物理页，物理范围由正文标题匹配确定。

## 输出

根节点即 PDF，章节作为 `children` 逐级嵌套。每个节点包含：

```json
{
  "title": "孟尝君列传 第十五",
  "level": 1,
  "page_start": 5,
  "page_end": 12,
  "content": [
    {"type": "paragraph", "text": "……", "page_idx": 5}
  ],
  "children": [],
  "metadata": {
    "match_score": 1.0,
    "match_kind": "strong",
    "source": "llm",
    "title_usage": 1
  }
}
```

文档级还包含 `toc_pages`、`section_map`、`title_page_ranges`、`title_usage_counter`、`match_table`、`inferred_sections`、`page_classification` 与 `metadata`（模型降级信息、目录抽取来源、匹配统计等）。

补目节点仍位于 `children` 中，但 `metadata.source = "inferred"`、`metadata.inferred = true`、`metadata.match_kind = "inferred"`；`inferred_sections` 单独列出补目标题、页码、插入位置与 `title_source`。`metadata.matching` 中保留原目录的 `catalog_count`、`matched_count`，并新增 `inferred_count` 与 `total_catalog_count`；`section_map` 中被补目的记录为 `matched=true`、`inferred=true`、`match_source="inferred"`。前端树、阅读视图、匹配图例会用「补目」标签和不同颜色区分。

## 测试

```bash
python3 -m unittest discover -s tests -v
```

## 评测

评测只读取已有解析结果和 artifacts，不重新解析，也不调用模型：

```bash
# 从结果生成未审核金标草稿与 review.md
python3 -m pdfbookparser eval draft \
  --result output/book/online-vlm.json \
  --book-id book-id \
  --out output/eval/gold/book-id.json

# 对比多次已有运行
python3 -m pdfbookparser eval run \
  --gold output/eval/gold/book-id.json \
  --runs output/book/offline-v2.json output/book/online-vlm.json \
  --allow-draft \
  --out output/eval/reports/book-id
```

报告输出 `report.json` 与带总表的 `report.md`。真实书籍金标和报告放在被忽略的 `output/eval/`，不得提交；仓库测试只使用自编合成数据。格式、审核流程和指标定义见 [评测说明](docs/评测说明.md)。

检索评测从索引正文合成关键词、自然语言和改写问题，对比 BM25、向量、hybrid 与 hybrid_hier，并给出 Recall、nDCG、配对 bootstrap、消融、后端对等性和失败明细。数据集、缓存与报告同样只放本地 `output/eval/retrieval/`。命令、审核和指标定义见 [检索评测说明](docs/检索评测说明.md)。

P3c 还提供目录路由和检索 Agent 评测：

```bash
python3 -m pdfbookparser eval agent \
  --dataset output/eval/retrieval/physics-1.qa.json \
            output/eval/retrieval/shiji-selected.qa.json \
  --config config.local.json \
  --llm-model qwen4-35b-a3b \
  --llm-stream false
```

评测只用固定的 P3b 测试集抽样，比较单次 RAG、路由 RAG 与 ReAct Agent，并报告证据命中、引用校验、答案判分、跨书拒答和成本。协议和局限见 [检索评测说明](docs/检索评测说明.md)。

可先在不调用模型或 Embedding 的情况下比较候选模型的缓存复用：

```bash
python3 -m pdfbookparser eval agent --dry-run \
  --config config.local.json \
  --llm-model qwen4-max \
  --llm-stream false
```

运行前会估算新增输入 token；超过 `--max-tokens`（默认 900000）时会在
第一次调用前中止。遇到 HTTP 403 或额度错误会写出标记 `PARTIAL` 的报告
并以非零状态退出，成功缓存保留。

## 检索与 MCP

默认使用 Elasticsearch 建立 `pdfbp_books`、`pdfbp_nodes`、`pdfbp_chunks` 三个共享索引；Elasticsearch 不可达时自动降级到 SQLite：

```bash
python3 -m pdfbookparser index \
  --config config.local.json \
  --input output/book/online-vlm.json \
  --book-id book-id \
  --db output/index/library.db

python3 -m pdfbookparser search "加速度的方向" \
  --config config.local.json \
  --db output/index/library.db \
  --mode hybrid
```

`--config` 用于加载 Embedding 配置。未提供时 hybrid 会提示缺少查询向量并降级为 BM25；`vector` 模式会明确报错。支持 `bm25`、`vector`、`hybrid`、`hybrid_hier`、`route_hybrid`、`route_only`。所有模式都返回正文、面包屑、父/前/后/子节点和页码；`hybrid_hier` 是 `hybrid` 的兼容别名，响应的 `mode_resolved` 为 `hybrid`。

ES BM25 使用 `ik_max_word` 主字段与字二元组子字段组合召回，不再设置
会导致长自然语言查询空结果的字段级 `minimum_should_match`。固定
开发/测试评测未发现层级信号有稳定正增益，因此 `hybrid_hier` 默认与
`hybrid` 排序等价；层级路径和父/前/后/子节点仍随结果返回。

HTTP 提供 `/api/library`、`/api/search`、`/api/toc`、`/api/section`，浏览器页面为 `search.html`。

检索页的“问答”标签和 `POST /api/ask` 会先看目录，再选择、检索和阅读章节，最后返回带校验状态的页码引用。CLI 同样可用：

```bash
PDFBP_LLM_MODEL=qwen4-35b-a3b PDFBP_LLM_STREAM=false \
python3 -m pdfbookparser retrieval ask "牛顿第二定律的内容是什么" \
  --book-id physics-1 \
  --config config.local.json \
  --backend es
```

本地真实运行的一条 CLI 输出（省略了后续明细）：

```text
答案：根据教材第四章第3节"牛顿第二定律"，牛顿第二定律的内容是：
[1] physics-1:92 · PDF 页 99-100 · verified
[2] physics-1:92 · PDF 页 100-100 · verified
[3] physics-1:93 · PDF 页 100-101 · verified
可回答：是 · 步数 5 · 38607ms
```

Agent 的每个观察按 `agent_observation_chars` 截断，已读证据表每步放回 system 上下文；同一节点和页码范围重复读取只返回提示。`agent_max_steps` 与 `agent_max_tokens` 到达上限时会额外发起一次只允许 `finish` 的模型调用，并要求模型只基于已读证据作答；调用失败则 `answerable=false`。非评测 CLI 和 `/api/ask` 的 trace 默认写入 `output/traces/agent/`。没有证据时拒答。引用由确定性代码检查正文子串、字二元组覆盖率和页码范围；未通过的引用保留但明确标为 `partial` 或 `unverified`。

2026-12-10 的主三系统评测使用 `qwen3.8-27b`，`agent_max_tokens` 为
默认 24000，每本书 15 道测试题、每本 5 道跨书拒答题：

| 系统 | 证据命中 | 判官均分（0–2） | 强制结束率 |
|---|---:|---:|---:|
| S1 单次 RAG | 0.8667 | 1.7000 | 0 |
| S2 路由 RAG | 0.8667 | 1.7667 | 0 |
| S3 ReAct Agent | 0.9000 | 1.6667 | 0.0333 |

目录路由研究来自独立的 `deepseek-v4.1-flash` 运行：测试集
route_hit@1/3/5 为 0.7333/0.8000/0.8167；开发集选择 k=3，但测试集
`route_hybrid_k3` 的节 R@3 为 0.900，低于 `hybrid` 的 0.9333，
95% CI 为 [-0.1167, 0.0500]，因此路由没有作为默认检索方式（P3d 起默认模式为 `hybrid_rerank`，见下文）。路由和三
系统数字来自不同模型，不能视为同一模型的端到端结论。三系统正确拒答
率均为 1.0；S3 平均压缩 0.1333 次。

run 1 使用 `deepseek-v4.1-flash`、12000 Agent 预算，且强制 finish
只看到 80 字证据摘要，因此把已检索到的内容误判为“证据不足”；修复后
run 2 的 S3 强制结束率由 0.2333 降到 0.0333，答案分由 1.5667 升到
1.6667。两次都只有 15 题/本，bootstrap 区间很宽，不能把差异解释为
稳定总体提升。

P3d 将评测扩展到需要目录结构或跨节综合的问题。`eval structqa` 会从
目录树生成子节列举、章节定位、计数和首次出现题，并用独立生成模型
生成、校验跨范围题和比较题；最终比较 S1、S1-toc、Agent 和确定性自适
应策略。`hybrid_rerank` 对 hybrid 前 N 条候选调用可配置的 DashScope
重排模型，失败自动回退，CLI、HTTP、MCP 和 Agent search 都可显式使用。
真实评测必须先运行 `--dry-run`，确认统一模型和 token 预算后再调用接口：

```bash
python3 -m pdfbookparser eval structqa gen \
  --book-id physics-1 \
  --book-id shiji-selected \
  --config config.local.json

python3 -m pdfbookparser eval structqa run \
  --dataset output/eval/structqa/datasets/<date>/physics-1.qa.json \
            output/eval/structqa/datasets/<date>/shiji-selected.qa.json \
  --p3b-dataset output/eval/retrieval/physics-1.qa.json \
                output/eval/retrieval/shiji-selected.qa.json \
  --config config.local.json \
  --dry-run
```

本轮 T5/T6 与首轮作答使用 `qwen3.8-2.4t-a95b`，该模型在 P3b 阶段额度
中止后，四系统、判官和 P3b 检查统一改用 `qwen3.5-omni-plus`。每本测试集
12 道结构题；S2 因 P3c
未发现路由增益而省略，Agent 仍可调用 route 工具。合并结果：

| 系统 | 模型 | 自动分 | 证据召回 | 判官分/2 | answerable | forced | repaired | 平均步数 | token |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S1 | qwen3.5-omni-plus | 0.8696 | 0.9167 | 2.0000 | 0.9583 | 0 | 0 | 1.00 | 34971 |
| S1-toc | qwen3.5-omni-plus | 0.8944 | 0.9167 | 2.0000 | 0.9583 | 0 | 0 | 1.00 | 61863 |
| S3 | qwen3.5-omni-plus | 0.8162 | 0.9167 | 1.4286 | 0.8750 | 0.0833 | 0 | 2.17 | 153787 |
| S4 | qwen3.5-omni-plus | 0.7862 | 0.9167 | 1.4286 | 0.8750 | 0.0833 | 0 | 2.00 | 134156 |

结论：目录导航修复消除了原来的 q0021 循环和 q0007“无小节”错误，但没有改变总体判断；S3 相对 S1 自动分 -0.0533，95% CI [-0.1973, 0.0479]，证据召回差为 0，差异不显著（n=24，qwen3.5-omni-plus）。按书看，S3 在 shiji-selected 自动分高 0.0498、在 physics-1 低 0.1564。与上一版 post-fix 的 S3 0.8260/0.9167 相比，本轮为 0.8162/0.9167，结论未改变。

q0007 现在正确列出子节，F1 为 0.6667；q0021 不再循环，1 步回答，但把 3 节误答为 1 节，自动分仍为 0。qwen3.8-2.4t-a95b 在 P3b 阶段额度中止，其 PARTIAL 保留；完整表统一来自 qwen3.5-omni-plus。

T6 跨节比较题的题面用“A节/B节”指代两节，没有写出真实节名，Agent 因无法确定所指而拒答，所以 S3/S4 的判官分（1.4286）低于 S1（2.0000）不能解读为答案质量更差；该题型需要先修正题面再比较判官分。

最终
`qwen3-rerank` 将测试集节 R@3 从 0.9500 提到 1.0000、MRR@10 从
0.8750 提到 0.9750，因此默认检索模式改为 `hybrid_rerank`。早期
`qwen3.7-text-rerank` 的 120 次查询中 7 次额度回退，已从主表移除。
该默认决策基于开发集和测试集各 40 题（两本各 20 题）。

题型、金标、自动评分、重排决策和 S4 路由规则见
[检索评测说明](docs/检索评测说明.md)与[检索设计](docs/检索设计.md)。

MCP stdio 服务：

```bash
claude mcp add pdfbookparser -- \
  python3 -m pdfbookparser mcp \
  --db "/absolute/path/to/output/index/library.db" \
  --config "/absolute/path/to/config.local.json"
```

MCP 工具包括 `list_books`、`get_toc`、`search`、`read_section` 和
`route_toc`。外部 Agent 已负责推理，因此 MCP 不暴露内部 `ask`。

Elasticsearch 配置：

- `es_url` / `PDFBP_ES_URL`，默认 `http://127.0.0.1:9200`
- `es_api_key` 或 `es_user` + `es_password`
- `es_index_prefix` / `PDFBP_ES_INDEX_PREFIX`，默认 `pdfbp`
- `es_analyzer` / `PDFBP_ES_ANALYZER`：`auto`、`ik`、`cjk`
- `es_use_proxy` / `PDFBP_ES_USE_PROXY`：`auto`、`true`、`false`。默认 `auto` 时，`localhost`、回环地址和私有网段会显式绕过系统代理，公网地址仍尊重系统/环境代理；也可以用 CLI `--es-use-proxy` 强制覆盖。
- `retrieval_backend` / `PDFBP_RETRIEVAL_BACKEND`：默认 `es`

一键启动应用与独立开发 ES：

```bash
cp config.example.json config.local.json
docker compose up --build
```

应用只映射到 `127.0.0.1:8765`，不会暴露到局域网。Compose 使用
`pdfbookparser-elasticsearch` 服务与 `pdfbookparser-es-data` 卷；
`config.local.json` 以只读方式挂载。若 9200 已被其他项目占用，不要再
启动完整 compose，可只运行 app 并连接已有 ES：

```bash
docker build -t pdfbookparser .
docker run --rm -p 127.0.0.1:8765:8765 \
  -v "$PWD/output:/app/output" \
  -v "$PWD/config.local.json:/app/config.local.json:ro" \
  -e PDFBP_ES_URL=http://host.docker.internal:9200 \
  pdfbookparser python -m pdfbookparser.server \
  --host 0.0.0.0 --port 8765 \
  --config /app/config.local.json --online
```

Linux 若没有 `host.docker.internal`，请把它替换为宿主机可从容器访问的
地址。容器内服务监听 `0.0.0.0:8765`，宿主机仍应只映射到
`127.0.0.1`。未安装 `analysis-ik` 时自动使用内置 cjk 分析器。

把已有 SQLite 索引迁移到 ES，不重新调用 Embedding：

```bash
python3 -m pdfbookparser migrate --from sqlite --to es \
  --sqlite-db output/index/library.db \
  --book-id book-id \
  --replace \
  --config config.local.json
```

`--replace` 会在迁移现有全部书籍时重建 schema 版本较旧的共享索引。
显式 `--backend es` 时连接失败直接报错；未指定后端时自动降级
SQLite 并返回 warning。数据模型、客户端 RRF、ES mapping 和工具定义见
[检索设计](docs/检索设计.md)。

## 调试查看器

启动本地服务后，在首页右上方打开“调试查看器”。服务默认扫描仓库 `output/` 和本地结果缓存；其他 artifacts 根目录可重复传入：

```bash
python3 -m pdfbookparser.server --artifacts-root /path/to/runs --artifacts-root /another/runs
```

也可以直接在调试页选择 `.artifacts` 文件夹，在静态部署或 GitHub Pages 上查看中间结果。PDF 预览需要从本地服务运行中读取可用的原 PDF；文件夹模式可额外选择本地 PDF。

## 目录

```
pdfbookparser/
  mineru.py          # MinerU v2 数据归一化
  pdf.py             # PDF 页面图像渲染（可选 PyMuPDF）
  llm.py             # LLM/VLM/Embedding 网关与降级
  page_classifier.py # 页面类型识别与融合
  toc.py             # 目录抽取、融合、目录树
  matcher.py         # 标题强/弱匹配
  backfill.py        # 内容回填与结构化输出
  evaluation.py      # 离线金标草稿、指标计算与报告
  retrieval/         # 结构感知索引、后端、检索、MCP
  pipeline.py        # 端到端编排
  cli.py             # 命令行入口
  server.py          # 展示页与本地解析服务（/api/health、/api/sample、/api/parse、/vendor/*）
  static/            # 项目展示与演示页（HTML/CSS/JS，无前端框架）
    index.html
    styles.css
    app.js
    data/sample.json # 静态部署时使用的内置示例解析结果
    data/sample.pdf  # 静态部署时用于原文对照的内置示例 PDF
    vendor/pdfjs/    # 本地打包的 pdf.js（build、cmaps、standard_fonts）
.github/workflows/
  pages.yml          # 将 static/ 发布到 GitHub Pages
```
