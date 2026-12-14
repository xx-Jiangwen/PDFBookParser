"""运行配置。

所有参数均可通过 ``Config`` 直接传入、JSON 配置文件或 ``PDFBP_*`` 环境变量覆盖。
优先级：命令行/显式参数 > 环境变量 > JSON 配置 > 默认值。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, fields
from typing import Any, Dict, Optional, Union


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on", "是"}


def _as_int(value: Any) -> int:
    return int(str(value).strip())


def _as_float(value: Any) -> float:
    return float(str(value).strip())


def _as_stream(value: Any) -> Union[str, bool]:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"auto", "true", "false"}:
        return text
    if text in {"1", "yes", "y", "on"}:
        return True
    if text in {"0", "no", "n", "off"}:
        return False
    raise ValueError("stream 取值必须是 auto、true 或 false")


_ENV_MAP = {
    "PDFBP_INPUT": ("input_path", str),
    "PDFBP_OUTPUT": ("output_path", str),
    "PDFBP_PDF": ("pdf_path", str),
    "PDFBP_FORMAT": ("format", str),
    "PDFBP_OFFLINE": ("offline", _as_bool),
    "PDFBP_DOCUMENT_TITLE": ("document_title", str),
    "PDFBP_LLM_BASE_URL": ("llm_base_url", str),
    "PDFBP_LLM_API_KEY": ("llm_api_key", str),
    "PDFBP_MINERU_API_TOKEN": ("mineru_api_token", str),
    "PDFBP_MINERU_BACKEND": ("mineru_backend", str),
    "PDFBP_MINERU_LOCAL_URL": ("mineru_local_url", str),
    "PDFBP_MINERU_TIER": ("mineru_tier", str),
    "PDFBP_MINERU_PAGE_RANGE": ("mineru_page_range", str),
    "PDFBP_MINERU_TIMEOUT": ("mineru_timeout", _as_float),
    "PDFBP_LLM_MODEL": ("llm_model", str),
    "PDFBP_VLM_MODEL": ("vlm_model", str),
    "PDFBP_EMBEDDING_MODEL": ("embedding_model", str),
    "PDFBP_EMBEDDING_BATCH_SIZE": ("embedding_batch_size", _as_int),
    "PDFBP_LLM_TIMEOUT": ("llm_timeout", _as_float),
    "PDFBP_LLM_TEMPERATURE": ("llm_temperature", _as_float),
    "PDFBP_LLM_STREAM": ("llm_stream", _as_stream),
    "PDFBP_VLM_STREAM": ("vlm_stream", _as_stream),
    "PDFBP_IMAGES_DIR": ("images_dir", str),
    "PDFBP_ENABLE_LLM": ("enable_llm", _as_bool),
    "PDFBP_ENABLE_VLM": ("enable_vlm", _as_bool),
    "PDFBP_ENABLE_EMBEDDINGS": ("enable_embeddings", _as_bool),
    "PDFBP_TOC_DENSITY_THRESHOLD": ("toc_density_threshold", _as_float),
    "PDFBP_TOC_CONTINUITY_GAP": ("toc_continuity_gap", _as_int),
    "PDFBP_TOC_MIN_CONFIDENCE": ("toc_min_confidence", _as_float),
    "PDFBP_PAGE_HEURISTIC_THRESHOLD": ("page_heuristic_threshold", _as_float),
    "PDFBP_ALPHA": ("alpha", _as_float),
    "PDFBP_BETA": ("beta", _as_float),
    "PDFBP_STRONG_THRESHOLD": ("strong_threshold", _as_float),
    "PDFBP_WEAK_THRESHOLD": ("weak_threshold", _as_float),
    "PDFBP_MAX_LOOKAHEAD": ("max_lookahead", _as_int),
    "PDFBP_MATCHER_MODE": ("matcher_mode", str),
    "PDFBP_DP_WINDOW": ("dp_window", _as_int),
    "PDFBP_RENDER_DPI": ("render_dpi", _as_int),
    "PDFBP_MAX_PAGE_CHARS": ("max_page_chars", _as_int),
    "PDFBP_MAX_LLM_PAGES": ("max_llm_pages", _as_int),
    "PDFBP_TOC_SCAN_PAGES": ("toc_scan_pages", _as_int),
    "PDFBP_TOC_SCAN_TAIL": ("toc_scan_tail", _as_bool),
    "PDFBP_REFINE_LEVELS": ("refine_levels", _as_bool),
    "PDFBP_CATALOG_GAP_FILL": ("catalog_gap_fill", _as_bool),
    "PDFBP_GAP_FILL_RECURRING_MIN": ("gap_fill_recurring_min", _as_int),
    "PDFBP_EXPAND_TITLE_CANDIDATES": ("expand_title_candidates", _as_bool),
    "PDFBP_INCLUDE_NOISE": ("include_noise", _as_bool),
    "PDFBP_INCLUDE_BBOX": ("include_bbox", _as_bool),
    "PDFBP_ES_URL": ("es_url", str),
    "PDFBP_ES_API_KEY": ("es_api_key", str),
    "PDFBP_ES_USER": ("es_user", str),
    "PDFBP_ES_PASSWORD": ("es_password", str),
    "PDFBP_ES_INDEX_PREFIX": ("es_index_prefix", str),
    "PDFBP_ES_ANALYZER": ("es_analyzer", str),
    "PDFBP_ES_USE_PROXY": ("es_use_proxy", _as_stream),
    "PDFBP_ES_TIMEOUT": ("es_timeout", _as_float),
    "PDFBP_RETRIEVAL_BACKEND": ("retrieval_backend", str),
    "PDFBP_ROUTER_MAX_TOC_CHARS": ("router_max_toc_chars", _as_int),
    "PDFBP_ROUTER_MIN_CONFIDENCE": ("router_min_confidence", _as_float),
    "PDFBP_ROUTER_CACHE_DIR": ("router_cache_dir", str),
    "PDFBP_RERANK_MODEL": ("rerank_model", str),
    "PDFBP_RERANK_CANDIDATES": ("rerank_candidates", _as_int),
    "PDFBP_RERANK_CACHE_DIR": ("rerank_cache_dir", str),
    "PDFBP_TOC_PROMPT_MAX_CHARS": ("toc_prompt_max_chars", _as_int),
    "PDFBP_ADAPTIVE_SCORE_THRESHOLD": (
        "adaptive_score_threshold",
        _as_float,
    ),
    "PDFBP_RETRIEVAL_DEFAULT_MODE": ("retrieval_default_mode", str),
    "PDFBP_AGENT_OBSERVATION_CHARS": ("agent_observation_chars", _as_int),
    "PDFBP_AGENT_TOC_CHARS": ("agent_toc_chars", _as_int),
    "PDFBP_AGENT_FINISH_EVIDENCE_CHARS": (
        "agent_finish_evidence_chars",
        _as_int,
    ),
    "PDFBP_AGENT_MAX_STEPS": ("agent_max_steps", _as_int),
    "PDFBP_AGENT_MAX_TOKENS": ("agent_max_tokens", _as_int),
    "PDFBP_AGENT_PROTOCOL": ("agent_protocol", str),
}


@dataclass
class Config:
    """流水线配置。

    Attributes:
        input_path: MinerU v2 ``content_list`` JSON 路径。
        output_path: 结构化 JSON 输出路径。
        pdf_path: 原始 PDF 路径；为空时自动在输入目录查找 ``*_origin.pdf``。
        format: ``auto`` / ``v2``。
        offline: 为 True 时强制走规则与本地相似度降级路径，不发起任何网络请求。
        document_title: 输出根节点标题；为空时从首页标题或 PDF 文件名推断。
        include_noise: 是否把页眉、页脚、页码当作正文内容参与回填。
        include_bbox: 输出内容块时是否携带 bbox。
        max_page_chars: 送入 LLM 的单页文本上限。
        render_dpi: PDF 转图片的 DPI。
        images_dir: 可选，保存渲染出的页面图片，便于排查 VLM 输入。
        llm_base_url: OpenAI 兼容接口根地址，例如 ``https://api.openai.com/v1``。
        llm_api_key: 接口密钥；为空则自动降级。
        llm_model: 语言模型名，用于页面分类、目录抽取、目录融合。
        vlm_model: 视觉语言模型名，用于页面分类与目录图像抽取。
        mineru_api_token: 官方 MinerU 云端 Token；本地模式不需要。
        mineru_backend: MinerU 来源，``auto`` / ``local`` / ``cloud``。
        mineru_local_url: 自部署 MinerU API 根地址。
        mineru_tier: 自部署 MinerU 解析档位。
        mineru_page_range: 可选 1 基页码范围。
        mineru_timeout: MinerU 任务轮询超时。
        embedding_model: Embedding 模型名，用于语义相似度；为空时使用字符 n-gram 降级。
        embedding_batch_size: 单次 Embedding 请求的最大文本数，默认 25。
        llm_timeout: 单次模型调用超时（秒）。
        llm_temperature: 采样温度。
        llm_stream: LLM 流式策略，``auto`` / ``true`` / ``false``。
        vlm_stream: VLM 流式策略，``auto`` / ``true`` / ``false``。
        enable_llm: 是否允许调用语言模型。
        enable_vlm: 是否允许调用视觉语言模型。
        enable_embeddings: 是否允许调用 Embedding 模型。
        toc_density_threshold: 交集密度阈值。
        toc_continuity_gap: 连续页码允许的最大间隔（1 表示相邻页）。
        toc_min_confidence: 参与融合的目录页最低置信度。
        page_heuristic_threshold: 离线页面分类判定为目录页的分数阈值。
        alpha: 语义相似度权重。
        beta: 文本相似度权重。
        strong_threshold: 强匹配融合相似度阈值。
        weak_threshold: 弱匹配融合相似度阈值。
        max_lookahead: 强匹配单次最多前向检查的正文标题数，0 表示不限制。
        matcher_mode: 标题匹配模式，``greedy``（默认）或单调对齐 ``dp``。
        dp_window: DP 带状对齐半宽，0 表示不限制。
        refine_levels: 是否允许用正文标题 level 对不可信 fallback 条目做受限修正。
        catalog_gap_fill: 是否把未匹配正文标题补入原目录相邻节点之间，默认开启。
        gap_fill_recurring_min: 正文章节标题重复达到该次数时视为栏目，不再补目。
        expand_title_candidates: 是否把无 text_level 的短行标题（卷/章/附录等）纳入正文标题候选，默认开启。
        max_llm_pages: 页面分类最多调用 LLM 的页数，0 表示全部。
        es_url: Elasticsearch HTTP 地址。
        es_api_key: 可选 Elasticsearch API Key。
        es_user / es_password: 可选 Basic Auth。
        es_index_prefix: 本项目 ES 索引前缀，所有写操作必须匹配。
        es_analyzer: ``auto`` / ``ik`` / ``cjk``。
        es_use_proxy: auto/true/false；auto 对回环与私有网段绕过代理。
        es_timeout: Elasticsearch 请求超时。
        retrieval_backend: 默认检索后端 ``es`` 或 ``sqlite``。
        router_max_toc_chars: 单次目录路由的字符上限。
        router_min_confidence: 路由器可接受的最低置信度。
        router_cache_dir: 路由模型回复缓存目录。
        rerank_model: DashScope 文本重排模型名。
        rerank_candidates: ``hybrid_rerank`` 送入重排的 hybrid 候选数。
        rerank_cache_dir: 重排成功响应的缓存目录。
        toc_prompt_max_chars: S1-toc 单次目录提示的最大字符数。
        adaptive_score_threshold: S4 根据 top-1 RRF 分数升级的最低阈值。
        retrieval_default_mode: 未显式指定 mode 时各入口使用的检索模式。
        agent_observation_chars: Agent 单条观察最大字符数。
        agent_toc_chars: Agent 单次目录观察的最大字符数。
        agent_finish_evidence_chars: 强制结束时送给模型的证据字符上限。
        agent_max_steps: Agent 最大 ReAct 步数。
        agent_max_tokens: Agent 累计输入 token 预算。
        agent_protocol: Agent 协议 ``auto`` / ``tools`` / ``json``。
    """

    input_path: str = ""
    output_path: str = "output/structured.json"
    pdf_path: Optional[str] = None
    format: str = "auto"
    offline: bool = False
    document_title: Optional[str] = None

    include_noise: bool = False
    include_bbox: bool = False
    max_page_chars: int = 4000
    render_dpi: int = 120
    images_dir: Optional[str] = None

    llm_base_url: str = ""
    llm_api_key: str = ""
    mineru_api_token: str = ""
    mineru_backend: str = "auto"
    mineru_local_url: str = ""
    mineru_tier: str = "standard"
    mineru_page_range: str = ""
    mineru_timeout: float = 1800.0
    llm_model: str = ""
    vlm_model: str = ""
    embedding_model: str = ""
    embedding_batch_size: int = 25
    llm_timeout: float = 90.0
    llm_temperature: float = 0.0
    llm_stream: Union[str, bool] = "auto"
    vlm_stream: Union[str, bool] = "auto"
    enable_llm: bool = True
    enable_vlm: bool = True
    enable_embeddings: bool = True

    toc_density_threshold: float = 0.6
    toc_continuity_gap: int = 1
    toc_min_confidence: float = 0.0
    page_heuristic_threshold: float = 0.5

    alpha: float = 0.6
    beta: float = 0.4
    strong_threshold: float = 0.68
    weak_threshold: float = 0.45
    max_lookahead: int = 20
    matcher_mode: str = "greedy"
    dp_window: int = 0

    refine_levels: bool = True
    catalog_gap_fill: bool = True
    gap_fill_recurring_min: int = 3
    expand_title_candidates: bool = True
    max_llm_pages: int = 0
    toc_scan_pages: int = 0
    toc_scan_tail: bool = True
    llm_page_batch_size: int = 5
    vlm_page_batch_size: int = 6
    toc_candidate_threshold: float = 0.25
    max_concurrency: int = 4
    llm_max_retries: int = 2
    toc_chunk_pages: int = 3
    artifacts_dir: Optional[str] = None
    es_url: str = "http://127.0.0.1:9200"
    es_api_key: str = ""
    es_user: str = ""
    es_password: str = ""
    es_index_prefix: str = "pdfbp"
    es_analyzer: str = "auto"
    es_use_proxy: Union[str, bool] = "auto"
    es_timeout: float = 30.0
    retrieval_backend: str = "es"
    router_max_toc_chars: int = 6000
    router_min_confidence: float = 0.35
    router_cache_dir: str = "output/cache/retrieval"
    rerank_model: str = "qwen3-rerank"
    rerank_candidates: int = 20
    rerank_cache_dir: str = "output/cache/rerank"
    toc_prompt_max_chars: int = 6000
    adaptive_score_threshold: float = 0.0
    retrieval_default_mode: str = "hybrid_rerank"
    agent_observation_chars: int = 2500
    agent_toc_chars: int = 6000
    agent_finish_evidence_chars: int = 6000
    agent_max_steps: int = 6
    agent_max_tokens: int = 24000
    agent_protocol: str = "auto"

    # ------------------------------------------------------------------ 能力判断
    @property
    def llm_ready(self) -> bool:
        return bool(
            not self.offline
            and self.enable_llm
            and self.llm_base_url
            and self.llm_api_key
            and self.llm_model
        )

    @property
    def vlm_ready(self) -> bool:
        return bool(self.llm_ready and self.enable_vlm and self.vlm_model)

    @property
    def embedding_ready(self) -> bool:
        return bool(
            not self.offline
            and self.enable_embeddings
            and self.llm_base_url
            and self.llm_api_key
            and self.embedding_model
        )

    # ------------------------------------------------------------------ 加载
    @classmethod
    def load(
        cls,
        config_path: Optional[str] = None,
        overrides: Optional[Dict[str, Any]] = None,
    ) -> "Config":
        data: Dict[str, Any] = {}
        if config_path:
            with open(config_path, "r", encoding="utf-8") as fh:
                loaded = json.load(fh)
            if not isinstance(loaded, dict):
                raise ValueError("配置文件顶层必须是 JSON 对象")
            data.update(loaded)

        known = {item.name for item in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError("未知配置项: %s" % ", ".join(unknown))

        cfg = cls(**data)
        cfg.apply_env()
        if overrides:
            for key, value in overrides.items():
                if value is not None and key in known:
                    setattr(cfg, key, value)
        cfg.normalize()
        return cfg

    def apply_env(self) -> None:
        for env_name, (attr, caster) in _ENV_MAP.items():
            if env_name not in os.environ:
                continue
            raw = os.environ[env_name]
            if raw == "":
                continue
            try:
                setattr(self, attr, caster(raw))
            except (TypeError, ValueError) as exc:
                raise ValueError("环境变量 %s 取值非法: %r" % (env_name, raw)) from exc

    def normalize(self) -> None:
        self.format = (self.format or "auto").lower()
        if self.format not in {"auto", "v2"}:
            raise ValueError("本项目仅支持 MinerU v2：format 必须是 auto 或 v2")
        if self.alpha < 0 or self.beta < 0 or self.alpha + self.beta <= 0:
            raise ValueError("alpha/beta 必须为非负且不能同时为 0")
        total = self.alpha + self.beta
        self.alpha = self.alpha / total
        self.beta = self.beta / total
        if self.toc_continuity_gap < 0:
            self.toc_continuity_gap = 0
        self.matcher_mode = (self.matcher_mode or "greedy").strip().lower()
        if self.matcher_mode not in {"greedy", "dp"}:
            raise ValueError("matcher_mode 必须是 greedy 或 dp")
        self.dp_window = max(0, int(self.dp_window))
        self.gap_fill_recurring_min = max(1, int(self.gap_fill_recurring_min))
        self.mineru_backend = (
            self.mineru_backend or "auto"
        ).strip().lower()
        if self.mineru_backend not in {"auto", "local", "cloud"}:
            raise ValueError("mineru_backend 必须是 auto、local 或 cloud")
        self.mineru_local_url = (self.mineru_local_url or "").rstrip("/")
        self.mineru_tier = (self.mineru_tier or "standard").strip().lower()
        if self.mineru_tier not in {"flash", "basic", "standard", "advanced"}:
            raise ValueError("mineru_tier 必须是 flash、basic、standard 或 advanced")
        self.mineru_page_range = (self.mineru_page_range or "").strip()
        self.mineru_timeout = max(1.0, float(self.mineru_timeout))
        self.es_url = (self.es_url or "http://127.0.0.1:9200").rstrip("/")
        self.es_index_prefix = (
            self.es_index_prefix or "pdfbp"
        ).strip().lower()
        if not self.es_index_prefix.replace("_", "").replace("-", "").isalnum():
            raise ValueError("es_index_prefix 只能包含字母、数字、下划线和连字符")
        self.es_analyzer = (self.es_analyzer or "auto").strip().lower()
        if self.es_analyzer not in {"auto", "ik", "cjk"}:
            raise ValueError("es_analyzer 必须是 auto、ik 或 cjk")
        self.es_use_proxy = _as_stream(self.es_use_proxy)
        if isinstance(self.es_use_proxy, str):
            self.es_use_proxy = self.es_use_proxy.lower()
        self.es_timeout = max(1.0, float(self.es_timeout))
        self.retrieval_backend = (
            self.retrieval_backend or "es"
        ).strip().lower()
        if self.retrieval_backend not in {"es", "sqlite"}:
            raise ValueError("retrieval_backend 必须是 es 或 sqlite")
        self.router_max_toc_chars = max(500, int(self.router_max_toc_chars))
        self.router_min_confidence = max(
            0.0,
            min(1.0, float(self.router_min_confidence)),
        )
        self.rerank_model = (self.rerank_model or "").strip()
        self.rerank_candidates = max(1, int(self.rerank_candidates))
        self.toc_prompt_max_chars = max(
            500,
            int(self.toc_prompt_max_chars),
        )
        self.adaptive_score_threshold = max(
            0.0,
            float(self.adaptive_score_threshold),
        )
        self.retrieval_default_mode = (
            self.retrieval_default_mode or "hybrid_rerank"
        ).strip().lower()
        if self.retrieval_default_mode not in {
            "bm25",
            "vector",
            "hybrid",
            "hybrid_hier",
            "hybrid_rerank",
            "route_hybrid",
            "route_only",
        }:
            raise ValueError(
                "retrieval_default_mode 必须是受支持的检索模式"
            )
        self.agent_observation_chars = max(
            200,
            int(self.agent_observation_chars),
        )
        self.agent_toc_chars = max(
            1000,
            int(self.agent_toc_chars),
        )
        self.agent_finish_evidence_chars = max(
            1000,
            int(self.agent_finish_evidence_chars),
        )
        self.agent_max_steps = max(1, int(self.agent_max_steps))
        self.agent_max_tokens = max(1000, int(self.agent_max_tokens))
        self.agent_protocol = (self.agent_protocol or "auto").strip().lower()
        if self.agent_protocol not in {"auto", "tools", "json"}:
            raise ValueError("agent_protocol 必须是 auto、tools 或 json")
        if self.render_dpi <= 0:
            self.render_dpi = 120
        if self.max_page_chars <= 0:
            self.max_page_chars = 4000
        if self.embedding_batch_size <= 0:
            self.embedding_batch_size = 25
        for name in ("llm_page_batch_size", "vlm_page_batch_size", "max_concurrency", "toc_chunk_pages"):
            if getattr(self, name) <= 0:
                setattr(self, name, 1)
        self.llm_max_retries = max(0, int(self.llm_max_retries))
        self.llm_stream = _as_stream(self.llm_stream)
        self.vlm_stream = _as_stream(self.vlm_stream)
        if isinstance(self.llm_stream, str):
            self.llm_stream = self.llm_stream.lower()
        if isinstance(self.vlm_stream, str):
            self.vlm_stream = self.vlm_stream.lower()
        self.toc_scan_pages = max(0, int(self.toc_scan_pages))
