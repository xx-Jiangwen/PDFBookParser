"""原始 PDF 页面图像渲染（VLM 输入）。

PyMuPDF 为可选依赖；不可用时 VLM 自动降级，不影响离线流水线。
"""

from __future__ import annotations

import glob
import os
from typing import Dict, List, Optional

try:  # pragma: no cover - 取决于运行环境
    import fitz  # type: ignore
except Exception:  # pragma: no cover
    fitz = None  # type: ignore


def guess_pdf_path(input_path: str, explicit: Optional[str] = None) -> Optional[str]:
    """确定原始 PDF 路径。

    显式路径优先；否则在输入目录寻找 ``*_origin.pdf``，最后退化为任意 PDF。
    """
    if explicit:
        return explicit if os.path.exists(explicit) else None
    input_dir = os.path.dirname(os.path.abspath(input_path))
    patterns = ["*_origin.pdf", "*origin*.pdf", "*.pdf"]
    for pattern in patterns:
        matches = sorted(glob.glob(os.path.join(input_dir, pattern)))
        if matches:
            return matches[0]
    return None


class PageImageRenderer:
    """按需把 PDF 页面渲染为 PNG 字节。"""

    def __init__(self, pdf_path: Optional[str], dpi: int = 120):
        self.pdf_path = pdf_path
        self.dpi = dpi
        self._doc = None
        self.error: Optional[str] = None
        if not pdf_path:
            self.error = "未提供原始 PDF，VLM 图像输入不可用"
        elif fitz is None:
            self.error = "未安装 PyMuPDF，VLM 图像输入不可用"
        elif not os.path.exists(pdf_path):
            self.error = "PDF 文件不存在: %s" % pdf_path

    @property
    def available(self) -> bool:
        return self.error is None

    @property
    def page_count(self) -> int:
        if not self.available:
            return 0
        try:
            self._ensure_doc()
            return int(self._doc.page_count)  # type: ignore[union-attr]
        except Exception:
            return 0

    def _ensure_doc(self) -> None:
        if self._doc is None and self.available:
            assert fitz is not None and self.pdf_path is not None
            self._doc = fitz.open(self.pdf_path)
            try:
                if self._doc.needs_pass:
                    self._doc.authenticate("")
            except Exception:
                pass

    def render(self, page_idx: int) -> Optional[bytes]:
        if not self.available:
            return None
        try:
            self._ensure_doc()
            assert self._doc is not None
            if page_idx < 0 or page_idx >= self._doc.page_count:
                return None
            page = self._doc.load_page(page_idx)
            scale = self.dpi / 72.0
            matrix = fitz.Matrix(scale, scale)  # type: ignore[attr-defined]
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            return pix.tobytes("png")
        except Exception as exc:  # pragma: no cover - 运行环境相关
            self.error = "PDF 渲染失败: %s" % exc
            return None

    def save_pages(self, page_indices: List[int], directory: str) -> Dict[int, str]:
        """把指定页保存为 PNG，返回 page_idx -> 路径。"""
        if not directory:
            return {}
        os.makedirs(directory, exist_ok=True)
        saved: Dict[int, str] = {}
        for page_idx in page_indices:
            data = self.render(page_idx)
            if not data:
                continue
            path = os.path.join(directory, "page_%04d.png" % page_idx)
            with open(path, "wb") as fh:
                fh.write(data)
            saved[page_idx] = path
        return saved

    def close(self) -> None:
        if self._doc is not None:
            try:
                self._doc.close()
            except Exception:
                pass
            self._doc = None

    def __enter__(self) -> "PageImageRenderer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
