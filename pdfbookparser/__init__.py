"""PDFBookParser: 将 PDF/MinerU 解析结果还原为以 PDF 为根的嵌套结构化目录。

对外入口::

    from pdfbookparser import parse_pdf_book, Config

    result = parse_pdf_book(Config(input_path="...content_list_v2.json"))
"""

from .config import Config
from .pipeline import PDFBookParser, parse_pdf_book
from .version import __version__

__all__ = ["Config", "PDFBookParser", "parse_pdf_book", "__version__"]
