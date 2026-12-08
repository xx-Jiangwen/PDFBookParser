"""Best-effort intermediate artifact output for human review."""
import json
import logging
import os

_LOG = logging.getLogger("pdfbookparser.artifacts")

class ArtifactWriter:
    def __init__(self, directory):
        self.directory = directory
        os.makedirs(directory, exist_ok=True)

    def write_json(self, name, data):
        try:
            with open(os.path.join(self.directory, name), "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception:
            _LOG.exception("artifact write failed: %s", name)

    def write_text(self, name, text):
        try:
            with open(os.path.join(self.directory, name), "w", encoding="utf-8") as f:
                f.write(text)
        except Exception:
            _LOG.exception("artifact write failed: %s", name)
