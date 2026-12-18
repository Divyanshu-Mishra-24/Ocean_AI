from pathlib import Path
from typing import Dict, Iterable, List

from .factory import deterministic_answer
from .io_utils import read_json
from .models import AgentDefinition
from .retrieval import chunk_document
from .models import SourceDocument


class AgentRunner:
    def __init__(self, definition_path: Path, documents_folder: Path):
        raw = read_json(definition_path)
        self.agent = AgentDefinition(
            name=raw["name"],
            system_prompt=raw["system_prompt"],
            retrieval=raw["retrieval"],
            tools=raw["tools"],
            output_contract=raw["output_contract"],
            groundability=raw.get("groundability", {}),
        )
        self.chunks = []
        for path in sorted(documents_folder.iterdir()):
            if path.is_file() and path.suffix.lower() in {".txt", ".md", ".csv", ".json", ".pdf", ".docx"}:
                if "synthesis_prompt" in path.name.lower():
                    continue
                if path.suffix.lower() == ".csv":
                    from .io_utils import csv_to_text
                    text = csv_to_text(path)
                elif path.suffix.lower() == ".pdf":
                    from .io_utils import extract_pdf
                    text = extract_pdf(path)
                elif path.suffix.lower() == ".docx":
                    from .io_utils import extract_docx
                    text = extract_docx(path)
                else:
                    text = path.read_text(encoding="utf-8")
                self.chunks.extend(chunk_document(SourceDocument(str(path), text),
                                                  self.agent.retrieval["chunk_size"],
                                                  self.agent.retrieval["overlap"]))

    def chat(self, question: str) -> str:
        return deterministic_answer(self.agent, self.chunks, question)
