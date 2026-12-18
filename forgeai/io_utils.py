import csv
import json
import subprocess
from pathlib import Path
from typing import Iterable, List, Optional

from .models import SourceDocument


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")


def load_documents(folder: Path) -> List[SourceDocument]:
    supported = {".txt", ".md", ".csv", ".json", ".pdf", ".docx"}
    documents = []
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in supported:
            continue
        if "synthesis_prompt" in path.name.lower():
            continue
        if path.suffix.lower() == ".csv":
            text = csv_to_text(path)
        elif path.suffix.lower() == ".json":
            text = path.read_text(encoding="utf-8")
        elif path.suffix.lower() == ".pdf":
            text = extract_pdf(path)
        elif path.suffix.lower() == ".docx":
            text = extract_docx(path)
        else:
            text = path.read_text(encoding="utf-8")
        if text.strip():
            documents.append(SourceDocument(path=str(path), text=text))
    return documents


def csv_to_text(path: Path) -> str:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    if not rows:
        return ""
    header = rows[0]
    lines = [f"CSV source: {path.name}", ", ".join(header)]
    for row in rows[1:]:
        lines.append(", ".join(f"{name}: {value}" for name, value in zip(header, row)))
    return "\n".join(lines)


def extract_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        text = "\n\n".join(pages)
        if text.strip():
            return text
    except Exception:
        pass

    for executable in ("pdftotext",):
        try:
            result = subprocess.run(
                [executable, "-layout", str(path), "-"],
                capture_output=True,
                text=True,
                timeout=60,
                check=True,
            )
            if result.stdout.strip():
                return result.stdout
        except (FileNotFoundError, subprocess.SubprocessError):
            continue
    return ""


def extract_docx(path: Path) -> str:
    try:
        from docx import Document
        document = Document(str(path))
        paragraphs = [paragraph.text.strip() for paragraph in document.paragraphs if paragraph.text.strip()]
        for table in document.tables:
            for row in table.rows:
                paragraphs.append(" | ".join(cell.text.strip() for cell in row.cells))
        return "\n".join(paragraphs)
    except Exception:
        return ""

