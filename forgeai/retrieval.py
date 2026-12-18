import re
from typing import Iterable, List, Tuple

from .models import SourceDocument


_WORD = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> set:
    return set(_WORD.findall(text.lower()))


def chunk_document(document: SourceDocument, chunk_size: int = 900, overlap: int = 150) -> List[dict]:
    text = re.sub(r"\n{3,}", "\n\n", document.text)
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunks.append({
            "source": document.path,
            "text": text[start:end].strip(),
        })
        if end == len(text):
            break
        start = end - overlap
    return chunks


def retrieve(chunks: List[dict], query: str, top_k: int = 4) -> List[dict]:
    query_terms = tokenize(query)
    scored = []
    stop_terms = {"how", "what", "which", "does", "do", "is", "are", "the", "a", "an", "and", "or", "for", "of", "to", "in", "on"}
    important = query_terms - stop_terms
    for index, chunk in enumerate(chunks):
        terms = tokenize(chunk["text"])
        overlap = len(important & terms)
        coverage = overlap / max(1, len(important))
        phrase_bonus = 0.25 if important and important.issubset(terms) else 0.0
        scored.append((coverage + 0.08 * overlap + phrase_bonus, index, chunk))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [chunk for _, _, chunk in scored[:top_k] if chunk]
