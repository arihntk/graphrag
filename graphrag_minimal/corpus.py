from dataclasses import dataclass
import json
from pathlib import Path

DEFAULT_CORPUS = Path("data/corpus.json")
CHUNK_CHARS = 900
CHUNK_OVERLAP = 150


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str


@dataclass(frozen=True)
class Chunk:
    id: int
    document_id: str
    title: str
    text: str


def load_corpus(path: str | Path = DEFAULT_CORPUS) -> list[Document]:
    raw = json.loads(Path(path).read_text())
    documents = []
    for item in raw:
        documents.append(Document(id=str(item["id"]), title=item["title"], text=item["text"]))
    return documents


def chunk_corpus(documents: list[Document], size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> list[Chunk]:
    chunks: list[Chunk] = []
    for document in documents:
        text = f"{document.title}. {document.text}"
        start = 0
        while start < len(text):
            piece = text[start:start + size].strip()
            if piece:
                chunks.append(Chunk(id=len(chunks), document_id=document.id, title=document.title, text=piece))
            if start + size >= len(text):
                break
            start += max(1, size - overlap)
    return chunks
