import os
from pathlib import Path
from typing import List, Dict, Any
from langchain.text_splitter import RecursiveCharacterTextSplitter
from .chroma_store import upsert_chunks

SUPPORTED_EXTS = {".txt", ".md"}

def load_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")

def discover_files(paths: List[str]) -> List[Path]:
    found: List[Path] = []
    for p in paths:
        fp = Path(p)
        if fp.is_dir():
            for ext in SUPPORTED_EXTS:
                found.extend(fp.rglob(f"*{ext}"))
        elif fp.is_file() and fp.suffix.lower() in SUPPORTED_EXTS:
            found.append(fp)
    # Deduplicate and sort for determinism
    uniq = sorted(set(found))
    return uniq

def chunk_docs(files: List[Path]) -> List[Dict[str, Any]]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: List[Dict[str, Any]] = []
    for f in files:
        text = load_text_file(f)
        if not text.strip():
            continue
        for i, piece in enumerate(splitter.split_text(text)):
            chunks.append({
                "id": f"{f.name}-{i}",
                "text": piece,
                "source": str(f),
                "source_file": f.name,
                "chunk_index": i,
            })
    return chunks

def ingest(paths: List[str], collection: str = "docs") -> int:
    files = discover_files(paths)
    if not files:
        return 0
    chunks = chunk_docs(files)
    count = upsert_chunks(collection, chunks)
    return count
