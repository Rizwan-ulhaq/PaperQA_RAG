"""Document loading for text, Markdown and PDF sources.

When LangChain is installed, directory loading is delegated to its
``DirectoryLoader``. Without it, a plain pathlib-based loader handles the
same formats. PDF support uses ``pypdf``; if it is missing, loading a PDF
raises a clear error naming the package to install.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED_SUFFIXES = {".txt", ".md", ".pdf"}


@dataclass
class Document:
    """A loaded document or a single page of one."""

    source: str  # file name the text came from
    title: str  # human-readable title (first heading or file stem)
    page: int  # 1-based page number; 1 for formats without pages
    text: str
    metadata: dict = field(default_factory=dict)


def _title_for(path: Path, text: str) -> str:
    for line in text.splitlines():
        stripped = line.strip().lstrip("#").strip()
        if stripped:
            return stripped
    return path.stem.replace("_", " ").replace("-", " ").title()


def _load_text_file(path: Path) -> list[Document]:
    text = path.read_text(encoding="utf-8", errors="replace")
    return [
        Document(
            source=path.name,
            title=_title_for(path, text),
            page=1,
            text=text,
            metadata={"path": str(path), "format": path.suffix.lstrip(".")},
        )
    ]


def _load_pdf(path: Path) -> list[Document]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError(
            f"Cannot load {path.name}: PDF support requires the 'pypdf' "
            "package. Install it with: pip install pypdf"
        ) from exc

    reader = PdfReader(str(path))
    documents = []
    for number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if not text.strip():
            continue
        documents.append(
            Document(
                source=path.name,
                title=_title_for(path, text) if number == 1 else path.stem,
                page=number,
                text=text,
                metadata={"path": str(path), "format": "pdf"},
            )
        )
    return documents


def load_file(path: str | Path) -> list[Document]:
    """Load one file into a list of Documents (one per PDF page)."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        return _load_pdf(path)
    if path.suffix.lower() in {".txt", ".md"}:
        return _load_text_file(path)
    raise ValueError(f"Unsupported file type: {path.suffix} ({path})")


def _load_directory_plain(directory: Path) -> list[Document]:
    documents: list[Document] = []
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            documents.extend(load_file(path))
    return documents


def _load_directory_langchain(directory: Path) -> list[Document]:
    from langchain_community.document_loaders import DirectoryLoader

    loader = DirectoryLoader(
        str(directory), glob="**/*.*", silent_errors=True
    )
    documents: list[Document] = []
    for loaded in loader.load():
        source = Path(loaded.metadata.get("source", "unknown"))
        if source.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        text = loaded.page_content
        documents.append(
            Document(
                source=source.name,
                title=_title_for(source, text),
                page=int(loaded.metadata.get("page", 0)) + 1,
                text=text,
                metadata={"path": str(source), "via": "langchain"},
            )
        )
    return documents


def load_documents(paths: list[str | Path]) -> list[Document]:
    """Load documents from files and/or directories.

    Directories are scanned recursively for .txt, .md and .pdf files.
    LangChain's DirectoryLoader is used for directories when LangChain is
    installed; otherwise the built-in loader runs.
    """
    documents: list[Document] = []
    use_langchain = _langchain_available()
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            if use_langchain:
                documents.extend(_load_directory_langchain(path))
            else:
                documents.extend(_load_directory_plain(path))
        elif path.is_file():
            documents.extend(load_file(path))
        else:
            raise FileNotFoundError(f"No such file or directory: {path}")
    return documents


def _langchain_available() -> bool:
    try:
        import langchain_community  # noqa: F401

        return True
    except ImportError:
        return False
