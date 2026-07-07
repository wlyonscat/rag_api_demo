"""Document loaders for PDF and plain-text files."""

from pathlib import Path

from pypdf import PdfReader


SUPPORTED_EXTENSIONS = {".pdf", ".txt"}


def load_document(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {suffix}. Use PDF or .txt.")

    if suffix == ".txt":
        return path.read_text(encoding="utf-8", errors="replace")

    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages).strip()


def iter_documents(folder: Path) -> list[Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"Documents folder not found: {folder}")

    files = sorted(
        p
        for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not files:
        raise FileNotFoundError(f"No PDF or .txt files found in {folder}")
    return files
