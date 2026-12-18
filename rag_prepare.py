
from pathlib import Path
from pypdf import PdfReader


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DOCUMENTS_DIR = BASE_DIR / "documents"

CHUNK_SIZE = 450
CHUNK_OVERLAP = 60

# Tried in order: paragraph break, line break, sentence end, word boundary.
# A chunk this size (roughly one paragraph or a couple of sentences) keeps
# embeddings focused on a single fact instead of several unrelated ones
# blurred together - a document search test with several distinct entities
# (sensors, each with their own stats) showed the old 800-char/raw-index
# splitter merging two or three of them into one chunk, which made the
# embedding too generic to tell them apart at retrieval time.
SEPARATORS = ["\n\n", "\n", ". ", " "]


# ==========================================
# 2. LIRE UN SEUL DOCUMENT
# ==========================================

def load_document(file_path: Path) -> list[dict]:

    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Fichier introuvable : {file_path}"
        )

    documents = []
    extension = file_path.suffix.lower()

    # ---------- PDF ----------

    if extension == ".pdf":

        print(f"\nLecture PDF : {file_path.name}")

        reader = PdfReader(str(file_path))

        for page_number, page in enumerate(
            reader.pages,
            start=1
        ):

            text = page.extract_text() or ""

            if text.strip():

                documents.append({
                    "source": file_path.name,
                    "page": page_number,
                    "text": text
                })

    # ---------- TXT ----------

    elif extension == ".txt":

        print(f"\nLecture TXT : {file_path.name}")

        text = file_path.read_text(
            encoding="utf-8-sig"
        )

        if text.strip():

            documents.append({
                "source": file_path.name,
                "page": 0,
                "text": text
            })

    else:

        raise ValueError(
            "Format non pris en charge. "
            "Formats acceptés : PDF et TXT."
        )

    return documents


# ==========================================
# 3. LIRE TOUS LES DOCUMENTS
# ==========================================

def load_documents() -> list[dict]:

    documents = []

    if not DOCUMENTS_DIR.exists():

        print("Le dossier documents/ est introuvable.")
        return documents

    for file_path in sorted(DOCUMENTS_DIR.iterdir()):

        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in [
            ".pdf",
            ".txt"
        ]:
            continue

        documents.extend(
            load_document(file_path)
        )

    return documents


# ==========================================
# 4. DÉCOUPER EN CHUNKS
# ==========================================

def _hard_split(text: str) -> list[str]:
    # Last resort when a piece of text has no paragraph, line or sentence
    # break to split on (e.g. one giant run-on line) - same fixed-window
    # approach as before, kept only as a fallback.
    pieces = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        pieces.append(text[start:end])
        if end >= len(text):
            break
        start = end - CHUNK_OVERLAP
    return pieces


def _recursive_split(text: str, separators: list[str]) -> list[str]:
    if len(text) <= CHUNK_SIZE:
        return [text]

    if not separators:
        return _hard_split(text)

    separator, *remaining = separators
    if separator not in text:
        return _recursive_split(text, remaining)

    parts = text.split(separator)
    pieces = []
    current: list[str] = []
    current_len = 0

    for part in parts:
        added_len = len(part) + (len(separator) if current else 0)

        if current and current_len + added_len > CHUNK_SIZE:
            pieces.append(separator.join(current))
            current, current_len = [], 0

        if len(part) > CHUNK_SIZE:
            if current:
                pieces.append(separator.join(current))
                current, current_len = [], 0
            pieces.extend(_recursive_split(part, remaining))
        else:
            current.append(part)
            current_len += added_len

    if current:
        pieces.append(separator.join(current))

    return pieces


def split_into_chunks(
    documents: list[dict]
) -> list[dict]:

    chunks = []

    for document in documents:

        pieces = _recursive_split(document["text"], SEPARATORS)

        chunk_number = 0
        for piece in pieces:

            content = piece.strip()
            if not content:
                continue

            chunks.append({
                "source": document["source"],
                "page": document["page"],
                "chunk_number": chunk_number,
                "content": content
            })

            chunk_number += 1

    return chunks


# ==========================================
# 5. TEST EN TERMINAL
# ==========================================

if __name__ == "__main__":

    documents = load_documents()
    chunks = split_into_chunks(documents)

    print("\n=== RÉSULTATS ===")

    print(
        "Unités de texte chargées :",
        len(documents)
    )

    print("Chunks créés :", len(chunks))

    if chunks:

        first_chunk = chunks[0]

        print("\n=== EXEMPLE DE CHUNK ===")
        print("Source :", first_chunk["source"])
        print("Page :", first_chunk["page"])
        print(
            "Numéro de chunk :",
            first_chunk["chunk_number"]
        )
        print("Contenu :")
        print(first_chunk["content"][:500])

    else:

        print("Aucun texte extrait.")
