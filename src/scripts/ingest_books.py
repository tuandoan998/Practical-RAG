from pathlib import Path
import json
from dotenv import load_dotenv

load_dotenv()

from ingestion import DoclingIngestor

RAW_DIR = Path("../data/tech_books")
OUTPUT_FILE = Path("../data/processed/chunks.json")


def main():
    all_chunks = []

    ingestor = DoclingIngestor()

    for pdf_path in RAW_DIR.glob("*.pdf"):
        chunks = ingestor.ingest(str(pdf_path))
        all_chunks.extend(chunks)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    print(f"Ingested {len(all_chunks)} chunks")


if __name__ == "__main__":
    main()
