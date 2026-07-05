from __future__ import annotations

import re
from pathlib import Path

RAW_DIR = Path("data/raw_gutenberg")
PROCESSED_DIR = Path("data/processed")
OUTPUT_FILE = PROCESSED_DIR / "gutenberg_cleaned.txt"


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    for marker in [
        r"(?im)^\*\*\* start of this project gutenberg ebook.*$",
        r"(?im)^start of this project gutenberg ebook.*$",
        r"(?im)^\*\*\*start of the project gutenberg ebook.*$",
    ]:
        match = re.search(marker, text)
        if match:
            text = text[match.end() :]
            break

    for marker in [
        r"(?im)^\*\*\* end of this project gutenberg ebook.*$",
        r"(?im)^end of this project gutenberg ebook.*$",
        r"(?im)^\*\*\*end of the project gutenberg ebook.*$",
    ]:
        match = re.search(marker, text)
        if match:
            text = text[: match.start()]
            break

    text = re.sub(r"(?im)^produced by .*?$", "", text)
    text = re.sub(r"(?im)^transcribers note:.*?$", "", text)
    text = re.sub(r"(?im)^this ebook is for the use of.*?$", "", text)
    text = re.sub(r"(?im)^copyright laws of the country.*?$", "", text)
    text = re.sub(r"(?im)^\s*\*+\s*$", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    parts: list[str] = []

    for raw_path in sorted(RAW_DIR.glob("*.txt")):
        text = raw_path.read_text(encoding="utf-8", errors="ignore")
        cleaned = clean_text(text)
        if cleaned:
            parts.append(cleaned)
            print(f"Processed {raw_path.name}")

    combined = "\n\n".join(parts)
    OUTPUT_FILE.write_text(combined, encoding="utf-8")
    print(f"Wrote cleaned corpus to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
