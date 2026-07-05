from __future__ import annotations

import os
from pathlib import Path

import requests

BOOKS = [
    (11, "Alice's Adventures in Wonderland"),
    (84, "Frankenstein"),
    (2701, "Moby-Dick; or, The Whale"),
    (76, "Adventures of Huckleberry Finn"),
    (16328, "Beowulf"),
]


def download_gutenberg_book(book_id: int, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    url = f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt"
    output_path = output_dir / f"{book_id}.txt"

    if output_path.exists():
        return output_path

    response = requests.get(url, timeout=60)
    response.raise_for_status()
    output_path.write_text(response.text, encoding="utf-8")
    return output_path


def main() -> None:
    raw_dir = Path("data/raw_gutenberg")
    raw_dir.mkdir(parents=True, exist_ok=True)

    for book_id, title in BOOKS:
        path = download_gutenberg_book(book_id, raw_dir)
        print(f"Downloaded {title} -> {path}")


if __name__ == "__main__":
    main()
