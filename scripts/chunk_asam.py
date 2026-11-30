"""Step 1: clean the ASAM HTML guide and split it into overlapping token windows."""

import argparse
import json
import re
import sys
from pathlib import Path

import tiktoken
from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm.corpus import DATA_SOURCES, SOURCE_HTML, get_chunk_path  # noqa: E402

# (window, overlap) in tokens.
CHUNK_WINDOWS = {
    "small": (250, 40),
    "standard": (400, 60),
    "large": (600, 80),
}


def clean_html_to_text(contents):
    """Keep headings, paragraphs and list items; headings become Markdown."""
    doc = BeautifulSoup(contents, "html.parser")
    lines = []
    for tag in doc.find_all(["h1", "h2", "h3", "h4", "p", "li"]):
        text = tag.get_text(strip=True)
        if not text:
            continue
        if tag.name.startswith("h"):
            text = f"\n{'#' * int(tag.name[1])} {text}\n"
        lines.append(text)
    return "\n".join(lines)


def chunk_sections(text, size):
    """Chunk each heading section separately so windows never span two sections."""
    encoder = tiktoken.get_encoding("cl100k_base")
    window, overlap = CHUNK_WINDOWS[size]

    for section_index, section in enumerate(re.split(r"(?=\n#{1,4} )", text)):
        section_id = f"sec_{section_index:04d}"
        tokens = encoder.encode(section.strip())
        for chunk_index, start in enumerate(range(0, len(tokens), window - overlap)):
            end = start + window
            yield {
                "id": f"{section_id}_chunk_{chunk_index:05d}",
                "section": section_id,
                "start_token": start,
                "end_token": end,
                "text": encoder.decode(tokens[start:end]).strip(),
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=DATA_SOURCES, default="standard")
    parser.add_argument("--input", type=Path, default=SOURCE_HTML, help="ASAM User Guide as HTML")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(f"{args.input} not found. Download the ASAM OpenSCENARIO User Guide as HTML (see README).")

    output = args.output or get_chunk_path(args.size)
    text = clean_html_to_text(args.input.read_text(encoding="utf-8", errors="ignore"))
    chunks = list(chunk_sections(text, args.size))
    if not chunks:
        parser.error("No chunks found. Supply the ASAM guide as HTML.")

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as file:
        for chunk in chunks:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    print(f"Wrote {len(chunks)} chunks to {output}")


if __name__ == "__main__":
    main()
