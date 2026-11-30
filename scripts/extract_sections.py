"""Split the ASAM HTML guide into one text file per h2/h3 section."""

import argparse
import re
import sys
from pathlib import Path

from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from llm.corpus import SOURCE_HTML  # noqa: E402

HEADINGS = re.compile(r'<h[23]\s+id="([^"]+)">(.+?)</h[23]>', re.DOTALL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=SOURCE_HTML)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    raw = args.input.read_text(encoding="utf-8")
    headings = list(HEADINGS.finditer(raw))
    args.out.mkdir(parents=True, exist_ok=True)
    for index, heading in enumerate(headings):
        end = headings[index + 1].start() if index + 1 < len(headings) else len(raw)
        section = BeautifulSoup(raw[heading.end():end], "html.parser").get_text(" ", strip=True)
        filename = re.sub(r"[^A-Za-z0-9_-]", "_", heading.group(1))
        (args.out / f"{filename}.txt").write_text(section, encoding="utf-8")
    print(f"Extracted {len(headings)} sections into {args.out}")


if __name__ == "__main__":
    main()
