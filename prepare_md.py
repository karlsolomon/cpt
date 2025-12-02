#!/usr/bin/env python
# --------------------------------------------------------------
# prepare_md.py
#   • Reads a markdown (.md) file
#   • (Optionally) strips the markdown markup → plain text
#   • Creates a 🤗 datasets.Dataset with a single column "text"
#   • Saves the dataset to disk for later tokenisation
# --------------------------------------------------------------

import pathlib
import sys

# ---- 1️⃣  Third‑party imports ---------------------------------
try:
    import markdown               # pip install markdown
    from bs4 import BeautifulSoup # pip install beautifulsoup4
    from datasets import Dataset, DatasetDict
except Exception as exc:  # friendly error if a dep is missing
    sys.exit(
        f"\n❌  Missing dependency: {exc}\n"
        "Install them with:\n"
        "    pip install markdown beautifulsoup4 datasets\n"
    )

# ---- 2️⃣  Paths ------------------------------------------------
MD_PATH = pathlib.Path("textbook.md")          # <‑‑ change if needed
OUT_DIR = pathlib.Path("textbook_dataset")     # where the HF dataset will live

if not MD_PATH.is_file():
    sys.exit(f"\n❌  Markdown file not found: {MD_PATH}\n")

# ---- 3️⃣  Load raw markdown ------------------------------------
raw_md = MD_PATH.read_text(encoding="utf-8")

# --------------------------------------------------------------
# 4️⃣  Convert markdown → HTML → plain text
# --------------------------------------------------------------
#   1️⃣ markdown → HTML (the library always gives us well‑formed HTML)
#   2️⃣ BeautifulSoup parses that HTML and `get_text()` extracts the
#      visible characters, discarding all tags, entities, etc.
# --------------------------------------------------------------

# 1️⃣ markdown → HTML
html = markdown.markdown(raw_md, extensions=["extra", "codehilite", "toc"])

# 2️⃣ HTML → plain text (BeautifulSoup is tolerant of any HTML quirks)
soup = BeautifulSoup(html, features="html.parser")
plain_text = soup.get_text(separator="\n")   # keep line‑breaks for readability

# --------------------------------------------------------------
# 5️⃣  Split into *reasonable* chunks
# --------------------------------------------------------------
# For a 1 MB textbook a simple line‑split works fine.
# If you ever move to a larger corpus you might want to chunk
# by a fixed token count (see the “Chunking” tip at the bottom).
# --------------------------------------------------------------

lines = [ln.strip() for ln in plain_text.split("\n") if ln.strip()]  # drop empties

if not lines:
    sys.exit("\n❌  No non‑empty lines were extracted from the markdown.\n")

# --------------------------------------------------------------
# 6️⃣  Build a 🤗 datasets.Dataset
# --------------------------------------------------------------
ds = Dataset.from_dict({"text": lines})

# --------------------------------------------------------------
# 7️⃣  Persist to disk (so you can re‑load without re‑parsing)
# --------------------------------------------------------------
OUT_DIR.mkdir(parents=True, exist_ok=True)
ds.save_to_disk(str(OUT_DIR))

print(f"✅  Finished! 🎉\n • {len(ds)} samples saved to '{OUT_DIR}'")