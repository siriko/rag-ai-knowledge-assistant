import json
import re
from pathlib import Path


# Define chunking parameters
CHUNK_SIZE = 120
OVERLAP = 20


# Validate chunking parameters
if not 0 <= OVERLAP < CHUNK_SIZE:
    raise ValueError(
        "Overlap must be between 0 and chunk size minus 1."
    )


# Define processed data folder
folder = Path(__file__).resolve().parents[1] / "data" / "processed"


# Load cleaned text
with (folder / "cleaned_text.json").open(
    encoding="utf-8"
) as file:

    pages = json.load(file)


# Initialize collections
chunks = []
seen_pages = set()
paper_ids = set()


# Process individual pages
for page in pages:

    paper_id = page["paper_id"]

    number = page["page_number"]

    key = (paper_id, number)

    text = page["text"]


    # Find word positions while preserving original spacing
    words = list(re.finditer(r"\S+", text))


    # Check for empty or duplicate pages
    if not words or key in seen_pages:

        raise ValueError(
            f"Empty or duplicate page: {key}"
        )


    seen_pages.add(key)

    paper_ids.add(paper_id)


    # Initialize starting position
    start = 0

    chunk_number = 1


    # Create overlapping chunks
    while start < len(words):

        end = min(start + CHUNK_SIZE, len(words))

        chunk_text = text[
            words[start].start():words[end - 1].end()
        ]


        # Store chunk information
        chunks.append({

            "chunk_id": f"{paper_id}_p{number}_c{chunk_number}",

            "paper_id": paper_id,

            "title": page["title"],

            "page_number": number,

            "pdf_url": page["pdf_url"],

            "chunk_number": chunk_number,

            "start_word": start + 1,

            "end_word": end,

            "text": chunk_text,

            "word_count": end - start,

            "replacement_count": chunk_text.count("\ufffd"),

            "page_needs_review": page["replacement_count"] > 0
        })


        # Stop when the last word is included
        if end == len(words):
            break


        # Move to the next chunk with overlap
        start = end - OVERLAP

        chunk_number += 1


# Validate generated chunks
if not chunks:

    raise ValueError(
        "No chunks generated. Check cleaned_text.json."
    )


# Define output file
output = folder / "chunks.json"


# Save chunks into JSON
with output.open("w", encoding="utf-8") as file:

    json.dump(
        chunks,
        file,
        indent=2,
        ensure_ascii=False
    )


# Display chunking summary
print("\nText Chunking Summary")

print("Papers:", len(paper_ids))

print("Pages:", len(seen_pages))

print("Total chunks:", len(chunks))

print(
    "Largest chunk in words:",
    max(c["word_count"] for c in chunks)
)

print(
    "Chunks with replacement characters:",
    sum(c["replacement_count"] > 0 for c in chunks)
)

print("Saved to:", output)