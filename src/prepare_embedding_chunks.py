import json
import re
from pathlib import Path
from sentence_transformers import SentenceTransformer


# Define processed data folder
folder = Path(__file__).resolve().parents[1] / "data" / "processed"


# Load embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)


# Get maximum token limit
limit = model.max_seq_length


# Function to calculate token count
def count_tokens(text):

    result = model.tokenizer(
        text,
        add_special_tokens=True,
        truncation=False,
        verbose=False
    )

    return len(result["input_ids"])


# Function to split oversized chunks
def split_text(text, first_word, offset=0):

    size = count_tokens(text)

    # Keep chunks within the token limit
    if size <= limit:

        yield offset, first_word, text, size
        return

    # Find individual word positions
    words = list(re.finditer(r"\S+", text))

    if len(words) >= 2:

        # Calculate midpoint
        mid = len(words) // 2

        # Add overlapping words
        pad = min(10, len(words) // 10)

        left_end = words[mid + pad - 1].end()

        right_start = words[mid - pad].start()

        shift = mid - pad

    else:

        # Handle long formulas without spaces
        if len(text) < 2:

            raise ValueError("Cannot split this input further")

        left_end = right_start = len(text) // 2

        shift = 0

    # Recursively split the first section
    yield from split_text(
        text[:left_end],
        first_word,
        offset
    )

    # Recursively split the second section
    yield from split_text(
        text[right_start:],
        first_word + shift,
        offset + right_start
    )


# Load original chunks
with (folder / "chunks.json").open(
    encoding="utf-8"
) as file:

    chunks = json.load(file)


# Initialize variables
ready = []

split_count = 0


# Process every chunk
for chunk in chunks:

    original = chunk["text"]

    parent = chunk["chunk_id"]

    parts = list(
        split_text(original, chunk["start_word"])
    )

    covered = 0

    # Count oversized original chunks
    if len(parts) > 1:

        split_count += 1


    # Create final embedding chunks
    for i, (start, first, text, size) in enumerate(parts, 1):

        # Check for missing text
        if original[covered:start].strip():

            raise ValueError(f"Missing text in {parent}")

        covered = max(covered, start + len(text))

        # Preserve original metadata
        row = chunk.copy()

        row["parent_chunk_id"] = parent

        # Create unique chunk IDs
        row["chunk_id"] = (
            parent if len(parts) == 1
            else f"{parent}_part{i}"
        )

        row["text"] = text

        row["word_count"] = len(text.split())

        row["start_word"] = first

        row["end_word"] = first + row["word_count"] - 1

        row["token_count"] = size

        row["replacement_count"] = text.count("\ufffd")

        ready.append(row)


    # Verify complete text coverage
    if covered != len(original):

        raise ValueError(f"Incomplete coverage in {parent}")


# Check duplicate chunk IDs
if len({r["chunk_id"] for r in ready}) != len(ready):

    raise ValueError("Duplicate chunk IDs")


# Validate final token lengths
largest = max(r["token_count"] for r in ready)

if largest > limit or any(
    not r["text"].strip() for r in ready
):

    raise ValueError("Invalid chunk size")


# Save final embedding-ready chunks
output = folder / "embedding_chunks.json"

with output.open("w", encoding="utf-8") as file:

    json.dump(
        ready,
        file,
        ensure_ascii=False,
        indent=2
    )


# Display final summary
print("\nEmbedding Chunk Preparation Summary")

print("Original chunks:", len(chunks))

print("Original chunks split:", split_count)

print("Final chunks:", len(ready))

print("Maximum tokens:", largest)

print("Remaining oversized chunks: 0")

print("Saved to:", output)