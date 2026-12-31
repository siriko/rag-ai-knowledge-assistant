import json
from pathlib import Path
from collections import defaultdict


# Define project paths
folder = Path(__file__).resolve().parents[1] / "data" / "processed"


# Load cleaned text
with (folder / "cleaned_text.json").open(
    encoding="utf-8"
) as file:

    pages = json.load(file)


# Load generated chunks
with (folder / "chunks.json").open(
    encoding="utf-8"
) as file:

    chunks = json.load(file)


# Define chunk configuration
CHUNK_SIZE = 120
OVERLAP = 20


# Initialize validation variables
chunk_ids = set()

paper_ids = set()

grouped_chunks = defaultdict(list)

empty_chunks = 0
oversized_chunks = 0
duplicate_ids = 0
overlap_errors = 0
coverage_errors = 0
metadata_errors = 0
word_count_errors = 0


# Validate individual chunks
for chunk in chunks:

    chunk_id = chunk["chunk_id"]

    paper_id = chunk["paper_id"]

    page_number = chunk["page_number"]

    words = chunk["text"].split()


    # Check duplicate chunk IDs
    if chunk_id in chunk_ids:

        duplicate_ids += 1

    chunk_ids.add(chunk_id)

    paper_ids.add(paper_id)


    # Check empty chunks
    if not words:

        empty_chunks += 1


    # Check maximum chunk size
    if len(words) > CHUNK_SIZE:

        oversized_chunks += 1


    # Validate recorded word count
    if len(words) != chunk["word_count"]:

        word_count_errors += 1


    # Group chunks by paper and page
    key = (paper_id, page_number)

    grouped_chunks[key].append(chunk)


# Store expected page identifiers
expected_pages = {
    (page["paper_id"], page["page_number"])
    for page in pages
}


# Identify missing and unexpected pages
missing_pages = expected_pages - set(grouped_chunks)

extra_pages = set(grouped_chunks) - expected_pages


# Validate overlap and original text coverage
for page in pages:

    key = (page["paper_id"], page["page_number"])

    page_chunks = grouped_chunks.get(key, [])


    if not page_chunks:

        coverage_errors += 1
        continue


    # Arrange chunks in correct order
    page_chunks.sort(key=lambda chunk: chunk["chunk_number"])


    # Check metadata
    for chunk in page_chunks:

        if (
            chunk["title"] != page["title"]
            or chunk["pdf_url"] != page["pdf_url"]
        ):

            metadata_errors += 1


    # Start rebuilding the original page
    reconstructed_words = page_chunks[0]["text"].split()


    # Check consecutive chunks
    for i in range(1, len(page_chunks)):

        previous_words = page_chunks[i - 1]["text"].split()

        current_words = page_chunks[i]["text"].split()


        # Validate overlap
        if previous_words[-OVERLAP:] != current_words[:OVERLAP]:

            overlap_errors += 1


        # Remove repeated overlap while reconstructing
        reconstructed_words.extend(current_words[OVERLAP:])


    # Compare reconstructed text with original cleaned text
    original_words = page["text"].split()

    if reconstructed_words != original_words:

        coverage_errors += 1


# Display validation results
print("\nChunk Validation Summary")

print("Total papers:", len(paper_ids))

print("Total pages:", len(grouped_chunks))

print("Total chunks:", len(chunks))

print("Unique chunk IDs:", len(chunk_ids))

print("Duplicate chunk IDs:", duplicate_ids)

print("Empty chunks:", empty_chunks)

print("Oversized chunks:", oversized_chunks)

print("Word count errors:", word_count_errors)

print("Overlap errors:", overlap_errors)

print("Text coverage errors:", coverage_errors)

print("Metadata errors:", metadata_errors)

print("Missing pages:", len(missing_pages))

print("Extra pages:", len(extra_pages))


# Calculate chunk statistics
word_counts = [
    len(chunk["text"].split()) for chunk in chunks
]

if word_counts:

    print("Minimum chunk size:", min(word_counts))

    print("Maximum chunk size:", max(word_counts))

    print(
        "Average chunk size:",
        round(sum(word_counts) / len(word_counts), 2)
    )


# Final validation status
errors = [
    duplicate_ids,
    empty_chunks,
    oversized_chunks,
    word_count_errors,
    overlap_errors,
    coverage_errors,
    metadata_errors,
    len(missing_pages),
    len(extra_pages)
]

if pages and chunks and sum(errors) == 0:

    print("\nAll chunk validation checks passed!")

else:

    print("\nValidation issues detected.")