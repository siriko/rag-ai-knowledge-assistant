import json
from pathlib import Path

import pymupdf


# Function to handle invalid Unicode characters
def clean_unicode(text):
    raw = text.encode("utf-16-le", errors="surrogatepass")
    return raw.decode("utf-16-le", errors="replace")


# Define project folder paths
root = Path(__file__).resolve().parent.parent

pdf_folder = root / "data" / "raw"

processed = root / "data" / "processed"

output_file = processed / "extracted_text.json"

temp_file = processed / "extracted_text.json.tmp"


# Load research paper metadata
with (processed / "papers.json").open(encoding="utf-8") as file:
    papers = json.load(file)


# Initialize lists and counters
pages = []
failed_papers = []
processed_papers = 0


# Process each research paper
for paper in papers:

    paper_id = paper["paper_id"]

    filename = paper_id.replace("/", "_") + ".pdf"

    paper_pages = []

    try:
        # Open the PDF document
        with pymupdf.open(pdf_folder / filename) as document:

            if document.page_count == 0:
                raise ValueError("PDF has no pages")

            # Extract text from each page
            for number, page in enumerate(document, start=1):

                raw_text = page.get_text("text", sort=True)

                # Clean invalid Unicode characters
                text = clean_unicode(raw_text).strip()

                # Store page information
                paper_pages.append({
                    "paper_id": paper_id,
                    "title": clean_unicode(paper["title"]),
                    "page_number": number,
                    "pdf_url": paper["pdf_url"],
                    "text": text,
                    "word_count": len(text.split()),
                    "character_count": len(text)
                })

    except Exception as error:

        failed_papers.append(paper_id)

        print("Failed:", paper_id, error)

        continue

    # Store successfully extracted pages
    pages.extend(paper_pages)

    processed_papers += 1

    print("Extracted:", paper_id, "| Pages:", len(paper_pages))


# Calculate extraction statistics
total_pages = len(pages)

total_words = sum(
    p["word_count"] for p in pages
)

total_characters = sum(
    p["character_count"] for p in pages
)

empty_pages = sum(
    1 for p in pages if not p["text"]
)

replacement_pages = sum(
    1 for p in pages if "\ufffd" in p["text"]
)


# Display extraction summary
print("\nText Extraction Summary")

print("Total papers processed:", processed_papers)

print("Total pages processed:", total_pages)

print("Total words:", total_words)

print("Total characters:", total_characters)

print("Empty pages:", empty_pages)

print("Pages containing replacement characters:", replacement_pages)

print("Failed papers:", len(failed_papers))


# Calculate average words per page
if total_pages:

    print(
        "Average words per page:",
        round(total_words / total_pages, 2)
    )


# Prevent saving incomplete extraction results
if failed_papers or not pages:

    print("Failed paper IDs:", failed_papers)

    raise SystemExit(
        "Extraction incomplete. Output file left unchanged."
    )


# Save extracted text into a temporary JSON file
with temp_file.open("w", encoding="utf-8") as file:

    json.dump(
        pages,
        file,
        indent=4,
        ensure_ascii=False
    )


# Replace the previous file after successful saving
temp_file.replace(output_file)

print("Text saved to:", output_file)