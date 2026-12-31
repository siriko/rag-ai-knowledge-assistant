import json
import re
from pathlib import Path

import pymupdf


# Define project paths
root = Path(__file__).resolve().parents[1]

data_folder = root / "data"

processed_folder = data_folder / "processed"

input_file = processed_folder / "extracted_text.json"

output_file = processed_folder / "cleaned_text.json"


# Load extracted text
with input_file.open("r", encoding="utf-8") as file:
    pages = json.load(file)


# Function to clean extracted text
def clean_text(text):

    # Standardize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Repair words broken by soft hyphens
    text = re.sub(
        r"(?<=[A-Za-z])\u00ad\n[ \t]*(?=[a-z])",
        "",
        text
    )

    # Remove unnecessary spaces before line breaks
    text = re.sub(r"[ \t]+(?=\n)", "", text)

    # Remove excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remove leading and trailing whitespace
    text = text.strip()

    return text


# Initialize counters
changed_pages = 0
replacement_pages = 0
replacement_characters = 0

original_words = 0
cleaned_words = 0

original_characters = 0
cleaned_characters = 0

empty_pages = 0
short_pages = 0


# Process each page
for page in pages:

    original_text = page["text"]

    # Calculate original statistics
    original_words += len(original_text.split())

    original_characters += len(original_text)

    # Apply text cleaning
    cleaned_text = clean_text(original_text)

    # Check whether text was modified
    if cleaned_text != original_text:
        changed_pages += 1

    # Calculate updated statistics
    word_count = len(cleaned_text.split())

    character_count = len(cleaned_text)

    cleaned_words += word_count

    cleaned_characters += character_count

    # Identify empty pages
    if not cleaned_text:
        empty_pages += 1

    # Identify short pages
    if word_count < 50:
        short_pages += 1

    # Count replacement characters
    count = cleaned_text.count("\ufffd")

    # Update page information
    page["text"] = cleaned_text
    page["word_count"] = word_count
    page["character_count"] = character_count
    page["replacement_count"] = count

    # Identify problematic pages
    if count > 0:

        replacement_pages += 1
        replacement_characters += count

        paper_id = page["paper_id"].replace("/", "_")

        page_number = page["page_number"]

        print("\nPage requires review")
        print("Paper ID:", paper_id)
        print("Page number:", page_number)
        print("Replacement characters:", count)

        # Locate original PDF
        pdf_path = data_folder / "raw" / f"{paper_id}.pdf"

        # Define preview image location
        preview_path = (
            processed_folder /
            f"review_{paper_id}_p{page_number}.png"
        )

        # Generate image of affected PDF page
        with pymupdf.open(pdf_path) as document:

            pdf_page = document[page_number - 1]

            image = pdf_page.get_pixmap(dpi=150)

            image.save(str(preview_path))

        print("Preview saved:", preview_path.name)


# Save cleaned text
with output_file.open("w", encoding="utf-8") as file:

    json.dump(
        pages,
        file,
        indent=2,
        ensure_ascii=False
    )


# Display text cleaning summary
print("\nText Cleaning Summary")

print("Total pages processed:", len(pages))

print("Pages modified:", changed_pages)

print("Original word count:", original_words)

print("Cleaned word count:", cleaned_words)

print("Original character count:", original_characters)

print("Cleaned character count:", cleaned_characters)

print("Empty pages:", empty_pages)

print("Short pages:", short_pages)

print("Pages requiring review:", replacement_pages)

print("Total replacement characters:", replacement_characters)

print("Cleaned text saved to:", output_file)