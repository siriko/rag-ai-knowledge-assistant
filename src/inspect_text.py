import json
from pathlib import Path

# Define project paths
root = Path(__file__).resolve().parent.parent

input_file = root / "data" / "processed" / "extracted_text.json"

# Load extracted text
with input_file.open("r", encoding="utf-8") as file:
    pages = json.load(file)

# Initialize counters
replacement_pages = 0
replacement_characters = 0
short_pages = 0
empty_pages = 0

# Inspect each page
for page in pages:

    text = page["text"]

    # Check empty pages
    if not text.strip():
        empty_pages += 1

    # Check pages containing fewer than 50 words
    if page["word_count"] < 50:
        short_pages += 1

    # Identify replacement characters
    if "\ufffd" in text:

        replacement_pages += 1

        count = text.count("\ufffd")
        replacement_characters += count

        print("\nReplacement Character Detected")

        print("Paper ID:", page["paper_id"])
        print("Title:", page["title"])
        print("Page Number:", page["page_number"])
        print("Word Count:", page["word_count"])
        print("Replacement Characters:", count)

        # Locate the first replacement character
        position = text.find("\ufffd")

        # Extract surrounding text
        start = max(0, position - 150)
        end = min(len(text), position + 150)

        print("\nAffected Text:")
        print(text[start:end].replace("\ufffd", "[INVALID]"))

        print("-" * 80)

# Display inspection summary
print("\nText Quality Inspection Summary")

print("Total pages inspected:", len(pages))
print("Empty pages:", empty_pages)
print("Pages with fewer than 50 words:", short_pages)
print("Pages with replacement characters:", replacement_pages)
print("Total replacement characters:", replacement_characters)