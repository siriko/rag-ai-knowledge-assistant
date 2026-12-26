import json
import pymupdf
from pathlib import Path

# Define file and folder paths
pdf_folder = Path("data/raw")
metadata_file = Path("data/processed/papers.json")

# Load research paper metadata
with open(metadata_file, "r", encoding="utf-8") as file:
    papers = json.load(file)

# Get expected PDF filenames
expected_files = {
    paper["paper_id"].replace("/", "_") + ".pdf"
    for paper in papers
}

# Get actual PDF filenames
actual_files = {
    file.name for file in pdf_folder.glob("*.pdf")
}

# Identify missing and unexpected files
missing_files = expected_files - actual_files
extra_files = actual_files - expected_files

# Initialize counters
valid_pdfs = 0
invalid_pdfs = []
total_pages = 0

# Validate each expected PDF
for filename in sorted(expected_files):

    file_path = pdf_folder / filename

    if not file_path.exists():
        continue

    try:
        with pymupdf.open(file_path) as document:

            if not document.is_pdf:
                raise ValueError("Invalid PDF format")

            if document.needs_pass:
                raise ValueError("Password-protected PDF")

            if document.page_count == 0:
                raise ValueError("PDF contains no pages")

            # Check whether every page can be loaded
            for page in document:
                page.get_text()

            total_pages += document.page_count
            valid_pdfs += 1

            print("Valid:", filename)

    except Exception as error:
        invalid_pdfs.append(filename)
        print("Invalid:", filename, error)

# Display validation summary
print("\nValidation Summary")
print("Total metadata records:", len(papers))
print("Unique expected PDFs:", len(expected_files))
print("Total PDF files:", len(actual_files))
print("Valid PDFs:", valid_pdfs)
print("Invalid PDFs:", len(invalid_pdfs))
print("Missing PDFs:", len(missing_files))
print("Extra PDFs:", len(extra_files))
print("Total pages:", total_pages)

if valid_pdfs > 0:
    print("Average pages per paper:",
          round(total_pages / valid_pdfs, 2))

if missing_files:
    print("Missing files:", sorted(missing_files))

if extra_files:
    print("Extra files:", sorted(extra_files))

if invalid_pdfs:
    print("Invalid files:", invalid_pdfs)