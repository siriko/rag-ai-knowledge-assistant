import json
import time
from pathlib import Path
from urllib.request import urlopen

import pymupdf

# Define the download folder
download_folder = Path("data/raw")

# Create the folder if it does not exist
download_folder.mkdir(parents=True, exist_ok=True)

# Read research paper metadata
with open("data/processed/papers.json", "r", encoding="utf-8") as file:
    papers = json.load(file)

# Initialize counters
downloaded = 0
skipped = 0
failed = 0

# Download each research paper
for paper in papers:

    paper_id = paper["paper_id"].replace("/", "_")
    pdf_url = paper["pdf_url"]

    # Create the PDF file path
    file_path = download_folder / f"{paper_id}.pdf"

    # Avoid downloading existing files again
    if file_path.exists():
        print("Already exists:", paper_id)
        skipped += 1
        continue

    try:
        print("Downloading:", paper_id)

        # Download PDF content
        with urlopen(pdf_url, timeout=60) as response:
            pdf_content = response.read()

        # Validate the downloaded PDF
        with pymupdf.open(stream=pdf_content, filetype="pdf") as document:
            if document.page_count == 0:
                raise ValueError("PDF contains no pages")

        # Save the PDF
        file_path.write_bytes(pdf_content)

        print("Successfully downloaded:", paper_id)

        downloaded += 1

    except Exception as error:
        print("Download failed:", paper_id)
        print("Error:", error)
        failed += 1

    # Wait before making another request
    time.sleep(3)

# Display download summary
print("\nDownload Summary")
print("Total papers:", len(papers))
print("Successfully downloaded:", downloaded)
print("Already existing:", skipped)
print("Failed downloads:", failed)