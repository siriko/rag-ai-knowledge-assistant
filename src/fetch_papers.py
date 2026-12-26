import arxiv
import json
from pathlib import Path

# Create arXiv client
client = arxiv.Client()

# Define metadata file location
metadata_path = Path("data/processed/papers.json")

# Define research topics
topics = {
    "Artificial Intelligence": "cat:cs.AI",
    "Machine Learning": "cat:cs.LG",
    "Natural Language Processing": "cat:cs.CL",
    "Computer Vision": "cat:cs.CV",
    "Large Language Models": 'ti:"large language model"'
}

# Load existing research papers
with open(metadata_path, "r", encoding="utf-8") as file:
    papers = json.load(file)

# Store existing paper IDs without version numbers
existing_ids = {
    paper["paper_id"].split("v")[0]
    for paper in papers
}

print("Existing papers:", len(papers))

# Collect papers from each research topic
for topic, query in topics.items():

    print("\nCollecting papers for:", topic)

    # Count papers already collected for this topic
    count = sum(
        1 for paper in papers
        if paper.get("topic") == topic
    )

    if count >= 19 or len(papers) >= 100:
        continue

    search = arxiv.Search(
        query=query,
        max_results=100,
        sort_by=arxiv.SortCriterion.SubmittedDate
    )

    for paper in client.results(search):

        # Extract unique paper ID
        paper_id = paper.get_short_id()
        base_id = paper_id.split("v")[0]

        # Skip duplicate research papers
        if base_id in existing_ids:
            continue

        # Store research paper metadata
        paper_data = {
            "title": paper.title,
            "authors": [
                author.name for author in paper.authors
            ],
            "abstract": paper.summary,
            "published_date": paper.published.date().isoformat(),
            "paper_id": paper_id,
            "pdf_url": paper.pdf_url,
            "topic": topic
        }

        papers.append(paper_data)
        existing_ids.add(base_id)

        count += 1

        print("Collected:", paper.title)

        # Stop after reaching the target
        if count >= 19 or len(papers) >= 100:
            break

    # Save progress after each topic
    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(papers, file, indent=4, ensure_ascii=False)

    print("Total papers for", topic, ":", count)

# Display final summary
print("\nCollection Summary")
print("Total papers saved:", len(papers))
print("Unique paper IDs:", len(existing_ids))
print("Duplicate papers:", len(papers) - len(existing_ids))