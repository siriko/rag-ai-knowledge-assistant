import arxiv
import json

# Create an arXiv client
client = arxiv.Client()

# Search for AI and Machine Learning research papers
search = arxiv.Search(
    query="cat:cs.AI OR cat:cs.LG",
    max_results=5,
    sort_by=arxiv.SortCriterion.SubmittedDate
)

# Create an empty list to store research paper metadata
papers = []

# Retrieve research papers
for paper in client.results(search):

    # Store individual paper details in a dictionary
    paper_data = {
        "title": paper.title,
        "authors": [author.name for author in paper.authors],
        "abstract": paper.summary,
        "published_date": paper.published.date().isoformat(),
        "paper_id": paper.get_short_id(),
        "pdf_url": paper.pdf_url
    }

    # Add paper metadata to the list
    papers.append(paper_data)

    # Display collected paper title
    print("Collected:", paper.title)

# Save all research paper metadata into a JSON file
with open("data/processed/papers.json", "w", encoding="utf-8") as file:
    json.dump(papers, file, indent=4, ensure_ascii=False)

# Display total number of papers saved
print("Total papers saved:", len(papers))