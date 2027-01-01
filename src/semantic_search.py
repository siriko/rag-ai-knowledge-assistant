import json
import time
import faiss
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer


# Define project paths
root = Path(__file__).resolve().parents[1]

vector_folder = root / "data" / "vector_store"

processed_folder = root / "data" / "processed"


# Define input files
index_file = vector_folder / "research_papers.index"

ids_file = vector_folder / "embedding_ids.json"

chunks_file = processed_folder / "embedding_chunks.json"


# Load embedding model
print("Loading embedding model...")

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)


# Load FAISS index
print("Loading FAISS index...")

index = faiss.read_index(str(index_file))


# Load chunk IDs
with ids_file.open("r", encoding="utf-8") as file:

    chunk_ids = json.load(file)


# Load original text chunks
with chunks_file.open("r", encoding="utf-8") as file:

    chunks = json.load(file)


# Create dictionary for fast chunk retrieval
chunk_lookup = {

    chunk["chunk_id"]: chunk

    for chunk in chunks
}


# Validate index and metadata
if index.ntotal != len(chunk_ids):

    raise ValueError("Index and chunk ID count mismatch")


if len(chunk_lookup) != len(chunks):

    raise ValueError("Duplicate chunk IDs detected")


if chunk_ids != [chunk["chunk_id"] for chunk in chunks]:

    raise ValueError("Chunk ID mapping mismatch")


print("\nSemantic Search System Ready")

print("Total indexed vectors:", index.ntotal)

print("Embedding dimensions:", index.d)


# Define semantic search function
def semantic_search(query, top_k=5):

    # Check query token length
    tokens = model.tokenizer(
        query,
        truncation=False,
        verbose=False
    )

    if len(tokens["input_ids"]) > model.max_seq_length:

        raise ValueError("Question exceeds model token limit")


    # Convert user question into an embedding
    query_embedding = model.encode(

        [query],

        normalize_embeddings=True,

        convert_to_numpy=True
    )


    # Convert query into float32 format
    query_embedding = np.ascontiguousarray(

        query_embedding,

        dtype=np.float32
    )


    # Search FAISS index
    scores, indices = index.search(

        query_embedding,

        top_k
    )


    # Store search results
    results = []


    # Retrieve matching text chunks
    for score, position in zip(scores[0], indices[0]):

        if position < 0:

            continue

        chunk_id = chunk_ids[position]

        chunk = chunk_lookup[chunk_id]


        results.append({

            "chunk_id": chunk_id,

            "paper_id": chunk["paper_id"],

            "title": chunk["title"],

            "page_number": chunk["page_number"],

            "text": chunk["text"],

            "pdf_url": chunk["pdf_url"],

            "similarity_score": float(score)

        })


    return results


# Interactive question-answering loop
if __name__ == "__main__":

    while True:

        query = input(
            "\nEnter your question (or type exit): "
        ).strip()


        # Exit the program
        if query.lower() == "exit":

            print("Semantic search closed.")

            break


        # Prevent empty questions
        if not query:

            print("Please enter a valid question.")

            continue


        # Start measuring retrieval time
        start_time = time.perf_counter()


        # Perform semantic search
        try:

            results = semantic_search(query, top_k=5)

        except ValueError as error:

            print(error)

            continue


        # Calculate retrieval time
        end_time = time.perf_counter()

        retrieval_time = end_time - start_time


        # Display results
        print("\nTop 5 Relevant Research Chunks")


        for rank, result in enumerate(results, start=1):

            print("\n" + "=" * 80)

            print("Rank:", rank)

            print("Paper ID:", result["paper_id"])

            print("Title:", result["title"])

            print("Page Number:", result["page_number"])

            print(
                "Similarity Score:",
                round(result["similarity_score"], 4)
            )

            print("\nRelevant Text:")

            print(result["text"])

            print("\nSource:", result["pdf_url"])


        # Display execution statistics
        print("\n" + "=" * 80)

        print("Total results:", len(results))

        print(
            "Retrieval time in seconds:",
            round(retrieval_time, 4)
        )