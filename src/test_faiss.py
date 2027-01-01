import faiss
import numpy as np
from pathlib import Path


# Define project paths
root = Path(__file__).resolve().parents[1]

embedding_file = root / "data" / "vector_store" / "embeddings.npy"


# Load saved embeddings
embeddings = np.load(
    embedding_file,
    allow_pickle=False
)


# Select first five embeddings
sample_embeddings = embeddings[:5]


# Get embedding dimensions
dimension = sample_embeddings.shape[1]


# Create FAISS index
index = faiss.IndexFlatIP(dimension)


# Add sample embeddings
index.add(sample_embeddings)


# Display index information
print("\nFAISS Index Information")

print("FAISS version:", faiss.__version__)

print("Embedding dimensions:", dimension)

print("Total indexed vectors:", index.ntotal)

print("Index trained:", index.is_trained)


# Use the first embedding as a search query
query = sample_embeddings[0:1]


# Retrieve three most similar vectors
scores, indices = index.search(query, 3)


# Display search results
print("\nSimilarity Search Results")

print("Similarity scores:", scores)

print("Matching vector indices:", indices)


# Validate the self-similarity score
if np.isclose(scores[0][0], 1.0, atol=1e-5):

    print("\nFAISS similarity test passed!")

else:

    print("\nFAISS similarity test requires investigation.")