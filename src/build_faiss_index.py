import faiss
import numpy as np
import json
import time
from pathlib import Path


# Define project paths
root = Path(__file__).resolve().parents[1]

vector_folder = root / "data" / "vector_store"


# Define input and output files
embedding_file = vector_folder / "embeddings.npy"

ids_file = vector_folder / "embedding_ids.json"

index_file = vector_folder / "research_papers.index"


# Load saved embeddings
embeddings = np.load(
    embedding_file,
    allow_pickle=False
)


# Load corresponding chunk IDs
with ids_file.open("r", encoding="utf-8") as file:

    chunk_ids = json.load(file)


print("Embeddings loaded successfully")


# Convert embeddings into contiguous float32 format
embeddings = np.ascontiguousarray(
    embeddings,
    dtype=np.float32
)


# Validate embedding shape
if embeddings.shape != (19067, 384):

    raise ValueError("Unexpected embedding shape")


# Validate embedding and chunk ID counts
if len(embeddings) != len(chunk_ids):

    raise ValueError("Embedding and chunk ID count mismatch")


# Verify unique chunk IDs
if len(chunk_ids) != len(set(chunk_ids)):

    raise ValueError("Duplicate chunk IDs detected")


# Check invalid numerical values
if not np.isfinite(embeddings).all():

    raise ValueError("Invalid numerical values detected")


# Verify normalization
norms = np.linalg.norm(embeddings, axis=1)

if not np.allclose(norms, 1.0, atol=1e-5, rtol=0):

    raise ValueError("Embeddings are not normalized")


# Get embedding dimensions
dimension = embeddings.shape[1]


# Start measuring indexing time
start_time = time.perf_counter()


# Create FAISS index
index = faiss.IndexFlatIP(dimension)


# Add all embeddings
index.add(embeddings)


# Calculate indexing time
indexing_time = time.perf_counter() - start_time


# Verify indexed vector count
if index.ntotal != len(embeddings):

    raise ValueError("FAISS indexing failed")


# Save FAISS index
faiss.write_index(index, str(index_file))

print("FAISS index saved successfully")


# Reload saved FAISS index
loaded_index = faiss.read_index(str(index_file))


# Validate reloaded index
if loaded_index.ntotal != len(embeddings):

    raise ValueError("Reloaded index count mismatch")


if loaded_index.d != dimension:

    raise ValueError("Embedding dimension mismatch")


# Reconstruct vectors to verify saved data
reconstructed = loaded_index.reconstruct_n(
    0,
    loaded_index.ntotal
)


# Compare saved vectors with original embeddings
vectors_match = np.array_equal(
    embeddings,
    reconstructed
)


if not vectors_match:

    raise ValueError("Saved vectors do not match original vectors")


# Perform sample similarity search
query = embeddings[0:1]

scores, indices = loaded_index.search(query, 5)


# Validate self-similarity
if not np.isclose(scores[0][0], 1.0, atol=1e-5):

    raise ValueError("Similarity search validation failed")


# Calculate index file size
index_size = index_file.stat().st_size / 1_000_000


# Display final summary
print("\nFAISS Index Creation Summary")

print("Index type: IndexFlatIP")

print("Total embeddings:", len(embeddings))

print("Total indexed vectors:", loaded_index.ntotal)

print("Embedding dimensions:", loaded_index.d)

print("Total chunk IDs:", len(chunk_ids))

print("Index trained:", loaded_index.is_trained)

print("Original vectors matched:", vectors_match)

print("Index size in MB:", round(index_size, 2))

print("Indexing time in seconds:", round(indexing_time, 4))

print("Index saved to:", index_file)


# Display sample search results
print("\nSample Similarity Search")

print("Top 5 similarity scores:", scores)

print("Top 5 vector indices:", indices)


print("\nAll FAISS validation checks passed!")