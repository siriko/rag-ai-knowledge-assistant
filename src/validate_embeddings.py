import json
import numpy as np
from pathlib import Path


# Define project paths
root = Path(__file__).resolve().parents[1]

vector_folder = root / "data" / "vector_store"

processed_folder = root / "data" / "processed"


# Define input files
embedding_file = vector_folder / "embeddings.npy"

ids_file = vector_folder / "embedding_ids.json"

chunks_file = processed_folder / "embedding_chunks.json"


# Load saved embeddings
embeddings = np.load(embedding_file, allow_pickle=False)


# Load saved chunk IDs
with ids_file.open("r", encoding="utf-8") as file:

    chunk_ids = json.load(file)


# Load embedding-ready text chunks
with chunks_file.open("r", encoding="utf-8") as file:

    chunks = json.load(file)


# Validate embedding structure
if embeddings.ndim != 2:

    raise ValueError("Embeddings must be a 2D array")


# Expected embedding shape
expected_shape = (19067, 384)


# Validate embedding dimensions
shape_valid = embeddings.shape == expected_shape


# Validate data type
dtype_valid = embeddings.dtype == np.float32


# Check for NaN values
nan_count = np.isnan(embeddings).sum()


# Check for infinite values
infinite_count = np.isinf(embeddings).sum()


# Calculate vector magnitudes
norms = np.linalg.norm(embeddings, axis=1)


# Check for zero vectors
zero_vectors = np.count_nonzero(norms == 0)


# Validate normalization
normalized = np.allclose(
    norms,
    1.0,
    atol=1e-5,
    rtol=0
)


# Check duplicate chunk IDs
duplicate_ids = len(chunk_ids) - len(set(chunk_ids))


# Extract original chunk IDs
original_ids = [

    chunk["chunk_id"] for chunk in chunks
]


# Validate chunk ID mapping
mapping_valid = chunk_ids == original_ids


# Check total record counts
count_valid = (

    len(embeddings) == len(chunk_ids) == len(chunks)
)


# Display validation results
print("\nEmbedding Validation Summary")

print("Total embeddings:", len(embeddings))

print("Embedding shape:", embeddings.shape)

print("Expected shape matched:", shape_valid)

print("Data type:", embeddings.dtype)

print("Correct data type:", dtype_valid)

print("Total chunk IDs:", len(chunk_ids))

print("Total text chunks:", len(chunks))

print("Record counts matched:", count_valid)

print("Duplicate chunk IDs:", duplicate_ids)

print("NaN values:", nan_count)

print("Infinite values:", infinite_count)

print("Zero vectors:", zero_vectors)

print("Normalized embeddings:", normalized)

print("Chunk ID mapping correct:", mapping_valid)


# Calculate embedding storage size
print(
    "Embedding size in MB:",
    round(embeddings.nbytes / 1_000_000, 2)
)


# Final validation
if (

    shape_valid
    and dtype_valid
    and count_valid
    and nan_count == 0
    and infinite_count == 0
    and zero_vectors == 0
    and duplicate_ids == 0
    and normalized
    and mapping_valid

):

    print("\nAll embedding validation checks passed!")

else:

    print("\nEmbedding validation issues detected!")