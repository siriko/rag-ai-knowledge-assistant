import json
import time
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer


# Define project paths
root = Path(__file__).resolve().parents[1]

input_file = root / "data" / "processed" / "embedding_chunks.json"

output_folder = root / "data" / "vector_store"

output_folder.mkdir(parents=True, exist_ok=True)

output_file = output_folder / "embeddings.npy"

ids_file = output_folder / "embedding_ids.json"


# Load embedding-ready chunks
with input_file.open("r", encoding="utf-8") as file:

    chunks = json.load(file)


print("Total chunks loaded:", len(chunks))


# Load pretrained embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)


print("Model loaded successfully")

print("Device:", model.device)

print("Maximum tokens:", model.max_seq_length)


# Extract text and corresponding chunk IDs
texts = [chunk["text"] for chunk in chunks]

chunk_ids = [chunk["chunk_id"] for chunk in chunks]


# Validate input data
if not texts:
    raise ValueError("No text chunks found")


if len(chunk_ids) != len(set(chunk_ids)):
    raise ValueError("Duplicate chunk IDs detected")


if any(
    chunk["token_count"] > model.max_seq_length
    for chunk in chunks
):
    raise ValueError("Oversized chunks detected")


# Start measuring execution time
start_time = time.perf_counter()


# Generate vector embeddings
print("\nGenerating embeddings...")

embeddings = model.encode(

    texts,

    batch_size=32,

    show_progress_bar=True,

    convert_to_numpy=True,

    normalize_embeddings=True
)


# Convert embeddings to float32
embeddings = embeddings.astype(np.float32, copy=False)


# Calculate execution time
end_time = time.perf_counter()

execution_time = end_time - start_time


# Validate embedding shape
expected_shape = (len(chunks), 384)

if embeddings.shape != expected_shape:

    raise ValueError("Unexpected embedding shape")


# Check for invalid numerical values
if not np.isfinite(embeddings).all():

    raise ValueError("Invalid numerical values detected")


# Validate vector normalization
norms = np.linalg.norm(embeddings, axis=1)

if not np.allclose(norms, 1.0, atol=1e-5):

    raise ValueError("Embedding normalization failed")


# Save embeddings
np.save(output_file, embeddings)


# Save corresponding chunk IDs
with ids_file.open("w", encoding="utf-8") as file:

    json.dump(chunk_ids, file, indent=2)


# Display embedding summary
print("\nEmbedding Generation Summary")

print("Total chunks:", len(chunks))

print("Embedding shape:", embeddings.shape)

print("Embedding dimensions:", embeddings.shape[1])

print("Total numerical values:", embeddings.size)

print("Data type:", embeddings.dtype)

print(
    "Embedding size in MB:",
    round(embeddings.nbytes / 1_000_000, 2)
)

print(
    "Execution time in seconds:",
    round(execution_time, 2)
)

print(
    "Execution time in minutes:",
    round(execution_time / 60, 2)
)

print("Normalized embeddings: Yes")

print("Invalid numerical values: 0")

print("Embeddings saved to:", output_file)

print("Chunk IDs saved to:", ids_file)

print("\nEmbedding generation completed successfully!")