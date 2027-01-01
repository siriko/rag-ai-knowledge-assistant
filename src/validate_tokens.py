import json
from pathlib import Path
from sentence_transformers import SentenceTransformer


# Load embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)


# Load tokenizer
tokenizer = model.tokenizer

# Get maximum token limit
max_tokens = model.max_seq_length


# Define file paths
root = Path(__file__).resolve().parents[1]

folder = root / "data" / "processed"

input_file = folder / "chunks.json"

output_file = folder / "oversized_chunks.json"


# Load generated chunks
with input_file.open("r", encoding="utf-8") as file:

    chunks = json.load(file)


# Initialize variables
token_counts = []

oversized_chunks = []

valid_chunks = 0


# Validate each chunk
for chunk in chunks:

    text = chunk["text"]

    # Convert text into token IDs
    tokens = tokenizer(
        text,
        add_special_tokens=True,
        truncation=False,
        verbose=False
    )

    # Calculate token count
    token_count = len(tokens["input_ids"])

    token_counts.append(token_count)


    # Identify oversized chunks
    if token_count > max_tokens:

        oversized_chunks.append({

            "chunk_id": chunk["chunk_id"],

            "paper_id": chunk["paper_id"],

            "page_number": chunk["page_number"],

            "word_count": chunk["word_count"],

            "token_count": token_count,

            "excess_tokens": token_count - max_tokens

        })

    else:

        valid_chunks += 1


# Save oversized chunk information
with output_file.open("w", encoding="utf-8") as file:

    json.dump(
        oversized_chunks,
        file,
        indent=4,
        ensure_ascii=False
    )


# Display validation summary
print("\nToken Validation Summary")

print("Total chunks:", len(chunks))

print("Maximum model token limit:", max_tokens)

print("Valid chunks:", valid_chunks)

print("Oversized chunks:", len(oversized_chunks))


if token_counts:

    print("Minimum token count:", min(token_counts))

    print("Maximum token count:", max(token_counts))

    print(
        "Average token count:",
        round(sum(token_counts) / len(token_counts), 2)
    )

    print(
        "Valid chunk percentage:",
        round(valid_chunks / len(chunks) * 100, 2),
        "%"
    )


# Final validation result
if oversized_chunks:

    print("\nSome chunks exceed the model token limit.")

else:

    print("\nAll chunks are within the model token limit.")