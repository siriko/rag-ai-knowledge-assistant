from sentence_transformers import SentenceTransformer


# Load the pretrained embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)


# Define sample sentences
sentences = [
    "I love machine learning.",
    "I enjoy studying artificial intelligence.",
    "I like playing cricket."
]


# Generate embeddings
embeddings = model.encode(
    sentences,
    normalize_embeddings=True
)


# Display model information
print("\nModel Information")

print("Device:", model.device)

print("Maximum token length:", model.max_seq_length)


# Display embedding information
print("\nEmbedding Information")

print("Number of sentences:", len(sentences))

print("Embedding shape:", embeddings.shape)

print("Embedding dimensions:", len(embeddings[0]))


# Display first 10 values of each embedding
for i, sentence in enumerate(sentences):

    print("\nSentence:", sentence)

    print("First 10 embedding values:")

    print(embeddings[i][:10])


# Calculate cosine similarity
similarity_1_2 = embeddings[0] @ embeddings[1]

similarity_1_3 = embeddings[0] @ embeddings[2]

similarity_2_3 = embeddings[1] @ embeddings[2]


# Display similarity scores
print("\nCosine Similarity Results")

print(
    "Sentence 1 and Sentence 2:",
    round(float(similarity_1_2), 4)
)

print(
    "Sentence 1 and Sentence 3:",
    round(float(similarity_1_3), 4)
)

print(
    "Sentence 2 and Sentence 3:",
    round(float(similarity_2_3), 4)
)