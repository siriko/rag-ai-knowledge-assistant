import json
import time
from pathlib import Path

from semantic_search import semantic_search


# Define evaluation questions
test_questions = [

    {
        "question": (
            "How do AI agents behave when psychology "
            "experiments are embedded in everyday work?"
        ),
        "expected_paper_id": "2612.39769v1"
    },

    {
        "question": (
            "How can humanoid robots learn full-body "
            "motion tracking using world models?"
        ),
        "expected_paper_id": "2612.39768v1"
    },

    {
        "question": (
            "How can web agents balance helping users "
            "and preventing harm to other people?"
        ),
        "expected_paper_id": "2612.39754v1"
    }

]


# Initialize evaluation counters
hit_at_1 = 0

hit_at_5 = 0

reciprocal_rank_total = 0

total_time = 0

evaluation_results = []


# Evaluate each question
for number, test in enumerate(test_questions, start=1):

    question = test["question"]

    expected_id = test["expected_paper_id"]


    print("\n" + "=" * 70)

    print("Question number:", number)

    print("Question:", question)

    print("Expected paper ID:", expected_id)


    # Measure retrieval time
    start_time = time.perf_counter()

    results = semantic_search(question, top_k=5)

    retrieval_time = time.perf_counter() - start_time

    total_time += retrieval_time


    # Find the first matching result
    relevant_rank = None

    retrieved_ids = []


    for rank, result in enumerate(results, start=1):

        paper_id = result["paper_id"]

        retrieved_ids.append(paper_id)

        print(
            "Rank:", rank,
            "| Paper ID:", paper_id,
            "| Score:", round(result["similarity_score"], 4)
        )


        if paper_id == expected_id and relevant_rank is None:

            relevant_rank = rank


    # Calculate Hit@1
    if relevant_rank == 1:

        hit_at_1 += 1


    # Calculate Hit@5 and reciprocal rank
    if relevant_rank is not None:

        hit_at_5 += 1

        reciprocal_rank = 1 / relevant_rank

    else:

        reciprocal_rank = 0


    reciprocal_rank_total += reciprocal_rank


    # Display individual results
    print("Relevant rank:", relevant_rank)

    print("Reciprocal rank:", round(reciprocal_rank, 4))

    print(
        "Retrieval time:",
        round(retrieval_time, 4),
        "seconds"
    )


    # Store evaluation results
    evaluation_results.append({

        "question": question,

        "expected_paper_id": expected_id,

        "retrieved_paper_ids": retrieved_ids,

        "relevant_rank": relevant_rank,

        "reciprocal_rank": reciprocal_rank,

        "retrieval_time": retrieval_time

    })


# Calculate final metrics
total_questions = len(test_questions)

hit_1_percentage = hit_at_1 / total_questions * 100

hit_5_percentage = hit_at_5 / total_questions * 100

mrr = reciprocal_rank_total / total_questions

average_time = total_time / total_questions


# Display final evaluation summary
print("\n" + "=" * 70)

print("Retrieval Evaluation Summary")

print("Total questions:", total_questions)

print("Hit@1:", round(hit_1_percentage, 2), "%")

print("Hit@5:", round(hit_5_percentage, 2), "%")

print("MRR@5:", round(mrr, 4))

print(
    "Average retrieval time:",
    round(average_time, 4),
    "seconds"
)


# Save evaluation results
root = Path(__file__).resolve().parents[1]

output_file = (
    root / "data" / "processed" / "retrieval_evaluation.json"
)


with output_file.open("w", encoding="utf-8") as file:

    json.dump({

        "total_questions": total_questions,

        "hit_at_1": hit_1_percentage,

        "hit_at_5": hit_5_percentage,

        "mrr_at_5": mrr,

        "average_retrieval_time": average_time,

        "results": evaluation_results

    }, file, indent=4, ensure_ascii=False)


print("Evaluation results saved successfully!")