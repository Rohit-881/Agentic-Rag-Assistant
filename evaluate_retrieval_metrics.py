
from app.services.embedding import EmbeddingService
from app.services.vector_store import ChromaVectorStore
from app.services.retrieval import retrieve_relevant_chunks
from app.config import EVALUATION_COLLECTION_NAME


TOP_K = 3
SIMILARITY_THRESHOLD = 0.30


TEST_CASES = [
    # HR Policy
    {
        "question": "How many casual leave days are available?",
        "source": "HR_Policy.pdf",
        "heading": "1. Casual Leave",
    },
    {
        "question": "What is the sick leave policy?",
        "source": "HR_Policy.pdf",
        "heading": "2. Sick Leave",
    },
    {
        "question": "What are the employee attendance rules?",
        "source": "HR_Policy.pdf",
        "heading": "3. Attendance and Working Hours",
    },
    {
        "question": "What are the company working hours?",
        "source": "HR_Policy.pdf",
        "heading": "3. Attendance and Working Hours",
    },
    {
        "question": "How do employees apply for casual leave?",
        "source": "HR_Policy.pdf",
        "heading": "1. Casual Leave",
    },
    {
        "question": "What should an employee do when they are sick?",
        "source": "HR_Policy.pdf",
        "heading": "2. Sick Leave",
    },
    {
        "question": "What are the rules for arriving late to work?",
        "source": "HR_Policy.pdf",
        "heading": "3. Attendance and Working Hours",
    },
    {
        "question": "Which public holidays are provided to employees?",
        "source": "HR_Policy.pdf",
        "heading": "4. Public Holidays",
    },
    {
        "question": "Who approves employee leave requests?",
        "source": "HR_Policy.pdf",
        "heading": "5. Leave Approval",
    },

    # Refund Policy
    {
        "question": "What is the refund eligibility policy?",
        "source": "Refund_Policy.pdf",
        "heading": "1. Refund Eligibility",
    },
    {
        "question": "How long does a refund take?",
        "source": "Refund_Policy.pdf",
        "heading": "2. Refund Processing Time",
    },
    {
        "question": "Can customers cancel their orders?",
        "source": "Refund_Policy.pdf",
        "heading": "3. Order Cancellation",
    },
    {
        "question": "What happens if a customer receives a damaged item?",
        "source": "Refund_Policy.pdf",
        "heading": "4. Damaged or Incorrect Items",
    },
    {
        "question": "How is the refund amount returned to customers?",
        "source": "Refund_Policy.pdf",
        "heading": "5. Refund Method",
    },

    # Employee Handbook
    {
        "question": "What is the workplace conduct policy?",
        "source": "Employee_Handbook.pdf",
        "heading": "1. Workplace Conduct",
    },
    {
        "question": "What are the rules for working remotely?",
        "source": "Employee_Handbook.pdf",
        "heading": "2. Remote Work",
    },
    {
        "question": "How should employees protect company information?",
        "source": "Employee_Handbook.pdf",
        "heading": "3. Information Security",
    },
    {
        "question": "What are the rules for using company equipment?",
        "source": "Employee_Handbook.pdf",
        "heading": "4. Equipment",
    },
    {
        "question": "How does the company manage employee performance?",
        "source": "Employee_Handbook.pdf",
        "heading": "5. Performance and Development",
    },
    {
        "question": "What opportunities are available for employee development?",
        "source": "Employee_Handbook.pdf",
        "heading": "5. Performance and Development",
    },
    {
        "question": "What behaviour is expected from employees at work?",
        "source": "Employee_Handbook.pdf",
        "heading": "1. Workplace Conduct",
    },
]




OUT_OF_SCOPE_QUESTIONS = [
    "Who won the Cricket World Cup?",
    "What is the capital of Japan?",
    "Explain how photosynthesis works.",
    "What is the latest version of Python?",
    "Who invented the telephone?",
    "How does a combustion engine work?",
    "What is the distance between Earth and Mars?",
    "Explain the process of machine learning.",
    "What is the chemical formula of water?",
    "Who is the current president of the United States?",
    "How do airplanes generate lift?",
    "What is the history of the Roman Empire?",
]



def is_relevant(chunk, expected_source, expected_heading):
    return (
        chunk["metadata"].get("source_filename") == expected_source
        and expected_heading.lower() in chunk["text"].lower()
    )


def main():
    embedding_service = EmbeddingService()

    vector_store = ChromaVectorStore(
        collection_name=EVALUATION_COLLECTION_NAME
    )

    precision_scores = []
    reciprocal_ranks = []
    recall_hits = 0

    print("\n" + "=" * 65)
    print("RETRIEVAL METRICS EVALUATION")
    print("=" * 65)

    for case in TEST_CASES:
        results = retrieve_relevant_chunks(
            query=case["question"],
            embedding_service=embedding_service,
            vector_store=vector_store,
            top_k=TOP_K,
            similarity_threshold=SIMILARITY_THRESHOLD,
        )

        relevant_ranks = [
            rank
            for rank, chunk in enumerate(results, start=1)
            if is_relevant(
                chunk,
                case["source"],
                case["heading"],
            )
        ]

        relevant_count = len(relevant_ranks)

        # Precision@K uses K as its denominator.
        precision = relevant_count / TOP_K

        # Each test case has one designated relevant section.
        recall = 1 if relevant_count > 0 else 0

        reciprocal_rank = (
            1 / relevant_ranks[0]
            if relevant_ranks
            else 0
        )

        precision_scores.append(precision)
        reciprocal_ranks.append(reciprocal_rank)
        recall_hits += recall

        print(f"\nQuestion: {case['question']}")
        print(f"Retrieved chunks: {len(results)}")
        print(f"Relevant chunks: {relevant_count}")
        print(f"Precision@{TOP_K}: {precision:.3f}")
        print(f"Recall@{TOP_K}: {recall:.3f}")
        print(f"Reciprocal Rank: {reciprocal_rank:.3f}")

    total_questions = len(TEST_CASES)

    precision_at_k = sum(precision_scores) / total_questions
    recall_at_k = recall_hits / total_questions
    mrr = sum(reciprocal_ranks) / total_questions

    print("\n" + "=" * 65)
    print("FINAL METRICS")
    print("=" * 65)

    print(f"Precision@{TOP_K}: {precision_at_k:.3f}")
    print(f"Recall@{TOP_K}:    {recall_at_k:.3f}")
    print(f"MRR:               {mrr:.3f}")

    print("\n" + "=" * 65)
    print("OUT-OF-SCOPE EVALUATION")
    print("=" * 65)

    rejected = 0

    for question in OUT_OF_SCOPE_QUESTIONS:
        results = retrieve_relevant_chunks(
            query=question,
            embedding_service=embedding_service,
            vector_store=vector_store,
            top_k=TOP_K,
            similarity_threshold=SIMILARITY_THRESHOLD,
        )

        is_rejected = len(results) == 0

        if is_rejected:
            rejected += 1

        print(f"\nQuestion: {question}")
        print(f"Rejected: {is_rejected}")

    rejection_rate = rejected / len(OUT_OF_SCOPE_QUESTIONS)

    print(f"\nOut-of-scope rejection rate: {rejection_rate:.3f}")


if __name__ == "__main__":
    main()
