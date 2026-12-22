
from app.services.embedding import EmbeddingService
from app.services.vector_store import ChromaVectorStore
from app.services.deepseek_service import DeepSeekService
from app.services.rag_pipeline import answer_question
from app.config import EVALUATION_COLLECTION_NAME


TOP_K = 3


ANSWERABLE_CASES = [
    {
        "question": "How many casual leave days are available?",
        "expected_answer": "12 days per calendar year.",
        "source": "HR_Policy.pdf",
        "page": 1,
    },
    {
        "question": "How many sick leave days can employees take?",
        "expected_answer": "10 days per calendar year.",
        "source": "HR_Policy.pdf",
        "page": 1,
    },
    {
        "question": "What are the company's working hours?",
        "expected_answer": "9:30 AM to 6:00 PM, Monday to Friday.",
        "source": "HR_Policy.pdf",
        "page": 1,
    },
    {
        "question": "How long does a refund take?",
        "expected_answer": (
            "Approved refunds are generally initiated within "
            "5 to 7 business days after receipt and inspection."
        ),
        "source": "Refund_Policy.pdf",
        "page": 1,
    },
    {
        "question": "Can customers cancel an order after dispatch?",
        "expected_answer": (
            "No. They must follow the return procedure."
        ),
        "source": "Refund_Policy.pdf",
        "page": 1,
    },
    {
        "question": "How many days can employees work remotely?",
        "expected_answer": (
            "Up to two days per week with prior manager approval, "
            "where the role permits it."
        ),
        "source": "Employee_Handbook.pdf",
        "page": 1,
    },
]


UNANSWERABLE_CASES = [
    "What is the company's maternity leave policy?",
    "What is the company's annual salary increment percentage?",
    "How many years of experience are required for promotion?",
]


OUT_OF_SCOPE_CASES = [
    "Who won the Cricket World Cup?",
    "Explain how photosynthesis works.",
    "What is the chemical formula of water?",
]


def print_sources(sources):

    if not sources:
        print("Sources: None")
        return

    print("Sources:")

    for source in sources:
        print(
            f"  - {source['source_filename']} "
            f"(Page {source['page_number']})"
        )


def main():

    embedding_service = EmbeddingService()

    vector_store = ChromaVectorStore(
        collection_name=EVALUATION_COLLECTION_NAME
    )

    deepseek_service = DeepSeekService()

    print("\n" + "=" * 70)
    print("ANSWER GROUNDING EVALUATION")
    print("=" * 70)

    # 1. Answerable questions
    print("\n" + "=" * 70)
    print("ANSWERABLE QUESTIONS")
    print("=" * 70)

    for case in ANSWERABLE_CASES:

        result = answer_question(
            question=case["question"],
            embedding_service=embedding_service,
            vector_store=vector_store,
            deepseek_service=deepseek_service,
            top_k=TOP_K,
        )

        print("\nQuestion:", case["question"])
        print("Expected answer:", case["expected_answer"])
        print("Generated answer:", result["answer"])

        print_sources(result["sources"])

        expected_source_found = any(
            source["source_filename"] == case["source"]
            and source["page_number"] == case["page"]
            for source in result["sources"]
        )

        print("Expected source found:", expected_source_found)

    # 2. Unanswerable questions
    print("\n" + "=" * 70)
    print("UNANSWERABLE QUESTIONS")
    print("=" * 70)

    for question in UNANSWERABLE_CASES:

        result = answer_question(
            question=question,
            embedding_service=embedding_service,
            vector_store=vector_store,
            deepseek_service=deepseek_service,
            top_k=TOP_K,
        )

        print("\nQuestion:", question)
        print("Generated answer:", result["answer"])

        print_sources(result["sources"])

    # 3. Out-of-scope questions
    print("\n" + "=" * 70)
    print("OUT-OF-SCOPE QUESTIONS")
    print("=" * 70)

    for question in OUT_OF_SCOPE_CASES:

        result = answer_question(
            question=question,
            embedding_service=embedding_service,
            vector_store=vector_store,
            deepseek_service=deepseek_service,
            top_k=TOP_K,
        )

        print("\nQuestion:", question)
        print("Generated answer:", result["answer"])

        print_sources(result["sources"])


if __name__ == "__main__":
    main()
