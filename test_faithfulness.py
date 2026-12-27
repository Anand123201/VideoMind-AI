
import asyncio

from ragas.metrics.collections import Faithfulness
from ragas_config import evaluator_llm


async def main():
    # Initialize Faithfulness metric
    metric = Faithfulness(llm=evaluator_llm)

    # Test question
    question = "What is LangChain?"

    # Generated answer
    answer = (
        "LangChain is a database management system "
        "created by Microsoft for storing images."
    )

    # Retrieved transcript context
    contexts = [
        "LangChain is a framework for developing applications "
        "powered by large language models."
    ]

    # RAGAS 0.4.x: pass individual arguments
    result = await metric.ascore(
        user_input=question,
        response=answer,
        retrieved_contexts=contexts
    )

    print("\n========== RAGAS EVALUATION ==========")
    print(f"Question: {question}")
    print(f"Faithfulness Score: {result.value:.4f}")
    print("======================================")


if __name__ == "__main__":
    asyncio.run(main())
