import os
from dotenv import load_dotenv

from ragas_evaluation import (
    create_ragas_metrics,
    run_ragas_evaluation,
)

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError("GOOGLE_API_KEY not found")

faithfulness, answer_relevancy = create_ragas_metrics(api_key)

question = "What is LangChain?"

answer = (
    "LangChain is a framework used to build applications "
    "powered by large language models."
)

retrieved_contexts = [
    "LangChain is a framework for developing applications "
    "powered by language models. It provides components "
    "for prompts, models, chains, and retrieval."
]

result = run_ragas_evaluation(
    question,
    answer,
    retrieved_contexts,
    faithfulness,
    answer_relevancy,
)

print("\nRAGAS Evaluation Results")
print("------------------------")
print("Faithfulness:", result["faithfulness"])
print("Answer Relevancy:", result["answer_relevancy"])