
import os
import asyncio

from google import genai
from openai import AsyncOpenAI

from ragas.llms import llm_factory
from ragas.embeddings import GoogleEmbeddings
from ragas.metrics.collections import Faithfulness, AnswerRelevancy
from ragas.metrics.collections import (
    ContextPrecisionWithReference,
    ContextRecall,
)

def create_ragas_metrics(
    api_key: str,
    chat_model: str = "gemini-3.5-flash-lite",
    embedding_model: str = "gemini-embedding-001",
):
    """
    Create RAGAS metrics using Google Gemini.
    """

    if not api_key:
        raise ValueError("Google API key is missing.")

    # Gemini asynchronous client
    client = AsyncOpenAI(
    api_key=api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    timeout=120.0,
    max_retries=2,
    )

    # Initialize RAGAS evaluator
    evaluator_llm = llm_factory(
        model=chat_model,
        provider="openai",
        client=client,
        adapter="instructor",
        temperature=0,
        max_tokens=4096,
    )

    # Native Google embeddings
    google_client = genai.Client(api_key=api_key)

    evaluator_embeddings = GoogleEmbeddings(
        client=google_client,
        model=embedding_model,
    )

    faithfulness = Faithfulness(llm=evaluator_llm)

    answer_relevancy = AnswerRelevancy(
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
    )

    context_precision = ContextPrecisionWithReference(
        llm=evaluator_llm,
    )

    context_recall = ContextRecall(
        llm=evaluator_llm,
    )

    return (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
    )


async def evaluate_with_ragas(
    question: str,
    answer: str,
    retrieved_contexts: list[str],
    reference: str,
    faithfulness_metric,
    relevance_metric,
    context_precision_metric,
    context_recall_metric,
):
    """
    Evaluate one RAG answer using four RAGAS metrics.
    """

    faithfulness_result = await faithfulness_metric.ascore(
        user_input=question,
        response=answer,
        retrieved_contexts=retrieved_contexts,
    )

    relevance_result = await relevance_metric.ascore(
        user_input=question,
        response=answer,
    )

    precision_result = await context_precision_metric.ascore(
        user_input=question,
        retrieved_contexts=retrieved_contexts,
        reference=reference,
    )

    recall_result = await context_recall_metric.ascore(
        user_input=question,
        retrieved_contexts=retrieved_contexts,
        reference=reference,
    )

    return {
        "faithfulness": float(faithfulness_result.value),
        "answer_relevancy": float(relevance_result.value),
        "context_precision": float(precision_result.value),
        "context_recall": float(recall_result.value),
    }


def run_ragas_evaluation(
    question: str,
    answer: str,
    retrieved_contexts: list[str],
    reference: str,
    faithfulness_metric,
    relevance_metric,
    context_precision_metric,
    context_recall_metric,
):
    """
    Synchronous helper for Streamlit.
    """

    return asyncio.run(
        evaluate_with_ragas(
            question=question,
            answer=answer,
            retrieved_contexts=retrieved_contexts,
            reference=reference,
            faithfulness_metric=faithfulness_metric,
            relevance_metric=relevance_metric,
            context_precision_metric=context_precision_metric,
            context_recall_metric=context_recall_metric,
        )
    )


def run_ragas_batch_evaluation(
    evaluation_cases: list[dict],
    faithfulness_metric,
    relevance_metric,
    context_precision_metric,
    context_recall_metric,
):
    """
    Evaluate multiple questions using one event loop.
    """

    async def evaluate_all():
        results = []

        for case in evaluation_cases:

            if not case["retrieved_contexts"]:
                results.append({
                    "faithfulness": 0.0,
                    "answer_relevancy": 0.0,
                    "context_precision": 0.0,
                    "context_recall": 0.0,
                })
                continue

            score = await evaluate_with_ragas(
                question=case["question"],
                answer=case["answer"],
                retrieved_contexts=case["retrieved_contexts"],
                reference=case["reference"],
                faithfulness_metric=faithfulness_metric,
                relevance_metric=relevance_metric,
                context_precision_metric=context_precision_metric,
                context_recall_metric=context_recall_metric,
            )

            results.append(score)

        return results

    return asyncio.run(evaluate_all())
