
import pytest

from rag_evaluation import (
    extract_keywords,
    retrieval_coverage,
    answer_support,
)


def test_english_keyword_extraction():
    result = extract_keywords("PDF contains multiple components")

    assert "pdf" in result
    assert "component" in result


def test_hindi_keyword_normalization():
    result = extract_keywords(
        "पीडीएफ के कई कंपोनेंट्स और इंटरेक्शंस होंगे"
    )

    assert "pdf" in result
    assert "component" in result
    assert "interaction" in result


def test_retrieval_coverage():
    context = "पीडीएफ के कई कंपोनेंट्स और इंटरेक्शंस होंगे"

    result = retrieval_coverage(
        context,
        ["PDF", "components", "interactions", "orchestration"],
    )

    assert result["score"] == 0.75
    assert result["missing_keywords"] == ["orchestration"]


def test_answer_support():
    context = "पीडीएफ के कई कंपोनेंट्स और इंटरेक्शंस होंगे"
    answer = "PDF contains multiple components and interactions"

    result = answer_support(answer, context)

    assert result["score"] == 1.0
    assert result["unsupported_terms"] == []


def test_empty_answer_support():
    result = answer_support("", "Some transcript content")

    assert result["score"] == 0.0


def test_empty_retrieval_coverage():
    result = retrieval_coverage("", ["PDF", "components"])

    assert result["score"] == 0.0
