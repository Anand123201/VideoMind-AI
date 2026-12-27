
import re
from typing import Any
import unicodedata

STOPWORDS = {
    "this", "that", "with", "from", "have", "will", "what", "when",
    "where", "which", "about", "their", "there", "they", "them",
    "then", "than", "into", "your", "does", "explain", "describe",
    "discussed", "video", "were", "been", "being", "also", "some",
    "such", "only", "very", "more", "most", "the", "and", "for",
    "are", "was", "you", "how", "why", "who", "can", "its", "not",
    "but", "each", "other", "these", "those", "basically", "just",
    "using", "used", "use", "give", "given", "provides", "provided",
    "contains", "contain", "multiple", "many",
    "several", "within", "across", "including",
    }

# English and Hindi technical vocabulary normalization
ALIASES = {
    # LangChain components
    "models": "model",
    "मॉडल": "model",
    "मॉडल्स": "model",

    "prompts": "prompt",
    "प्रॉम्स": "prompt",
    "प्रॉम्प्ट": "prompt",
    "प्रॉम्प्ट्स": "prompt",
    "प्रॉम्ट्स": "prompt",

    "chains": "chain",
    "चेन": "chain",
    "चेन्स": "chain",
    "चेंस": "chain",

    "memories": "memory",
    "मेमोरी": "memory",
    "मेमोरीज": "memory",

    "indexes": "index",
    "इंडेक्स": "index",
    "इंडेक्सेस": "index",

    "agents": "agent",
    "एजेंट": "agent",
    "एजेंट्स": "agent",

    # Structured output
    "validation": "validate",
    "validated": "validate",
    "validating": "validate",
    "वैलिडेशन": "validate",

    "dictionaries": "dictionary",
    "डिक्शनरी": "dictionary",

    "स्कीमा": "schema",
    "स्कीम": "schema",

    # General technical vocabulary
    "llms": "llm",
    "एलएलएम": "llm",
    "एलएलएम्स": "llm",

    "इनपुट": "input",
    "इनपुट्स": "input",
    "आउटपुट": "output",
    "आउटपुट्स": "output",

    "queries": "query",
    "questions": "question",
    "क्वेश्चन": "question",
    "क्वेश्चंस": "question",

    "instructions": "instruction",
    "निर्देश": "instruction",

    "messages": "message",
    "मैसेज": "message",
    "मैसेजेस": "message",
    
     # Hindi transliteration normalization
    "ओपन": "open",
    "सोर्स": "source",
    "फ्रेमवर्क": "framework",
    "एप्लीकेशन": "application",
    "एप्लीकेशंस": "application",
    "एप्लिकेशन": "application",
    "एप्लिकेशंस": "application",
}


def _canonical_token(token: str) -> str:
    token = ALIASES.get(token, token)

    if re.fullmatch(r"[a-z]+", token):
        if len(token) > 4 and token.endswith("ies"):
            token = token[:-3] + "y"
        elif len(token) > 4 and token.endswith(
            ("ches", "shes", "xes", "zes")
        ):
            token = token[:-2]
        elif len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
            token = token[:-1]

    return ALIASES.get(token, token)




def extract_keywords(text: str) -> set[str]:
    """Extract and normalize English and Hindi keywords."""

    aliases = {
        "पीडीएफ": "pdf",
        "कंपोनेंट": "component",
        "कंपोनेंट्स": "component",
        "इंटरेक्शन": "interaction",
        "इंटरेक्शंस": "interaction",
        "components": "component",
        "interactions": "interaction",
    }

    # Normalize Unicode characters before tokenization.
    text = unicodedata.normalize("NFC", text.lower())

    # Keep complete Devanagari words, including vowel signs.
    words = re.findall(
        r"[a-zA-Z]+|[\u0900-\u097F]+",
        text
    )

    normalized_words = set()

    for word in words:
        word = aliases.get(word, word)

        if word not in STOPWORDS:
            normalized_words.add(word)

    return normalized_words



def _expected_concepts(expected_keywords: list[str]) -> set[str]:
    return {
        token
        for phrase in expected_keywords
        for token in extract_keywords(phrase)
    }


def retrieval_coverage(
    retrieved_context: str,
    expected_keywords: list[str],
) -> dict[str, Any]:

    context_words = extract_keywords(retrieved_context)
    expected = _expected_concepts(expected_keywords)

    matched = expected.intersection(context_words)
    missing = expected - context_words

    score = len(matched) / len(expected) if expected else 0.0

    return {
        "score": round(score, 3),
        "matched_keywords": sorted(matched),
        "missing_keywords": sorted(missing),
        "expected_keyword_count": len(expected),
    }


def answer_support(answer: str, retrieved_context: str) -> dict[str, Any]:
    """Lexical overlap diagnostic, not a factuality metric."""

    answer_words = extract_keywords(answer)
    context_words = extract_keywords(retrieved_context)

    matched = answer_words.intersection(context_words)

    score = len(matched) / len(answer_words) if answer_words else 0.0

    return {
        "score": round(score, 3),
        "matched_word_count": len(matched),
        "answer_word_count": len(answer_words),
        "matched_terms": sorted(matched),
        "unsupported_terms": sorted(answer_words - context_words),
    }


def evaluate_test_case(
    answer: str,
    retrieved_docs: list,
    expected_keywords: list[str],
    latency_seconds: float,
) -> dict[str, Any]:

    context = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    retrieval_result = retrieval_coverage(
        context, expected_keywords
    )

    support_result = answer_support(answer, context)

    return {
        "retrieval_coverage": retrieval_result,
        "answer_support": support_result,
        "latency_seconds": round(latency_seconds, 2),
        "retrieved_chunks": len(retrieved_docs),
    }


def evaluate_answer_relevance(
    question: str,
    answer: str,
) -> dict[str, Any]:
    """Lexical relevance diagnostic, not semantic relevance."""

    question_words = extract_keywords(question)
    answer_words = extract_keywords(answer)

    matched = question_words.intersection(answer_words)

    score = len(matched) / len(question_words) if question_words else 0.0

    return {
        "score": round(score, 3),
        "matched_terms": sorted(matched),
        "question_term_count": len(question_words),
    }
