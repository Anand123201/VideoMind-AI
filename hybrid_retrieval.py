import re
from rank_bm25 import BM25Plus
from langchain_core.documents import Document


def tokenize_text(text: str) -> list[str]:
    """Convert text into clean lowercase tokens."""
    text = text.lower()

    tokens = re.findall(r"[a-z0-9]+|[\u0900-\u097f]+", text)

    return tokens


def create_bm25_index(documents: list[Document]):
    """Create a BM25 index from retrieved documents."""

    tokenized_documents = [
        tokenize_text(doc.page_content)
        for doc in documents
    ]

    return BM25Plus(tokenized_documents)


def bm25_search(
    bm25_index,
    documents: list[Document],
    query: str,
    top_k: int = 4,
) -> list[Document]:
    """Retrieve the most relevant documents using BM25."""

    tokenized_query = tokenize_text(query)

    scores = bm25_index.get_scores(tokenized_query)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True,
    )

    return [
        documents[index]
        for index in ranked_indices[:top_k]
        if scores[index] > 0
    ]
    
    
def reciprocal_rank_fusion(
    ranked_results: list[list[Document]],
    k: int = 60,
    top_k: int = 4,
) -> list[Document]:
    """Combine multiple ranked document lists using RRF."""

    rrf_scores = {}
    document_lookup = {}

    for result_list in ranked_results:
        for rank, doc in enumerate(result_list, start=1):

            doc_key = (
                doc.metadata.get("video_id"),
                doc.metadata.get("chunk_id"),
                doc.page_content,
            )

            rrf_scores[doc_key] = (
                rrf_scores.get(doc_key, 0) + 1 / (k + rank)
            )

            document_lookup[doc_key] = doc

    sorted_keys = sorted(
        rrf_scores,
        key=lambda key: rrf_scores[key],
        reverse=True,
    )

    return [
    document_lookup[key]
    for key in sorted_keys[:top_k]
    ]
    
    
    