
'''from langchain_core.documents import Document
from hybrid_retrieval import create_bm25_index, bm25_search


documents = [
    Document(page_content="LangChain is an open-source framework for building LLM applications."),
    Document(page_content="FAISS is a vector database used for similarity search."),
    Document(page_content="LangChain एक ओपन सोर्स फ्रेमवर्क है जिससे LLM applications बनाई जाती हैं।"),
    Document(page_content="Retrieval Augmented Generation combines retrieval with language models."),
]

bm25_index = create_bm25_index(documents)
from hybrid_retrieval import tokenize_text

print("English query tokens:", tokenize_text("What is LangChain?"))
print("English document tokens:", tokenize_text(documents[0].page_content))

print("English BM25 scores:", bm25_index.get_scores(
    tokenize_text("What is LangChain?")
))

questions = [
    "What is LangChain?",
    "LangChain क्या है?",
]

for question in questions:
    results = bm25_search(
        bm25_index,
        documents,
        question,
        top_k=2,
    )

    print("\nQuestion:", question)

    for index, doc in enumerate(results, start=1):
        print(f"\nResult {index}:")
        print(doc.page_content)'''
        
        
from langchain_core.documents import Document
from hybrid_retrieval import reciprocal_rank_fusion


# Create sample documents
doc_a = Document(page_content="Document A")
doc_b = Document(page_content="Document B")
doc_c = Document(page_content="Document C")


# Simulated BM25 ranking
bm25_results = [doc_a, doc_b, doc_c]

# Simulated FAISS ranking
faiss_results = [doc_b, doc_c, doc_a]


# Apply Reciprocal Rank Fusion
hybrid_results = reciprocal_rank_fusion(
    [bm25_results, faiss_results]
)


print("\nRRF Combined Ranking:")

for rank, doc in enumerate(hybrid_results, start=1):
    print(f"Rank {rank}: {doc.page_content}")