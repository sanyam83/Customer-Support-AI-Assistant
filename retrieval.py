from ingestion import get_chroma_client
from config import EMBEDDING_MODEL, EMBED_SENTENCE_MODEL, API_KEY, GEN_MODEL
from chromadb.utils import embedding_functions
from mistralai import Mistral
from typing import List
import numpy as np

def get_collection(db_name="support_tweets"):
    client = get_chroma_client()
    return client.get_collection(
        name=db_name,
        embedding_function=embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBEDDING_MODEL
        )
    )

# def retrieve(query, k=3):
#     collection = get_collection()
#     query_emb = EMBED_SENTENCE_MODEL.encode([query], normalize_embeddings=True)
#     results = collection.query(query_embeddings=query_emb, n_results=k)

#     return [
#         {
#             "input": doc,
#             "response": meta.get("response"),
#             "score": 1-dist
#         }
#         for doc, meta, dist in zip(
#             results["documents"][0],
#             results["metadatas"][0],
#             results["distances"][0]
#         )
#     ]

client = Mistral(api_key=API_KEY)

def get_collection(db_name="support_tweets"):
    client_chroma = get_chroma_client()
    return client_chroma.get_collection(
        name=db_name,
        embedding_function=embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBEDDING_MODEL
        )
    )

def expand_query_mistral(query: str, n: int = 3) -> list:
    prompt = f"""Generate {n} alternative phrasings of the following customer query:
'{query}'
Keep them short, natural, and semantically equivalent.
Return each on a new line."""
    
    completion = client.chat.complete(
        model=GEN_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
    )

    expansions = completion.choices[0].message.content.split("\n")
    expansions = [e.strip("-• ") for e in expansions if e.strip()]
    return [query] + expansions[:n]


def retrieve(query: str, k: int = 5, top_n: int = 10) -> List[dict]:
    collection = get_collection()

    expanded_queries = expand_query_mistral(query)
    print(f"\nExpanded Queries: {expanded_queries}")

    expanded_embs = EMBED_SENTENCE_MODEL.encode(expanded_queries, normalize_embeddings=True)
    combined_emb = np.mean(expanded_embs, axis=0, keepdims=True)

    results = collection.query(
        query_embeddings=combined_emb,
        n_results=top_n,
        include=["documents", "metadatas", "distances"]
    )

    docs = []
    for idx, doc, meta, dist in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        docs.append({
            "id": idx,
            "input": doc,
            "response": meta.get("response"),
            "score": 1 - dist,
        })

    top_docs = sorted(docs, key=lambda x: x["score"], reverse=True)[:k]
    print(f"\nRetrieved {len(top_docs)} Docs\n")
    return top_docs
