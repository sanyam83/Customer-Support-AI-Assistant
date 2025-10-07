import os
import typing as t
from datasets import Dataset

from langchain_mistralai.chat_models import ChatMistralAI
from langchain.schema import HumanMessage

from ragas import evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.metrics import faithfulness, answer_relevancy

from langchain_community.embeddings import HuggingFaceEmbeddings


os.environ["MISTRAL_API_KEY"] = "sm6QcBtoJvY7QptW0LGYSUlGS3ivduEc"

chat_mistral = ChatMistralAI(
    model="mistral-small-2506",
    temperature=0.0,
    max_retries=2
)

wrapped_llm = LangchainLLMWrapper(chat_mistral)

hf_embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
wrapped_embeddings = LangchainEmbeddingsWrapper(hf_embeddings)


metrics = [faithfulness, answer_relevancy]


def precision_at_k(retrieved_docs, threshold=0.5):
    relevant = [doc for doc in retrieved_docs if doc["score"] >= threshold]
    return len(relevant) / len(retrieved_docs) if retrieved_docs else 0.0

def recall_at_k(retrieved_docs, all_docs, threshold=0.5):
    relevant_total = [doc for doc in all_docs if doc["score"] >= threshold]
    relevant_retrieved = [doc for doc in retrieved_docs if doc["score"] >= threshold]
    return len(relevant_retrieved) / len(relevant_total) if relevant_total else 0.0

def evaluate_rag(query, generated_answer, retrieved_docs, all_docs=None):
    """
    Evaluates a RAG-generated answer using RAGAS metrics (LLM-based)
    + IR metrics (precision@k, recall@k)
    """
    dataset = Dataset.from_dict({
        "question": [query],
        "answer": [generated_answer],
        "contexts": [[doc["response"] for doc in retrieved_docs]]
    })
    from dataclasses import asdict

    ragas_result = evaluate(dataset=dataset, metrics=metrics, llm=wrapped_llm, embeddings=wrapped_embeddings)
    print(ragas_result)
    ragas_result_dict = asdict(ragas_result)
    ragas_result_dict["precision@k"] = precision_at_k(retrieved_docs)
    ragas_result_dict["recall@k"] = recall_at_k(retrieved_docs, all_docs if all_docs else retrieved_docs)

    return ragas_result_dict