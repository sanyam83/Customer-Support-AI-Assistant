# RAG Customer Support Assistant

A **Retrieval-Augmented Generation (RAG)** chatbot with built-in **semantic query expansion**, **automatic session handling**, **conversation logging**, and **evaluation metrics** using **RAGAS** — designed for intelligent customer support and document QA.

---

## Features

### Conversational Chat with Context
- Multi-turn chat sessions (handled automatically using `UUID` session IDs)
- Session persistence across multiple queries — no need to pass IDs manually

### Intelligent Retrieval
- **Vector-based semantic retrieval** using embeddings (FAISS or similar)
- **Query Expansion (Semantic):** expands user questions with paraphrases to improve recall

### Explainability
- Displays **which retrieved documents contributed most** to the final answer
- Logs document scores and highlights the most relevant evidence

### Evaluation
- Integrated **RAGAS** metrics:
  - Faithfulness
  - Answer Relevance
- Also supports **Recall@k** and **Precision@k** — even without ground truth
  
### Logging & Persistence
- Each interaction (input, retrieved docs, generated response, and metrics) is logged in a JSON file


---

## 🛠️ Installation

```bash
git clone https://github.com/yourusername/rag-chatbot.git
cd rag-chatbot
pip install -r requirements.txt
python app.py


