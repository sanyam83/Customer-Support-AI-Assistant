from retrieval import retrieve
from generator import run_mistral
from langchain.memory import ConversationBufferMemory

session_memories = {}

def generate_answer(query, session_id: str, k=3):
    if session_id not in session_memories:
        session_memories[session_id] = ConversationBufferMemory(
            memory_key="chat_history", return_messages=True
        )

    memory = session_memories[session_id]

    docs = retrieve(query, k=k)
    print("Retrieval Done")
    print("*" * 50)
    print(docs)

    context = "\n\n".join(
        [f"Example {i+1}:\nCustomer: {d['input']}\nAgent: {d['response']}"
         for i, d in enumerate(docs)]
    )

    chat_history = memory.load_memory_variables({})["chat_history"]
    history_text = "\n".join([f"{m.type}: {m.content}" for m in chat_history]) if chat_history else ""

    prompt = f"""ROLE: You are a helpful and professional customer support assistant.

TASK:
1. Answer the customer’s question directly and clearly first, using only the retrieved examples and chat history.
3. If the answer requires clarification, ask one clear follow-up question**.
4. Use retrieved examples only as reference; do not repeat them unless necessary.
5. Maintain a friendly and professional tone.
6. You are answering directly to the customer.

Chat History:
{history_text}

Retrieved Agent Examples (similar queries):
{context}

Customer Question:
{query}

(give a clear and direct answer first, then optionally provide additional context or next steps) Agent Answer:"""

    print(prompt)
    answer = run_mistral(prompt)

    memory.save_context({"input": query}, {"output": answer})

    return {"answer": answer, "retrieved": docs}
