from fastapi import FastAPI, Query
import uuid
import json
import os
from datetime import datetime
import uvicorn
from rag import generate_answer
from eval import evaluate_rag
import numpy as np
from rag import session_memories


app = FastAPI()
user_memories = {}

def convert_to_python(obj):
    if isinstance(obj, dict):
        return {k: convert_to_python(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_python(x) for x in obj]
    elif isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    else:
        return obj

LOG_FILE = "chat_logs.json"

def save_interaction(session_id, question, answer, retrieved, evaluation):
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, "r") as f:
            logs = json.load(f)
    else:
        logs = {}

    if session_id not in logs:
        logs[session_id] = []

    logs[session_id].append({
        "timestamp": datetime.now().isoformat(),
        "question": question,
        "answer": answer,
        "retrieved": retrieved,
        "evaluation": evaluation
    })

    with open(LOG_FILE, "w") as f:
        json.dump(logs, f, indent=2)



@app.post("/ask")
def ask_question(
    question: str = Query(..., description="User question"),
    session_id: str = Query(None, description="Optional session ID"),
):
    if not session_id:
        session_id = str(uuid.uuid4())

    result = generate_answer(question, session_id=session_id, k=5)

    eval_metrics = evaluate_rag(
        query=question,
        generated_answer=result["answer"],
        retrieved_docs=result["retrieved"]
    )

    return convert_to_python({
        "session_id": session_id,
        "answer": result["answer"],
        "retrieved": result["retrieved"],
        "evaluation": eval_metrics
    })

@app.delete("/clear_chat")
def clear_chat():
    if not session_memories:
        return {"status": "no active session"}

    current_session_id = list(session_memories.keys())[-1]
    del session_memories[current_session_id]

    return {"status": "cleared", "session_id": current_session_id}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, timeout_keep_alive=60)
