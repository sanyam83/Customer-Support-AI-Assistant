import tqdm
import chromadb
from chromadb.utils import embedding_functions
from config import CHROMA_DB_DIR, EMBEDDING_MODEL

def get_chroma_client():
    return chromadb.PersistentClient(path=CHROMA_DB_DIR)

def ingest_data(inputs, outputs, db_name="support_tweets", batch_size=500):
    client = get_chroma_client()
    collection = client.get_or_create_collection(
        name=db_name,
        embedding_function=embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBEDDING_MODEL,
        )
    )

    for i in tqdm.tqdm(range(0, len(inputs), batch_size)):
        batch_inputs = inputs[i:i+batch_size]
        batch_outputs = outputs[i:i+batch_size]
        ids = [str(j) for j in range(i, i+len(batch_inputs))]
        metadatas = [{"response": out} for out in batch_outputs]

        collection.add(documents=batch_inputs, ids=ids, metadatas=metadatas)

    print(f"Ingestion Completed.")
