import os
from mistralai import Mistral
from config import API_KEY, GEN_MODEL

client = Mistral(api_key=API_KEY)

def run_mistral(user_message):
    messages = [
        {
            "role": "user", "content": user_message
        }
    ]
    chat_response = client.chat.complete(
        model=GEN_MODEL,
        messages=messages
    )
    return chat_response.choices[0].message.content
