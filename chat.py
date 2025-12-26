import json
from openai import OpenAI
import faiss
import numpy as np
import env


K_VALUE = 18
query = input('Query? >> ')


print(f"Loading vectorstore")
index:faiss.IndexFlatL2 = faiss.read_index('index.faiss')
with open('chunk_store.json', 'r') as f:
    chunk_store:dict = json.load(f)
    chunk_store = {int(k):v for k,v in chunk_store.items()}


print(f"Embedding query")
client = OpenAI(api_key=env.OPENAI_API_KEY)
response = client.embeddings.create(
    input = query,
    model = env.EMBEDDING_MODEL,
)
embedding_vector = np.array(response.data[0].embedding, dtype='float32').reshape(1, -1)


print(f"Retrieving context")
distances, ids = index.search(embedding_vector, k=K_VALUE)
chunk_texts = [chunk_store[int(id_)] for id_ in ids[0]]


print(f"Answering question")
system_prompt = """
You are a HermitCraft knowledge bot.
You are provided with chunks of text from the user's vectorstore.
Your purpose is to answer questions based on the provided text.
If the text does not contain the answer, you MUST say that you do not know the answer.
"""
context = '\n---\n'.join([f"Chunk #{i+1}: {text}" for i,text in enumerate(chunk_texts)])
messages = [
    {"role":"system", "content":system_prompt},
    {"role":"system", "content":context},
    {"role":"user", "content": query},
]
response = client.chat.completions.create(
    messages = messages,
    model = env.CHAT_MODEL,
)
bot_response = response.choices[0].message.content


print(f"Answer >> {bot_response}")
