import json
import os
from typing import List, Tuple
import faiss
import numpy as np
from openai import OpenAI
import env


TRANSCRIPTS_DIR = os.path.join(os.getcwd(), 'transcripts')
LINES_PER_CHUNK = 32
LINES_OVERLAP = 4


client = OpenAI(api_key=env.OPENAI_API_KEY)


def load_and_chunk_file(file_path:str, file_index:int) -> List[str]:
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    chunk_boundaries: List[Tuple[int, int]] = []
    for i in range(0, len(lines), LINES_PER_CHUNK):
        minimum_line_num = max(0, i-LINES_PER_CHUNK-LINES_OVERLAP)
        maximum_line_num = min(i+1, i+LINES_OVERLAP+1)
        if maximum_line_num - minimum_line_num == 1:
            continue
        entry = (minimum_line_num, maximum_line_num)
        chunk_boundaries.append(entry)

    chunks = []
    for start_line, end_line in chunk_boundaries:
        text = ' '.join(lines[start_line: end_line])
        text_cleaned = text.encode('ascii', errors='ignore').decode('ascii').replace('\n', '')
        chunks.append(text_cleaned)
    return chunks


all_chunks = []
for i,filename in enumerate(os.listdir(TRANSCRIPTS_DIR)):
    print(f"Chunking {filename}")
    filepath = os.path.join(TRANSCRIPTS_DIR, filename)
    file_chunks = load_and_chunk_file(filepath, i)
    all_chunks.extend(file_chunks)

print(f"Created {len(all_chunks)} chunks")


CHUNKS_PARTITION_SIZE = 100
partition_embeddings:List[np.ndarray] = []

for i in range(0, len(all_chunks), CHUNKS_PARTITION_SIZE):
    max_index = min(len(all_chunks), i+CHUNKS_PARTITION_SIZE)
    partition = all_chunks[i:max_index]
    print(f"Embedding partition {i}-{max_index}")
    response = client.embeddings.create(
        input = partition,
        model = env.EMBEDDING_MODEL,
    )
    embeddings = np.array([d.embedding for d in response.data], dtype='float32')
    partition_embeddings.append(embeddings)

all_embeddings = np.concatenate(partition_embeddings)
dim = all_embeddings.shape[1]

base_index = faiss.IndexFlatL2(dim)
index_with_metadata = faiss.IndexIDMap(base_index)
ids = np.arange(0, len(all_embeddings))
index_with_metadata.add_with_ids(all_embeddings, ids)

chunk_store = {int(id_): chunk_text for id_, chunk_text in zip(ids, all_chunks)}


print(f"Writing vectorstore")
faiss.write_index(index_with_metadata, 'index.faiss')
with open('chunk_store.json', 'w') as f:
    json.dump(chunk_store, f)
