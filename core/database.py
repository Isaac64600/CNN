import numpy as np

import chromadb

from core import config

IMAGE_COLLECTION = "wound_images"
TEXT_COLLECTION = "medical_knowledge"
_MAX_BATCH = 5000


def get_client(persist_directory=None):
    if persist_directory is None:
        persist_directory = str(config.PROJECT_ROOT / "chroma_db")
    return chromadb.PersistentClient(path=persist_directory)


def get_or_create_image_collection(client):
    return client.get_or_create_collection(
        name=IMAGE_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )


def index_embeddings(collection, embeddings, metadatas, ids):
    embeddings = _to_list_of_lists(embeddings)
    if not (len(embeddings) == len(metadatas) == len(ids)):
        raise ValueError(
            f"Length mismatch: {len(embeddings)} embeddings, "
            f"{len(metadatas)} metadatas, {len(ids)} ids must all be equal."
        )

    for start in range(0, len(ids), _MAX_BATCH):
        end = start + _MAX_BATCH
        collection.add(
            embeddings=embeddings[start:end],
            metadatas=metadatas[start:end],
            ids=ids[start:end],
        )
    return len(ids)


def search_similar(collection, query_embedding, k=None):
    if k is None:
        k = config.TOP_K_SIMILAR

    query = _to_list_of_lists(query_embedding)
    if len(query) != 1:
        query = [np.asarray(query_embedding, dtype=np.float32).ravel().tolist()]

    n_results = min(k, max(collection.count(), 1))
    result = collection.query(
        query_embeddings=query,
        n_results=n_results,
        include=["metadatas", "distances"],
    )

    metadatas = result["metadatas"][0]
    distances = result["distances"][0]
    return [(meta, 1.0 - float(dist)) for meta, dist in zip(metadatas, distances)]


def get_or_create_text_collection(client):
    return client.get_or_create_collection(
        name=TEXT_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )


def _to_list_of_lists(embeddings):
    arr = np.asarray(embeddings, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    return arr.tolist()
