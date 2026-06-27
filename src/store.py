import hashlib
import uuid
from collections import defaultdict

from pathlib import Path
from loguru import logger
import json
import re


from langchain_community.document_loaders.pdf import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels


@lru_cache(maxsize=1) #to avoid init embedding many times

def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": "cuda"},
        encode_kwargs={"normalize_embeddings": True},
    )

@lru_cache(maxsize=1) #to avoid init Qdrant many times
def get_client() -> QdrantClient:  #connect to Qdrant 
    return QdrantClient(path=str(settings.storage_dir)) 

def ensure_collection(recreate: bool = False): #before store the data, check whether the collection exist in Qdrant 
    client = get_client()
    if recreate and client.collection_exists(settings.qdrant_collection):
        client.delete_collection(settings.qdrant_collection)

    if not client.collection_exists(settings.qdrant_collection):
        dim = len(get_embeddings().embed_query("test")) 
        client.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config=qmodels.VectorParams(
                size=dim, distance=qmodels.Distance.COSINE),
        )

def get_vector_store():
    return QdrantVectorStore(
        client=get_client(),
        collection_name=settings.qdrant_collection,
        embedding=get_embeddings(),
    )

def save_and_ingest_pdf(file_bytes, filename):
    path = Path(file_path)
    ensure_collection(recreate=False)
    chunks = build_chunks([path])
    if not chunks:
        return 0

    ids = [str(uuid.uuid5(uuid.NAMESPACE_DNS, c.metadata["chunk_id"]))
        for c in chunks]
    get_vector_store().add_documents(chunks, ids=ids)
    logger.info(f"Saved {len(chunks)} chunks from {path.name}")


    return len(chunks)