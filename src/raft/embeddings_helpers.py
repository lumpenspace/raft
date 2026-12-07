"""
This module provides helper functions for working with embeddings.
"""

import hashlib
import json
import os
from typing import Dict, Any, List
from chromadb import PersistentClient
from openai import OpenAI

from . import hx
from .sources import date_num
from .project import DatasetLike, dataset_paths

# Any model behind an OpenAI-compatible endpoint works (OPENAI_BASE_URL
# pointed at ollama, say, with RAFT_EMBEDDING_MODEL=nomic-embed-text);
# one collection must keep one model, since vectors are only comparable
# within it.
EMBEDDING_MODEL = os.environ.get("RAFT_EMBEDDING_MODEL", "text-embedding-ada-002")

_client = None


def _embedding_model() -> str:
    return os.environ.get("RAFT_EMBEDDING_MODEL", EMBEDDING_MODEL)


def _get_client() -> OpenAI:
    """
    The embeddings client. RAFT_EMBEDDING_BASE_URL / RAFT_EMBEDDING_API_KEY
    let embeddings live on a different server than the chat models (an
    ollama next to an mlx_lm.server, say); unset, the OpenAI defaults apply.
    """
    global _client
    if _client is None:
        _client = OpenAI(
            base_url=os.environ.get("RAFT_EMBEDDING_BASE_URL") or None,
            api_key=os.environ.get("RAFT_EMBEDDING_API_KEY") or None,
        )
    return _client


def get_embedding(text: str) -> List[float]:
    """
    Get the embedding for a given text using OpenAI's API.

    Args:
        text (str): The text to embed.

    Returns:
        List[float]: The embedding vector.
    """
    embedding_object = _get_client().embeddings.create(
        input=text, model=_embedding_model()
    )
    embedding_vector = embedding_object.data[0].embedding
    return embedding_vector


def get_embeddings_batch(texts: List[str]) -> List[List[float]]:
    """
    Embed a batch of texts in a single API call, falling back to
    per-item calls if the endpoint rejects batch input.
    """
    if not texts:
        return []
    if len(texts) == 1:
        return [get_embedding(texts[0])]
    try:
        response = _get_client().embeddings.create(
            input=texts, model=_embedding_model()
        )
        ordered = sorted(response.data, key=lambda item: item.index)
        return [item.embedding for item in ordered]
    except Exception:
        return [get_embedding(t) for t in texts]


def _chunk_id(metadata: Dict[str, Any]) -> str:
    """Collision-free chunk ID keyed on source URL/title and part number."""
    source = str(metadata.get("url") or metadata.get("title") or "")
    part = str(metadata.get("part") or "1")
    digest = hashlib.sha1(f"{source}\0{part}".encode("utf-8")).hexdigest()[:16]
    return f"doc_{digest}_p{part}"


def store_exchange_embedding(
    exchange: Dict[str, Any], dataset: DatasetLike, metadata: Dict[str, Any], embedding: List[float]
) -> None:
    """
    Remember one exchange as a conversation memory: the question and the
    persona's answer, dated, so later conversations can recall it (the
    earlier-writings filter applies to it like to any document).
    """
    question = exchange.get("question", "")
    answer = exchange.get("answer", "")
    participants = metadata.get("participants") or {}
    q_name = participants.get("q", "Q") if isinstance(participants, dict) else "Q"
    a_name = participants.get("a", "A") if isinstance(participants, dict) else "A"
    document = f"{q_name}: {question}\n{a_name}: {answer}" if answer else question

    url = str(metadata.get("url", ""))
    digest = hashlib.sha1(f"{url}\0{question}\0{answer}".encode("utf-8")).hexdigest()[:24]
    id = f"ex_{digest}"

    paths = dataset_paths(dataset)
    paths.chroma_path.mkdir(parents=True, exist_ok=True)
    chroma_client = PersistentClient(path=str(paths.chroma_path))
    collection = chroma_client.get_or_create_collection(paths.collection)

    meta: Dict[str, Any] = {
        k: v for k, v in metadata.items() if isinstance(v, (str, int, float, bool))
    }
    if isinstance(participants, dict):
        meta["participants"] = ", ".join(str(v) for v in participants.values())
    meta["kind"] = "exchange"
    # Comparable date for the earlier-writings-only retrieval filter.
    meta["date_num"] = date_num(meta.get("date"))
    collection.upsert(ids=id, embeddings=embedding, documents=document, metadatas=meta)


def store_grounding_embeddings(
    dataset: DatasetLike,
    batch_size: int | None = None,
    force: bool = False,
) -> int:
    """
    Store grounding embeddings for a given dataset, in batches, skipping
    chunks already stored with ``date_num`` unless ``force=True``.

    Returns:
        int: Number of newly embedded/upserted chunks.
    """
    paths = dataset_paths(dataset)
    paths.chroma_path.mkdir(parents=True, exist_ok=True)
    chroma_client = PersistentClient(path=str(paths.chroma_path))
    collection = chroma_client.get_or_create_collection(paths.collection)

    resolved_batch = max(
        1,
        batch_size
        if batch_size is not None
        else int(os.environ.get("RAFT_EMBED_BATCH_SIZE", "64")),
    )

    sourcefile = paths.chunks_path
    rows: List[tuple[str, Dict[str, Any], str]] = []
    with sourcefile.open("r") as f:
        for line in f:
            if not line.strip():
                continue
            metadata, document = json.loads(line)
            metadata["date_num"] = date_num(metadata.get("date"))
            rows.append((_chunk_id(metadata), metadata, document))

    if not rows:
        hx.warn(f"no chunks found in {sourcefile}")
        return 0

    already_dated: set[str] = set()
    if not force:
        existing = collection.get(include=["metadatas"])
        for cid, cmeta in zip(
            existing.get("ids") or [],
            existing.get("metadatas") or [],
        ):
            if isinstance(cmeta, dict) and "date_num" in cmeta:
                already_dated.add(cid)

    pending = [row for row in rows if row[0] not in already_dated]
    if not pending:
        hx.ok(f"all {len(rows)} chunk(s) already embedded in {paths.chroma_path}")
        return 0

    skipped = len(rows) - len(pending)
    if skipped:
        hx.say(f"skipping {skipped} already-embedded chunk(s)")

    hx.step(f"embedding {len(pending)} chunk(s) in batches of {resolved_batch}")
    embedded = 0
    for start in range(0, len(pending), resolved_batch):
        batch = pending[start : start + resolved_batch]
        ids = [row[0] for row in batch]
        metadatas = [row[1] for row in batch]
        documents = [row[2] for row in batch]
        vectors = get_embeddings_batch(documents)
        collection.upsert(
            ids=ids,
            embeddings=vectors,
            documents=documents,
            metadatas=metadatas,
        )
        embedded += len(batch)
        hx.say(f"  {embedded}/{len(pending)} chunk(s) stored")
    hx.ok(f"embedded {embedded} chunk(s) into {paths.chroma_path}")
    return embedded
