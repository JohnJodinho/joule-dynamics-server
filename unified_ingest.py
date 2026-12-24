"""
unified_ingest.py
─────────────────
Idempotent synchronization of methodology documents and remote Supabase embeddings.
"""

import json
import os
import uuid
from services.embedding_service import embed_texts
from supabase import create_client, Client
from config import SUPABASE_SERVICE_ROLE_KEY, SUPABASE_URL
from services.observability import setup_logger

logger = setup_logger(__name__)


def _fetch_remote_kb(supabase: Client) -> dict:
    """Fetches existing records from Supabase re_knowledge_base indexed by section title."""
    try:
        remote_res = supabase.table("re_knowledge_base").select(
            "id, section_title, chunk_content").execute()
        return {row["section_title"]: row for row in (remote_res.data or [])}
    except Exception as e:
        logger.error(
            f"Failed to fetch existing records from Supabase re_knowledge_base: {e}")
        return {}


def _insert_chunk(supabase: Client, title: str, content: str, vector: list[float]) -> bool:
    """Computes embedding and inserts a new chunk into re_knowledge_base."""
    logger.info(f"Adding new chunk: {title}")
    deterministic_id = str(uuid.uuid5(uuid.NAMESPACE_URL, title))
    payload = {
        "id": deterministic_id,
        "section_title": title,
        "chunk_content": content,
        "embedding": vector,
    }
    try:
        supabase.table("re_knowledge_base").insert(payload).execute()
        return True
    except Exception as e:
        logger.error(f"Failed to insert {title}: {e}")
        return False


def _update_chunk(supabase: Client, title: str, content: str, vector: list[float]) -> bool:
    """Recomputes embedding and updates an existing chunk in re_knowledge_base."""
    logger.info(f"Updating modified chunk: {title}")
    payload = {
        "chunk_content": content,
        "embedding": vector,
    }
    try:
        supabase.table("re_knowledge_base").update(
            payload).eq("section_title", title).execute()
        return True
    except Exception as e:
        logger.error(f"Failed to update {title}: {e}")
        return False


def _cleanup_remote_orphans(supabase: Client, remote_data: dict, local_titles: set) -> int:
    """Deletes deprecated records from Supabase that no longer exist locally."""
    deleted_count = 0
    for remote_title, remote_row in remote_data.items():
        if remote_title not in local_titles:
            logger.info(
                f"Deleting deprecated chunk from Supabase: {remote_title}")
            try:
                supabase.table("re_knowledge_base").delete().eq(
                    "id", remote_row["id"]).execute()
                deleted_count += 1
            except Exception as e:
                logger.error(f"Failed to delete orphan {remote_title}: {e}")
    return deleted_count


def reconcile_real_estate_kb(supabase: Client, methodology_docs: list) -> dict:
    """Performs 3-way idempotent reconciliation of methodology docs against Supabase."""
    stats = {"added": 0, "updated": 0, "deleted": 0, "unchanged": 0}
    remote_data = _fetch_remote_kb(supabase)
    local_titles = set()
    changed_docs = []

    for doc in methodology_docs:
        title = doc.get("section_title")
        content = doc.get("chunk_content")
        if title:
            local_titles.add(title)
        if not title or not content:
            continue

        remote_row = remote_data.get(title)
        if remote_row is None:
            changed_docs.append((doc, "added"))
        elif remote_row.get("chunk_content", "").strip() != content.strip():
            changed_docs.append((doc, "updated"))
        else:
            stats["unchanged"] += 1

    if changed_docs:
        vectors = embed_texts(
            [doc["chunk_content"] for doc, _ in changed_docs],
            normalize_embeddings=False,
        )
        for (doc, action), vector in zip(changed_docs, vectors):
            title = doc["section_title"]
            content = doc["chunk_content"]
            vector_list = vector.tolist()
            if action == "added":
                succeeded = _insert_chunk(
                    supabase, title, content, vector_list)
            else:
                succeeded = _update_chunk(
                    supabase, title, content, vector_list)
            if succeeded:
                stats[action] += 1

    stats["deleted"] = _cleanup_remote_orphans(
        supabase, remote_data, local_titles)
    logger.info(f"Reconciliation complete: {stats}")
    return stats


def _load_methodology_docs() -> list:
    """Loads methodology_kb.json if the file is present."""
    if not os.path.exists("methodology_kb.json"):
        return []
    try:
        with open("methodology_kb.json", "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"Failed to read methodology_kb.json: {e}")
        return []


def ensure_ingested():
    """Synchronizes methodology documents and their vectors to Supabase."""
    logger.info("Verifying ingestion state...")
    methodology_docs = _load_methodology_docs()
    supabase: Client = create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)
    reconcile_real_estate_kb(supabase, methodology_docs)


if __name__ == "__main__":
    ensure_ingested()
