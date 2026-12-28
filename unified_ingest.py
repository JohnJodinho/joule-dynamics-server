"""
unified_ingest.py
─────────────────
Idempotent synchronization of methodology documents and remote Supabase embeddings.

Embedding model (Phase 7): bge-base-768-v1, 768 dims, one model for every
caller. Ingest embeds with input_type "document" and the real estate
normalize flag from config. Section size limit: 1000 characters per
section with 100 characters of overlap; longer sections are split into
overlapping chunks with derived titles before embedding. No section in
methodology_kb.json exceeds the limit today, so the limit is a guard.

Forced re-embed (Phase 7 migration): run `python unified_ingest.py
--force` once, after the vector(768) column change is applied and the
Phase 7 backend is deployed, to re-embed all 33 sections at 768 dims.
"""

import argparse
import json
import os
import uuid
from pathlib import Path

from services.embedding_service import embed_texts, stored_embedding_dims
from supabase import create_client, Client
import config
from config import SUPABASE_SERVICE_ROLE_KEY, SUPABASE_URL
from services.observability import setup_logger

logger = setup_logger(__name__)

_KB_PATH = Path(__file__).resolve().parent / "methodology_kb.json"
# Phase 7, BE-08: section size limit in characters, with overlap.
_SECTION_MAX_CHARS = 1000
_SECTION_OVERLAP_CHARS = 100
# BGE allows at most 4 texts per embedding request.
_EMBED_BATCH_SIZE = 4


def _split_section(title: str, content: str) -> list:
    """Splits one section into chunks of at most 1000 chars, 100 overlap.

    Short sections pass through unchanged. Longer sections become
    overlapping chunks with derived titles, so no text is silently cut.
    """
    if len(content) <= _SECTION_MAX_CHARS:
        return [(title, content)]
    chunks = []
    part = 1
    start = 0
    while start < len(content):
        end = min(start + _SECTION_MAX_CHARS, len(content))
        chunks.append((f"{title} (part {part})", content[start:end]))
        if end >= len(content):
            break
        start = end - _SECTION_OVERLAP_CHARS
        part += 1
    return chunks


def _fetch_remote_kb(supabase: Client) -> dict:
    """Fetches existing records from Supabase re_knowledge_base indexed by section title.

    Raises on failure instead of returning an empty dict: an empty dict
    would make every local doc look new, and the cleanup step would then
    treat every remote row as an orphan. The caller aborts the run and
    keeps the old rows.
    """
    remote_res = supabase.table("re_knowledge_base").select(
        "id, section_title, chunk_content, embedding").execute()
    return {row["section_title"]: row for row in (remote_res.data or [])}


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
    """Deletes deprecated records from Supabase that no longer exist locally.

    Deletes nothing when the local list is empty: an empty local set
    means the load failed, not that every remote row is deprecated.
    """
    if not local_titles:
        logger.warning(
            "Local methodology list is empty, deleting no remote rows.")
        return 0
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


def reconcile_real_estate_kb(supabase: Client, methodology_docs: list, force_reembed: bool = False) -> dict:
    """Performs 3-way idempotent reconciliation of methodology docs against Supabase.

    force_reembed treats every doc as changed, so the Phase 7 migration
    can re-embed all rows at 768 dims without deleting them first. A
    remote fetch failure aborts the run with stats["aborted"] True and
    keeps the old rows: nothing is inserted, updated or deleted.
    """
    stats = {"added": 0, "updated": 0, "deleted": 0,
             "unchanged": 0, "skipped": 0, "aborted": False}
    try:
        remote_data = _fetch_remote_kb(supabase)
    except Exception as e:
        logger.error(
            f"Failed to fetch existing records from Supabase "
            f"re_knowledge_base, aborting ingest and keeping old rows: {e}")
        stats["aborted"] = True
        return stats
    local_titles = set()
    changed_docs = []

    expanded_docs = []
    for doc in methodology_docs:
        title = doc.get("section_title")
        content = doc.get("chunk_content")
        if not title or not content:
            continue
        for part_title, part_content in _split_section(title, content):
            expanded_docs.append(
                {"section_title": part_title, "chunk_content": part_content})

    for doc in expanded_docs:
        title = doc.get("section_title")
        content = doc.get("chunk_content")
        local_titles.add(title)

        remote_row = remote_data.get(title)
        if remote_row is None:
            changed_docs.append((doc, "added"))
        elif force_reembed:
            changed_docs.append((doc, "updated"))
        elif remote_row.get("chunk_content", "").strip() != content.strip():
            changed_docs.append((doc, "updated"))
        else:
            # RAG-03 ingest-time size check: a stored vector that is not
            # 768-dim is stale from the old model, so re-embed the row.
            # PostgREST returns the vector as a string; count elements,
            # not characters, so a 768-dim string is not mistaken for
            # stale. A missing or empty stored vector also re-embeds.
            dims = stored_embedding_dims(remote_row.get("embedding"))
            if dims != config.EMBEDDING_DIMENSIONS:
                logger.warning(
                    "Stored vector for '%s' is %s-dim, re-embedding at %s dims",
                    title, dims, config.EMBEDDING_DIMENSIONS)
                changed_docs.append((doc, "updated"))
            else:
                stats["unchanged"] += 1

    if changed_docs:
        # Embed in BGE-sized batches. A failed batch is logged and its
        # sections skipped, so an embedding outage cannot stop the app
        # from starting (BE-08).
        for start in range(0, len(changed_docs), _EMBED_BATCH_SIZE):
            batch = changed_docs[start:start + _EMBED_BATCH_SIZE]
            try:
                vectors = embed_texts(
                    [doc["chunk_content"] for doc, _ in batch],
                    normalize_embeddings=config.REAL_ESTATE_EMBEDDING_NORMALIZE,
                    input_type="document",
                )
            except Exception as e:
                logger.error(
                    "Embedding failed for %s sections, skipping them: %s",
                    len(batch), e)
                stats["skipped"] += len(batch)
                continue
            for (doc, action), vector in zip(batch, vectors):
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
                else:
                    stats["skipped"] += 1

    stats["deleted"] = _cleanup_remote_orphans(
        supabase, remote_data, local_titles)
    logger.info(f"Reconciliation complete: {stats}")
    return stats


def _load_methodology_docs() -> list:
    """Loads methodology_kb.json from the repo root, not the working directory."""
    if not _KB_PATH.exists():
        return []
    try:
        with open(_KB_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"Failed to read methodology_kb.json: {e}")
        return []


def ensure_ingested(force_reembed: bool = False):
    """Synchronizes methodology documents and their vectors to Supabase."""
    logger.info("Verifying ingestion state...")
    methodology_docs = _load_methodology_docs()
    supabase: Client = create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)
    reconcile_real_estate_kb(supabase, methodology_docs, force_reembed=force_reembed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Sync methodology docs to Supabase.")
    parser.add_argument(
        "--force", action="store_true",
        help="Re-embed every section, even unchanged ones (Phase 7 migration).")
    args = parser.parse_args()
    ensure_ingested(force_reembed=args.force)
