-- Phase 7: 768-dim migration for public.re_knowledge_base.
-- DO NOT APPLY without John's word naming these exact statements.
--
-- Live facts, verified 28 Dec 2026 by SELECT (no write made):
--   * Column public.re_knowledge_base.embedding is declared vector(384).
--   * All 33 rows are at the old dimension; zero are 768-dim.
--   * Index idx_re_kb_embedding is HNSW on (embedding vector_cosine_ops).
--   * match_re_methodology is dimension agnostic (query_embedding vector,
--     match_threshold DEFAULT 0.5, match_count DEFAULT 3) and needs no change.
--
-- The ALTER fails while old-dimension values are present, because they cannot be
-- cast to vector(768). The values are cleared first, then the column is
-- altered. Steps 1 to 3 run before the Phase 7 backend merge. The forced
-- re-embed runs after the merge and deploy, then step 4 recreates the
-- index. Order: DDL, merge and deploy, re-embed, index, verify.
--
-- Window: from step 2 until the re-embed finishes, methodology RAG returns
-- nothing (the stored vectors are NULL), and Pulse answers methodology
-- questions without grounding. Keep that window short: run the re-embed
-- immediately after the deploy.
--
-- 1. Drop the HNSW index. It indexes old-dimension vectors and blocks the ALTER.
DROP INDEX IF EXISTS public.idx_re_kb_embedding;

-- 2. Clear the stored vectors so the type change can proceed. Content
-- (section_title, chunk_content) is untouched; the re-embed repopulates
-- the vectors from methodology_kb.json.
UPDATE public.re_knowledge_base SET embedding = NULL;

-- 3. Alter the column to 768 dims.
ALTER TABLE public.re_knowledge_base
    ALTER COLUMN embedding TYPE vector(768);

-- 4. Run AFTER the Phase 7 backend deploys: the forced re-embed.
--    From the backend repo root, with the Render env values for
--    SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY and EMBEDDING_MODEL_API_KEY:
--        python unified_ingest.py --force
--    Then recreate the index over the 768-dim vectors:
--        CREATE INDEX idx_re_kb_embedding
--            ON public.re_knowledge_base
--            USING hnsw (embedding vector_cosine_ops);
--
-- 5. Verify (SELECT only):
--        SELECT vector_dims(embedding) AS dims, count(*) AS rows
--          FROM public.re_knowledge_base GROUP BY 1;
--    Must return exactly one row: dims 768, rows 33. Zero rows at 384.
--    Then ask Pulse a methodology question live and confirm a grounded
--    answer with sources.
--
-- Rollback is a re-embed, not a revert: reverting the code alias alone
-- leaves 768-dim rows that old-model queries cannot read. To roll back,
-- set the values to NULL, alter the column back to the old dimension, deploy
-- the old-model code, and run the forced re-embed again.
