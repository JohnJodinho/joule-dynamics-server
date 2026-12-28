-- Phase 4 (SES-01): sessions table for server issued Pulse sessions.
--
-- One row per session, holding the message list as jsonb, so history
-- survives a backend restart and is shared across workers. The id is the
-- raw 128 bit session id (32 hex chars). The signed token is never stored;
-- only the raw id is the key.
--
-- DO NOT APPLY without John's approval. This file is a migration only.
-- RLS is enabled and no policy grants anon access: only the service role
-- client used by the backend reads and writes this table.
--
-- The service role also needs an explicit table privilege: RLS bypass
-- does not grant SELECT, INSERT, UPDATE or DELETE. Without the GRANT
-- below, session issuance fails live with permission denied (42501).
-- The GRANT was approved and applied live on 27 Dec 2026.

create table if not exists public.sessions (
    id text primary key,
    messages jsonb not null default '[]'::jsonb,
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now(),
    expires_at timestamptz
);

create index if not exists sessions_expires_at_idx
    on public.sessions (expires_at);

alter table public.sessions enable row level security;

grant select, insert, update, delete on public.sessions to service_role;

-- No policies are created on purpose. With RLS enabled and no policy,
-- anon and authenticated roles have no access. The service role bypasses
-- RLS and is the only reader and writer.
