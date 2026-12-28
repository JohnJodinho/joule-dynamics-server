-- Stage 2 Phase 9 (OBS-01): application log table for database JSON logs.
--
-- One row per log record, holding the fields the OBS-01 formatter emits:
-- timestamp, level, request id, session id, route and message, plus a
-- details jsonb column for structured extras (tool name, latency,
-- token usage, model).
--
-- RLS is enabled and no policy grants anon access: only the service role
-- client used by the backend reads and writes this table. The service
-- role also needs an explicit table privilege: RLS bypass does not grant
-- SELECT or INSERT. Without the GRANT below, the database log handler
-- fails live with permission denied (42501).

create table if not exists public.app_logs (
    id uuid primary key default gen_random_uuid(),
    created_at timestamptz not null default now(),
    level text not null,
    logger text not null default '',
    request_id text not null default '',
    session_id text not null default '',
    route text not null default '',
    message text not null,
    details jsonb not null default '{}'::jsonb
);

create index if not exists app_logs_created_at_idx
    on public.app_logs (created_at desc);

create index if not exists app_logs_request_id_idx
    on public.app_logs (request_id);

alter table public.app_logs enable row level security;

grant select, insert on public.app_logs to service_role;

-- No policies are created on purpose. With RLS enabled and no policy,
-- anon and authenticated roles have no access. The service role bypasses
-- RLS and is the only reader and writer.
