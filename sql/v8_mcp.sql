-- SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
-- SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
-- SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:AI
-- SPDX-License-Identifier: Apache-2.0

-- ── AI-first programme: MCP egress (ai DESIGN.md §4.7)
--
-- External Model Context Protocol servers become tools. A tenant registers a
-- server once and its tools are available to bound agents with the same
-- schema validation, rate limit, cap, PII strip, and audit as a native tool.
--
-- TWO RULES SHAPE THIS SCHEMA.
--
-- 1. `streamable_http` only. A tenant-authored `stdio` server would be
--    arbitrary process execution inside a platform service, so it is refused
--    at the schema level rather than only in the handler.
--
-- 2. Tool names are namespaced `{server}__{tool}` with a unique index. Two
--    servers both exposing `search` is the normal case, not an edge case, and
--    resolving it by last-write-wins would silently shadow one of them.
--
-- WHY v8: every shipped version is recorded in `sys.vertical_migrations` and
-- the runner skips a recorded version.

CREATE TABLE IF NOT EXISTS ai.mcp_servers (
    id           UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    env_id       UUID NOT NULL,
    name         TEXT NOT NULL,
    -- 'streamable_http' only (see above). The CHECK is the boundary.
    transport    TEXT NOT NULL DEFAULT 'streamable_http'
                 CHECK (transport = 'streamable_http'),
    -- http(s) only so the scheme cannot be abused (file:, gopher:, ...).
    url          TEXT NOT NULL CHECK (url LIKE 'http://%' OR url LIKE 'https://%'),
    -- Secret REFERENCE, never material (ai DESIGN §4.6).
    auth_ref     TEXT NOT NULL DEFAULT '',
    -- Prefix applied to every tool this server exposes.
    tool_prefix  TEXT NOT NULL,
    timeout_ms   INTEGER NOT NULL DEFAULT 30000 CHECK (timeout_ms > 0),
    enabled      BOOLEAN NOT NULL DEFAULT true,
    -- Last successful discovery, so a stale catalogue is visible.
    last_discovered_at TIMESTAMPTZ,
    last_error   TEXT,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (env_id, name)
);

CREATE TABLE IF NOT EXISTS ai.mcp_tools (
    id             UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    env_id         UUID NOT NULL,
    server_id      UUID NOT NULL REFERENCES ai.mcp_servers (id) ON DELETE CASCADE,
    -- The name the server uses locally.
    name           TEXT NOT NULL,
    -- `{prefix}__{name}` - what the model sees and what a tool call targets.
    exposed_name   TEXT NOT NULL,
    description    TEXT NOT NULL DEFAULT '',
    input_schema   JSONB NOT NULL DEFAULT '{}',
    enabled        BOOLEAN NOT NULL DEFAULT true,
    discovered_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    -- Namespacing is enforced here, not in application code: two servers may
    -- both offer `search`, but the exposed namespace is unique per env.
    UNIQUE (env_id, exposed_name)
);

CREATE INDEX IF NOT EXISTS idx_ai_mcp_tools_server ON ai.mcp_tools (server_id);

ALTER TABLE ai.mcp_servers ENABLE ROW LEVEL SECURITY;
ALTER TABLE ai.mcp_servers FORCE ROW LEVEL SECURITY;
ALTER TABLE ai.mcp_tools   ENABLE ROW LEVEL SECURITY;
ALTER TABLE ai.mcp_tools   FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS ai_mcp_servers_all ON ai.mcp_servers;
CREATE POLICY ai_mcp_servers_all ON ai.mcp_servers
    USING (sentin8_context_initialized() AND sentin8_current_env_id() = env_id)
    WITH CHECK (sentin8_context_initialized() AND sentin8_current_env_id() = env_id);

DROP POLICY IF EXISTS ai_mcp_tools_all ON ai.mcp_tools;
CREATE POLICY ai_mcp_tools_all ON ai.mcp_tools
    USING (sentin8_context_initialized() AND sentin8_current_env_id() = env_id)
    WITH CHECK (sentin8_context_initialized() AND sentin8_current_env_id() = env_id);

GRANT SELECT, INSERT, UPDATE, DELETE ON ai.mcp_servers TO sentin8_ai_service;
GRANT SELECT, INSERT, UPDATE, DELETE ON ai.mcp_tools   TO sentin8_ai_service;
