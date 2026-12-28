-- SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
-- SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
-- SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:AI
-- SPDX-License-Identifier: Apache-2.0

-- ── AI-first programme: long-term memory (ai DESIGN.md §4.11)
--
-- A conversation summariser exists; recall across conversations does not, so
-- the assistant meets every user fresh.
--
-- TWO DESIGN CONSTRAINTS SHAPE THIS TABLE.
--
-- 1. Holder-scoped, not env-scoped. A memory belongs to a SUBJECT under the
--    same `owner_sub` rule as conversations. An env admin may read for
--    support (the context-stamped flag); a peer may not.
--
-- 2. Memory carries its ORIGIN REGION. Memory is exactly the capability that
--    would undo the residency gate (§4.9): a fact learned in an EU
--    conversation must not be retrieved into a call routed to a US provider.
--    Storing the region on the row makes that a retrieval predicate rather
--    than an inference from `source_run_id`, whose run may itself have been
--    deleted by retention.
--
-- WHY v7: every shipped version is recorded in `sys.vertical_migrations` and
-- the runner skips a recorded version.

CREATE TABLE IF NOT EXISTS ai.memories (
    id             UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    env_id         UUID NOT NULL,
    -- The holder. Retrieval filters on this; a peer must never see it.
    owner_sub      TEXT NOT NULL,
    -- Which agent learned it, so an agent's memory can be cleared without
    -- touching another's.
    agent_id       UUID,
    -- 'fact' | 'preference' | 'episode'. Kept narrow on purpose: a free-form
    -- kind would be unqueryable, and consolidation across kinds is deferred.
    kind           TEXT NOT NULL
                   CHECK (kind IN ('fact', 'preference', 'episode')),
    content        TEXT NOT NULL CHECK (length(content) > 0),
    -- Same dimensionality as ai.embeddings so one pgvector index strategy
    -- applies to both.
    embedding      vector(1536),
    -- Provenance: makes a memory explicable ("this is why the agent believed
    -- that") and removable when its run is purged.
    source_run_id  UUID,
    source_conversation_id UUID,
    -- Confidence reported by the extractor; low-confidence rows can be
    -- filtered without deleting them.
    confidence     NUMERIC(4, 3) NOT NULL DEFAULT 0.5
                   CHECK (confidence >= 0 AND confidence <= 1),
    -- Region of the conversation that produced this content (ai DESIGN §4.9).
    -- NULL is treated as unusable under a constrained policy (fail closed).
    region         TEXT,
    expires_at     TIMESTAMPTZ,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    -- Re-extracting the same fact from a replayed run must not duplicate it.
    UNIQUE (env_id, owner_sub, agent_id, kind, content)
);

CREATE INDEX IF NOT EXISTS idx_ai_memories_owner
    ON ai.memories (env_id, owner_sub, kind);

-- Expiry sweep target (Cron proxy-back), mirroring the trace archive shape.
CREATE INDEX IF NOT EXISTS idx_ai_memories_expiry
    ON ai.memories (env_id, expires_at)
    WHERE expires_at IS NOT NULL;

ALTER TABLE ai.memories ENABLE ROW LEVEL SECURITY;
ALTER TABLE ai.memories FORCE ROW LEVEL SECURITY;

-- Holder-scoped: the row is visible to its owner, or to an env admin reading
-- for support. This mirrors ai.conversations so a single mental model covers
-- both.
DROP POLICY IF EXISTS ai_memories_holder ON ai.memories;
CREATE POLICY ai_memories_holder ON ai.memories
    USING (
        sentin8_context_initialized()
        AND sentin8_current_env_id() = env_id
        AND (
            sentin8_is_env_admin()
            OR sentin8_current_subject_id() = owner_sub
        )
    )
    WITH CHECK (
        sentin8_context_initialized()
        AND sentin8_current_env_id() = env_id
        AND (
            sentin8_is_env_admin()
            OR sentin8_current_subject_id() = owner_sub
        )
    );

GRANT SELECT, INSERT, UPDATE, DELETE ON ai.memories TO sentin8_ai_service;

-- Memory is a policy-bounded capability: an agent that must not remember
-- (a stateless classification agent) is declared, not inferred.
ALTER TABLE ai.agent_policies
    ADD COLUMN IF NOT EXISTS memory_enabled BOOLEAN NOT NULL DEFAULT false;
ALTER TABLE ai.agent_policies
    ADD COLUMN IF NOT EXISTS memory_retention_days INTEGER NOT NULL DEFAULT 30;
