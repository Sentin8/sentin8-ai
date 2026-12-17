-- SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
-- SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
-- SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:AI
-- SPDX-License-Identifier: Apache-2.0

-- v9 - Responses API envelopes (ai DESIGN.md §3, §4.14). Applied by
-- `vertical enroll` as migration version 9; earlier versions are not
-- re-run.
--
-- Why this lives in AI and not in Sentin8:Infer: the Responses contract is
-- stateful (`previous_response_id`, `conversation`), and conversational
-- state is AI's (ai DESIGN.md §1 - "model execution itself" is the only
-- thing the runtime owns; the runtime is a stateless compute leaf and holds
-- no tenant rows). The transcript lives in ai.messages, shared with the
-- agent-turn plane, so a conversation opened through either surface is the
-- same object.

-- A conversation's caller metadata (the Responses conversation object
-- carries it; the agent plane simply leaves it empty). Added in the same
-- migration as ai.responses because both belong to the same surface.
ALTER TABLE ai.conversations
    ADD COLUMN IF NOT EXISTS metadata JSONB NOT NULL DEFAULT '{}'::jsonb;

CREATE TABLE IF NOT EXISTS ai.responses (
    id                   UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    env_id               UUID NOT NULL,
    -- The conversation this turn belongs to (NULL for a standalone turn).
    conversation_id      UUID REFERENCES ai.conversations (id) ON DELETE SET NULL,
    -- The response this turn continued from (the replay chain).
    previous_response_id UUID REFERENCES ai.responses (id) ON DELETE SET NULL,
    model                TEXT NOT NULL,
    status               TEXT NOT NULL DEFAULT 'completed'
                         CHECK (status IN ('completed', 'incomplete', 'failed')),
    instructions         TEXT,
    -- The turn's own input items (the replayed prefix lives in the
    -- referenced response / conversation; replay follows the reference).
    input_items          JSONB NOT NULL DEFAULT '[]'::jsonb,
    -- The ordered output items (message and function_call entries).
    output               JSONB NOT NULL DEFAULT '[]'::jsonb,
    usage                JSONB,
    metadata             JSONB NOT NULL DEFAULT '{}'::jsonb,
    store                BOOLEAN NOT NULL DEFAULT true,
    created_at           TIMESTAMPTZ NOT NULL DEFAULT now(),
    completed_at         TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_ai_responses_env
    ON ai.responses (env_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_ai_responses_conversation
    ON ai.responses (conversation_id, created_at DESC);

-- Holder-scoped RLS, the same posture ai.conversations carries: a turn is
-- visible to the subject that owns the conversation it belongs to. A
-- standalone turn (no conversation) is owned by whoever wrote it - the row
-- still carries env_id so the env boundary always applies.
ALTER TABLE ai.responses ENABLE ROW LEVEL SECURITY;
ALTER TABLE ai.responses FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS ai_responses_select ON ai.responses;
CREATE POLICY ai_responses_select ON ai.responses
    FOR SELECT
    USING (
        sentin8_context_initialized()
        AND env_id = sentin8_current_env_id()
        AND (
            conversation_id IS NULL
            OR EXISTS (
                SELECT 1 FROM ai.conversations c
                 WHERE c.id = ai.responses.conversation_id
                   AND c.env_id = ai.responses.env_id
            )
        )
    );

DROP POLICY IF EXISTS ai_responses_insert ON ai.responses;
CREATE POLICY ai_responses_insert ON ai.responses
    FOR INSERT
    WITH CHECK (
        sentin8_context_initialized()
        AND env_id = sentin8_current_env_id()
    );

DROP POLICY IF EXISTS ai_responses_update ON ai.responses;
CREATE POLICY ai_responses_update ON ai.responses
    FOR UPDATE
    USING (
        sentin8_context_initialized()
        AND env_id = sentin8_current_env_id()
    )
    WITH CHECK (
        sentin8_context_initialized()
        AND env_id = sentin8_current_env_id()
    );

DROP POLICY IF EXISTS ai_responses_delete ON ai.responses;
CREATE POLICY ai_responses_delete ON ai.responses
    FOR DELETE
    USING (
        sentin8_context_initialized()
        AND env_id = sentin8_current_env_id()
    );

-- The service role reads/writes its own schema (RLS still applies - the
-- grant is the table-level permission, the policy is the row-level gate).
GRANT SELECT, INSERT, UPDATE, DELETE ON ai.responses TO sentin8_ai_service;
