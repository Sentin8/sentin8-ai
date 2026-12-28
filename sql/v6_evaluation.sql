-- SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
-- SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
-- SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:AI
-- SPDX-License-Identifier: Apache-2.0

-- ── AI-first programme: evaluation practice (ai DESIGN.md §4.10)
--
-- `ai.evaluations` scored cases by exact match or substring only, which proves
-- a prompt runs and cannot decide whether a change is safe to ship. These
-- tables add the two things that make evaluation a gate:
--
--   ai.eval_metrics   - named metric definitions (deterministic, judge,
--                       trajectory), so a score is comparable across versions
--   ai.eval_baselines - the stored score per (prompt, version, metric) that a
--                       candidate is measured against
--
-- WHY v6: every shipped version is recorded in `sys.vertical_migrations` and
-- the runner skips a recorded version, so editing one applies on fresh
-- databases only.

CREATE TABLE IF NOT EXISTS ai.eval_metrics (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    env_id      UUID NOT NULL,
    name        TEXT NOT NULL,
    -- 'exact' | 'contains' | 'regex' | 'judge' | 'trajectory'. A judge is the
    -- only kind that spends tokens, so the value is explicit rather than
    -- inferred from the presence of a rubric.
    kind        TEXT NOT NULL
                CHECK (kind IN ('exact', 'contains', 'regex', 'judge', 'trajectory')),
    -- The rubric (judge) or pattern (regex); empty for the other kinds.
    criterion   TEXT NOT NULL DEFAULT '',
    threshold   NUMERIC(5, 4) NOT NULL DEFAULT 0.5
                CHECK (threshold >= 0 AND threshold <= 1),
    enabled     BOOLEAN NOT NULL DEFAULT true,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (env_id, name)
);

CREATE TABLE IF NOT EXISTS ai.eval_baselines (
    id             UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    env_id         UUID NOT NULL,
    prompt_name    TEXT NOT NULL,
    prompt_version INTEGER NOT NULL,
    metric         TEXT NOT NULL,
    -- Mean score observed for that (prompt, version, metric). Pinned so a
    -- later evaluation cannot silently redefine what "no regression" means.
    score          NUMERIC(6, 5) NOT NULL CHECK (score >= 0 AND score <= 1),
    cases_total    INTEGER NOT NULL DEFAULT 0,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (env_id, prompt_name, prompt_version, metric)
);

ALTER TABLE ai.eval_metrics   ENABLE ROW LEVEL SECURITY;
ALTER TABLE ai.eval_metrics   FORCE ROW LEVEL SECURITY;
ALTER TABLE ai.eval_baselines ENABLE ROW LEVEL SECURITY;
ALTER TABLE ai.eval_baselines FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS ai_eval_metrics_all ON ai.eval_metrics;
CREATE POLICY ai_eval_metrics_all ON ai.eval_metrics
    USING (sentin8_context_initialized() AND sentin8_current_env_id() = env_id)
    WITH CHECK (sentin8_context_initialized() AND sentin8_current_env_id() = env_id);

DROP POLICY IF EXISTS ai_eval_baselines_all ON ai.eval_baselines;
CREATE POLICY ai_eval_baselines_all ON ai.eval_baselines
    USING (sentin8_context_initialized() AND sentin8_current_env_id() = env_id)
    WITH CHECK (sentin8_context_initialized() AND sentin8_current_env_id() = env_id);

GRANT SELECT, INSERT, UPDATE, DELETE ON ai.eval_metrics   TO sentin8_ai_service;
GRANT SELECT, INSERT, UPDATE, DELETE ON ai.eval_baselines TO sentin8_ai_service;

-- The "which metrics constrain this prompt" lookup, and the baseline fetch a
-- promotion check performs.
CREATE INDEX IF NOT EXISTS idx_ai_eval_baselines_prompt
    ON ai.eval_baselines (env_id, prompt_name, prompt_version);
