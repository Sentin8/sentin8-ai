-- SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
-- SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
-- SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:AI
-- SPDX-License-Identifier: Apache-2.0

-- ── AI-first programme: cost attribution (ai DESIGN.md §5)
--
-- `ai.traces` already carries tokens and a per-call `cost_usd`, so a report
-- can be computed on demand. A LEDGER exists because a charge must be
-- immutable and settleable: a report recomputed later cannot answer "was this
-- invoiced", and a price-book change would silently rewrite history.
--
-- Pricing is data, not code (`ai.price_book`), so a provider price change is
-- a row rather than a deploy.
--
-- WHY v5 AND NOT AN EDIT TO AN EARLIER VERSION
-- Every shipped version is recorded in `sys.vertical_migrations` and the
-- runner skips a recorded version, so editing one applies on fresh databases
-- only and silently never reaches an existing one.

CREATE TABLE IF NOT EXISTS ai.price_book (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    env_id          UUID NOT NULL,
    model           TEXT NOT NULL,
    -- Per 1,000 tokens, the unit providers quote in. Converting at ingest
    -- keeps the arithmetic in one place.
    input_per_1k    NUMERIC(14, 8) NOT NULL DEFAULT 0 CHECK (input_per_1k >= 0),
    output_per_1k   NUMERIC(14, 8) NOT NULL DEFAULT 0 CHECK (output_per_1k >= 0),
    currency        TEXT NOT NULL DEFAULT 'USD',
    effective_from  TIMESTAMPTZ NOT NULL DEFAULT now(),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (env_id, model, effective_from)
);

CREATE TABLE IF NOT EXISTS ai.cost_ledger (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    env_id          UUID NOT NULL,
    run_id          UUID NOT NULL,
    model           TEXT NOT NULL,
    input_tokens    BIGINT NOT NULL DEFAULT 0,
    output_tokens   BIGINT NOT NULL DEFAULT 0,
    -- Pinned at the moment the cost was incurred; never recomputed.
    amount          NUMERIC(14, 8) NOT NULL DEFAULT 0,
    currency        TEXT NOT NULL DEFAULT 'USD',
    -- From the caller's live attributes, never from a request parameter: a
    -- caller able to name its account could bill another tenant. NULL means
    -- unattributed - the charge is still recorded, so the gap is visible.
    billing_account TEXT,
    cost_center     TEXT,
    -- Flips only when the billing service ACKNOWLEDGES, so a billing outage
    -- delays a charge instead of losing it. The same transaction that closes
    -- an agent run inserts the row, so a charge cannot outlive a failed run.
    settled         BOOLEAN NOT NULL DEFAULT false,
    settled_at      TIMESTAMPTZ,
    attempt_count   INTEGER NOT NULL DEFAULT 0,
    last_error      TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    -- One charge per run per model: a replayed close (retry, resume) cannot
    -- double-bill.
    UNIQUE (env_id, run_id, model)
);

CREATE INDEX IF NOT EXISTS idx_ai_cost_ledger_unsettled
    ON ai.cost_ledger (env_id, created_at)
    WHERE settled = false;

ALTER TABLE ai.price_book  ENABLE ROW LEVEL SECURITY;
ALTER TABLE ai.price_book  FORCE ROW LEVEL SECURITY;
ALTER TABLE ai.cost_ledger ENABLE ROW LEVEL SECURITY;
ALTER TABLE ai.cost_ledger FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS ai_price_book_all ON ai.price_book;
CREATE POLICY ai_price_book_all ON ai.price_book
    USING (sentin8_context_initialized() AND sentin8_current_env_id() = env_id)
    WITH CHECK (sentin8_context_initialized() AND sentin8_current_env_id() = env_id);

DROP POLICY IF EXISTS ai_cost_ledger_all ON ai.cost_ledger;
CREATE POLICY ai_cost_ledger_all ON ai.cost_ledger
    USING (sentin8_context_initialized() AND sentin8_current_env_id() = env_id)
    WITH CHECK (sentin8_context_initialized() AND sentin8_current_env_id() = env_id);

GRANT SELECT, INSERT, UPDATE ON ai.price_book  TO sentin8_ai_service;
GRANT SELECT, INSERT, UPDATE ON ai.cost_ledger TO sentin8_ai_service;
