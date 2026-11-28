-- SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
-- SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
-- SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:AI
-- SPDX-License-Identifier: Apache-2.0

-- ── AI-first programme: data residency (ai DESIGN.md §4.9)
--
-- The platform could not answer "may this prompt leave the EU": a provider
-- row named an endpoint but not a jurisdiction, so residency was an
-- operator's memory rather than a rule the system could enforce. Two
-- attributes close that:
--
--   ai.providers.region            - where the endpoint physically serves
--   ai.agent_policies.allowed_regions - which jurisdictions this agent's
--                                      prompts may reach
--
-- Both are admitted by Shield against the provider's region; this migration
-- only carries the data.
--
-- WHY THIS IS v4 AND NOT AN EDIT TO v3
-- Migration v3 (`agent_plane`) is already recorded in
-- `sys.vertical_migrations` on every database that ran it, and the runner
-- skips a recorded version. Editing v3 would therefore apply the new column
-- on fresh databases only and silently never reach an existing one. A new
-- version is the only shape that converges everywhere.
--
-- `ALTER TABLE ... ADD COLUMN IF NOT EXISTS` is correct here and is not
-- migration-shaped compatibility scaffolding: it makes the statement
-- idempotent so a partially applied run can be retried, and it is the same
-- form v2 uses. The column is authoritative in `init.sql` too, which is
-- where a fresh database gets it.

-- A closed set, mirroring `residency::REGIONS`. An unconstrained string
-- would let a typo create a jurisdiction no policy knows about, which reads
-- as "unconstrained" and fails open.
ALTER TABLE ai.providers
    ADD COLUMN IF NOT EXISTS region TEXT
    CHECK (region IN ('eu', 'us', 'uk', 'ca', 'au', 'in', 'jp', 'global'));

-- Empty array = the policy imposes no residency constraint. A non-empty list
-- refuses any provider whose region is absent or outside it, so an
-- unclassified provider fails closed rather than being assumed compliant.
ALTER TABLE ai.agent_policies
    ADD COLUMN IF NOT EXISTS allowed_regions JSONB NOT NULL DEFAULT '[]';

-- Residency lookups are per (env, provider) on an already-unique key, so no
-- index is needed; the policy scan is a single row by (env_id, name).
