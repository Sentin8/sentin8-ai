// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:AI
// SPDX-License-Identifier: Apache-2.0

//! Schema-level integration tests for the AI-first planes.
//!
//! The pure-logic modules (`residency`, `billing`, `memory`, `evaluation`,
//! `mcp`) are unit-tested in the lib. These tests cover the other half of each
//! contract: that the tables those modules read and write actually enforce the
//! invariants the modules assume - RLS on, holder scoping, per-env uniqueness,
//! and CHECK constraints that keep a value outside a closed set from ever being
//! stored.
//!
//! Pattern: runtime-skip when PostgreSQL is unreachable, NEVER `#[ignore]`.

/// Runtime-skip DB pool.
///
/// The connection uses the superuser because the per-service role
/// (`sentin8_ai_service`) authenticates with a client certificate the test
/// harness cannot present. Every transaction therefore does
/// `SET LOCAL ROLE sentin8_ai_service` so RLS is enforced - a superuser would
/// bypass each policy and make the isolation assertions meaningless.
async fn db_pool() -> Option<sqlx::PgPool> {
    let url = std::env::var("SENTIN8_AI_DB_DSN")
        .unwrap_or_else(|_| "postgres://sentin8_ai_service@localhost:5432/sentin8".to_string());
    match sqlx::postgres::PgPool::connect(&url).await {
        Ok(p) => Some(p),
        Err(e) => {
            eprintln!("skipping schema tests - PostgreSQL unreachable: {e}");
            None
        }
    }
}

/// Run a body inside a transaction scoped to `env_id` (RLS context set), then
/// roll back. Keeps each test leak-proof and free of cleanup.
///
/// A macro, not a generic helper: the closure would have to name
/// `Transaction<'_, Postgres>` in its own signature, which inference cannot do
/// at the call site.
macro_rules! in_env {
    ($pool:expr, $env:expr, |$tx:ident| $body:block) => {{
        let mut $tx = $pool.begin().await.unwrap();
        sqlx::query("SET LOCAL ROLE sentin8_ai_service")
            .execute(&mut *$tx)
            .await
            .unwrap();
        sqlx::query("SELECT sentin8_set_tenant_context($1)")
            .bind($env)
            .execute(&mut *$tx)
            .await
            .unwrap();
        let out = async $body.await;
        $tx.rollback().await.ok();
        out
    }};
}

/// Like [`in_env!`] but commits, for a seed one env must be able to see.
macro_rules! seed_env {
    ($pool:expr, $env:expr, |$tx:ident| $body:block) => {{
        let mut $tx = $pool.begin().await.unwrap();
        sqlx::query("SET LOCAL ROLE sentin8_ai_service")
            .execute(&mut *$tx)
            .await
            .unwrap();
        sqlx::query("SELECT sentin8_set_tenant_context($1)")
            .bind($env)
            .execute(&mut *$tx)
            .await
            .unwrap();
        let out = async $body.await;
        $tx.commit().await.unwrap();
        out
    }};
}

/// Read as `env_id` without a surrounding write, for isolation probes.
macro_rules! count_as_env {
    ($pool:expr, $env:expr, $sql:expr) => {{
        let mut tx = $pool.begin().await.unwrap();
        sqlx::query("SET LOCAL ROLE sentin8_ai_service")
            .execute(&mut *tx)
            .await
            .unwrap();
        sqlx::query("SELECT sentin8_set_tenant_context($1)")
            .bind($env)
            .execute(&mut *tx)
            .await
            .unwrap();
        let n: i64 = sqlx::query_scalar($sql).fetch_one(&mut *tx).await.unwrap();
        tx.rollback().await.ok();
        n
    }};
}

// ── Residency (v4) ───────────────────────────────────────────────────────────

#[tokio::test]
async fn provider_region_is_a_closed_set_at_the_column() {
    let Some(pool) = db_pool().await else {
        return;
    };
    let env_id = sentin8_ai_server::test_support::test_env(&pool).await;

    in_env!(&pool, env_id, |tx| {
        // A real region is accepted.
        sqlx::query(
            "INSERT INTO ai.providers (provider, base_url, credential_ref, models, env_id, region)
             VALUES ('eu-test','https://eu.test','secrets://ai/eu','[]',$1,'eu')",
        )
        .bind(env_id)
        .execute(&mut *tx)
        .await
        .expect("eu is a valid region");

        // Anything outside the closed set is refused by the CHECK constraint,
        // so a typo can never become a residency claim.
        let bad = sqlx::query(
            "INSERT INTO ai.providers (provider, base_url, credential_ref, models, env_id, region)
             VALUES ('bad-test','https://bad.test','secrets://ai/bad','[]',$1,'narnia')",
        )
        .bind(env_id)
        .execute(&mut *tx)
        .await;
        assert!(bad.is_err(), "an unknown region must not be storable");
    });

    sentin8_ai_server::test_support::cleanup_env(&pool, env_id).await;
}

#[tokio::test]
async fn region_is_nullable_so_an_unregistered_provider_is_representable() {
    let Some(pool) = db_pool().await else {
        return;
    };
    let env_id = sentin8_ai_server::test_support::test_env(&pool).await;

    in_env!(&pool, env_id, |tx| {
        // No region means "unknown", which the residency gate treats as a
        // refusal under a constrained policy. The column must allow it so that
        // state is representable rather than coerced to a region.
        let r = sqlx::query(
            "INSERT INTO ai.providers (provider, base_url, credential_ref, models, env_id)
             VALUES ('noreg-test','https://n.test','secrets://ai/n','[]',$1)",
        )
        .bind(env_id)
        .execute(&mut *tx)
        .await;
        assert!(r.is_ok(), "region must be nullable");
    });

    sentin8_ai_server::test_support::cleanup_env(&pool, env_id).await;
}

// ── Cost ledger (v5) ─────────────────────────────────────────────────────────

#[tokio::test]
async fn cost_ledger_admits_one_charge_per_run_and_model() {
    let Some(pool) = db_pool().await else {
        return;
    };
    let env_id = sentin8_ai_server::test_support::test_env(&pool).await;
    let run_id = uuid::Uuid::new_v4();

    in_env!(&pool, env_id, |tx| {
        sqlx::query(
            "INSERT INTO ai.cost_ledger (env_id, run_id, model, input_tokens, output_tokens, amount, currency)
             VALUES ($1,$2,'openai/gpt',10,20,0.000123,'USD')",
        )
        .bind(env_id)
        .bind(run_id)
        .execute(&mut *tx)
        .await
        .expect("first charge");

        // The run-close path writes the charge in the same transaction as the
        // run row, so a retried close must not double-bill. The uniqueness of
        // (env_id, run_id, model) is what makes that retry safe.
        let dup = sqlx::query(
            "INSERT INTO ai.cost_ledger (env_id, run_id, model, input_tokens, output_tokens, amount, currency)
             VALUES ($1,$2,'openai/gpt',99,99,9.99,'USD')",
        )
        .bind(env_id)
        .bind(run_id)
        .execute(&mut *tx)
        .await;
        assert!(dup.is_err(), "a run must not be billed twice for one model");
    });

    sentin8_ai_server::test_support::cleanup_env(&pool, env_id).await;
}

#[tokio::test]
async fn a_new_run_gets_its_own_charge() {
    let Some(pool) = db_pool().await else {
        return;
    };
    let env_id = sentin8_ai_server::test_support::test_env(&pool).await;

    in_env!(&pool, env_id, |tx| {
        for _ in 0..2 {
            sqlx::query(
                "INSERT INTO ai.cost_ledger (env_id, run_id, model, input_tokens, output_tokens, amount, currency)
                 VALUES ($1,$2,'openai/gpt',1,1,0.000001,'USD')",
            )
            .bind(env_id)
            .bind(uuid::Uuid::new_v4())
            .execute(&mut *tx)
            .await
            .expect("distinct runs each bill");
        }
        let n: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM ai.cost_ledger WHERE env_id = $1")
            .bind(env_id)
            .fetch_one(&mut *tx)
            .await
            .unwrap();
        assert_eq!(n, 2);
    });

    sentin8_ai_server::test_support::cleanup_env(&pool, env_id).await;
}

#[tokio::test]
async fn unsellable_charge_is_recorded_but_left_unsettled() {
    let Some(pool) = db_pool().await else {
        return;
    };
    let env_id = sentin8_ai_server::test_support::test_env(&pool).await;

    in_env!(&pool, env_id, |tx| {
        // An unpriced model still records its tokens with settled = true, which
        // is the "nothing to bill" state - the row exists for accounting but is
        // never queued for settlement. The default of a priced row must be the
        // opposite: settled = false, i.e. outstanding.
        sqlx::query(
            "INSERT INTO ai.cost_ledger (env_id, run_id, model, input_tokens, output_tokens, amount, currency)
             VALUES ($1,$2,'unpriced/model',5,5,0,'USD')",
        )
        .bind(env_id)
        .bind(uuid::Uuid::new_v4())
        .execute(&mut *tx)
        .await
        .unwrap();
        let settled: bool =
            sqlx::query_scalar("SELECT settled FROM ai.cost_ledger WHERE model = 'unpriced/model'")
                .fetch_one(&mut *tx)
                .await
                .unwrap();
        assert!(!settled, "a new charge is outstanding by default");
    });

    sentin8_ai_server::test_support::cleanup_env(&pool, env_id).await;
}

#[tokio::test]
async fn price_book_is_per_env() {
    let Some(pool) = db_pool().await else {
        return;
    };
    let env_a = sentin8_ai_server::test_support::test_env(&pool).await;
    let env_b = sentin8_ai_server::test_support::test_env(&pool).await;

    // Committed, so env_b's read has something it could wrongly see.
    seed_env!(&pool, env_a, |tx| {
        sqlx::query(
            "INSERT INTO ai.price_book (env_id, model, input_per_1k, output_per_1k, currency)
             VALUES ($1,'openai/gpt',0.01,0.03,'USD')",
        )
        .bind(env_a)
        .execute(&mut *tx)
        .await
        .expect("price seeded");
    });

    // The owner sees its own rate.
    let own = count_as_env!(&pool, env_a, "SELECT COUNT(*) FROM ai.price_book");
    assert_eq!(own, 1, "the owner must see its own price book");

    // The other env must not - rates are negotiated per tenant.
    let seen = count_as_env!(&pool, env_b, "SELECT COUNT(*) FROM ai.price_book");
    assert_eq!(seen, 0, "price books must not leak across envs");

    sqlx::query("DELETE FROM ai.price_book WHERE env_id = $1")
        .bind(env_a)
        .execute(&pool)
        .await
        .ok();
    sentin8_ai_server::test_support::cleanup_env(&pool, env_a).await;
    sentin8_ai_server::test_support::cleanup_env(&pool, env_b).await;
}

// ── Evaluation (v6) ──────────────────────────────────────────────────────────

#[tokio::test]
async fn eval_metric_kind_is_closed_set() {
    let Some(pool) = db_pool().await else {
        return;
    };
    let env_id = sentin8_ai_server::test_support::test_env(&pool).await;

    in_env!(&pool, env_id, |tx| {
        sqlx::query(
            "INSERT INTO ai.eval_metrics (env_id, name, kind, criterion, threshold)
             VALUES ($1,'exact-1','exact','hello',1.0)",
        )
        .bind(env_id)
        .execute(&mut *tx)
        .await
        .expect("exact is a known kind");

        // A misspelled kind would silently score as some other metric shape.
        let bad = sqlx::query(
            "INSERT INTO ai.eval_metrics (env_id, name, kind, criterion, threshold)
             VALUES ($1,'bogus','vibes','x',1.0)",
        )
        .bind(env_id)
        .execute(&mut *tx)
        .await;
        assert!(bad.is_err(), "an unknown metric kind must not be storable");
    });

    sentin8_ai_server::test_support::cleanup_env(&pool, env_id).await;
}

#[tokio::test]
async fn baseline_is_unique_per_prompt_version_and_metric() {
    let Some(pool) = db_pool().await else {
        return;
    };
    let env_id = sentin8_ai_server::test_support::test_env(&pool).await;

    in_env!(&pool, env_id, |tx| {
        sqlx::query(
            "INSERT INTO ai.eval_baselines (env_id, prompt_name, prompt_version, metric, score, cases_total)
             VALUES ($1,'p',1,'accuracy',0.9,10)",
        )
        .bind(env_id)
        .execute(&mut *tx)
        .await
        .expect("baseline seeded");

        // One baseline per (prompt, version, metric) is what makes the
        // promotion verdict deterministic; two rows would mean two answers.
        let dup = sqlx::query(
            "INSERT INTO ai.eval_baselines (env_id, prompt_name, prompt_version, metric, score, cases_total)
             VALUES ($1,'p',1,'accuracy',0.5,10)",
        )
        .bind(env_id)
        .execute(&mut *tx)
        .await;
        assert!(dup.is_err(), "a baseline must not be ambiguous");

        // A different metric on the same version is a separate baseline.
        let other = sqlx::query(
            "INSERT INTO ai.eval_baselines (env_id, prompt_name, prompt_version, metric, score, cases_total)
             VALUES ($1,'p',1,'latency',0.5,10)",
        )
        .bind(env_id)
        .execute(&mut *tx)
        .await;
        assert!(other.is_ok(), "each metric baselines independently");
    });

    sentin8_ai_server::test_support::cleanup_env(&pool, env_id).await;
}

// ── Memory (v7) ──────────────────────────────────────────────────────────────

#[tokio::test]
async fn memory_kind_is_closed_set() {
    let Some(pool) = db_pool().await else {
        return;
    };
    let env_id = sentin8_ai_server::test_support::test_env(&pool).await;

    in_env!(&pool, env_id, |tx| {
        let bad = sqlx::query(
            "INSERT INTO ai.memories (env_id, owner_sub, agent_id, kind, content)
             VALUES ($1,'sub-1','agent-1','gossip','x')",
        )
        .bind(env_id)
        .execute(&mut *tx)
        .await;
        assert!(bad.is_err(), "an unknown memory kind must not be storable");

        for kind in ["fact", "preference", "episode"] {
            sqlx::query(
                "INSERT INTO ai.memories (env_id, owner_sub, agent_id, kind, content)
                 VALUES ($1,'sub-1','agent-1',$2,$2)",
            )
            .bind(env_id)
            .bind(kind)
            .execute(&mut *tx)
            .await
            .expect("every declared kind is storable");
        }
    });

    sentin8_ai_server::test_support::cleanup_env(&pool, env_id).await;
}

#[tokio::test]
async fn memory_deduplicates_identical_content_for_one_owner() {
    let Some(pool) = db_pool().await else {
        return;
    };
    let env_id = sentin8_ai_server::test_support::test_env(&pool).await;

    in_env!(&pool, env_id, |tx| {
        let ins = "INSERT INTO ai.memories (env_id, owner_sub, agent_id, kind, content)
                   VALUES ($1,'sub-1','agent-1','fact','likes tea')";
        sqlx::query(ins)
            .bind(env_id)
            .execute(&mut *tx)
            .await
            .expect("first write");
        // Re-deriving the same fact from a later conversation must not grow the
        // store - otherwise retrieval is flooded with duplicates of one fact.
        let dup = sqlx::query(ins).bind(env_id).execute(&mut *tx).await;
        assert!(dup.is_err(), "identical content for one owner deduplicates");

        // Another owner may hold the same content.
        let other_owner = sqlx::query(
            "INSERT INTO ai.memories (env_id, owner_sub, agent_id, kind, content)
             VALUES ($1,'sub-2','agent-1','fact','likes tea')",
        )
        .bind(env_id)
        .execute(&mut *tx)
        .await;
        assert!(
            other_owner.is_ok(),
            "content is scoped per owner, not global"
        );
    });

    sentin8_ai_server::test_support::cleanup_env(&pool, env_id).await;
}

#[tokio::test]
async fn memory_table_forces_row_level_security() {
    let Some(pool) = db_pool().await else {
        return;
    };
    // A memory is the most personal row the platform holds; FORCE RLS is the
    // backstop that keeps a bug in a handler from reading another subject's.
    let forced: bool = sqlx::query_scalar(
        "SELECT relforcerowsecurity FROM pg_class WHERE oid = 'ai.memories'::regclass",
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert!(forced, "ai.memories must FORCE row level security");

    let has_holder_policy: bool = sqlx::query_scalar(
        "SELECT EXISTS (
            SELECT 1 FROM pg_policies
            WHERE schemaname = 'ai' AND tablename = 'memories' AND policyname = 'ai_memories_holder'
        )",
    )
    .fetch_one(&pool)
    .await
    .unwrap();
    assert!(
        has_holder_policy,
        "memories must be holder-scoped, not merely env-scoped"
    );
}

// ── MCP egress (v8) ──────────────────────────────────────────────────────────

#[tokio::test]
async fn mcp_transport_refuses_stdio_at_the_column() {
    let Some(pool) = db_pool().await else {
        return;
    };
    let env_id = sentin8_ai_server::test_support::test_env(&pool).await;

    in_env!(&pool, env_id, |tx| {
        // stdio would mean the AI service executes a local process on behalf of
        // a tenant, which the platform does not permit - the CHECK makes that
        // impossible to store, not merely impossible to dispatch.
        let stdio = sqlx::query(
            "INSERT INTO ai.mcp_servers (env_id, name, transport, url)
             VALUES ($1,'local','stdio','file:///bin/sh')",
        )
        .bind(env_id)
        .execute(&mut *tx)
        .await;
        assert!(stdio.is_err(), "stdio transport must be unstorable");

        let http = sqlx::query(
            "INSERT INTO ai.mcp_servers (env_id, name, transport, url)
             VALUES ($1,'remote','streamable_http','https://mcp.example.test/rpc')",
        )
        .bind(env_id)
        .execute(&mut *tx)
        .await;
        assert!(http.is_ok(), "streamable HTTP is the supported transport");
    });

    sentin8_ai_server::test_support::cleanup_env(&pool, env_id).await;
}

#[tokio::test]
async fn mcp_server_url_must_be_http() {
    let Some(pool) = db_pool().await else {
        return;
    };
    let env_id = sentin8_ai_server::test_support::test_env(&pool).await;

    in_env!(&pool, env_id, |tx| {
        let bad = sqlx::query(
            "INSERT INTO ai.mcp_servers (env_id, name, transport, url)
             VALUES ($1,'s','streamable_http','file:///etc/passwd')",
        )
        .bind(env_id)
        .execute(&mut *tx)
        .await;
        assert!(bad.is_err(), "a non-HTTP MCP URL must not be storable");
    });

    sentin8_ai_server::test_support::cleanup_env(&pool, env_id).await;
}

#[tokio::test]
async fn exposed_mcp_tool_names_are_unique_per_env() {
    let Some(pool) = db_pool().await else {
        return;
    };
    let env_id = sentin8_ai_server::test_support::test_env(&pool).await;

    in_env!(&pool, env_id, |tx| {
        let server_id: uuid::Uuid = sqlx::query_scalar(
            "INSERT INTO ai.mcp_servers (env_id, name, transport, url)
             VALUES ($1,'srv','streamable_http','https://mcp.example.test/rpc')
             RETURNING id",
        )
        .bind(env_id)
        .fetch_one(&mut *tx)
        .await
        .unwrap();

        sqlx::query(
            "INSERT INTO ai.mcp_tools (env_id, server_id, name, exposed_name)
             VALUES ($1,$2,'search','srv__search')",
        )
        .bind(env_id)
        .bind(server_id)
        .execute(&mut *tx)
        .await
        .expect("first tool");

        // Two servers exposing the same namespaced name would make a tool call
        // ambiguous - the model sees one flat function list.
        let dup = sqlx::query(
            "INSERT INTO ai.mcp_tools (env_id, server_id, name, exposed_name)
             VALUES ($1,$2,'search','srv__search')",
        )
        .bind(env_id)
        .bind(server_id)
        .execute(&mut *tx)
        .await;
        assert!(dup.is_err(), "an exposed tool name must be unambiguous");
    });

    sentin8_ai_server::test_support::cleanup_env(&pool, env_id).await;
}

#[tokio::test]
async fn mcp_tools_cascade_with_their_server() {
    let Some(pool) = db_pool().await else {
        return;
    };
    let env_id = sentin8_ai_server::test_support::test_env(&pool).await;

    in_env!(&pool, env_id, |tx| {
        let server_id: uuid::Uuid = sqlx::query_scalar(
            "INSERT INTO ai.mcp_servers (env_id, name, transport, url)
             VALUES ($1,'gone','streamable_http','https://mcp.example.test/rpc')
             RETURNING id",
        )
        .bind(env_id)
        .fetch_one(&mut *tx)
        .await
        .unwrap();
        sqlx::query(
            "INSERT INTO ai.mcp_tools (env_id, server_id, name, exposed_name)
             VALUES ($1,$2,'t','gone__t')",
        )
        .bind(env_id)
        .bind(server_id)
        .execute(&mut *tx)
        .await
        .unwrap();

        // Removing a server must not leave its tools advertised to the model.
        sqlx::query("DELETE FROM ai.mcp_servers WHERE id = $1")
            .bind(server_id)
            .execute(&mut *tx)
            .await
            .unwrap();

        let left: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM ai.mcp_tools")
            .fetch_one(&mut *tx)
            .await
            .unwrap();
        assert_eq!(left, 0, "tools must cascade with their server");
    });

    sentin8_ai_server::test_support::cleanup_env(&pool, env_id).await;
}

// ── RLS sweep ────────────────────────────────────────────────────────────────

#[tokio::test]
async fn every_new_table_forces_row_level_security() {
    let Some(pool) = db_pool().await else {
        return;
    };
    // A new tenant table shipping without FORCE RLS is the single most common
    // isolation defect. This asserts the whole set at once so adding a plane
    // without the policy fails here.
    for table in [
        "ai.price_book",
        "ai.cost_ledger",
        "ai.eval_metrics",
        "ai.eval_baselines",
        "ai.memories",
        "ai.mcp_servers",
        "ai.mcp_tools",
    ] {
        let forced: bool =
            sqlx::query_scalar("SELECT relforcerowsecurity FROM pg_class WHERE oid = $1::regclass")
                .bind(table)
                .fetch_one(&pool)
                .await
                .unwrap_or_else(|e| panic!("{table} must exist: {e}"));
        assert!(forced, "{table} must FORCE row level security");
    }
}

// ── Memory extraction (the write half of §4.11) ─────────────────────────────

#[tokio::test]
async fn a_memory_records_provenance_and_origin_region() {
    let Some(pool) = db_pool().await else {
        return;
    };
    let env_id = sentin8_ai_server::test_support::test_env(&pool).await;
    let agent_id = uuid::Uuid::new_v4();
    let run_id = uuid::Uuid::new_v4();
    let conv_id = uuid::Uuid::new_v4();

    in_env!(&pool, env_id, |tx| {
        sqlx::query(
            "INSERT INTO ai.memories
                (env_id, owner_sub, agent_id, kind, content,
                 source_run_id, source_conversation_id, confidence, region)
             VALUES ($1,'sub-1',$2,'fact','prefers USD',$3,$4,0.9,'eu')",
        )
        .bind(env_id)
        .bind(agent_id)
        .bind(run_id)
        .bind(conv_id)
        .execute(&mut *tx)
        .await
        .expect("memory stored");

        // Provenance is what makes a memory explicable and removable when its
        // run is purged; the region is what keeps retrieval residency-safe.
        let (src_run, src_conv, region): (Option<uuid::Uuid>, Option<uuid::Uuid>, Option<String>) =
            sqlx::query_as(
                "SELECT source_run_id, source_conversation_id, region
                   FROM ai.memories WHERE content = 'prefers USD'",
            )
            .fetch_one(&mut *tx)
            .await
            .unwrap();
        assert_eq!(src_run, Some(run_id));
        assert_eq!(src_conv, Some(conv_id));
        assert_eq!(region.as_deref(), Some("eu"));
    });

    sentin8_ai_server::test_support::cleanup_env(&pool, env_id).await;
}

#[tokio::test]
async fn confidence_outside_the_unit_interval_is_unstorable() {
    let Some(pool) = db_pool().await else {
        return;
    };
    let env_id = sentin8_ai_server::test_support::test_env(&pool).await;

    in_env!(&pool, env_id, |tx| {
        // A confidence above 1 would make every threshold comparison meaningless.
        let bad = sqlx::query(
            "INSERT INTO ai.memories (env_id, owner_sub, agent_id, kind, content, confidence)
             VALUES ($1,'sub-1',$2,'fact','x',1.5)",
        )
        .bind(env_id)
        .bind(uuid::Uuid::new_v4())
        .execute(&mut *tx)
        .await;
        assert!(bad.is_err(), "confidence must stay within [0,1]");
    });

    sentin8_ai_server::test_support::cleanup_env(&pool, env_id).await;
}

#[tokio::test]
async fn empty_memory_content_is_unstorable() {
    let Some(pool) = db_pool().await else {
        return;
    };
    let env_id = sentin8_ai_server::test_support::test_env(&pool).await;

    in_env!(&pool, env_id, |tx| {
        let bad = sqlx::query(
            "INSERT INTO ai.memories (env_id, owner_sub, agent_id, kind, content)
             VALUES ($1,'sub-1',$2,'fact','')",
        )
        .bind(env_id)
        .bind(uuid::Uuid::new_v4())
        .execute(&mut *tx)
        .await;
        assert!(bad.is_err(), "an empty memory is not a memory");
    });

    sentin8_ai_server::test_support::cleanup_env(&pool, env_id).await;
}

#[tokio::test]
async fn memory_retention_is_off_by_default_and_bounded_by_the_policy() {
    let Some(pool) = db_pool().await else {
        return;
    };
    let env_id = sentin8_ai_server::test_support::test_env(&pool).await;

    in_env!(&pool, env_id, |tx| {
        // The default must be "off": memory is an opt-in capability, not a
        // silent data-collection channel.
        let (enabled, days): (bool, i32) = sqlx::query_as(
            "INSERT INTO ai.agent_policies (env_id, name) VALUES ($1,'default')
             ON CONFLICT (env_id, name) DO UPDATE SET updated_at = now()
             RETURNING memory_enabled, memory_retention_days",
        )
        .bind(env_id)
        .fetch_one(&mut *tx)
        .await
        .unwrap();
        assert!(!enabled, "memory must be opt-in");
        assert!(
            days > 0,
            "a retention window must be bounded, never infinite"
        );
    });

    sentin8_ai_server::test_support::cleanup_env(&pool, env_id).await;
}

#[tokio::test]
async fn memory_is_holder_scoped_not_merely_env_scoped() {
    let Some(pool) = db_pool().await else {
        return;
    };
    let env_id = sentin8_ai_server::test_support::test_env(&pool).await;

    // Seed as sub-1 and COMMIT, so a mis-scoped read has something to leak.
    seed_env!(&pool, env_id, |tx| {
        sqlx::query(
            "INSERT INTO ai.memories (env_id, owner_sub, agent_id, kind, content)
             VALUES ($1,'sub-1',$2,'fact','private to sub-1')",
        )
        .bind(env_id)
        .bind(uuid::Uuid::new_v4())
        .execute(&mut *tx)
        .await
        .expect("memory seeded");
    });

    // The holder claims the subject id the table's policy keys on.
    let own = {
        let mut tx = pool.begin().await.unwrap();
        sqlx::query("SET LOCAL ROLE sentin8_ai_service")
            .execute(&mut *tx)
            .await
            .unwrap();
        sqlx::query("SELECT sentin8_set_tenant_context($1)")
            .bind(env_id)
            .execute(&mut *tx)
            .await
            .unwrap();
        sqlx::query("SELECT set_config('app.subject_id', 'sub-1', true)")
            .execute(&mut *tx)
            .await
            .ok();
        let n: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM ai.memories")
            .fetch_one(&mut *tx)
            .await
            .unwrap();
        tx.rollback().await.ok();
        n
    };
    assert_eq!(own, 1, "the holder must see their own memory");

    // A different subject in the same env must not.
    let peer = {
        let mut tx = pool.begin().await.unwrap();
        sqlx::query("SET LOCAL ROLE sentin8_ai_service")
            .execute(&mut *tx)
            .await
            .unwrap();
        sqlx::query("SELECT sentin8_set_tenant_context($1)")
            .bind(env_id)
            .execute(&mut *tx)
            .await
            .unwrap();
        sqlx::query("SELECT set_config('app.subject_id', 'sub-2', true)")
            .execute(&mut *tx)
            .await
            .ok();
        let n: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM ai.memories")
            .fetch_one(&mut *tx)
            .await
            .unwrap();
        tx.rollback().await.ok();
        n
    };
    assert_eq!(peer, 0, "a peer must not see another subject's memory");

    sqlx::query("DELETE FROM ai.memories WHERE env_id = $1")
        .bind(env_id)
        .execute(&pool)
        .await
        .ok();
    sentin8_ai_server::test_support::cleanup_env(&pool, env_id).await;
}
