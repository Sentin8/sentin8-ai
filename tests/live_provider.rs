// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:AI
// SPDX-License-Identifier: Apache-2.0

//! End-to-end agent turns against a REAL model provider.
//!
//! The unit and integration suites prove the loop's logic against mocks. They
//! cannot answer the question an operator actually asks: *does an agent work on
//! this fleet?* That question spans layers that are each tested separately and
//! were never tested together - the `ai.providers` row, the `credential_ref`
//! resolution, the adapter's wire shape, and the request the turn loop builds.
//!
//! OPT-IN and COST-BOUNDED. Run it with:
//!
//! ```text
//! SENTIN8_AI_LIVE_PROVIDER=1 \
//! SENTIN8_AI_LIVE_BASE_URL=https://ollama.com \
//! SENTIN8_AI_LIVE_CRED_REF=file:///path/to/key \
//! SENTIN8_AI_LIVE_MODEL=deepseek-v4.1-flash \
//!   cargo test --test live_provider -- --nocapture
//! ```
//!
//! Runtime-skip (never `#[ignore]`) when the opt-in is absent, so a plain
//! `cargo test` on a machine with no credential stays green and offline.
//!
//! Assertions are on OBSERVABLE FACTS - token counts, error classification,
//! non-empty content - never on the model's exact words, which are not
//! deterministic.

use sentin8_ai_server::providers::{
    ChatMessage, CompletionProvider, CompletionRequest, OllamaCloudAdapter, ProviderCredential,
};

/// Opt-in switch. Without it the test spends nothing.
const OPT_IN: &str = "SENTIN8_AI_LIVE_PROVIDER";

fn opted_in() -> bool {
    std::env::var(OPT_IN).map(|v| v == "1").unwrap_or(false)
}

/// A minimal, bounded request: a few tokens so a runaway generation cannot
/// drain an account.
fn tiny_request(model: &str) -> CompletionRequest {
    CompletionRequest {
        model: model.to_string(),
        messages: vec![ChatMessage {
            role: "user".into(),
            content: "Reply with exactly the two characters: OK".into(),
            images: Vec::new(),
            tool_calls: None,
            tool_call_id: None,
        }],
        temperature: Some(0.0),
        max_tokens: Some(16),
        tools: Vec::new(),
        tool_choice: None,
        response_format: None,
    }
}

/// The provider endpoint and model under test.
fn target() -> Option<(String, String)> {
    let base = std::env::var("SENTIN8_AI_LIVE_BASE_URL").ok()?;
    let model = std::env::var("SENTIN8_AI_LIVE_MODEL").ok()?;
    Some((base, model))
}

/// Resolve the credential through the REAL resolver.
///
/// Deliberately not `std::fs::read` - re-implementing the `file://`/`env://`/
/// `secrets://` chain in the test would let a ref-format regression pass here
/// and fail in production.
async fn resolve_credential() -> Option<ProviderCredential> {
    let reference = std::env::var("SENTIN8_AI_LIVE_CRED_REF").ok()?;
    let key = sentin8_ai_server::config::resolve_credential_for_test(&reference).await?;
    assert!(
        !key.trim().is_empty(),
        "the credential reference resolved to an EMPTY value - the ref is right but the \
         secret behind it is not"
    );
    // A key file with a trailing newline is a common operator mistake; the
    // resolver returns bytes verbatim, so the adapter would send
    // "Bearer <key>\n" and get a 401 with no useful message.
    assert_eq!(
        key.trim(),
        key,
        "the stored credential has surrounding whitespace, which breaks the Authorization header"
    );
    Some(ProviderCredential::Bearer(key))
}

#[tokio::test]
async fn the_configured_provider_answers_a_bounded_request() {
    if !opted_in() {
        eprintln!("skipping live provider test - set {OPT_IN}=1 to spend real tokens");
        return;
    }
    sentin8::tls::crypto::sentin8_pq_provider()
        .install_default()
        .ok();
    let Some((base_url, model)) = target() else {
        eprintln!("skipping - set SENTIN8_AI_LIVE_BASE_URL and SENTIN8_AI_LIVE_MODEL");
        return;
    };
    let Some(credential) = resolve_credential().await else {
        panic!(
            "the credential reference did not resolve - this is the 'provider reports \
             not configured' class, and it fails the same way in production"
        );
    };

    let adapter = OllamaCloudAdapter { base_url };
    let client = reqwest::Client::new();
    let resp = adapter
        .complete(&client, &credential, &tiny_request(&model))
        .await
        .expect("the configured provider must answer a valid request");

    assert!(
        !resp.content.trim().is_empty(),
        "a 200 with empty content means the wire shape no longer matches this provider"
    );
    assert!(
        resp.input_tokens > 0 && resp.output_tokens > 0,
        "usage must be provider-reported (estimated-only usage hides billing drift): \
         in={} out={}",
        resp.input_tokens,
        resp.output_tokens
    );
    eprintln!(
        "live ok: model={model} reply={:?} in={} out={} finish={:?}",
        resp.content.trim(),
        resp.input_tokens,
        resp.output_tokens,
        resp.finish_reason
    );
}

#[tokio::test]
async fn a_bad_credential_is_classified_terminal_not_retried() {
    if !opted_in() {
        eprintln!("skipping live provider test - set {OPT_IN}=1 to spend real tokens");
        return;
    }
    sentin8::tls::crypto::sentin8_pq_provider()
        .install_default()
        .ok();
    let Some((base_url, model)) = target() else {
        return;
    };

    let adapter = OllamaCloudAdapter { base_url };
    let client = reqwest::Client::new();
    let bogus = ProviderCredential::Bearer("definitely-not-a-valid-key".to_string());
    let err = adapter
        .complete(&client, &bogus, &tiny_request(&model))
        .await
        .expect_err("a bad credential must not succeed");

    // A 401 is TERMINAL. Classifying it transient would retry until the budget
    // gate trips and delay the operator's diagnosis with a misleading failure.
    assert!(
        !err.is_retryable(),
        "an auth failure must be terminal, not retried: {err:?}"
    );
}

#[tokio::test]
async fn the_seeded_agent_is_assemblable_from_its_three_rows() {
    // Proves the rows a turn needs agree: the agent's prompt exists at the
    // pinned version, the policy admits the prompt's model, and a provider row
    // advertises that model's provider. A mismatch is the "agent exists but
    // 422s on the first turn" class, which no single-layer test can see.
    use sqlx::Row;

    let url = match std::env::var("SENTIN8_AI_DB_DSN") {
        Ok(u) => u,
        Err(_) => {
            eprintln!("skipping assembly check - SENTIN8_AI_DB_DSN unset");
            return;
        }
    };
    let pool = match sqlx::PgPool::connect(&url).await {
        Ok(p) => p,
        Err(e) => {
            eprintln!("skipping assembly check - PostgreSQL unreachable: {e}");
            return;
        }
    };
    let env_id: uuid::Uuid = "00000000-0000-0000-0000-000000000002"
        .parse()
        .expect("platform env uuid");

    let mut tx = match pool.begin().await {
        Ok(t) => t,
        Err(e) => {
            eprintln!("skipping assembly check - cannot begin a transaction: {e}");
            return;
        }
    };
    if let Err(e) = sqlx::query("SELECT sentin8_set_tenant_context($1)")
        .bind(env_id)
        .execute(&mut *tx)
        .await
    {
        eprintln!("skipping assembly check - tenant context: {e}");
        return;
    }

    let row = sqlx::query(
        "SELECT p.model_primary, pol.allowed_models, pr.models
           FROM ai.agents a
           JOIN ai.prompts p
             ON p.name = a.prompt_name AND p.version = a.prompt_version AND p.env_id = a.env_id
           JOIN ai.agent_policies pol ON pol.name = a.policy_name AND pol.env_id = a.env_id
           LEFT JOIN ai.providers pr
             ON pr.env_id = a.env_id AND pr.provider = split_part(p.model_primary, '/', 1)
          WHERE a.env_id = $1 AND a.name = 'e2e-agent'",
    )
    .bind(env_id)
    .fetch_optional(&mut *tx)
    .await;

    let row = match row {
        Ok(Some(r)) => r,
        Ok(None) => {
            tx.rollback().await.ok();
            eprintln!("no seeded e2e-agent; skipping assembly check");
            return;
        }
        Err(e) => {
            eprintln!("skipping assembly check - query: {e}");
            return;
        }
    };

    let model_primary: String = row.get("model_primary");
    let allowed: serde_json::Value = row.get("allowed_models");
    let advertised: Option<serde_json::Value> = row.get("models");

    assert!(
        advertised.is_some(),
        "the prompt names provider {provider:?} but no ai.providers row matches it - every \
         turn would 422 'not configured for this environment'",
        provider = model_primary.split('/').next().unwrap_or("")
    );
    let allowed_list: Vec<&str> = allowed
        .as_array()
        .expect("allowed_models must be a JSON array")
        .iter()
        .filter_map(|v| v.as_str())
        .collect();
    assert!(
        allowed_list.contains(&model_primary.as_str()),
        "the policy must admit the prompt's model {model_primary:?}; it allows {allowed_list:?}"
    );

    tx.rollback().await.ok();
}
