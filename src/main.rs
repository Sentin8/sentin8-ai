// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:AI
// SPDX-License-Identifier: Apache-2.0

//! Sentin8 AI - platform AI capability layer.
//!
//! Boot runs on the platform `sentin8-shell` crate: registration flag,
//! PQ provider, config, capped pool, PG18 check, state binding, OpenAPI
//! merge, middleware stack and PQ-TLS listener are owned by the shell. This
//! binary supplies only its registration data, state and routes.

mod a2a;
mod admin_ui;
mod agent;
mod agent_gateway;
mod ai_aliases;
#[allow(dead_code)]
#[allow(dead_code)]
mod auth;
mod billing;
mod compliance;
#[allow(dead_code)]
mod config;
mod conversation;
#[allow(dead_code)]
mod evaluation;
mod handlers;
mod jobs;
mod mcp;
mod memory;
mod memory_consumer;
mod metrics;
mod openapi;

// The utoipa dump as a fn pointer for registration.rs (which cannot
// name crate::openapi - tests embed registration.rs into harness crates
// with no openapi module; see registration.rs).
#[cfg_attr(test, allow(dead_code))]
static OPENAPI_DUMP: fn() -> serde_json::Value = || {
    use utoipa::OpenApi as _;
    serde_json::to_value(openapi::AiOpenApi::openapi()).unwrap_or(serde_json::Value::Null)
};

mod policy;
#[allow(dead_code)]
mod provider_routes;
#[allow(dead_code)]
mod providers;
#[allow(dead_code)]
mod rate_limit;
mod registration;
mod residency;
#[allow(dead_code)]
mod responses_handlers;
#[allow(dead_code)]
mod responses_store;
#[allow(dead_code)]
mod responses_wire;
mod safety;
#[allow(dead_code)]
mod server;
#[allow(dead_code)]
mod tools;
#[allow(dead_code)]
mod turn;
#[allow(dead_code)]
mod vision;

use utoipa::OpenApi;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    sentin8::shell::serve(
        sentin8::shell::Sentin8Shell::new("sentin8:ai", "SENTIN8_AI")
            .with_registration(registration::print)
            .with_state(server::build_state)
            .with_own_health()
            .with_router(|router, _state| server::routes(router))
            .with_openapi(openapi::AiOpenApi::openapi()),
    )
    .await
}
