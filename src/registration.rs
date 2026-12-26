// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:AI
// SPDX-License-Identifier: Apache-2.0

//! Service self-registration data for Sentin8:AI.
//!
//! Output via `--print-registration` flag. The CLI runs the binary with this
//! flag and consumes the JSON to register the service in the platform DB.
//! See.

use sentin8::registration::{
    AdminScope, AdminUi, AdminUiPage, PgRole, PolicySetDecl, Registration, RelationDecl,
    ScheduleDecl, SqlMigration,
};
const PG_ROLES: &[PgRole] = &[PgRole {
    scope: "sentin8:ai:completion:write,sentin8:ai:chat:write,sentin8:ai:vision:write,sentin8:ai:embedding:write,sentin8:ai:retrieval:read",
    role: "sentin8_ai_service",
    bypass_rls: false,
    database: "sentin8",
    cross_schema_grants: &[],
}];

const ADMIN_UI_PAGES: &[AdminUiPage] = &[
    // First in the list on purpose: an approval is a blocked run. Every
    // other page is observability, this one is the work queue.
    AdminUiPage {
        route: "approvals",
        label: "Approvals",
        ui_endpoint: "/v1/admin/ui/approvals",
        data_endpoint: "/v1/admin/approvals",
        icon: "0xe8b0",
    },
    AdminUiPage {
        route: "prompts",
        label: "Prompts",
        ui_endpoint: "/v1/admin/ui/prompts",
        data_endpoint: "/v1/admin/prompts",
        icon: "0xe146",
    },
    AdminUiPage {
        route: "providers",
        label: "Providers",
        ui_endpoint: "/v1/admin/ui/providers",
        data_endpoint: "/v1/admin/providers",
        icon: "0xe8b8",
    },
    AdminUiPage {
        route: "traces",
        label: "Traces",
        ui_endpoint: "/v1/admin/ui/traces",
        data_endpoint: "/v1/admin/traces",
        icon: "0xe9d5",
    },
    AdminUiPage {
        route: "budgets",
        label: "Budgets",
        ui_endpoint: "/v1/admin/ui/budgets",
        data_endpoint: "/v1/admin/budgets",
        icon: "0xe8a3",
    },
    AdminUiPage {
        route: "dlq",
        label: "AI DLQ",
        ui_endpoint: "/v1/admin/ui/dlq",
        data_endpoint: "/v1/admin/dlq",
        icon: "0xe8b2",
    },
    AdminUiPage {
        route: "evaluations",
        label: "Evaluations",
        ui_endpoint: "/v1/admin/ui/evaluations",
        data_endpoint: "/v1/admin/evaluations",
        icon: "0xef82",
    },
    AdminUiPage {
        route: "policy-sets",
        label: "Policy Sets",
        ui_endpoint: "/v1/admin/ui/policy-sets",
        data_endpoint: "/v1/admin/policy-sets",
        icon: "0xe8b8",
    },
    AdminUiPage {
        route: "policy-decisions",
        label: "Policy Decisions",
        ui_endpoint: "/v1/admin/ui/policy-decisions",
        data_endpoint: "/v1/admin/policy-decisions",
        icon: "0xf070",
    },
];

const SQL_1_INIT: &str = include_str!("../sql/init.sql");
const SQL_2_EMBEDDING_MODEL_VERSION: &str = include_str!("../sql/v2_embedding_model_version.sql");
const SQL_3_AGENT_PLANE: &str = include_str!("../sql/v3_agent_plane.sql");
/// v4 - data residency attributes (ai DESIGN.md §4.9). A separate version
/// rather than an edit to v3, because v3 is already recorded in
/// `sys.vertical_migrations` and the runner skips a recorded version.
const SQL_4_RESIDENCY: &str = include_str!("../sql/v4_residency.sql");
/// v5 - cost attribution: `ai.price_book` + `ai.cost_ledger` (AI DESIGN.md
/// §5, AIFIRST-9).
const SQL_5_COST: &str = include_str!("../sql/v5_cost.sql");
/// v6 - evaluation metrics + baselines (ai DESIGN.md §4.10, AIFIRST-5).
const SQL_6_EVALUATION: &str = include_str!("../sql/v6_evaluation.sql");
/// v7 - long-term memory (ai DESIGN.md §4.11, AIFIRST-6).
const SQL_7_MEMORY: &str = include_str!("../sql/v7_memory.sql");
/// v8 - MCP servers + discovered tools (ai DESIGN.md §4.7, AIFIRST-3).
const SQL_8_MCP: &str = include_str!("../sql/v8_mcp.sql");
const SQL_9_RESPONSES: &str = include_str!("../sql/v9_responses.sql");

/// Serialize the utoipa OpenAPI spec (used for the `all` and `openapi` sections).

/// Default declarative policy sets (Sentin8:Policy design /):
/// action-granular scope permits over the LIVE effective scope set. Seeded
/// `origin='platform'`, `mode='enforced'` ( - step 5 is
/// the only gate; shadow is the emergency one-UPDATE rollback lever only).
const POLICIES: &[PolicySetDecl] = &[
    PolicySetDecl {
        policy_set_name: "scope-mirror",
        description: "Action-granular scope permits for sentin8:ai over the LIVE effective scope set. Enforced - step 5 is the only gate.",
        policies: "permit(principal, action == Action::\"sentin8:ai:completion:write\", resource) when { principal.scopes.contains(\"sentin8:ai:completion:write\") };\npermit(principal, action == Action::\"sentin8:ai:chat:write\", resource) when { principal.scopes.contains(\"sentin8:ai:chat:write\") };\npermit(principal, action == Action::\"sentin8:ai:vision:write\", resource) when { principal.scopes.contains(\"sentin8:ai:vision:write\") };\npermit(principal, action == Action::\"sentin8:ai:embedding:write\", resource) when { principal.scopes.contains(\"sentin8:ai:embedding:write\") };\npermit(principal, action == Action::\"sentin8:ai:retrieval:read\", resource) when { principal.scopes.contains(\"sentin8:ai:retrieval:read\") };\npermit(principal, action == Action::\"sentin8:ai:prompt:read\", resource) when { principal.scopes.contains(\"sentin8:ai:prompt:read\") || principal.scopes.contains(\"sentin8:ai:prompt:write\") };\npermit(principal, action == Action::\"sentin8:ai:prompt:write\", resource) when { principal.scopes.contains(\"sentin8:ai:prompt:write\") };\npermit(principal, action == Action::\"sentin8:ai:conversation:read\", resource) when { principal.scopes.contains(\"sentin8:ai:conversation:read\") || principal.scopes.contains(\"sentin8:ai:conversation:write\") };\npermit(principal, action == Action::\"sentin8:ai:conversation:write\", resource) when { principal.scopes.contains(\"sentin8:ai:conversation:write\") };\npermit(principal, action == Action::\"sentin8:ai:responses:read\", resource) when { principal.scopes.contains(\"sentin8:ai:responses:read\") || principal.scopes.contains(\"sentin8:ai:responses:write\") };\npermit(principal, action == Action::\"sentin8:ai:responses:write\", resource) when { principal.scopes.contains(\"sentin8:ai:responses:write\") };\npermit(principal, action == Action::\"sentin8:ai:agent:run\", resource) when { principal.scopes.contains(\"sentin8:ai:agent:run\") };\npermit(principal, action == Action::\"sentin8:ai:agent:read\", resource) when { principal.scopes.contains(\"sentin8:ai:agent:read\") || principal.scopes.contains(\"sentin8:ai:agent:write\") };\npermit(principal, action == Action::\"sentin8:ai:agent:write\", resource) when { principal.scopes.contains(\"sentin8:ai:agent:write\") };\npermit(principal, action == Action::\"sentin8:ai:agent:approve\", resource) when { principal.scopes.contains(\"sentin8:ai:agent:approve\") || principal.scopes.contains(\"sentin8:ai:agent:write\") };\npermit(principal, action == Action::\"sentin8:ai:tool:read\", resource) when { principal.scopes.contains(\"sentin8:ai:tool:read\") || principal.scopes.contains(\"sentin8:ai:tool:write\") };\npermit(principal, action == Action::\"sentin8:ai:tool:write\", resource) when { principal.scopes.contains(\"sentin8:ai:tool:write\") };\npermit(principal, action == Action::\"sentin8:ai:infer:write\", resource) when { principal.scopes.contains(\"sentin8:ai:infer:write\") };",
        schema: None,
        mode: "enforced",
        default_enabled: true,
    },
];

/// Default ReBAC relation tuples (design) - none declared by this
/// service today; env admins author their own graph via the admin API.
const RELATIONS: &[RelationDecl] = &[];

/// Cross-service actions AI exposes to the BFF generic dispatcher
/// (`/bff/action/{action}`). `agent.turn` opens a turn; `agent.approve`
/// decides a paused approval. Design: ai DESIGN.md §4.1.
const SERVICE_ACTIONS: &[sentin8::registration::ServiceActionEntry] = &[
    sentin8::registration::ServiceActionEntry {
        action: "agent.turn",
        service_type: "sentin8:ai",
        platform_domain_key: "ai",
        method: "POST",
        endpoint: "/v1/conversations/{conversation_id}/turns",
        scope: "sentin8:ai:agent:run",
    },
    sentin8::registration::ServiceActionEntry {
        action: "agent.approve",
        service_type: "sentin8:ai",
        platform_domain_key: "ai",
        method: "POST",
        endpoint: "/v1/approvals/{approval_id}/decide",
        scope: "sentin8:ai:agent:approve",
    },
];

/// Declarative event→work bindings (AGENTS.md "event-driven execution"):
/// the AI service consumes its own stream family directly (document
/// pipeline, embedding/summary jobs) and binds the Cron maintenance
/// schedules. Registered at enroll; the platform never hardcodes these.
///
/// `json!` is not const-callable, so the slice is leaked once per process
/// (registration runs once at boot/`--print-registration`).
fn event_triggers() -> &'static [sentin8::registration::EventTriggerDecl] {
    use std::sync::OnceLock;
    static TRIGGERS: OnceLock<&'static [sentin8::registration::EventTriggerDecl]> = OnceLock::new();
    TRIGGERS.get_or_init(|| {
        let decls = vec![
            // Document pipeline - document.uploaded events from ANY
            // vertical route to the AI direct consumer (stream family `ai`).
            sentin8::registration::EventTriggerDecl {
                event_type: "document:uploaded",
                target: serde_json::json!({ "kind": "direct", "consumer": "document-pipeline" }),
                consumer_group: crate::jobs::DOCUMENT_CONSUMER_GROUP,
                retry: serde_json::json!({ "max_retries": 3, "backoff": "exponential" }),
            },
            // Cron maintenance - trace archiving + stale re-embedding.
            sentin8::registration::EventTriggerDecl {
                event_type: "sentin8:ai:trace:archive",
                target: serde_json::json!({ "kind": "cron", "schedule_type": "ai-trace-archive" }),
                consumer_group: "sentin8-ai-maintenance",
                retry: serde_json::json!({ "max_retries": 2, "backoff": "exponential" }),
            },
            sentin8::registration::EventTriggerDecl {
                event_type: "sentin8:ai:embedding:stale",
                target: serde_json::json!({ "kind": "cron", "schedule_type": "ai-reembed-stale" }),
                consumer_group: "sentin8-ai-maintenance",
                retry: serde_json::json!({ "max_retries": 2, "backoff": "exponential" }),
            },
            // Memory extraction (ai DESIGN.md §4.11): `run:completed` carries
            // the owner, agent, and origin region, so the consumer extracts
            // without calling back into this service.
            sentin8::registration::EventTriggerDecl {
                event_type: "sentin8:ai:run:completed",
                target: serde_json::json!({ "kind": "direct", "consumer": "memory" }),
                consumer_group: crate::jobs::MEMORY_CONSUMER_GROUP,
                retry: serde_json::json!({ "max_retries": 3, "backoff": "exponential" }),
            },
            // Agent turn trigger: an inbound event opens a turn instead of a
            // job. `target.kind: "agent"` is the declarative binding the
            // dispatcher routes to `POST /v1/conversations/{id}/turns`.
            sentin8::registration::EventTriggerDecl {
                event_type: "sentin8:ai:agent:turn_requested",
                target: serde_json::json!({ "kind": "agent", "agent_name": "" }),
                consumer_group: "sentin8-ai-agent",
                retry: serde_json::json!({ "max_retries": 2, "backoff": "exponential" }),
            },
        ];
        Box::leak(decls.into_boxed_slice())
    })
}
/// Print the registration JSON to stdout.
///
/// With no `--section` argument, outputs the full registration object.
/// With `--section=<name>`, outputs only that section as a standalone JSON value.
/// M2M DCR workload grants (self-registration): this
/// service's own `certless:<workload>` rows, upserted by `vertical enroll`.
/// The static auth seed is retired - this declaration is the ONLY
/// provisioning path (architecture- "DCR is dynamic").
/// Cover BOTH the full-identity `-policy` spelling (policy_bus_client) and
/// the bare `{short}-policy` spelling (stat_emit); the gate's superset
/// check admits any requested subset.
const M2M_GRANTS: &[sentin8::registration::M2mGrant] = &[
    sentin8::registration::M2mGrant {
        workload: "ai-audit",
        scopes: &["sentin8:sys:audit:write"],
    },
    sentin8::registration::M2mGrant {
        workload: "sentin8:ai",
        scopes: &[
            "sentin8:bus:consume",
            "sentin8:bus:produce",
            "sentin8:stat:measure",
        ],
    },
    // `ai` is the workload this service actually AUTHENTICATES as: the Bus SSE
    // consumer and the Sentin8:Secrets resolve both mint/load the `ai`
    // certificate (`server.rs`, `config::credential_from_ref`). A grant on any
    // other slug is inert for them - the certificate is the identity, so the
    // scopes must sit on the workload whose certificate is presented.
    sentin8::registration::M2mGrant {
        workload: "ai",
        scopes: &[
            "sentin8:bus:consume",
            "sentin8:stat:measure",
            // Provider credentials (ai DESIGN.md §4.6): `credential_from_ref`
            // resolves `secrets://ai/<name>` over THIS workload's certificate.
            // Without the grant every provider reports unconfigured - the
            // resolution is fail-closed, never a fallback to env/file.
            "sentin8:secrets:secret:read",
        ],
    },
    sentin8::registration::M2mGrant {
        workload: "ai-stat",
        scopes: &["sentin8:stat:measure"],
    },
    // The outbound proxy-back client (server.rs `outbound_m2m_source`):
    // proxy-back calls to Flow/Cron/Storage on the AI pipeline.
    sentin8::registration::M2mGrant {
        workload: "ai-proxy",
        scopes: &[
            "sentin8:flow:write",
            "sentin8:cron:write",
            "sentin8:storage:env:read",
            "sentin8:storage:env:write",
            // The in-fleet model runtime edge: AI is the caller that reaches
            // Sentin8:Infer as a provider (ai DESIGN.md §1 - the runtime is
            // a stateless compute leaf, AI owns the conversation state).
            "sentin8:infer:chat:write",
            "sentin8:infer:embeddings:write",
            "sentin8:infer:model:read",
        ],
    },
    sentin8::registration::M2mGrant {
        workload: "sentin8:ai-policy",
        scopes: &["sentin8:bus:consume", "sentin8:stat:measure"],
    },
    sentin8::registration::M2mGrant {
        workload: "ai-policy",
        scopes: &["sentin8:bus:consume", "sentin8:stat:measure"],
    },
    // (design/sentin8-vertical-data-plane-contract.md §VDC.7): the database-free HostContextResolver’s resolve workload - cache miss calls Sys `GET /v1/resolve/hostname`.
    sentin8::registration::M2mGrant {
        workload: "sentin8-ai-tls",
        scopes: &["sentin8:sys:instances:read"],
    },
];

pub fn print(section: Option<String>) -> anyhow::Result<()> {
    // The utoipa dump is a BINARY-crate static (main.rs): the embedded test
    // harnesses that compose this file cannot see it and never print a spec.
    #[cfg(not(test))]
    let dump: fn() -> serde_json::Value = crate::OPENAPI_DUMP;
    #[cfg(test)]
    let dump: fn() -> serde_json::Value = || serde_json::Value::Null;

    let reg = Registration {
        service_type: "sentin8:ai",
        subdomain: "ai",
        health_path: "/v1/health",
        exposure: "",
        admin_scopes: &[
            // Granular vocabulary : handlers gate each
            // primitive on its `sentin8:ai:{resource}:{action}` scope.
            AdminScope::Tuple("sentin8:ai:admin", "sentin8:ai:completion:write"),
            AdminScope::Tuple("sentin8:ai:admin", "sentin8:ai:chat:write"),
            // Vision input (ai DESIGN.md §4.15): an image-bearing chat
            // request evaluates BOTH chat:write and vision:write.
            AdminScope::Tuple("sentin8:ai:admin", "sentin8:ai:vision:write"),
            AdminScope::Tuple("sentin8:ai:admin", "sentin8:ai:embedding:write"),
            AdminScope::Tuple("sentin8:ai:admin", "sentin8:ai:retrieval:read"),
            AdminScope::Tuple("sentin8:ai:admin", "sentin8:ai:prompt:read"),
            AdminScope::Tuple("sentin8:ai:admin", "sentin8:ai:prompt:write"),
            AdminScope::Tuple("sentin8:ai:admin", "sentin8:ai:conversation:read"),
            AdminScope::Tuple("sentin8:ai:admin", "sentin8:ai:conversation:write"),
            // Responses API (ai DESIGN §4.14): the stateful chat contract.
            AdminScope::Tuple("sentin8:ai:admin", "sentin8:ai:responses:read"),
            AdminScope::Tuple("sentin8:ai:admin", "sentin8:ai:responses:write"),
            AdminScope::Tuple("sentin8:ai:admin", "sentin8:ai:agent:run"),
            AdminScope::Tuple("sentin8:ai:admin", "sentin8:ai:agent:read"),
            AdminScope::Tuple("sentin8:ai:admin", "sentin8:ai:agent:write"),
            AdminScope::Tuple("sentin8:ai:admin", "sentin8:ai:agent:approve"),
            AdminScope::Tuple("sentin8:ai:admin", "sentin8:ai:tool:read"),
            AdminScope::Tuple("sentin8:ai:admin", "sentin8:ai:tool:write"),
            // Policy-admin surface (policy design; per-service scope).
            AdminScope::Tuple("sentin8:ai:admin", "sentin8:ai:policy:read"),
            AdminScope::Tuple("sentin8:ai:admin", "sentin8:ai:policy:write"),
        ],
        error_codes: &[],
        consent_providers: &[],
        consent_flows: &[],
        admin_ui: Some(AdminUi {
            label: "AI",
            icon: "0xe146",
            service_flag: "ai",
            pages: ADMIN_UI_PAGES,
        }),
        sql_migrations: vec![
            SqlMigration {
                version: 1,
                name: "init",
                sql: SQL_1_INIT,
            },
            SqlMigration {
                version: 2,
                name: "embedding_model_version",
                sql: SQL_2_EMBEDDING_MODEL_VERSION,
            },
            SqlMigration {
                version: 3,
                name: "agent_plane",
                sql: SQL_3_AGENT_PLANE,
            },
            SqlMigration {
                version: 4,
                name: "residency",
                sql: SQL_4_RESIDENCY,
            },
            SqlMigration {
                version: 5,
                name: "cost",
                sql: SQL_5_COST,
            },
            SqlMigration {
                version: 6,
                name: "evaluation",
                sql: SQL_6_EVALUATION,
            },
            SqlMigration {
                version: 7,
                name: "memory",
                sql: SQL_7_MEMORY,
            },
            SqlMigration {
                version: 8,
                name: "mcp",
                sql: SQL_8_MCP,
            },
            SqlMigration {
                version: 9,
                name: "responses",
                sql: SQL_9_RESPONSES,
            },
        ],
        pg_roles: PG_ROLES,
        policies: POLICIES,
        relations: RELATIONS,
        event_triggers: event_triggers(),
        // Declarative maintenance schedules (SDD §2.4) - provisioned by
        // `vertical enroll`, fired by cron against the internal proxy-back
        // endpoint (no boot-time cron calls). Weekly trace archive
        // (Sundays 03:00) + nightly stale re-embedding (daily 04:00).
        schedules: &[
            ScheduleDecl {
                schedule_type: "ai-trace-archive",
                cron_expression: "0 3 * * 0",
                timezone: "UTC",
                target_config: r#"{"internalPath": "/v1/internal", "scheduleType": "ai-trace-archive"}"#,
                max_retries: 3,
            },
            ScheduleDecl {
                schedule_type: "ai-reembed-stale",
                cron_expression: "0 4 * * *",
                timezone: "UTC",
                target_config: r#"{"internalPath": "/v1/internal", "scheduleType": "ai-reembed-stale"}"#,
                max_retries: 3,
            },
        ],
        audit_findings: None,
        service_actions: Some(SERVICE_ACTIONS),
        m2m_grants: Some(M2M_GRANTS),
        openapi_url: "/openapi.json",
        openapi: dump,
    };
    sentin8::registration::print_registration(section, &reg, dump)
}

#[cfg(test)]
mod event_audit_tests {
    //! AIFIRST-12: an event published with no consumer is a defect, not a
    //! feature. `sentin8:ai:turn:delta` was emitted into the void because the
    //! BFF's stream-family map had no `ai` arm, and nothing failed. These
    //! tests make the two halves of the contract checkable:
    //!
    //! 1. Every declared trigger names a consumer group (a trigger with no
    //!    group cannot be subscribed to).
    //! 2. Every event this service emits is either bound to a trigger, or
    //!    listed as deliberately informational. A new emit site must make a
    //!    decision here rather than vanishing silently.

    use super::event_triggers;

    /// Events this service emits that intentionally have no in-service
    /// consumer. Each entry needs a reason, and the reason is the contract:
    /// a downstream party may consume it, but this service does not, and
    /// nothing breaks if nobody does.
    const INFORMATIONAL_EVENTS: &[(&str, &str)] = &[
        (
            "sentin8:ai:conversation:created",
            "lifecycle notice for UI/analytics; no behaviour depends on it",
        ),
        (
            "sentin8:ai:conversation:archived",
            "lifecycle notice; retention sweeps read the table, not the event",
        ),
        (
            "sentin8:ai:prompt:updated",
            "cache/inspection notice; prompts are read per request",
        ),
        (
            "sentin8:ai:tool:updated",
            "in-process cache invalidation key; also delivered over MemBus",
        ),
        (
            "sentin8:ai:agent:updated",
            "in-process cache invalidation key; also delivered over MemBus",
        ),
        (
            "sentin8:ai:provider:updated",
            "route-cache invalidation key; also delivered over MemBus",
        ),
        (
            "sentin8:ai:approval:decided",
            "delivered to the waiting client over SSE; no server-side consumer",
        ),
        (
            "sentin8:ai:mcp:server:updated",
            "tool-cache invalidation key; also delivered over MemBus",
        ),
        (
            "sentin8:ai:turn:delta",
            "delivered to the client over SSE (bff family map); no in-service consumer",
        ),
    ];

    #[test]
    fn run_completed_is_consumed_by_the_memory_plane() {
        // DESIGN.md §4.11: extraction is event-driven. If this trigger is
        // absent the memory consumer never starts on a real event stream, and
        // memory silently stops being written while retrieval still reads.
        let t = event_triggers()
            .iter()
            .find(|t| t.event_type == "sentin8:ai:run:completed")
            .expect("run:completed must have a declared consumer");
        assert_eq!(t.consumer_group, crate::jobs::MEMORY_CONSUMER_GROUP);
        assert_eq!(
            t.target.get("kind").and_then(|k| k.as_str()),
            Some("direct"),
            "memory is a direct consumer - no Func module owns this reaction"
        );
    }

    #[test]
    fn every_declared_trigger_names_a_consumer_group() {
        for t in event_triggers() {
            assert!(
                !t.consumer_group.trim().is_empty(),
                "trigger for {} has no consumer_group - it cannot be subscribed to",
                t.event_type
            );
            assert!(
                !t.event_type.trim().is_empty(),
                "a trigger declares an empty event_type"
            );
        }
    }

    #[test]
    fn informational_events_carry_a_reason() {
        // The reason is the decision record; an empty one means nobody
        // thought about what breaks without a consumer.
        for (event, reason) in INFORMATIONAL_EVENTS {
            assert!(
                !reason.trim().is_empty(),
                "{event} is listed as informational without a reason"
            );
            assert!(
                event.starts_with("sentin8:ai:"),
                "{event} must use the ai event namespace"
            );
        }
    }

    #[test]
    fn no_event_is_both_triggered_and_informational() {
        // A type that is consumed AND listed as unconsumed is a stale entry
        // that would hide a future removal of the trigger.
        for t in event_triggers() {
            assert!(
                !INFORMATIONAL_EVENTS.iter().any(|(e, _)| *e == t.event_type),
                "{} is both declared as a trigger and listed as informational",
                t.event_type
            );
        }
    }

    #[test]
    fn event_names_follow_the_colon_convention() {
        // AGENTS.md: `vertical:service:resource:operation`, no dots. A name
        // that violates the shape is dropped by the BFF relay, which is the
        // exact stranding failure this module exists to prevent.
        for (event, _) in INFORMATIONAL_EVENTS {
            assert!(
                !event.contains('.'),
                "{event} contains a dot; event names use colons only"
            );
            assert!(
                event.matches(':').count() >= 3,
                "{event} must have at least four colon-separated segments"
            );
        }
    }
}
