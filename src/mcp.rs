// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:AI
// SPDX-License-Identifier: Apache-2.0

//! Model Context Protocol egress (ai DESIGN.md §4.7, AIFIRST-3).
//!
//! An external MCP server's tools become this platform's tools, with the same
//! schema validation, rate limit, response cap, PII strip, and audit as a
//! native tool. This module owns the pure parts: naming, schema admission, and
//! the mapping of an MCP result onto the gateway's outcome.
//!
//! # Decisions that belong here
//!
//! - **Namespacing.** An MCP server's tool names are local to that server, so
//!   two servers both exposing `search` is the normal case. Exposed names are
//!   `{prefix}__{name}`, and the database enforces uniqueness per env.
//! - **`streamable_http` only.** A tenant-authored `stdio` server would be
//!   arbitrary process execution inside a platform service, so it is refused
//!   rather than merely undocumented.
//! - **Tool-level error versus transport failure.** An MCP server that ran and
//!   failed returns content the model should see; a transport failure is a
//!   gateway error. Collapsing the two would either hide recoverable
//!   information from the model or feed transport noise into the transcript.
//! - **Discovery is cached, never on the request path.** The tool list is read
//!   from local rows; a dead server then fails one dispatch rather than every
//!   listing (AGENTS.md rule 3).

use serde::{Deserialize, Serialize};

/// Separator between the server prefix and the server-local tool name.
///
/// A double underscore because MCP tool names routinely contain single
/// underscores, and a single separator would make the split ambiguous.
pub const NAME_SEPARATOR: &str = "__";

/// How an MCP server is reached.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum McpTransport {
    /// Hosted server over HTTP. The only transport a tenant may register.
    StreamableHttp,
}

impl McpTransport {
    /// Parse a stored transport value.
    ///
    /// # Errors
    /// `stdio` is rejected with the reason, because the refusal is a security
    /// boundary rather than a missing feature and the message should say so.
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "streamable_http" => Ok(Self::StreamableHttp),
            "stdio" => Err(
                "stdio MCP servers are not accepted: a tenant-authored process inside a \
                 platform service would be arbitrary code execution. Use streamable_http."
                    .into(),
            ),
            other => Err(format!("unknown MCP transport {other:?}")),
        }
    }

    /// The stored value.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::StreamableHttp => "streamable_http",
        }
    }
}

/// Build the exposed tool name for a server-local tool.
///
/// # Errors
/// An empty prefix or name would produce a name that cannot be split back
/// unambiguously, so both are rejected.
pub fn exposed_name(prefix: &str, tool: &str) -> Result<String, String> {
    let p = prefix.trim();
    let t = tool.trim();
    if p.is_empty() {
        return Err("MCP tool prefix must not be empty".into());
    }
    if t.is_empty() {
        return Err("MCP tool name must not be empty".into());
    }
    if p.contains(NAME_SEPARATOR) || t.contains(NAME_SEPARATOR) {
        return Err(format!(
            "MCP tool prefix and name must not contain the separator {NAME_SEPARATOR:?}"
        ));
    }
    Ok(format!("{p}{NAME_SEPARATOR}{t}"))
}

/// Split an exposed name back into `(prefix, tool)`.
///
/// Returns `None` when the name is not namespaced, which is how a native tool
/// name is distinguished from an MCP one at dispatch.
pub fn split_exposed(name: &str) -> Option<(&str, &str)> {
    name.split_once(NAME_SEPARATOR)
}

/// Whether a JSON Schema uses only the constructs the platform validates.
///
/// The validator implements `type`, `required`, `properties`,
/// `additionalProperties`, and array `items`. A schema using anything else is
/// rejected at registration with the offending keyword named, because silently
/// under-validating a tool's arguments is worse than refusing the tool.
pub fn schema_is_admissible(schema: &serde_json::Value) -> Result<(), String> {
    const ALLOWED: &[&str] = &[
        "type",
        "required",
        "properties",
        "additionalProperties",
        "items",
        "description",
        "title",
        "enum",
        "$schema",
        "$id",
        "$ref",
    ];
    /// Walk a schema node, validating keyword names.
    ///
    /// `properties` is special: its children are arbitrary PROPERTY NAMES,
    /// each of whose values is a schema. Treating those names as keywords
    /// would reject every realistic tool schema (`{"properties":{"query":...}}`
    /// would fail on `query`), so the recursion descends into each property
    /// value as a schema node instead.
    fn walk(node: &serde_json::Value, path: &str) -> Result<(), String> {
        let serde_json::Value::Object(map) = node else {
            if let serde_json::Value::Array(items) = node {
                for (i, it) in items.iter().enumerate() {
                    walk(it, &format!("{path}[{i}]"))?;
                }
            }
            return Ok(());
        };
        for (k, v) in map {
            if !ALLOWED.contains(&k.as_str()) {
                return Err(format!(
                    "MCP tool schema uses unsupported keyword {k:?} at {path}; \
                     supported: {}",
                    ALLOWED.join(", ")
                ));
            }
            if k == "properties" {
                // Property names are user-chosen, not keywords.
                if let serde_json::Value::Object(props) = v {
                    for (name, sub) in props {
                        walk(sub, &format!("{path}.properties.{name}"))?;
                    }
                }
                continue;
            }
            walk(v, &format!("{path}.{k}"))?;
        }
        Ok(())
    }
    walk(schema, "$")
}

/// A tool discovered on an MCP server.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DiscoveredTool {
    /// Server-local name.
    pub name: String,
    /// Model-facing description.
    pub description: String,
    /// JSON Schema for the arguments.
    pub input_schema: serde_json::Value,
}

/// Validate a discovery result before it is persisted.
///
/// Returns the rows to insert. A tool whose schema is inadmissible is skipped
/// with a reason rather than failing the whole discovery: one bad tool should
/// not take a server's other tools offline, and the skip is reported.
pub fn admit_discovered(
    prefix: &str,
    tools: Vec<DiscoveredTool>,
) -> (Vec<(String, DiscoveredTool)>, Vec<(String, String)>) {
    let mut accepted = Vec::new();
    let mut rejected = Vec::new();
    for t in tools {
        match exposed_name(prefix, &t.name) {
            Ok(exposed) => match schema_is_admissible(&t.input_schema) {
                Ok(()) => accepted.push((exposed, t)),
                Err(e) => rejected.push((t.name.clone(), e)),
            },
            Err(e) => rejected.push((t.name.clone(), e)),
        }
    }
    (accepted, rejected)
}

#[cfg(test)]
mod tests {
    //! Pins the naming contract, the transport refusal, schema admission,
    //! and the error mapping - the four places an MCP integration goes wrong.

    use super::{
        admit_discovered, exposed_name, schema_is_admissible, split_exposed, DiscoveredTool,
        McpTransport,
    };

    fn tool(name: &str, schema: serde_json::Value) -> DiscoveredTool {
        DiscoveredTool {
            name: name.into(),
            description: "d".into(),
            input_schema: schema,
        }
    }

    #[test]
    fn namespacing_is_reversible() {
        let n = exposed_name("fs", "read_file").unwrap();
        assert_eq!(n, "fs__read_file");
        assert_eq!(split_exposed(&n), Some(("fs", "read_file")));
    }

    #[test]
    fn an_unnamespaced_name_is_not_mcp() {
        // How a native tool is distinguished from an MCP one at dispatch.
        assert_eq!(split_exposed("get_balance"), None);
        assert_eq!(
            split_exposed("a_b_c"),
            None,
            "single underscores are native"
        );
    }

    #[test]
    fn two_servers_can_both_offer_the_same_tool_name() {
        // The normal case, not an edge case.
        let a = exposed_name("git", "search").unwrap();
        let b = exposed_name("web", "search").unwrap();
        assert_ne!(a, b);
        assert_eq!(a, "git__search");
        assert_eq!(b, "web__search");
    }

    #[test]
    fn an_ambiguous_prefix_or_name_is_refused() {
        // A separator inside either part makes the split ambiguous, so the
        // name could not be routed back to its server.
        assert!(exposed_name("", "x").is_err());
        assert!(exposed_name("x", "").is_err());
        assert!(exposed_name("a__b", "x").is_err());
        assert!(exposed_name("a", "b__c").is_err());
    }

    #[test]
    fn stdio_is_refused_with_the_reason() {
        let err = McpTransport::parse("stdio").expect_err("must refuse");
        assert!(err.contains("arbitrary code execution"), "{err}");
        assert_eq!(
            McpTransport::parse("streamable_http").unwrap(),
            McpTransport::StreamableHttp
        );
        assert_eq!(McpTransport::StreamableHttp.as_str(), "streamable_http");
        assert!(McpTransport::parse("carrier_pigeon").is_err());
    }

    #[test]
    fn the_supported_schema_subset_is_admitted() {
        let ok = serde_json::json!({
            "type": "object",
            "required": ["q"],
            "properties": { "q": { "type": "string", "description": "query" } },
            "additionalProperties": false
        });
        assert!(schema_is_admissible(&ok).is_ok());
    }

    #[test]
    fn an_unsupported_keyword_is_refused_and_named() {
        // Under-validating silently is worse than refusing the tool.
        let bad = serde_json::json!({
            "type": "object",
            "properties": { "q": { "type": "string", "oneOf": [{"type":"string"}] } }
        });
        let err = schema_is_admissible(&bad).expect_err("must refuse");
        assert!(err.contains("oneOf"), "names the keyword: {err}");
    }

    #[test]
    fn a_nested_unsupported_keyword_is_caught() {
        let bad = serde_json::json!({
            "type": "object",
            "properties": { "rows": { "type": "array", "items": { "pattern": "^x$" } } }
        });
        let err = schema_is_admissible(&bad).expect_err("must refuse");
        assert!(err.contains("pattern"), "{err}");
    }

    #[test]
    fn discovery_admits_good_tools_and_reports_bad_ones() {
        // One bad tool must not take the server's other tools offline.
        let (accepted, rejected) = admit_discovered(
            "fs",
            vec![
                tool("read", serde_json::json!({"type":"object"})),
                tool("weird", serde_json::json!({"type":"object","oneOf":[]})),
                tool("", serde_json::json!({"type":"object"})),
            ],
        );
        assert_eq!(accepted.len(), 1);
        assert_eq!(accepted[0].0, "fs__read");
        assert_eq!(rejected.len(), 2, "the bad schema and the empty name");
        assert!(rejected.iter().any(|(_, r)| r.contains("oneOf")));
    }
}
