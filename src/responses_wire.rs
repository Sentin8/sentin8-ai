// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:AI
// SPDX-License-Identifier: Apache-2.0

//! Responses API (`/v1/responses`) - the item-shaped chat contract
//! (ai DESIGN.md §4.1 and §4.14).
//!
//! This surface is where OpenAI's Responses API becomes the platform's
//! conversational contract, and the ownership split is deliberate:
//!
//! - **State lives here.** `previous_response_id` and `conversation` both
//!   resolve against AI's own tables (`ai.conversations`, `ai.messages`,
//!   `ai.responses`) - never against the runtime. Sentin8:Infer is a
//!   stateless compute leaf (infer DESIGN.md §1: it holds no tenant
//!   data), so a client that needs history gets it from the context AI
//!   assembles here.
//! - **Inference does not.** Once the item list is flattened to chat
//!   messages, one provider call runs on the same router every other AI
//!   surface uses - budgets, moderation, cache, and traces included for
//!   free.
//!
//! Items are the storage unit as well: an item replays verbatim as input
//! on the next turn, so nothing is lost in a chat-message round trip.

use axum::http::StatusCode;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// Prefix of a response id.
pub const RESPONSE_ID_PREFIX: &str = "resp_";
/// Prefix of a conversation id.
pub const CONVERSATION_ID_PREFIX: &str = "conv_";
/// Prefix of an output message item id.
pub const MESSAGE_ID_PREFIX: &str = "msg_";
/// Prefix of a function-call item id.
pub const FUNCTION_CALL_ID_PREFIX: &str = "fc_";
/// Prefix of a function-call correlation id.
pub const CALL_ID_PREFIX: &str = "call_";

/// Upper bound on replayed context depth for the `previous_response_id`
/// chain walk.
pub const MAX_CHAIN_DEPTH: usize = 32;
/// Upper bound on `input` items in one request.
pub const MAX_INPUT_ITEMS: usize = 256;
/// Upper bound on `instructions` characters.
pub const MAX_INSTRUCTIONS_CHARS: usize = 32_768;
/// Lower bound on `max_output_tokens`.
pub const MIN_OUTPUT_TOKENS: u32 = 16;
/// Upper bound on items added to a conversation in one call.
pub const MAX_CONVERSATION_ITEMS: usize = 20;
/// Upper bound on a conversation's replayed items.
pub const MAX_CONTEXT_ITEMS: usize = 200;

// ── Identifiers ───────────────────────────────────────────────────────────

/// Build a public id from a prefix and a UUID.
pub fn public_id(prefix: &str, id: Uuid) -> String {
    format!("{prefix}{}", id.simple())
}

/// Parse a public id back to its UUID.
///
/// The bare UUID is accepted as well as the prefixed form: the agent-turn
/// plane's `/v1/conversations` has always returned a plain UUID, and a
/// conversation is one object whichever surface created it - refusing the
/// unprefixed form would make the two planes' ids incompatible.
pub fn parse_public_id(prefix: &str, value: &str) -> Option<Uuid> {
    match value.strip_prefix(prefix) {
        Some(rest) => Uuid::parse_str(rest).ok(),
        None => Uuid::parse_str(value).ok(),
    }
}

// ── Request surface ───────────────────────────────────────────────────────

/// The request `input`: a plain string or a list of items.
#[derive(Debug, Clone, Deserialize, utoipa::ToSchema)]
#[serde(untagged)]
pub enum ResponsesInput {
    /// `"hello"`.
    Text(String),
    /// A list of input items.
    Items(Vec<serde_json::Value>),
}

/// A reference to a conversation: the bare id or the `{id}` object form.
#[derive(Debug, Clone, Deserialize, utoipa::ToSchema)]
#[serde(untagged)]
pub enum ConversationRef {
    /// `"conv_..."`.
    Id(String),
    /// `{"id": "conv_..."}`.
    Object {
        /// The conversation id.
        id: String,
    },
}

impl ConversationRef {
    /// The referenced id.
    pub fn id(&self) -> &str {
        match self {
            ConversationRef::Id(s) => s,
            ConversationRef::Object { id } => id,
        }
    }
}

/// A declared tool on the Responses surface (flat `function` shape).
#[derive(Debug, Clone, Serialize, Deserialize, utoipa::ToSchema)]
pub struct ResponsesTool {
    /// `function` - the only kind this surface executes.
    #[serde(rename = "type", default)]
    pub kind: Option<String>,
    /// The function name.
    #[serde(default)]
    pub name: Option<String>,
    /// The description shown to the model.
    #[serde(default)]
    pub description: Option<String>,
    /// The JSON-Schema parameters object.
    #[serde(default)]
    pub parameters: Option<serde_json::Value>,
    /// Strict schema adherence flag (accepted and echoed).
    #[serde(default)]
    pub strict: Option<bool>,
}

/// The `text` configuration (output format).
#[derive(Debug, Clone, Default, Deserialize, utoipa::ToSchema)]
pub struct TextConfig {
    /// The format block.
    #[serde(default)]
    pub format: Option<TextFormat>,
}

/// The output format discriminator.
#[derive(Debug, Clone, Deserialize, utoipa::ToSchema)]
pub struct TextFormat {
    /// `text` or `json_object`.
    #[serde(rename = "type")]
    pub kind: String,
}

/// `POST /v1/responses` request.
#[derive(Debug, Clone, Deserialize, utoipa::ToSchema)]
pub struct ResponsesRequest {
    /// The served model (empty = the configured default route).
    #[serde(default)]
    pub model: Option<String>,
    /// The input.
    #[serde(default)]
    pub input: Option<ResponsesInput>,
    /// A system/developer instruction. Replaces the previous turn's
    /// instructions when continuing.
    #[serde(default)]
    pub instructions: Option<String>,
    /// Output token cap.
    #[serde(default)]
    pub max_output_tokens: Option<u32>,
    /// Sampling temperature.
    #[serde(default)]
    pub temperature: Option<f64>,
    /// Nucleus sampling mass.
    #[serde(default)]
    pub top_p: Option<f64>,
    /// Stream lifecycle events over SSE.
    #[serde(default)]
    pub stream: Option<bool>,
    /// Persist the response (default true).
    #[serde(default)]
    pub store: Option<bool>,
    /// Continue from an earlier response (its context is replayed).
    #[serde(default)]
    pub previous_response_id: Option<String>,
    /// Attach to a conversation (its items are prepended; this turn is
    /// appended afterwards).
    #[serde(default)]
    pub conversation: Option<ConversationRef>,
    /// The declared tools.
    #[serde(default)]
    pub tools: Option<Vec<ResponsesTool>>,
    /// `auto` | `none` | `required` | `{"type":"function","name":"x"}`.
    #[serde(default)]
    pub tool_choice: Option<serde_json::Value>,
    /// Free-form metadata (16 pairs, 64/512 char bounds).
    #[serde(default)]
    pub metadata: Option<std::collections::BTreeMap<String, String>>,
    /// The output format configuration.
    #[serde(default)]
    pub text: Option<TextConfig>,
    /// `auto` | `disabled`.
    #[serde(default)]
    pub truncation: Option<String>,
    /// Accepted for wire compatibility.
    #[serde(default)]
    pub parallel_tool_calls: Option<bool>,
}

impl ResponsesRequest {
    /// The input items (never empty when at least a string was given).
    pub fn input_items(&self) -> Vec<serde_json::Value> {
        match &self.input {
            None => vec![],
            Some(ResponsesInput::Text(t)) => {
                vec![serde_json::json!({ "type": "message", "role": "user", "content": t })]
            }
            Some(ResponsesInput::Items(items)) => items.clone(),
        }
    }

    /// Whether the response is persisted (default true).
    pub fn store(&self) -> bool {
        self.store.unwrap_or(true)
    }

    /// Whether lifecycle events are streamed.
    pub fn stream(&self) -> bool {
        self.stream.unwrap_or(false)
    }

    /// Validate the request shape.
    pub fn validate(&self) -> Result<(), (StatusCode, String)> {
        if self.previous_response_id.is_some() && self.conversation.is_some() {
            return Err(bad(
                "previous_response_id and conversation are mutually exclusive",
            ));
        }
        if let Some(i) = &self.instructions {
            if i.len() > MAX_INSTRUCTIONS_CHARS {
                return Err(bad(format!(
                    "instructions exceeds the {MAX_INSTRUCTIONS_CHARS}-character cap"
                )));
            }
        }
        let items = self.input_items();
        if items.len() > MAX_INPUT_ITEMS {
            return Err(bad(format!("input exceeds the {MAX_INPUT_ITEMS}-item cap")));
        }
        if items.is_empty()
            && self.instructions.is_none()
            && self.previous_response_id.is_none()
            && self.conversation.is_none()
        {
            return Err(bad(
                "input is required (or instructions with prior context)",
            ));
        }
        if let Some(m) = self.max_output_tokens {
            if m < MIN_OUTPUT_TOKENS {
                return Err(bad(format!(
                    "max_output_tokens must be at least {MIN_OUTPUT_TOKENS}"
                )));
            }
        }
        if let Some(t) = self.temperature {
            if !(0.0..=2.0).contains(&t) {
                return Err(bad("temperature must be within [0.0, 2.0]"));
            }
        }
        if let Some(p) = self.top_p {
            if !(0.0..=1.0).contains(&p) || p == 0.0 {
                return Err(bad("top_p must be within (0.0, 1.0]"));
            }
        }
        match self.truncation.as_deref() {
            None | Some("auto") | Some("disabled") => {}
            Some(other) => return Err(bad(format!("truncation '{other}' is not auto|disabled"))),
        }
        if let Some(md) = &self.metadata {
            validate_metadata(md)?;
        }
        if let Some(format) = self.text.as_ref().and_then(|t| t.format.as_ref()) {
            match format.kind.as_str() {
                "text" | "json_object" => {}
                other => {
                    return Err(bad(format!(
                        "text.format '{other}' is not text|json_object"
                    )))
                }
            }
        }
        if let Some(tools) = &self.tools {
            for tool in tools {
                match tool.kind.as_deref() {
                    Some("function") | None => {}
                    Some(other) => {
                        return Err(unprocessable(format!(
                            "tool '{other}' is not supported - this surface executes function \
                             tools only"
                        )))
                    }
                }
                if tool.name.as_deref().unwrap_or_default().is_empty() {
                    return Err(bad("a function tool must carry a name"));
                }
            }
        }
        self.chat_tool_choice()?;
        // A forced single function must be declared - rejected before any
        // provider spend.
        if let ChatToolChoice::Function(name) = self.chat_tool_choice()? {
            let declared = self
                .tools
                .as_ref()
                .map(|tools| {
                    tools
                        .iter()
                        .any(|t| t.name.as_deref() == Some(name.as_str()))
                })
                .unwrap_or(false);
            if !declared {
                return Err(unprocessable(format!(
                    "tool_choice names function '{name}' which is not declared in tools"
                )));
            }
        }
        for item in items {
            item_to_chat(&item)?;
        }
        Ok(())
    }

    /// The normalized tool-choice decision.
    pub fn chat_tool_choice(&self) -> Result<ChatToolChoice, (StatusCode, String)> {
        match &self.tool_choice {
            None => Ok(ChatToolChoice::Auto),
            Some(serde_json::Value::String(s)) => match s.as_str() {
                "auto" => Ok(ChatToolChoice::Auto),
                "none" => Ok(ChatToolChoice::None),
                "required" => Ok(ChatToolChoice::Required),
                other => Err(bad(format!(
                    "tool_choice '{other}' is not auto|none|required"
                ))),
            },
            Some(serde_json::Value::Object(map)) => {
                let kind = map.get("type").and_then(|v| v.as_str()).unwrap_or_default();
                if kind != "function" {
                    return Err(unprocessable(format!(
                        "tool_choice '{kind}' is not supported - function tools only"
                    )));
                }
                let name = map
                    .get("name")
                    .and_then(|v| v.as_str())
                    .filter(|n| !n.is_empty())
                    .ok_or_else(|| bad("a forced function tool_choice needs a name"))?;
                Ok(ChatToolChoice::Function(name.to_string()))
            }
            Some(_) => Err(bad("tool_choice must be a string or a function object")),
        }
    }

    /// Build the chat messages for the provider: the replayed context, the
    /// instructions, then this turn's input. A `json_object` format injects
    /// the instruction (the provider is not asked for a schema here - the
    /// prompt registry owns structured output, DESIGN.md §4.8).
    pub fn to_chat_messages(
        &self,
        context: &[serde_json::Value],
    ) -> Result<Vec<crate::providers::ChatMessage>, (StatusCode, String)> {
        let mut messages: Vec<crate::providers::ChatMessage> = Vec::new();
        if let Some(instructions) = &self.instructions {
            messages.push(crate::providers::ChatMessage {
                role: "system".into(),
                content: instructions.clone(),
                ..Default::default()
            });
        }
        if self
            .text
            .as_ref()
            .and_then(|t| t.format.as_ref())
            .map(|f| f.kind == "json_object")
            .unwrap_or(false)
        {
            messages.insert(
                0,
                crate::providers::ChatMessage {
                    role: "system".into(),
                    content: "Reply with a single valid JSON object and nothing else.".into(),
                    ..Default::default()
                },
            );
        }
        for item in context.iter().chain(self.input_items().iter()) {
            messages.extend(item_to_chat(item)?);
        }
        if messages.is_empty() {
            return Err(bad("no input messages to send"));
        }
        Ok(messages)
    }

    /// The declared tools in the provider's nested shape, narrowed when a
    /// specific function is forced.
    pub fn provider_tools(&self) -> Vec<serde_json::Value> {
        let declared = self.tools.clone().unwrap_or_default();
        let forced = match self.chat_tool_choice() {
            Ok(ChatToolChoice::Function(name)) => Some(name),
            _ => None,
        };
        declared
            .iter()
            .filter(|t| match &forced {
                Some(name) => t.name.as_deref() == Some(name.as_str()),
                None => true,
            })
            .map(|t| {
                serde_json::json!({
                    "type": "function",
                    "function": {
                        "name": t.name.clone().unwrap_or_default(),
                        "description": t.description.clone().unwrap_or_default(),
                        "parameters": t.parameters.clone()
                            .unwrap_or_else(|| serde_json::json!({"type": "object", "properties": {}})),
                    }
                })
            })
            .collect()
    }
}

/// The normalized tool-choice decision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatToolChoice {
    /// The model decides.
    Auto,
    /// No tools this turn.
    None,
    /// At least one tool call required.
    Required,
    /// Exactly this function (the tool set is narrowed to it).
    Function(String),
}

// ── Item projection ───────────────────────────────────────────────────────

/// Project ONE Responses item onto chat messages. A `function_call` item
/// becomes an assistant tool-call message; a `function_call_output` item
/// becomes a `tool` message; a `message` item becomes one message of its
/// role. Text-only: image and file parts are refused honestly.
pub fn item_to_chat(
    item: &serde_json::Value,
) -> Result<Vec<crate::providers::ChatMessage>, (StatusCode, String)> {
    let kind = item
        .get("type")
        .and_then(|v| v.as_str())
        .unwrap_or("message");
    match kind {
        "message" => {
            let role = item
                .get("role")
                .and_then(|v| v.as_str())
                .ok_or_else(|| bad("a message item needs a role"))?;
            let role = match role {
                "developer" => "system",
                "user" | "system" | "assistant" => role,
                other => {
                    return Err(bad(format!(
                        "item role '{other}' is not user|assistant|system|developer"
                    )))
                }
            };
            let content = item
                .get("content")
                .ok_or_else(|| bad("a message item needs content"))?;
            let text = content_text(content)?;
            Ok(vec![crate::providers::ChatMessage {
                role: role.to_string(),
                content: text,
                ..Default::default()
            }])
        }
        "function_call" => {
            let name = item
                .get("name")
                .and_then(|v| v.as_str())
                .ok_or_else(|| bad("a function_call item needs a name"))?;
            let arguments = match item.get("arguments") {
                Some(serde_json::Value::String(s)) => s.clone(),
                Some(other) => other.to_string(),
                None => "{}".to_string(),
            };
            let call_id = item
                .get("call_id")
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .unwrap_or_else(|| public_id(CALL_ID_PREFIX, Uuid::new_v4()));
            Ok(vec![crate::providers::ChatMessage {
                role: "assistant".into(),
                content: String::new(),
                images: Vec::new(),
                tool_calls: Some(vec![crate::providers::ToolCall {
                    id: call_id,
                    name: name.to_string(),
                    arguments: serde_json::from_str(&arguments)
                        .unwrap_or_else(|_| serde_json::json!({ "raw": arguments })),
                }]),
                tool_call_id: None,
            }])
        }
        "function_call_output" => {
            let call_id = item
                .get("call_id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| bad("a function_call_output item needs a call_id"))?;
            let output = match item.get("output") {
                Some(serde_json::Value::String(s)) => s.clone(),
                Some(other) => content_text(other)?,
                None => String::new(),
            };
            Ok(vec![crate::providers::ChatMessage {
                role: "tool".into(),
                content: output,
                tool_call_id: Some(call_id.to_string()),
                ..Default::default()
            }])
        }
        other => Err(unprocessable(format!(
            "item type '{other}' is not supported - this surface accepts text messages, \
             function_call, and function_call_output items"
        ))),
    }
}

/// Flatten a content value (string or part list) to text.
fn content_text(content: &serde_json::Value) -> Result<String, (StatusCode, String)> {
    match content {
        serde_json::Value::String(s) => Ok(s.clone()),
        serde_json::Value::Array(parts) => {
            let mut out = String::new();
            for part in parts {
                match part
                    .get("type")
                    .and_then(|v| v.as_str())
                    .unwrap_or_default()
                {
                    "input_text" | "output_text" | "text" => out.push_str(
                        part.get("text")
                            .and_then(|v| v.as_str())
                            .unwrap_or_default(),
                    ),
                    "input_image" => {
                        return Err(unprocessable(
                            "image input is not supported on this surface - send the image as a \
                             user-message part on POST /v1/chat to a vision-capable model",
                        ))
                    }
                    "input_file" => {
                        return Err(unprocessable(
                            "file input is not supported - attach the text instead",
                        ))
                    }
                    other => {
                        return Err(unprocessable(format!(
                            "content part '{other}' is not supported"
                        )))
                    }
                }
            }
            Ok(out)
        }
        serde_json::Value::Null => Ok(String::new()),
        other => Err(bad(format!(
            "content must be a string or a part list, got '{other}'"
        ))),
    }
}

/// Validate a metadata map.
pub fn validate_metadata(
    md: &std::collections::BTreeMap<String, String>,
) -> Result<(), (StatusCode, String)> {
    if md.len() > 16 {
        return Err(bad("metadata exceeds 16 pairs"));
    }
    for (k, v) in md {
        if k.len() > 64 {
            return Err(bad(format!("metadata key '{k}' exceeds 64 characters")));
        }
        if v.len() > 512 {
            return Err(bad(format!(
                "metadata value for '{k}' exceeds 512 characters"
            )));
        }
    }
    Ok(())
}

/// Validate an items list (shape + count).
pub fn validate_items(items: &[serde_json::Value]) -> Result<(), (StatusCode, String)> {
    if items.len() > MAX_CONVERSATION_ITEMS {
        return Err(bad(format!(
            "at most {MAX_CONVERSATION_ITEMS} items per call"
        )));
    }
    for item in items {
        item_to_chat(item)?;
    }
    Ok(())
}

// ── Output items ──────────────────────────────────────────────────────────

/// Build an output `message` item carrying `text`.
pub fn output_message_item(text: &str) -> serde_json::Value {
    serde_json::json!({
        "id": public_id(MESSAGE_ID_PREFIX, Uuid::new_v4()),
        "type": "message",
        "status": "completed",
        "role": "assistant",
        "content": [{ "type": "output_text", "text": text, "annotations": [] }],
    })
}

/// Build an output `function_call` item.
pub fn output_function_call_item(name: &str, arguments: &str, call_id: &str) -> serde_json::Value {
    serde_json::json!({
        "id": public_id(FUNCTION_CALL_ID_PREFIX, Uuid::new_v4()),
        "type": "function_call",
        "status": "completed",
        "name": name,
        "arguments": arguments,
        "call_id": call_id,
    })
}

/// The aggregated `output_text` convenience field.
pub fn aggregate_output_text(output: &[serde_json::Value]) -> String {
    let mut text = String::new();
    for item in output {
        if item.get("type").and_then(|v| v.as_str()) != Some("message") {
            continue;
        }
        if let Some(parts) = item.get("content").and_then(|v| v.as_array()) {
            for part in parts {
                if part.get("type").and_then(|v| v.as_str()) == Some("output_text") {
                    text.push_str(
                        part.get("text")
                            .and_then(|v| v.as_str())
                            .unwrap_or_default(),
                    );
                }
            }
        }
    }
    text
}

/// Project a provider reply onto output items: tool calls when the provider
/// returned them, otherwise one message.
pub fn output_items_from_reply(
    content: &str,
    tool_calls: &[crate::providers::ToolCall],
) -> Vec<serde_json::Value> {
    if tool_calls.is_empty() {
        return vec![output_message_item(content)];
    }
    tool_calls
        .iter()
        .map(|c| {
            // The provider decodes arguments into JSON; the Responses wire
            // carries them as the string the model emitted.
            let args = serde_json::to_string(&c.arguments).unwrap_or_else(|_| "{}".into());
            output_function_call_item(&c.name, &args, &c.id)
        })
        .collect()
}

// ── Error helpers ─────────────────────────────────────────────────────────

fn bad(msg: impl Into<String>) -> (StatusCode, String) {
    (StatusCode::BAD_REQUEST, msg.into())
}

fn unprocessable(msg: impl Into<String>) -> (StatusCode, String) {
    (StatusCode::UNPROCESSABLE_ENTITY, msg.into())
}

// ── Wire response objects ─────────────────────────────────────────────────

/// Token accounting on the Responses surface.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, utoipa::ToSchema)]
pub struct ResponsesUsage {
    /// Prompt tokens.
    pub input_tokens: u64,
    /// Input breakdown.
    pub input_tokens_details: InputTokensDetails,
    /// Completion tokens.
    pub output_tokens: u64,
    /// Output breakdown.
    pub output_tokens_details: OutputTokensDetails,
    /// Sum of the two.
    pub total_tokens: u64,
}

/// The input breakdown.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, utoipa::ToSchema)]
pub struct InputTokensDetails {
    /// Tokens served from a prompt cache.
    pub cached_tokens: u64,
    /// Tokens written to a prompt cache.
    pub cache_write_tokens: u64,
}

/// The output breakdown.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, utoipa::ToSchema)]
pub struct OutputTokensDetails {
    /// Reasoning tokens.
    pub reasoning_tokens: u64,
}

impl ResponsesUsage {
    /// Map the provider's counts onto the Responses shape.
    pub fn from_counts(input_tokens: u64, output_tokens: u64, cache_hit: bool) -> Self {
        Self {
            input_tokens,
            input_tokens_details: InputTokensDetails {
                cached_tokens: if cache_hit { input_tokens } else { 0 },
                cache_write_tokens: 0,
            },
            output_tokens,
            output_tokens_details: OutputTokensDetails {
                reasoning_tokens: 0,
            },
            total_tokens: input_tokens + output_tokens,
        }
    }
}

/// The response object returned by create/get.
#[derive(Debug, Clone, Serialize, utoipa::ToSchema)]
pub struct ResponseObject {
    /// `resp_...`.
    pub id: String,
    /// Always `response`.
    pub object: &'static str,
    /// Creation time (Unix seconds).
    pub created_at: i64,
    /// `completed` | `incomplete` | `failed` | `in_progress`.
    pub status: String,
    /// Why the response is incomplete.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub incomplete_details: Option<serde_json::Value>,
    /// The model that generated it.
    pub model: String,
    /// The ordered output items.
    pub output: Vec<serde_json::Value>,
    /// The aggregated assistant text.
    pub output_text: String,
    /// Token accounting.
    pub usage: Option<ResponsesUsage>,
    /// The instructions echoed back.
    pub instructions: Option<String>,
    /// The output cap echoed back.
    pub max_output_tokens: Option<u32>,
    /// The temperature echoed back.
    pub temperature: Option<f64>,
    /// The nucleus mass echoed back.
    pub top_p: Option<f64>,
    /// The resolved tool choice.
    pub tool_choice: serde_json::Value,
    /// The declared tools as accepted.
    pub tools: Vec<serde_json::Value>,
    /// Whether parallel tool calls were requested.
    pub parallel_tool_calls: bool,
    /// The continued-from response.
    pub previous_response_id: Option<String>,
    /// The conversation this turn belongs to.
    pub conversation: Option<serde_json::Value>,
    /// Whether the response was persisted.
    pub store: bool,
    /// The caller's metadata.
    pub metadata: std::collections::BTreeMap<String, String>,
    /// Completion time (Unix seconds).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completed_at: Option<i64>,
    /// The error, when the generation failed.
    pub error: Option<serde_json::Value>,
}

/// A conversation object.
#[derive(Debug, Clone, Serialize, utoipa::ToSchema)]
pub struct ConversationObject {
    /// `conv_...`.
    pub id: String,
    /// Always `conversation`.
    pub object: &'static str,
    /// Creation time (Unix seconds).
    pub created_at: i64,
    /// Caller metadata.
    pub metadata: std::collections::BTreeMap<String, String>,
}

/// `POST /v1/conversations/{id}/items` request.
#[derive(Debug, Clone, Deserialize, utoipa::ToSchema)]
pub struct CreateItemsBody {
    /// The items to append (at most 20).
    pub items: Vec<serde_json::Value>,
}

/// A page of items.
#[derive(Debug, Clone, Serialize, utoipa::ToSchema)]
pub struct ItemListResponse {
    /// Always `list`.
    pub object: &'static str,
    /// The items in conversation order.
    pub data: Vec<serde_json::Value>,
    /// The first id on the page.
    pub first_id: Option<String>,
    /// The last id on the page.
    pub last_id: Option<String>,
    /// Whether more items follow.
    pub has_more: bool,
}

/// Query for the item list surface.
#[derive(Debug, Deserialize, utoipa::ToSchema)]
pub struct ItemListQuery {
    /// The environment (RLS context).
    #[serde(default)]
    pub target_env_id: Option<String>,
    /// Page size (default 20, max 100).
    #[serde(default)]
    pub limit: Option<usize>,
    /// `asc` (default) or `desc`.
    #[serde(default)]
    pub order: Option<String>,
}

// ── Row helpers ───────────────────────────────────────────────────────────

/// Coerce a stored JSON column into an item array.
pub fn as_items(value: &serde_json::Value) -> Vec<serde_json::Value> {
    match value {
        serde_json::Value::Array(items) => items.clone(),
        _ => vec![],
    }
}

/// Fold a server id into an item that does not carry one yet.
pub fn with_item_id(mut item: serde_json::Value, id: Uuid) -> serde_json::Value {
    if let Some(obj) = item.as_object_mut() {
        obj.entry("id")
            .or_insert_with(|| serde_json::Value::String(format!("item_{}", id.simple())));
    }
    item
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(json: serde_json::Value) -> ResponsesRequest {
        serde_json::from_value(json).unwrap()
    }

    #[test]
    fn public_id_round_trips() {
        let id = Uuid::new_v4();
        let wire = public_id(RESPONSE_ID_PREFIX, id);
        assert!(wire.starts_with("resp_"));
        assert_eq!(parse_public_id(RESPONSE_ID_PREFIX, &wire), Some(id));
    }

    #[test]
    fn public_id_rejects_foreign_shapes() {
        assert_eq!(parse_public_id(RESPONSE_ID_PREFIX, "conv_123"), None);
        assert_eq!(parse_public_id(RESPONSE_ID_PREFIX, "resp_notauuid"), None);
    }

    #[test]
    fn text_input_becomes_one_user_message() {
        let r = req(serde_json::json!({ "input": "hi" }));
        let items = r.input_items();
        assert_eq!(items.len(), 1);
        assert_eq!(items[0]["role"], "user");
        assert_eq!(items[0]["content"], "hi");
    }

    #[test]
    fn developer_role_projects_to_system() {
        let msgs = item_to_chat(&serde_json::json!({
            "type": "message", "role": "developer", "content": "be brief"
        }))
        .unwrap();
        assert_eq!(msgs[0].role, "system");
        assert_eq!(msgs[0].content, "be brief");
    }

    #[test]
    fn content_parts_are_concatenated() {
        let msgs = item_to_chat(&serde_json::json!({
            "type": "message",
            "role": "user",
            "content": [
                {"type": "input_text", "text": "a"},
                {"type": "input_text", "text": "b"}
            ]
        }))
        .unwrap();
        assert_eq!(msgs[0].content, "ab");
    }

    #[test]
    fn image_part_is_refused() {
        let e = item_to_chat(&serde_json::json!({
            "type": "message",
            "role": "user",
            "content": [{"type": "input_image", "image_url": "https://x/y.png"}]
        }))
        .unwrap_err();
        assert_eq!(e.0, StatusCode::UNPROCESSABLE_ENTITY);
    }

    #[test]
    fn function_call_item_becomes_assistant_tool_call() {
        let msgs = item_to_chat(&serde_json::json!({
            "type": "function_call",
            "call_id": "call_1",
            "name": "get_weather",
            "arguments": "{\"city\":\"Oslo\"}"
        }))
        .unwrap();
        assert_eq!(msgs[0].role, "assistant");
        let calls = msgs[0].tool_calls.as_ref().unwrap();
        assert_eq!(calls[0].id, "call_1");
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments["city"], "Oslo");
    }

    #[test]
    fn function_call_output_becomes_tool_message() {
        let msgs = item_to_chat(&serde_json::json!({
            "type": "function_call_output",
            "call_id": "call_1",
            "output": "sunny"
        }))
        .unwrap();
        assert_eq!(msgs[0].role, "tool");
        assert_eq!(msgs[0].tool_call_id.as_deref(), Some("call_1"));
        assert_eq!(msgs[0].content, "sunny");
    }

    #[test]
    fn unknown_item_type_is_unprocessable() {
        let e = item_to_chat(&serde_json::json!({ "type": "web_search_call" })).unwrap_err();
        assert_eq!(e.0, StatusCode::UNPROCESSABLE_ENTITY);
    }

    #[test]
    fn minimal_request_validates() {
        assert!(req(serde_json::json!({ "input": "hi" })).validate().is_ok());
    }

    #[test]
    fn empty_input_without_context_is_rejected() {
        let e = req(serde_json::json!({})).validate().unwrap_err();
        assert!(e.1.contains("input is required"));
    }

    #[test]
    fn previous_response_id_and_conversation_are_exclusive() {
        let e = req(serde_json::json!({
            "input": "hi",
            "previous_response_id": "resp_x",
            "conversation": "conv_y"
        }))
        .validate()
        .unwrap_err();
        assert!(e.1.contains("mutually exclusive"));
    }

    #[test]
    fn max_output_tokens_floor_is_enforced() {
        assert!(
            req(serde_json::json!({ "input": "hi", "max_output_tokens": 4 }))
                .validate()
                .is_err()
        );
        assert!(
            req(serde_json::json!({ "input": "hi", "max_output_tokens": 16 }))
                .validate()
                .is_ok()
        );
    }

    #[test]
    fn temperature_and_top_p_bounds() {
        assert!(
            req(serde_json::json!({ "input": "hi", "temperature": 2.0 }))
                .validate()
                .is_ok()
        );
        assert!(
            req(serde_json::json!({ "input": "hi", "temperature": 2.5 }))
                .validate()
                .is_err()
        );
        assert!(req(serde_json::json!({ "input": "hi", "top_p": 1.0 }))
            .validate()
            .is_ok());
        assert!(req(serde_json::json!({ "input": "hi", "top_p": 0.0 }))
            .validate()
            .is_err());
    }

    #[test]
    fn json_object_format_injects_the_instruction() {
        let r = req(serde_json::json!({
            "input": "hi",
            "text": { "format": { "type": "json_object" } }
        }));
        assert!(r.validate().is_ok());
        let msgs = r.to_chat_messages(&[]).unwrap();
        assert_eq!(msgs[0].role, "system");
        assert!(msgs[0].content.contains("JSON"));
    }

    #[test]
    fn json_schema_format_is_rejected() {
        let e = req(serde_json::json!({
            "input": "hi",
            "text": { "format": { "type": "json_schema" } }
        }))
        .validate()
        .unwrap_err();
        assert!(e.1.contains("json_schema") || e.1.contains("not text"));
    }

    #[test]
    fn builtin_tools_are_refused() {
        let e = req(serde_json::json!({
            "input": "hi",
            "tools": [{ "type": "web_search" }]
        }))
        .validate()
        .unwrap_err();
        assert_eq!(e.0, StatusCode::UNPROCESSABLE_ENTITY);
    }

    #[test]
    fn function_tool_requires_a_name() {
        let e = req(serde_json::json!({
            "input": "hi",
            "tools": [{ "type": "function" }]
        }))
        .validate()
        .unwrap_err();
        assert!(e.1.contains("name"));
    }

    #[test]
    fn forced_function_narrows_the_tool_set() {
        let r = req(serde_json::json!({
            "input": "hi",
            "tools": [
                { "type": "function", "name": "a", "parameters": {} },
                { "type": "function", "name": "b", "parameters": {} }
            ],
            "tool_choice": { "type": "function", "name": "b" }
        }));
        assert!(r.validate().is_ok());
        let tools = r.provider_tools();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0]["function"]["name"], "b");
    }

    #[test]
    fn forced_function_must_be_declared() {
        let r = req(serde_json::json!({
            "input": "hi",
            "tools": [{ "type": "function", "name": "a", "parameters": {} }],
            "tool_choice": { "type": "function", "name": "zzz" }
        }));
        let e = r.validate().unwrap_err();
        assert_eq!(e.0, StatusCode::UNPROCESSABLE_ENTITY);
    }

    #[test]
    fn instructions_precede_the_replayed_context_and_input() {
        let r = req(serde_json::json!({
            "input": "and now?",
            "instructions": "be terse"
        }));
        let ctx = vec![
            serde_json::json!({"type":"message","role":"user","content":"first"}),
            serde_json::json!({"type":"message","role":"assistant","content":"answer"}),
        ];
        let msgs = r.to_chat_messages(&ctx).unwrap();
        let roles: Vec<&str> = msgs.iter().map(|m| m.role.as_str()).collect();
        assert_eq!(roles, vec!["system", "user", "assistant", "user"]);
        assert_eq!(msgs[3].content, "and now?");
    }

    #[test]
    fn output_items_are_shape_correct() {
        let msg = output_message_item("42");
        assert_eq!(msg["type"], "message");
        assert_eq!(msg["content"][0]["type"], "output_text");
        assert!(msg["id"].as_str().unwrap().starts_with("msg_"));

        let call = output_function_call_item("f", "{}", "call_9");
        assert_eq!(call["type"], "function_call");
        assert_eq!(call["call_id"], "call_9");
        assert!(call["id"].as_str().unwrap().starts_with("fc_"));

        assert_eq!(aggregate_output_text(&[msg]), "42");
    }

    #[test]
    fn provider_tool_calls_become_function_call_items() {
        let calls = vec![crate::providers::ToolCall {
            id: "call_1".into(),
            name: "f".into(),
            arguments: serde_json::json!({"a": 1}),
        }];
        let items = output_items_from_reply("", &calls);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0]["type"], "function_call");
        assert_eq!(items[0]["arguments"], "{\"a\":1}");
    }

    #[test]
    fn usage_maps_and_sums() {
        let u = ResponsesUsage::from_counts(10, 5, false);
        assert_eq!(u.input_tokens, 10);
        assert_eq!(u.output_tokens, 5);
        assert_eq!(u.total_tokens, 15);
        assert_eq!(u.input_tokens_details.cached_tokens, 0);
        let cached = ResponsesUsage::from_counts(10, 5, true);
        assert_eq!(cached.input_tokens_details.cached_tokens, 10);
    }

    #[test]
    fn metadata_bounds_are_enforced() {
        let mut md = std::collections::BTreeMap::new();
        md.insert("k".repeat(65), "v".to_string());
        assert!(validate_metadata(&md).is_err());
        let mut ok = std::collections::BTreeMap::new();
        ok.insert("k".to_string(), "v".to_string());
        assert!(validate_metadata(&ok).is_ok());
    }

    #[test]
    fn item_count_cap_is_enforced() {
        let with_id = with_item_id(serde_json::json!({"type":"message"}), Uuid::new_v4());
        assert!(with_id["id"].as_str().unwrap().starts_with("item_"));
        let mut items = vec![];
        for i in 0..(MAX_CONVERSATION_ITEMS + 1) {
            items.push(serde_json::json!({"type":"message","role":"user","content":i.to_string()}));
        }
        assert!(validate_items(&items).is_err());
    }
}
