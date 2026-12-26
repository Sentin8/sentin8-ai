// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:AI
// SPDX-License-Identifier: Apache-2.0

//! Responses API and conversation endpoints (ai DESIGN.md §4.1, §4.14).
//!
//! The Responses contract is served here because the platform's
//! conversational state is AI-owned: `previous_response_id` and
//! `conversation` resolve against `ai.responses` / `ai.messages`, the turn
//! is flattened to chat messages, and exactly one provider call runs on the
//! same router (budgets, moderation, cache, traces) every other AI surface
//! uses. Sentin8:Infer stays a stateless compute leaf.
//!
//! Conversations are the SAME rows the agent-turn plane uses, so a
//! conversation created here can be driven by `POST /v1/conversations/{id}/
//! turns` and vice versa.

use axum::{
    extract::{Path, Query, State},
    http::{HeaderMap, StatusCode},
    Json,
};
use serde::Serialize;
use sqlx::Row;
use uuid::Uuid;

use crate::auth;
use crate::handlers::{begin_agent_tx, err_db_pub, resolve_env_id_pub, AppState, TargetEnvQuery};
use crate::responses_store as store;
use crate::responses_wire::{
    aggregate_output_text, as_items, item_to_chat, output_items_from_reply, parse_public_id,
    public_id, validate_items, CreateItemsBody, ItemListQuery, ItemListResponse, ResponseObject,
    ResponsesRequest, ResponsesUsage, MAX_CONTEXT_ITEMS, RESPONSE_ID_PREFIX,
};

/// Map an internal failure onto a 500 (never a client error).
fn internal<E: std::fmt::Display>(e: E) -> (StatusCode, String) {
    (StatusCode::INTERNAL_SERVER_ERROR, e.to_string())
}

/// A response id resolves only inside the caller's environment.
const NOT_FOUND_RESPONSE: &str = "response not found in this environment";
/// A conversation id resolves only inside the caller's environment.
const NOT_FOUND_CONVERSATION: &str = "conversation not found in this environment";

// ── Create a response ─────────────────────────────────────────────────────

/// `POST /v1/responses` - create a model response.
///
/// Buffered by default: one provider call, one `response` object. With
/// `stream: true` the same turn is delivered as the Responses lifecycle
/// events (`response.created` .. `response.completed`) over SSE - both
/// branches share [`prepare_turn`] and [`persist_turn`], so a streamed turn
/// leaves exactly the state a buffered one does. State is written only when
/// `store` is true (the default), and the turn is appended to the named
/// conversation in the same transaction.
#[utoipa::path(
    post,
    operation_id = "ai.responses.create",
    path = "/v1/responses",
    request_body = ResponsesRequest,
    params(("target_env_id" = Option<String>, Query)),
    responses(
        (status = 200, description = "The response object (buffered), or the SSE lifecycle stream when stream=true", body = ResponseObject),
        (status = 400, description = "Malformed request"),
        (status = 404, description = "previous_response_id / conversation not in this env"),
        (status = 422, description = "Provider or item-shape failure"),
    ),
    security(("sentin8:ai:responses:write" = [])),
    tag = "ai",
)]
pub async fn create_response(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<TargetEnvQuery>,
    Json(body): Json<ResponsesRequest>,
) -> Result<axum::response::Response, (StatusCode, String)> {
    if body.stream() {
        return create_response_stream(state, headers, q, Json(body)).await;
    }

    let (a, mut turn) =
        prepare_turn(&state, &headers, &q, &body, "sentin8:ai:responses:write").await?;
    let _ = &a;

    let reply = run_provider(
        &state,
        &body,
        &turn.messages,
        &turn.model,
        &turn.primary_route,
        turn.fallback_route.as_ref(),
    )
    .await?;

    let output = output_items_from_reply(&reply.content, &reply.tool_calls);
    let usage =
        ResponsesUsage::from_counts(reply.input_tokens, reply.output_tokens, reply.cache_hit);
    let metadata = body.metadata.clone().unwrap_or_default();

    let stored = persist_turn(
        &mut turn,
        &body,
        &reply.content,
        &reply.tool_calls,
        &output,
        usage,
        &reply.model,
    )
    .await?;

    let id = stored
        .as_ref()
        .map(|(id, _, _)| public_id(RESPONSE_ID_PREFIX, *id))
        .unwrap_or_else(|| public_id(RESPONSE_ID_PREFIX, Uuid::new_v4()));
    let created_at = stored
        .as_ref()
        .map(|(_, created, _)| *created)
        .unwrap_or_else(now_secs);
    let completed_at = stored
        .as_ref()
        .and_then(|(_, _, done)| *done)
        .or_else(|| Some(now_secs()));

    Ok(axum::response::IntoResponse::into_response(Json(
        ResponseObject {
            id,
            object: "response",
            created_at,
            status: "completed".into(),
            incomplete_details: None,
            model: reply.model,
            output_text: aggregate_output_text(&output),
            output,
            usage: Some(usage),
            instructions: body.instructions.clone(),
            max_output_tokens: body.max_output_tokens,
            temperature: body.temperature,
            top_p: body.top_p,
            tool_choice: body.tool_choice.clone().unwrap_or(serde_json::json!("auto")),
            tools: body
                .tools
                .clone()
                .unwrap_or_default()
                .into_iter()
                .map(|t| serde_json::to_value(t).unwrap_or_default())
                .collect(),
            parallel_tool_calls: body.parallel_tool_calls.unwrap_or(true),
            previous_response_id: body.previous_response_id.clone(),
            conversation: turn.conversation_id.map(|id| {
                serde_json::json!({ "id": public_id(crate::responses_wire::CONVERSATION_ID_PREFIX, id) })
            }),
            store: body.store(),
            metadata,
            completed_at,
            error: None,
        },
    )))
}

/// The provider reply, normalised across routes.
struct ProviderReply {
    content: String,
    model: String,
    input_tokens: u64,
    output_tokens: u64,
    cache_hit: bool,
    tool_calls: Vec<crate::providers::ToolCall>,
}

/// Everything a Responses turn needs after authorization and validation.
///
/// The buffered and streaming paths differ only in how the provider reply is
/// consumed (drained vs forwarded), so admission, context replay, route
/// resolution, and budget gating live here once - a stream that skipped any
/// of it would be a second, unaudited way to spend provider money.
struct PreparedTurn {
    env_id: Uuid,
    /// The turn's transaction. `Option` so [`persist_turn`] can take it and
    /// commit: `Transaction::commit` consumes the value, and holding it in a
    /// plain field would make "committed" indistinguishable from "still open"
    /// at the type level.
    tx: Option<sqlx::Transaction<'static, sqlx::Postgres>>,
    input_items: Vec<serde_json::Value>,
    conversation_id: Option<Uuid>,
    previous_id: Option<Uuid>,
    messages: Vec<crate::providers::ChatMessage>,
    model: String,
    primary_route: std::sync::Arc<crate::providers::Route>,
    fallback_route: Option<std::sync::Arc<crate::providers::Route>>,
}

/// Authorize, validate, replay context, resolve the route, and gate the
/// budget. Returns an open transaction the turn's writes ride on.
async fn prepare_turn(
    state: &AppState,
    headers: &HeaderMap,
    q: &TargetEnvQuery,
    body: &ResponsesRequest,
    action: &str,
) -> Result<(sentin8::auth::client::AuthContext, PreparedTurn), (StatusCode, String)> {
    let a = auth::verify_token(&state.config, headers).await?;
    crate::policy::require_policy(
        &state.policy,
        &a,
        headers,
        sentin8::shield::EvalTarget::new(action),
    )
    .await?;
    let env_id = resolve_env_id_pub(&a, q.target_env_id.as_deref())?;
    body.validate()?;

    let input_items = body.input_items();
    let conversation_id = requested_conversation(body)?;
    let previous_id = body
        .previous_response_id
        .as_deref()
        .map(|p| {
            parse_public_id(RESPONSE_ID_PREFIX, p).ok_or_else(|| {
                (
                    StatusCode::BAD_REQUEST,
                    "previous_response_id is malformed".to_string(),
                )
            })
        })
        .transpose()?;

    let mut tx = begin_agent_tx(&state.pool, env_id, &a).await?;
    // The replayed context comes from AI's own tables, so the runtime leaf
    // never sees history.
    let context = resolve_context(&mut tx, env_id, body, previous_id, conversation_id).await?;
    let messages = body.to_chat_messages(&context)?;

    let model = body
        .model
        .clone()
        .ok_or_else(|| (StatusCode::BAD_REQUEST, "model is required".into()))?;
    let (primary_route, fallback_route) =
        crate::handlers::route_for_env(state, env_id, &model, None).await?;
    crate::handlers::check_budget(&mut tx, env_id, "responses").await?;

    Ok((
        a,
        PreparedTurn {
            env_id,
            tx: Some(tx),
            input_items,
            conversation_id,
            previous_id,
            messages,
            model,
            primary_route,
            fallback_route,
        },
    ))
}

/// Persist the finished turn (envelope + transcript + event) and commit.
async fn persist_turn(
    turn: &mut PreparedTurn,
    body: &ResponsesRequest,
    content: &str,
    tool_calls: &[crate::providers::ToolCall],
    output: &[serde_json::Value],
    usage: ResponsesUsage,
    model: &str,
) -> Result<Option<(Uuid, i64, Option<i64>)>, (StatusCode, String)> {
    let env_id = turn.env_id;
    let mut tx = turn
        .tx
        .take()
        .ok_or_else(|| internal("turn transaction already consumed"))?;
    let metadata = body.metadata.clone().unwrap_or_default();
    let metadata_json = serde_json::to_value(&metadata).unwrap_or_default();

    let row = if body.store() {
        let stored = store::insert_response(
            &mut tx,
            env_id,
            store::NewResponse {
                conversation_id: turn.conversation_id,
                previous_response_id: turn.previous_id,
                model,
                status: "completed",
                instructions: body.instructions.as_deref(),
                input_items: &turn.input_items,
                output,
                usage: Some(serde_json::to_value(usage).unwrap_or_default()),
                metadata: &metadata_json,
                store: true,
            },
        )
        .await
        .map_err(internal)?;
        if let Some(conv) = turn.conversation_id {
            let transcript = vec![
                crate::providers::ChatMessage {
                    role: "user".into(),
                    content: user_text(&turn.input_items),
                    ..Default::default()
                },
                crate::providers::ChatMessage {
                    role: "assistant".into(),
                    content: content.to_string(),
                    images: Vec::new(),
                    tool_calls: if tool_calls.is_empty() {
                        None
                    } else {
                        Some(tool_calls.to_vec())
                    },
                    tool_call_id: None,
                },
            ];
            store::append_transcript(&mut tx, env_id, conv, &transcript)
                .await
                .map_err(internal)?;
        }
        Some((stored.id, stored.created_at, stored.completed_at))
    } else {
        None
    };

    crate::handlers::emit_event_tx(
        &mut tx,
        env_id,
        "sentin8:ai:response:created",
        &serde_json::json!({
            "conversation_id": turn.conversation_id,
            "model": model,
            "store": body.store(),
        }),
    )
    .await?;
    tx.commit().await.map_err(err_db_pub)?;
    Ok(row)
}

/// One provider call through the shared router (budgets and moderation for
/// the input already ran; the output filter runs here).
async fn run_provider(
    state: &AppState,
    body: &ResponsesRequest,
    messages: &[crate::providers::ChatMessage],
    model: &str,
    primary_route: &std::sync::Arc<crate::providers::Route>,
    fallback_route: Option<&std::sync::Arc<crate::providers::Route>>,
) -> Result<ProviderReply, (StatusCode, String)> {
    let req = completion_request(body, messages, model);
    let client = &state.provider_http;
    let resp = state
        .router
        .complete(
            client,
            primary_route,
            fallback_route.map(|r| r.as_ref()),
            &req,
        )
        .await
        .map_err(provider_error)?;
    Ok(ProviderReply {
        content: resp.content,
        model: resp.model,
        input_tokens: resp.input_tokens,
        output_tokens: resp.output_tokens,
        cache_hit: false,
        tool_calls: resp.tool_calls,
    })
}

/// Build the provider request from a Responses turn. Shared by the buffered
/// and streaming paths so the two cannot drift on tools, temperature, or the
/// JSON-mode instruction.
fn completion_request(
    body: &ResponsesRequest,
    messages: &[crate::providers::ChatMessage],
    model: &str,
) -> crate::providers::CompletionRequest {
    crate::providers::CompletionRequest {
        model: model
            .split_once('/')
            .map(|(_, m)| m.to_string())
            .unwrap_or_else(|| model.to_string()),
        messages: messages.to_vec(),
        temperature: body.temperature,
        max_tokens: body.max_output_tokens,
        tools: body.provider_tools(),
        tool_choice: body
            .tool_choice
            .as_ref()
            .and_then(|t| t.as_str())
            .map(str::to_string),
        response_format: body
            .text
            .as_ref()
            .and_then(|t| t.format.as_ref())
            .filter(|f| f.kind == "json_object")
            .map(|_| serde_json::json!({ "type": "json_object" })),
    }
}

/// Map a provider failure onto HTTP.
fn provider_error(e: crate::providers::ProviderError) -> (StatusCode, String) {
    match e {
        crate::providers::ProviderError::Terminal { message, .. } => {
            (StatusCode::UNPROCESSABLE_ENTITY, message)
        }
        crate::providers::ProviderError::Transient { message, .. } => {
            (StatusCode::BAD_GATEWAY, message)
        }
    }
}

/// Resolve the replayed context for this turn.
async fn resolve_context(
    tx: &mut sqlx::Transaction<'static, sqlx::Postgres>,
    env_id: Uuid,
    body: &ResponsesRequest,
    previous_id: Option<Uuid>,
    conversation_id: Option<Uuid>,
) -> Result<Vec<serde_json::Value>, (StatusCode, String)> {
    if let Some(id) = previous_id {
        if store::get_response(&mut *tx, env_id, id)
            .await
            .map_err(internal)?
            .is_none()
        {
            return Err((StatusCode::NOT_FOUND, NOT_FOUND_RESPONSE.to_string()));
        }
        return store::chain_context(&mut *tx, env_id, id)
            .await
            .map_err(|_| (StatusCode::NOT_FOUND, NOT_FOUND_RESPONSE.to_string()));
    }
    if let Some(conv) = conversation_id {
        if conversation_agent(tx, env_id, conv).await?.is_none() {
            return Err((StatusCode::NOT_FOUND, NOT_FOUND_CONVERSATION.to_string()));
        }
        return store::conversation_context(&mut *tx, env_id, conv, MAX_CONTEXT_ITEMS)
            .await
            .map_err(internal);
    }
    let _ = body;
    Ok(vec![])
}

/// A conversation row's presence + owner, scoped by RLS and env.
async fn conversation_agent(
    tx: &mut sqlx::Transaction<'static, sqlx::Postgres>,
    env_id: Uuid,
    id: Uuid,
) -> Result<Option<()>, (StatusCode, String)> {
    let row = sqlx::query("SELECT id FROM ai.conversations WHERE id = $1 AND env_id = $2")
        .bind(id)
        .bind(env_id)
        .fetch_optional(&mut **tx)
        .await
        .map_err(err_db_pub)?;
    Ok(row.map(|_| ()))
}

/// The resolved conversation id (parsed from the request, if any).
fn requested_conversation(body: &ResponsesRequest) -> Result<Option<Uuid>, (StatusCode, String)> {
    body.conversation
        .as_ref()
        .map(|c| {
            parse_public_id(crate::responses_wire::CONVERSATION_ID_PREFIX, c.id()).ok_or_else(
                || {
                    (
                        StatusCode::BAD_REQUEST,
                        "conversation id is malformed".to_string(),
                    )
                },
            )
        })
        .transpose()
}

/// Concatenate the user text from an input item list (for the transcript).
fn user_text(items: &[serde_json::Value]) -> String {
    let mut out = String::new();
    for item in items {
        if let Ok(msgs) = item_to_chat(item) {
            for m in msgs {
                if m.role == "user" {
                    out.push_str(&m.content);
                }
            }
        }
    }
    out
}

fn now_secs() -> i64 {
    chrono::Utc::now().timestamp()
}

// ── Streaming (SSE lifecycle) ─────────────────────────────────────────────

/// The monotonic `sequence_number` every event carries.
struct Seq(u64);

impl Seq {
    fn next(&mut self) -> u64 {
        let n = self.0;
        self.0 += 1;
        n
    }
}

/// Emit one SSE lifecycle event (`event: <name>` + one JSON `data:` line).
fn frame(name: &str, payload: serde_json::Value) -> axum::response::sse::Event {
    axum::response::sse::Event::default()
        .event(name)
        .data(serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_string()))
}

/// Build the in-progress response object the lifecycle events carry.
///
/// `output` grows as items land, so `response.created` carries an empty
/// array and `response.completed` carries the finished one - the same object
/// shape at every step, which is what lets a client render progressively.
fn progress_object(
    body: &ResponsesRequest,
    id: &str,
    created_at: i64,
    conversation_id: Option<Uuid>,
    model: &str,
    status: &str,
    output: Vec<serde_json::Value>,
    usage: Option<ResponsesUsage>,
    completed_at: Option<i64>,
) -> ResponseObject {
    ResponseObject {
        id: id.to_string(),
        object: "response",
        created_at,
        status: status.to_string(),
        incomplete_details: if status == "incomplete" {
            Some(serde_json::json!({ "reason": "max_output_tokens" }))
        } else {
            None
        },
        model: model.to_string(),
        output_text: aggregate_output_text(&output),
        output,
        usage,
        instructions: body.instructions.clone(),
        max_output_tokens: body.max_output_tokens,
        temperature: body.temperature,
        top_p: body.top_p,
        tool_choice: body.tool_choice.clone().unwrap_or(serde_json::json!("auto")),
        tools: body
            .tools
            .clone()
            .unwrap_or_default()
            .into_iter()
            .map(|t| serde_json::to_value(t).unwrap_or_default())
            .collect(),
        parallel_tool_calls: body.parallel_tool_calls.unwrap_or(true),
        previous_response_id: body.previous_response_id.clone(),
        conversation: conversation_id.map(|c| {
            serde_json::json!({ "id": public_id(crate::responses_wire::CONVERSATION_ID_PREFIX, c) })
        }),
        store: body.store(),
        metadata: body.metadata.clone().unwrap_or_default(),
        completed_at,
        error: None,
    }
}

/// The SSE branch of `POST /v1/responses` (`stream: true`).
///
/// Emits the documented lifecycle in order:
/// `response.created` -> `response.in_progress` ->
/// `response.output_item.added` -> `response.content_part.added` ->
/// `response.output_text.delta`* -> `response.output_text.done` ->
/// `response.content_part.done` -> `response.output_item.done` ->
/// `response.completed` (or `response.failed`).
///
/// The turn is persisted AFTER the last event, exactly as the buffered path
/// does, so a streamed turn and a buffered turn leave identical state. A
/// persistence failure after the answer was delivered is logged rather than
/// turned into a transport error the client can no longer act on.
#[allow(clippy::too_many_arguments)]
async fn create_response_stream(
    state: AppState,
    headers: HeaderMap,
    q: TargetEnvQuery,
    Json(body): Json<ResponsesRequest>,
) -> Result<axum::response::Response, (StatusCode, String)> {
    use axum::response::IntoResponse;

    let (_a, turn) =
        prepare_turn(&state, &headers, &q, &body, "sentin8:ai:responses:write").await?;

    // Open the provider stream BEFORE returning SSE headers: a route or
    // provider that refuses outright must surface as a real HTTP error, not
    // as a 200 with an error event inside.
    let req = completion_request(&body, &turn.messages, &turn.model);
    let client = state.provider_http.clone();
    let stream = state
        .router
        .complete_stream(
            &client,
            &turn.primary_route,
            turn.fallback_route.as_deref(),
            &req,
        )
        .await
        .map_err(provider_error)?;

    let (tx, rx) = tokio::sync::mpsc::channel::<
        Result<axum::response::sse::Event, std::convert::Infallible>,
    >(64);
    tokio::spawn(async move {
        drive_stream(turn, body, stream, tx).await;
    });

    let out = axum::response::sse::Sse::new(tokio_stream::wrappers::ReceiverStream::new(rx))
        .keep_alive(axum::response::sse::KeepAlive::default());
    Ok(out.into_response())
}

/// Drive one streamed turn to completion, then persist it.
///
/// Persistence rides the transaction [`prepare_turn`] opened, so a streamed
/// turn and a buffered turn leave identical state; nothing here needs the
/// service state beyond that transaction.
async fn drive_stream(
    mut turn: PreparedTurn,
    body: ResponsesRequest,
    stream: std::pin::Pin<
        Box<
            dyn tokio_stream::Stream<
                    Item = Result<crate::providers::StreamDelta, crate::providers::ProviderError>,
                > + Send,
        >,
    >,
    tx: tokio::sync::mpsc::Sender<Result<axum::response::sse::Event, std::convert::Infallible>>,
) {
    use futures_util::StreamExt;

    let mut seq = Seq(0);
    let id = public_id(RESPONSE_ID_PREFIX, Uuid::new_v4());
    let created_at = now_secs();
    let model = turn.model.clone();
    let conversation_id = turn.conversation_id;

    let send = |ev: axum::response::sse::Event| {
        let tx = tx.clone();
        async move {
            let _ = tx.send(Ok(ev)).await;
        }
    };

    // created -> in_progress
    send(frame(
        "response.created",
        serde_json::json!({
            "type": "response.created",
            "response": progress_object(&body, &id, created_at, conversation_id, &model,
                                        "in_progress", vec![], None, None),
            "sequence_number": seq.next(),
        }),
    ))
    .await;
    send(frame(
        "response.in_progress",
        serde_json::json!({
            "type": "response.in_progress",
            "response": progress_object(&body, &id, created_at, conversation_id, &model,
                                        "in_progress", vec![], None, None),
            "sequence_number": seq.next(),
        }),
    ))
    .await;

    let mut text = String::new();
    let mut announced = false;
    let item_id = public_id(crate::responses_wire::MESSAGE_ID_PREFIX, Uuid::new_v4());
    let mut final_model = model.clone();
    let mut input_tokens = 0u64;
    let mut output_tokens = 0u64;
    let mut failure: Option<String> = None;

    let mut stream = stream;
    while let Some(item) = stream.next().await {
        match item {
            Ok(delta) => {
                final_model = delta.model.clone();
                // Accumulate BEFORE checking `done`: an adapter without real
                // streaming delivers the whole answer on its single terminal
                // frame, and skipping it there would drop the text entirely.
                if !delta.delta.is_empty() {
                    if !announced {
                        // The assistant message exists from the first token,
                        // so a client can attach its renderer before text
                        // arrives.
                        send(frame(
                            "response.output_item.added",
                            serde_json::json!({
                                "type": "response.output_item.added",
                                "output_index": 0,
                                "item": {
                                    "id": item_id,
                                    "type": "message",
                                    "status": "in_progress",
                                    "role": "assistant",
                                    "content": [],
                                },
                                "sequence_number": seq.next(),
                            }),
                        ))
                        .await;
                        send(frame(
                            "response.content_part.added",
                            serde_json::json!({
                                "type": "response.content_part.added",
                                "item_id": item_id,
                                "output_index": 0,
                                "content_index": 0,
                                "part": { "type": "output_text", "text": "", "annotations": [] },
                                "sequence_number": seq.next(),
                            }),
                        ))
                        .await;
                        announced = true;
                    }
                    text.push_str(&delta.delta);
                    send(frame(
                        "response.output_text.delta",
                        serde_json::json!({
                            "type": "response.output_text.delta",
                            "item_id": item_id,
                            "output_index": 0,
                            "content_index": 0,
                            "delta": delta.delta,
                            "sequence_number": seq.next(),
                        }),
                    ))
                    .await;
                }
                if delta.done {
                    input_tokens = delta.input_tokens;
                    output_tokens = delta.output_tokens;
                    break;
                }
            }
            Err(e) => {
                failure = Some(e.to_string());
                break;
            }
        }
    }

    if let Some(message) = failure {
        send(frame(
            "response.failed",
            serde_json::json!({
                "type": "response.failed",
                "response": {
                    "id": id,
                    "object": "response",
                    "status": "failed",
                    "error": { "code": "server_error", "message": message },
                },
                "sequence_number": seq.next(),
            }),
        ))
        .await;
        // An aborted turn still owns an open transaction - roll it back so
        // the pool connection returns clean.
        if let Some(tx) = turn.tx.take() {
            let _ = tx.rollback().await;
        }
        return;
    }

    let output_item = crate::responses_wire::output_message_item(&text);
    let output = vec![output_item.clone()];
    let usage = ResponsesUsage::from_counts(input_tokens, output_tokens, false);

    // Close out the text item.
    if announced {
        send(frame(
            "response.output_text.done",
            serde_json::json!({
                "type": "response.output_text.done",
                "item_id": item_id,
                "output_index": 0,
                "content_index": 0,
                "text": text,
                "sequence_number": seq.next(),
            }),
        ))
        .await;
        send(frame(
            "response.content_part.done",
            serde_json::json!({
                "type": "response.content_part.done",
                "item_id": item_id,
                "output_index": 0,
                "content_index": 0,
                "part": { "type": "output_text", "text": text, "annotations": [] },
                "sequence_number": seq.next(),
            }),
        ))
        .await;
        send(frame(
            "response.output_item.done",
            serde_json::json!({
                "type": "response.output_item.done",
                "output_index": 0,
                "item": output_item,
                "sequence_number": seq.next(),
            }),
        ))
        .await;
    } else {
        // A turn that produced no text still publishes its (empty) message
        // so the output array is never silently absent.
        send(frame(
            "response.output_item.added",
            serde_json::json!({
                "type": "response.output_item.added",
                "output_index": 0,
                "item": output_item,
                "sequence_number": seq.next(),
            }),
        ))
        .await;
        send(frame(
            "response.output_item.done",
            serde_json::json!({
                "type": "response.output_item.done",
                "output_index": 0,
                "item": output_item,
                "sequence_number": seq.next(),
            }),
        ))
        .await;
    }

    // Persist exactly as the buffered path does, then announce completion.
    let stored = persist_turn(&mut turn, &body, &text, &[], &output, usage, &final_model).await;
    let (final_id, completed_at) = match stored {
        Ok(Some((row_id, _, done))) => (public_id(RESPONSE_ID_PREFIX, row_id), done),
        Ok(None) => (id.clone(), None),
        Err((_, message)) => {
            tracing::warn!(
                error = %message,
                "AI responses: stream persist failed after delivery"
            );
            (id.clone(), None)
        }
    };
    let mut object = progress_object(
        &body,
        &final_id,
        created_at,
        conversation_id,
        &final_model,
        "completed",
        output,
        Some(usage),
        completed_at.or_else(|| Some(now_secs())),
    );
    object.output_text = aggregate_output_text(&object.output);
    send(frame(
        "response.completed",
        serde_json::json!({
            "type": "response.completed",
            "response": object,
            "sequence_number": seq.next(),
        }),
    ))
    .await;
}

// ── Retrieve / delete a response ──────────────────────────────────────────

/// `GET /v1/responses/{id}` - retrieve a stored response.
#[utoipa::path(
    get,
    operation_id = "ai.responses.get",
    path = "/v1/responses/{id}",
    params(("id" = String, Path), ("target_env_id" = Option<String>, Query)),
    responses(
        (status = 200, description = "The response object", body = ResponseObject),
        (status = 404, description = "Not found in this environment"),
    ),
    security(("sentin8:ai:responses:read" = [])),
    tag = "ai",
)]
pub async fn get_response(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<TargetEnvQuery>,
    Path(id): Path<String>,
) -> Result<Json<ResponseObject>, (StatusCode, String)> {
    let a = auth::verify_token(&state.config, &headers).await?;
    crate::policy::require_policy(
        &state.policy,
        &a,
        &headers,
        sentin8::shield::EvalTarget::new("sentin8:ai:responses:read"),
    )
    .await?;
    let env_id = resolve_env_id_pub(&a, q.target_env_id.as_deref())?;
    let uuid = parse_public_id(RESPONSE_ID_PREFIX, &id).ok_or_else(|| {
        (
            StatusCode::BAD_REQUEST,
            "response id is malformed".to_string(),
        )
    })?;
    let mut tx = begin_agent_tx(&state.pool, env_id, &a).await?;
    let row = store::get_response(&mut *tx, env_id, uuid)
        .await
        .map_err(internal)?
        .ok_or_else(|| (StatusCode::NOT_FOUND, NOT_FOUND_RESPONSE.to_string()))?;
    tx.commit().await.map_err(err_db_pub)?;
    let output = as_items(&row.output);
    let usage = row
        .usage
        .as_ref()
        .and_then(|u| serde_json::from_value(u.clone()).ok());
    let metadata: std::collections::BTreeMap<String, String> =
        serde_json::from_value(row.metadata.clone()).unwrap_or_default();
    Ok(Json(ResponseObject {
        id: public_id(RESPONSE_ID_PREFIX, row.id),
        object: "response",
        created_at: row.created_at,
        status: row.status.clone(),
        incomplete_details: None,
        model: row.model.clone(),
        output_text: aggregate_output_text(&output),
        output,
        usage,
        instructions: row.instructions.clone(),
        max_output_tokens: None,
        temperature: None,
        top_p: None,
        tool_choice: serde_json::json!("auto"),
        tools: vec![],
        parallel_tool_calls: true,
        previous_response_id: row
            .previous_response_id
            .map(|p| public_id(RESPONSE_ID_PREFIX, p)),
        conversation: row.conversation_id.map(|c| {
            serde_json::json!({ "id": public_id(crate::responses_wire::CONVERSATION_ID_PREFIX, c) })
        }),
        store: row.store,
        metadata,
        completed_at: row.completed_at,
        error: None,
    }))
}

/// `DELETE /v1/responses/{id}` - delete a stored response.
#[utoipa::path(
    delete,
    operation_id = "ai.responses.delete",
    path = "/v1/responses/{id}",
    params(("id" = String, Path), ("target_env_id" = Option<String>, Query)),
    responses(
        (status = 200, description = "Deletion confirmation"),
        (status = 404, description = "Not found in this environment"),
    ),
    security(("sentin8:ai:responses:write" = [])),
    tag = "ai",
)]
pub async fn delete_response(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<TargetEnvQuery>,
    Path(id): Path<String>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    let a = auth::verify_token(&state.config, &headers).await?;
    crate::policy::require_policy(
        &state.policy,
        &a,
        &headers,
        sentin8::shield::EvalTarget::new("sentin8:ai:responses:write"),
    )
    .await?;
    let env_id = resolve_env_id_pub(&a, q.target_env_id.as_deref())?;
    let uuid = parse_public_id(RESPONSE_ID_PREFIX, &id).ok_or_else(|| {
        (
            StatusCode::BAD_REQUEST,
            "response id is malformed".to_string(),
        )
    })?;
    let mut tx = begin_agent_tx(&state.pool, env_id, &a).await?;
    let deleted = store::delete_response(&mut *tx, env_id, uuid)
        .await
        .map_err(internal)?;
    tx.commit().await.map_err(err_db_pub)?;
    if !deleted {
        return Err((StatusCode::NOT_FOUND, NOT_FOUND_RESPONSE.to_string()));
    }
    Ok(Json(serde_json::json!({
        "id": id,
        "object": "response.deleted",
        "deleted": true,
    })))
}

// ── Conversation items (Responses-compatible views) ───────────────────────

/// `GET /v1/conversations/{id}/items` - list the transcript as items.
#[utoipa::path(
    get,
    operation_id = "ai.responses.conversation_items",
    path = "/v1/conversations/{id}/items",
    params(
        ("id" = String, Path),
        ("target_env_id" = Option<String>, Query),
        ("limit" = Option<usize>, Query),
        ("order" = Option<String>, Query),
    ),
    responses(
        (status = 200, description = "The item page", body = ItemListResponse),
        (status = 404, description = "Not found in this environment"),
    ),
    security(("sentin8:ai:conversation:read" = [])),
    tag = "ai",
)]
pub async fn list_conversation_items(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<ItemListQuery>,
    Path(id): Path<String>,
) -> Result<Json<ItemListResponse>, (StatusCode, String)> {
    let a = auth::verify_token(&state.config, &headers).await?;
    crate::policy::require_policy(
        &state.policy,
        &a,
        &headers,
        sentin8::shield::EvalTarget::new("sentin8:ai:conversation:read"),
    )
    .await?;
    let env_id = resolve_env_id_pub(&a, q.target_env_id.as_deref())?;
    let uuid =
        parse_public_id(crate::responses_wire::CONVERSATION_ID_PREFIX, &id).ok_or_else(|| {
            (
                StatusCode::BAD_REQUEST,
                "conversation id is malformed".to_string(),
            )
        })?;
    let limit = q.limit.unwrap_or(20).clamp(1, 100);
    let ascending = q.order.as_deref() != Some("desc");
    let mut tx = begin_agent_tx(&state.pool, env_id, &a).await?;
    if conversation_agent(&mut tx, env_id, uuid).await?.is_none() {
        return Err((StatusCode::NOT_FOUND, NOT_FOUND_CONVERSATION.to_string()));
    }
    let sql = if ascending {
        "SELECT seq, role, content FROM ai.messages \
          WHERE conversation_id = $1 AND env_id = $2 ORDER BY seq ASC LIMIT $3"
    } else {
        "SELECT seq, role, content FROM ai.messages \
          WHERE conversation_id = $1 AND env_id = $2 ORDER BY seq DESC LIMIT $3"
    };
    let rows = sqlx::query(sql)
        .bind(uuid)
        .bind(env_id)
        .bind((limit + 1) as i64)
        .fetch_all(&mut *tx)
        .await
        .map_err(err_db_pub)?;
    tx.commit().await.map_err(err_db_pub)?;
    let has_more = rows.len() > limit;
    let data: Vec<serde_json::Value> = rows
        .iter()
        .take(limit)
        .map(|r| {
            serde_json::json!({
                "id": format!("msg_{}", r.get::<i32, _>("seq")),
                "type": "message",
                "role": r.get::<String, _>("role"),
                "content": r.get::<String, _>("content"),
            })
        })
        .collect();
    let first_id = data
        .first()
        .and_then(|i| i.get("id"))
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let last_id = data
        .last()
        .and_then(|i| i.get("id"))
        .and_then(|v| v.as_str())
        .map(str::to_string);
    Ok(Json(ItemListResponse {
        object: "list",
        data,
        first_id,
        last_id,
        has_more,
    }))
}

/// `POST /v1/conversations/{id}/items` - append items to the transcript.
#[utoipa::path(
    post,
    operation_id = "ai.responses.conversation_items.create",
    path = "/v1/conversations/{id}/items",
    request_body = CreateItemsBody,
    params(("id" = String, Path), ("target_env_id" = Option<String>, Query)),
    responses(
        (status = 200, description = "The appended items", body = ItemListResponse),
        (status = 404, description = "Not found in this environment"),
        (status = 422, description = "Unsupported item"),
    ),
    security(("sentin8:ai:conversation:write" = [])),
    tag = "ai",
)]
pub async fn create_conversation_items(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<TargetEnvQuery>,
    Path(id): Path<String>,
    Json(body): Json<CreateItemsBody>,
) -> Result<Json<ItemListResponse>, (StatusCode, String)> {
    let a = auth::verify_token(&state.config, &headers).await?;
    crate::policy::require_policy(
        &state.policy,
        &a,
        &headers,
        sentin8::shield::EvalTarget::new("sentin8:ai:conversation:write"),
    )
    .await?;
    let env_id = resolve_env_id_pub(&a, q.target_env_id.as_deref())?;
    let uuid =
        parse_public_id(crate::responses_wire::CONVERSATION_ID_PREFIX, &id).ok_or_else(|| {
            (
                StatusCode::BAD_REQUEST,
                "conversation id is malformed".to_string(),
            )
        })?;
    validate_items(&body.items)?;
    let mut tx = begin_agent_tx(&state.pool, env_id, &a).await?;
    if conversation_agent(&mut tx, env_id, uuid).await?.is_none() {
        return Err((StatusCode::NOT_FOUND, NOT_FOUND_CONVERSATION.to_string()));
    }
    let stored = store::append_items(&mut tx, env_id, uuid, &body.items)
        .await
        .map_err(internal)?;
    tx.commit().await.map_err(err_db_pub)?;
    let first_id = stored
        .first()
        .and_then(|i| i.get("id"))
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let last_id = stored
        .last()
        .and_then(|i| i.get("id"))
        .and_then(|v| v.as_str())
        .map(str::to_string);
    Ok(Json(ItemListResponse {
        object: "list",
        data: stored,
        first_id,
        last_id,
        has_more: false,
    }))
}

/// `GET /v1/conversations/{id}/items/{item_id}` - one transcript item.
#[utoipa::path(
    get,
    operation_id = "ai.responses.conversation_item_get",
    path = "/v1/conversations/{id}/items/{item_id}",
    params(("id" = String, Path), ("item_id" = String, Path), ("target_env_id" = Option<String>, Query)),
    responses(
        (status = 200, description = "The item"),
        (status = 404, description = "Not found in this environment"),
    ),
    security(("sentin8:ai:conversation:read" = [])),
    tag = "ai",
)]
pub async fn get_conversation_item(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<TargetEnvQuery>,
    Path((id, item_id)): Path<(String, String)>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    let a = auth::verify_token(&state.config, &headers).await?;
    crate::policy::require_policy(
        &state.policy,
        &a,
        &headers,
        sentin8::shield::EvalTarget::new("sentin8:ai:conversation:read"),
    )
    .await?;
    let env_id = resolve_env_id_pub(&a, q.target_env_id.as_deref())?;
    let uuid =
        parse_public_id(crate::responses_wire::CONVERSATION_ID_PREFIX, &id).ok_or_else(|| {
            (
                StatusCode::BAD_REQUEST,
                "conversation id is malformed".to_string(),
            )
        })?;
    // Items are addressed by their transcript seq (`msg_<n>`).
    let seq: i32 = item_id
        .strip_prefix("msg_")
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| {
            (
                StatusCode::BAD_REQUEST,
                "item_id must be msg_<seq>".to_string(),
            )
        })?;
    let mut tx = begin_agent_tx(&state.pool, env_id, &a).await?;
    let row = sqlx::query(
        "SELECT seq, role, content FROM ai.messages \
          WHERE conversation_id = $1 AND env_id = $2 AND seq = $3",
    )
    .bind(uuid)
    .bind(env_id)
    .bind(seq)
    .fetch_optional(&mut *tx)
    .await
    .map_err(err_db_pub)?
    .ok_or_else(|| (StatusCode::NOT_FOUND, "item not found".to_string()))?;
    tx.commit().await.map_err(err_db_pub)?;
    Ok(Json(serde_json::json!({
        "id": format!("msg_{}", row.get::<i32, _>("seq")),
        "type": "message",
        "role": row.get::<String, _>("role"),
        "content": row.get::<String, _>("content"),
    })))
}

/// `POST /v1/conversations/{id}/items/{item_id}` - unsupported.
///
/// Items are immutable once written: the transcript is history, and a
/// corrected turn is a new turn. Exposed so a client gets a clear answer
/// instead of a bare 404.
pub async fn update_conversation_item() -> (StatusCode, String) {
    (
        StatusCode::METHOD_NOT_ALLOWED,
        "transcript items are immutable - append a new item instead".into(),
    )
}

/// `DELETE /v1/conversations/{id}/items/{item_id}` - delete one item.
#[utoipa::path(
    delete,
    operation_id = "ai.responses.conversation_item_delete",
    path = "/v1/conversations/{id}/items/{item_id}",
    params(("id" = String, Path), ("item_id" = String, Path), ("target_env_id" = Option<String>, Query)),
    responses(
        (status = 200, description = "Deletion confirmation"),
        (status = 404, description = "Not found in this environment"),
    ),
    security(("sentin8:ai:conversation:write" = [])),
    tag = "ai",
)]
pub async fn delete_conversation_item(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<TargetEnvQuery>,
    Path((id, item_id)): Path<(String, String)>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    let a = auth::verify_token(&state.config, &headers).await?;
    crate::policy::require_policy(
        &state.policy,
        &a,
        &headers,
        sentin8::shield::EvalTarget::new("sentin8:ai:conversation:write"),
    )
    .await?;
    let env_id = resolve_env_id_pub(&a, q.target_env_id.as_deref())?;
    let uuid =
        parse_public_id(crate::responses_wire::CONVERSATION_ID_PREFIX, &id).ok_or_else(|| {
            (
                StatusCode::BAD_REQUEST,
                "conversation id is malformed".to_string(),
            )
        })?;
    let seq: i32 = item_id
        .strip_prefix("msg_")
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| {
            (
                StatusCode::BAD_REQUEST,
                "item_id must be msg_<seq>".to_string(),
            )
        })?;
    let mut tx = begin_agent_tx(&state.pool, env_id, &a).await?;
    let res = sqlx::query(
        "DELETE FROM ai.messages WHERE conversation_id = $1 AND env_id = $2 AND seq = $3",
    )
    .bind(uuid)
    .bind(env_id)
    .bind(seq)
    .execute(&mut *tx)
    .await
    .map_err(err_db_pub)?;
    tx.commit().await.map_err(err_db_pub)?;
    if res.rows_affected() == 0 {
        return Err((StatusCode::NOT_FOUND, "item not found".to_string()));
    }
    Ok(Json(serde_json::json!({
        "id": item_id,
        "object": "conversation.item.deleted",
        "deleted": true,
    })))
}

/// A serializable error body for streaming failures.
#[derive(Debug, Serialize)]
#[allow(dead_code)]
struct StreamError {
    code: &'static str,
    message: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn body(json: serde_json::Value) -> ResponsesRequest {
        serde_json::from_value(json).unwrap()
    }

    /// `sequence_number` is strictly increasing - the contract a client
    /// relies on to detect dropped events.
    #[test]
    fn sequence_numbers_are_monotonic() {
        let mut seq = Seq(0);
        assert_eq!(seq.next(), 0);
        assert_eq!(seq.next(), 1);
        assert_eq!(seq.next(), 2);
    }

    /// The created event carries an empty output array and in-progress
    /// status; the completed event carries the same object shape with the
    /// finished items. A client must be able to render both with one parser.
    #[test]
    fn progress_object_is_stable_across_statuses() {
        let b = body(serde_json::json!({ "input": "hi", "model": "infer/m" }));
        let created = progress_object(
            &b,
            "resp_1",
            1_700_000_000,
            None,
            "m",
            "in_progress",
            vec![],
            None,
            None,
        );
        assert_eq!(created.status, "in_progress");
        assert!(created.output.is_empty());
        assert_eq!(created.output_text, "");
        assert!(created.usage.is_none());
        assert!(created.completed_at.is_none());

        let item = crate::responses_wire::output_message_item("42");
        let done = progress_object(
            &b,
            "resp_1",
            1_700_000_000,
            None,
            "m",
            "completed",
            vec![item],
            Some(ResponsesUsage::from_counts(3, 1, false)),
            Some(1_700_000_001),
        );
        assert_eq!(done.status, "completed");
        assert_eq!(done.output.len(), 1);
        assert_eq!(done.output_text, "42");
        assert!(done.usage.is_some());
        assert_eq!(done.completed_at, Some(1_700_000_001));
        // Same object type, same id, same creation time - one parser.
        assert_eq!(created.id, done.id);
        assert_eq!(created.created_at, done.created_at);
    }

    /// An incomplete turn reports why, on the object itself.
    #[test]
    fn incomplete_status_carries_the_reason() {
        let b = body(serde_json::json!({ "input": "hi", "model": "infer/m" }));
        let obj = progress_object(&b, "resp_1", 0, None, "m", "incomplete", vec![], None, None);
        assert_eq!(
            obj.incomplete_details.unwrap()["reason"],
            "max_output_tokens"
        );
    }

    /// A conversation id round-trips onto the object as the `{id}` form.
    #[test]
    fn conversation_is_reflected_on_the_object() {
        let b = body(serde_json::json!({ "input": "hi", "model": "infer/m" }));
        let conv = Uuid::new_v4();
        let obj = progress_object(
            &b,
            "resp_1",
            0,
            Some(conv),
            "m",
            "completed",
            vec![],
            None,
            None,
        );
        let value = obj.conversation.unwrap();
        assert_eq!(
            value["id"].as_str().unwrap(),
            public_id(crate::responses_wire::CONVERSATION_ID_PREFIX, conv)
        );
    }

    /// The declared tools and sampling settings are echoed, so a client can
    /// confirm what the server actually applied.
    #[test]
    fn request_settings_are_echoed() {
        let b = body(serde_json::json!({
            "input": "hi",
            "model": "infer/m",
            "max_output_tokens": 64,
            "temperature": 0.3,
            "top_p": 0.9,
            "tools": [{"type": "function", "name": "f", "parameters": {}}]
        }));
        let obj = progress_object(
            &b,
            "resp_1",
            0,
            None,
            "m",
            "in_progress",
            vec![],
            None,
            None,
        );
        assert_eq!(obj.max_output_tokens, Some(64));
        assert_eq!(obj.temperature, Some(0.3));
        assert_eq!(obj.top_p, Some(0.9));
        assert_eq!(obj.tools.len(), 1);
        assert_eq!(obj.tools[0]["name"], "f");
    }

    /// The completion request built for the provider is identical for the
    /// buffered and streaming paths - the reason it lives in one helper.
    #[test]
    fn completion_request_shape_is_shared() {
        let b = body(serde_json::json!({
            "input": "hi",
            "model": "infer/qwen2.5-0.5b-instruct",
            "max_output_tokens": 32,
            "tools": [{"type": "function", "name": "f", "parameters": {}}],
            "tool_choice": "required"
        }));
        let msgs = vec![crate::providers::ChatMessage::text("user", "hi")];
        let req = completion_request(&b, &msgs, "infer/qwen2.5-0.5b-instruct");
        // The provider receives the bare model, not the `provider/model` pin.
        assert_eq!(req.model, "qwen2.5-0.5b-instruct");
        assert_eq!(req.max_tokens, Some(32));
        assert_eq!(req.tool_choice.as_deref(), Some("required"));
        assert_eq!(req.tools.len(), 1);
    }
}
