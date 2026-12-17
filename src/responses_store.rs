// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:AI
// SPDX-License-Identifier: Apache-2.0

//! Persistence for the Responses surface (ai DESIGN.md §3, §4.14).
//!
//! Two tables back it, both already tenant-scoped with holder-scoped RLS:
//!
//! - `ai.conversations` / `ai.messages` - the transcript, shared with the
//!   agent-turn plane. A Responses turn appends its user and assistant
//!   messages there so a conversation opened through either surface is
//!   the same object.
//! - `ai.responses` - the Responses-specific envelope (output items,
//!   usage, the `previous_response_id` link) that the item-shaped API
//!   replays.
//!
//! Every function takes an open transaction whose tenant context is
//! already stamped - the caller owns the transaction boundary so a
//! response row and its transcript rows commit together or not at all.

use anyhow::Result;
use sqlx::postgres::PgRow;
use sqlx::Row;
use uuid::Uuid;

use crate::responses_wire::{as_items, with_item_id, MAX_CHAIN_DEPTH};

/// A stored response envelope.
#[derive(Debug, Clone)]
pub struct ResponseRow {
    /// Primary key.
    pub id: Uuid,
    /// The conversation this turn belongs to.
    pub conversation_id: Option<Uuid>,
    /// The response this turn continued from.
    pub previous_response_id: Option<Uuid>,
    /// The model name.
    pub model: String,
    /// `completed` | `incomplete` | `failed`.
    pub status: String,
    /// The instructions used.
    pub instructions: Option<String>,
    /// The request's own input items.
    pub input_items: serde_json::Value,
    /// The ordered output items.
    pub output: serde_json::Value,
    /// Token accounting.
    pub usage: Option<serde_json::Value>,
    /// Caller metadata.
    pub metadata: serde_json::Value,
    /// Whether it was persisted by request.
    pub store: bool,
    /// Creation time (Unix seconds).
    pub created_at: i64,
    /// Completion time (Unix seconds).
    pub completed_at: Option<i64>,
}

fn response_from_row(row: &PgRow) -> ResponseRow {
    ResponseRow {
        id: row.get("id"),
        conversation_id: row.get("conversation_id"),
        previous_response_id: row.get("previous_response_id"),
        model: row.get("model"),
        status: row.get("status"),
        instructions: row.get("instructions"),
        input_items: row.get("input_items"),
        output: row.get("output"),
        usage: row.get("usage"),
        metadata: row.get("metadata"),
        store: row.get("store"),
        created_at: row
            .get::<chrono::DateTime<chrono::Utc>, _>("created_at")
            .timestamp(),
        completed_at: row
            .get::<Option<chrono::DateTime<chrono::Utc>>, _>("completed_at")
            .map(|t| t.timestamp()),
    }
}

/// The fields written for a finished turn.
pub struct NewResponse<'a> {
    /// The conversation this turn belongs to.
    pub conversation_id: Option<Uuid>,
    /// The response continued from.
    pub previous_response_id: Option<Uuid>,
    /// The model name.
    pub model: &'a str,
    /// `completed` | `incomplete` | `failed`.
    pub status: &'a str,
    /// The instructions used.
    pub instructions: Option<&'a str>,
    /// This turn's input items.
    pub input_items: &'a [serde_json::Value],
    /// The ordered output items.
    pub output: &'a [serde_json::Value],
    /// Token accounting.
    pub usage: Option<serde_json::Value>,
    /// Caller metadata.
    pub metadata: &'a serde_json::Value,
    /// Whether it was persisted by request.
    pub store: bool,
}

/// Persist a response envelope on the caller's transaction.
pub async fn insert_response(
    tx: &mut sqlx::PgConnection,
    env_id: Uuid,
    new: NewResponse<'_>,
) -> Result<ResponseRow> {
    let row = sqlx::query(
        "INSERT INTO ai.responses \
            (env_id, conversation_id, previous_response_id, model, status, instructions, \
             input_items, output, usage, metadata, store) \
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11) \
         RETURNING *",
    )
    .bind(env_id)
    .bind(new.conversation_id)
    .bind(new.previous_response_id)
    .bind(new.model)
    .bind(new.status)
    .bind(new.instructions)
    .bind(serde_json::Value::Array(new.input_items.to_vec()))
    .bind(serde_json::Value::Array(new.output.to_vec()))
    .bind(new.usage)
    .bind(new.metadata)
    .bind(new.store)
    .fetch_one(tx)
    .await?;
    Ok(response_from_row(&row))
}

/// Fetch one response envelope.
pub async fn get_response(
    tx: &mut sqlx::PgConnection,
    env_id: Uuid,
    id: Uuid,
) -> Result<Option<ResponseRow>> {
    let row = sqlx::query("SELECT * FROM ai.responses WHERE id = $1 AND env_id = $2")
        .bind(id)
        .bind(env_id)
        .fetch_optional(tx)
        .await?;
    Ok(row.as_ref().map(response_from_row))
}

/// Delete one response envelope.
pub async fn delete_response(tx: &mut sqlx::PgConnection, env_id: Uuid, id: Uuid) -> Result<bool> {
    let res = sqlx::query("DELETE FROM ai.responses WHERE id = $1 AND env_id = $2")
        .bind(id)
        .bind(env_id)
        .execute(tx)
        .await?;
    Ok(res.rows_affected() > 0)
}

/// Walk a `previous_response_id` chain and flatten it into replayable
/// items (oldest turn first, its input then its output). Depth-bounded so a
/// corrupted chain cannot become an unbounded read.
pub async fn chain_context(
    tx: &mut sqlx::PgConnection,
    env_id: Uuid,
    previous_response_id: Uuid,
) -> Result<Vec<serde_json::Value>> {
    let mut turns: Vec<(Vec<serde_json::Value>, Vec<serde_json::Value>)> = Vec::new();
    let mut cursor = Some(previous_response_id);
    let mut seen = 0usize;
    while let Some(id) = cursor {
        if seen >= MAX_CHAIN_DEPTH {
            break;
        }
        seen += 1;
        let row = sqlx::query("SELECT * FROM ai.responses WHERE id = $1 AND env_id = $2")
            .bind(id)
            .bind(env_id)
            .fetch_optional(&mut *tx)
            .await?;
        let Some(row) = row else {
            if seen == 1 {
                anyhow::bail!("previous_response_id does not resolve in this environment");
            }
            break;
        };
        let row = response_from_row(&row);
        turns.push((as_items(&row.input_items), as_items(&row.output)));
        cursor = row.previous_response_id;
    }
    turns.reverse();
    let mut flat = Vec::new();
    for (input, output) in turns {
        flat.extend(input);
        flat.extend(output);
    }
    Ok(flat)
}

/// Append messages to a conversation's transcript (the table the agent-turn
/// plane shares), assigning contiguous `seq` values after the current tail.
pub async fn append_transcript(
    tx: &mut sqlx::PgConnection,
    env_id: Uuid,
    conversation_id: Uuid,
    messages: &[crate::providers::ChatMessage],
) -> Result<()> {
    let tail: i32 = sqlx::query_scalar(
        "SELECT COALESCE(MAX(seq), 0) FROM ai.messages WHERE conversation_id = $1 AND env_id = $2",
    )
    .bind(conversation_id)
    .bind(env_id)
    .fetch_one(&mut *tx)
    .await?;
    for (offset, message) in messages.iter().enumerate() {
        sqlx::query(
            "INSERT INTO ai.messages (conversation_id, seq, role, content, tool_calls, \
                                      tool_call_id, env_id) \
             VALUES ($1, $2, $3, $4, $5, $6, $7)",
        )
        .bind(conversation_id)
        .bind(tail + offset as i32 + 1)
        .bind(&message.role)
        .bind(&message.content)
        .bind(
            message
                .tool_calls
                .as_ref()
                .and_then(|c| serde_json::to_value(c).ok()),
        )
        .bind(&message.tool_call_id)
        .bind(env_id)
        .execute(&mut *tx)
        .await?;
    }
    Ok(())
}

/// Store the turn's items on a conversation as transcript rows, folding a
/// server id into each item so the Responses item API can address them.
pub async fn append_items(
    tx: &mut sqlx::PgConnection,
    env_id: Uuid,
    conversation_id: Uuid,
    items: &[serde_json::Value],
) -> Result<Vec<serde_json::Value>> {
    let messages: Vec<crate::providers::ChatMessage> = items
        .iter()
        .flat_map(|item| crate::responses_wire::item_to_chat(item).unwrap_or_default())
        .collect();
    append_transcript(tx, env_id, conversation_id, &messages).await?;
    Ok(items
        .iter()
        .map(|item| with_item_id(item.clone(), Uuid::new_v4()))
        .collect())
}

/// Load a conversation's recent items, oldest first, for context replay.
pub async fn conversation_context(
    tx: &mut sqlx::PgConnection,
    env_id: Uuid,
    conversation_id: Uuid,
    limit: usize,
) -> Result<Vec<serde_json::Value>> {
    let rows = sqlx::query(
        "SELECT seq, role, content FROM ai.messages \
          WHERE conversation_id = $1 AND env_id = $2 \
          ORDER BY seq DESC LIMIT $3",
    )
    .bind(conversation_id)
    .bind(env_id)
    .bind(limit as i64)
    .fetch_all(&mut *tx)
    .await?;
    let mut items: Vec<serde_json::Value> = rows
        .iter()
        .map(|r| {
            serde_json::json!({
                "id": format!("msg_{}", r.get::<i32, _>("seq")),
                "type": "message",
                "role": r.get::<String, _>("role"),
                "content": r.get::<String, _>("content"),
            })
        })
        .collect();
    items.reverse();
    Ok(items)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn as_items_tolerates_non_arrays() {
        assert!(as_items(&serde_json::Value::Null).is_empty());
        assert_eq!(as_items(&serde_json::json!([{"type":"message"}])).len(), 1);
    }
}
