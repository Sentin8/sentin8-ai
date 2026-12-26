// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:AI
// SPDX-License-Identifier: Apache-2.0

//! Vision input validation and route capability (ai DESIGN.md §4.15).
//!
//! Image bytes ride a `/v1/chat` message as base64 content parts and are
//! never persisted, cached, traced or logged. This module is the single
//! place that decides whether an image payload is admissible and whether
//! the selected model is declared vision-capable for the environment.
//!
//! The capability is TENANT DATA: `ai.providers.models` is the operator's
//! catalog, and a model is vision-capable only when the catalog says so.
//! An undeclared model refuses an image request with a 422 naming the
//! model rather than silently sending the image to a text-only model.

use base64::Engine as _;

use crate::providers::ChatMessage;

/// Maximum number of images one message may carry.
pub const MAX_IMAGES_PER_MESSAGE: usize = 4;

/// Maximum decoded bytes of a single image.
pub const MAX_IMAGE_BYTES: usize = 4 * 1024 * 1024;

/// The media types an image part may carry.
pub const ALLOWED_MEDIA_TYPES: &[&str] = &["image/jpeg", "image/png", "image/webp"];

/// The request body cap for a vision-capable chat route. Sized for the
/// worst admissible payload (four images at the decoded cap, base64
/// expanded, plus envelopes) with headroom - the default 2 MiB limit
/// would refuse every real capture.
pub const VISION_BODY_LIMIT_BYTES: usize = 24 * 1024 * 1024;

/// Whether any message in the list carries an image part.
pub fn has_images(messages: &[ChatMessage]) -> bool {
    messages.iter().any(|m| !m.images.is_empty())
}

/// Validate every image part in the message list.
///
/// Rules:
/// - only a `user` message may carry images (a system prompt or a tool
///   result is not an image carrier);
/// - at most [`MAX_IMAGES_PER_MESSAGE`] per message;
/// - the media type must be on [`ALLOWED_MEDIA_TYPES`];
/// - the payload must be valid base64 that decodes to a non-empty value no
///   larger than [`MAX_IMAGE_BYTES`].
pub fn validate_images(messages: &[ChatMessage]) -> Result<(), String> {
    for m in messages {
        if m.images.is_empty() {
            continue;
        }
        if m.role != "user" {
            return Err(format!(
                "images are accepted on a user message only - message role '{}' carries {} image part(s)",
                m.role,
                m.images.len()
            ));
        }
        if m.images.len() > MAX_IMAGES_PER_MESSAGE {
            return Err(format!(
                "at most {MAX_IMAGES_PER_MESSAGE} images per message, got {}",
                m.images.len()
            ));
        }
        for (i, part) in m.images.iter().enumerate() {
            let media = part.media_type.trim().to_ascii_lowercase();
            if !ALLOWED_MEDIA_TYPES.contains(&media.as_str()) {
                return Err(format!(
                    "image {i}: media_type '{media}' is not accepted (allowed: {})",
                    ALLOWED_MEDIA_TYPES.join(", ")
                ));
            }
            let raw = part.data_base64.trim();
            if raw.is_empty() {
                return Err(format!("image {i}: data_base64 is empty"));
            }
            let decoded = base64::engine::general_purpose::STANDARD
                .decode(raw)
                .map_err(|e| format!("image {i}: data_base64 is not valid base64: {e}"))?;
            if decoded.is_empty() {
                return Err(format!("image {i}: data_base64 decodes to zero bytes"));
            }
            if decoded.len() > MAX_IMAGE_BYTES {
                return Err(format!(
                    "image {i}: {} bytes exceeds the {MAX_IMAGE_BYTES}-byte cap",
                    decoded.len()
                ));
            }
        }
    }
    Ok(())
}

/// The text-only projection of the message list: the same messages with
/// their image parts dropped.
///
/// Used for the audit prompt hash so it never carries material derived
/// from image bytes.
pub fn text_only(messages: &[ChatMessage]) -> Vec<ChatMessage> {
    messages
        .iter()
        .map(|m| {
            let mut copy = m.clone();
            copy.images.clear();
            copy
        })
        .collect()
}

/// A fixed-length digest of the message list INCLUDING image bytes, used
/// as the exact-match cache key material (ai DESIGN.md §4.15).
///
/// Hashing the bytes keeps the cache key bounded while making two
/// different images with the same prompt distinct keys - a text-only key
/// would replay the first image's answer for every later capture. The
/// digest never leaves this function and is never logged.
pub fn fingerprint(messages: &[ChatMessage]) -> String {
    use sha2::Digest as _;
    let mut h = sha2::Sha256::new();
    for m in messages {
        h.update(m.role.as_bytes());
        h.update([0]);
        h.update(m.content.as_bytes());
        h.update([0]);
        for img in &m.images {
            h.update(img.media_type.as_bytes());
            h.update([0]);
            h.update(img.data_base64.as_bytes());
            h.update([0]);
        }
        if let Some(calls) = &m.tool_calls {
            h.update(serde_json::to_string(calls).unwrap_or_default().as_bytes());
        }
        if let Some(id) = &m.tool_call_id {
            h.update(id.as_bytes());
        }
        h.update([1]);
    }
    format!("{:x}", h.finalize())
}

/// The wire model names an `ai.providers.models` catalog declares
/// vision-capable (ai DESIGN.md §4.15).
///
/// The catalog is a JSON array. A plain string entry is a text model; an
/// object entry may add `"vision": true`:
///
/// ```json
/// ["deepseek-v4.1-flash", {"name": "gpt-vision", "vision": true}]
/// ```
pub fn vision_models(models: &serde_json::Value) -> Vec<String> {
    let mut out = Vec::new();
    let Some(entries) = models.as_array() else {
        return out;
    };
    for entry in entries {
        let Some(obj) = entry.as_object() else {
            continue;
        };
        if obj.get("vision") != Some(&serde_json::Value::Bool(true)) {
            continue;
        }
        if let Some(name) = obj.get("name").and_then(|n| n.as_str()) {
            if !name.trim().is_empty() {
                out.push(name.trim().to_string());
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::providers::ImagePart;

    fn user_with(images: Vec<ImagePart>) -> ChatMessage {
        ChatMessage {
            role: "user".into(),
            content: "read this card".into(),
            images,
            ..Default::default()
        }
    }

    fn jpeg(bytes: &[u8]) -> ImagePart {
        ImagePart {
            media_type: "image/jpeg".into(),
            data_base64: base64::engine::general_purpose::STANDARD.encode(bytes),
        }
    }

    #[test]
    fn accepts_a_user_message_with_an_allowed_image() {
        let msgs = vec![user_with(vec![jpeg(b"fake-jpeg-bytes")])];
        assert!(has_images(&msgs));
        assert!(validate_images(&msgs).is_ok());
    }

    #[test]
    fn text_only_messages_carry_no_images() {
        let msgs = vec![ChatMessage::text("user", "hi")];
        assert!(!has_images(&msgs));
        assert!(validate_images(&msgs).is_ok());
    }

    #[test]
    fn refuses_images_on_non_user_roles() {
        let mut m = user_with(vec![jpeg(b"x")]);
        m.role = "system".into();
        let e = validate_images(&[m]).unwrap_err();
        assert!(e.contains("user message only"), "{e}");
    }

    #[test]
    fn refuses_unknown_media_type() {
        let bad = ImagePart {
            media_type: "image/svg+xml".into(),
            data_base64: base64::engine::general_purpose::STANDARD.encode(b"x"),
        };
        let e = validate_images(&[user_with(vec![bad])]).unwrap_err();
        assert!(e.contains("media_type"), "{e}");
    }

    #[test]
    fn refuses_invalid_base64_and_empty_payload() {
        let bad = ImagePart {
            media_type: "image/png".into(),
            data_base64: "not base64 !!".into(),
        };
        assert!(validate_images(&[user_with(vec![bad])]).is_err());
        let empty = ImagePart {
            media_type: "image/png".into(),
            data_base64: String::new(),
        };
        assert!(validate_images(&[user_with(vec![empty])]).is_err());
    }

    #[test]
    fn refuses_more_than_the_per_message_cap() {
        let imgs = (0..=MAX_IMAGES_PER_MESSAGE).map(|_| jpeg(b"x")).collect();
        let e = validate_images(&[user_with(imgs)]).unwrap_err();
        assert!(e.contains("at most"), "{e}");
    }

    #[test]
    fn refuses_an_image_over_the_byte_cap() {
        let over = vec![0u8; MAX_IMAGE_BYTES + 1];
        let e = validate_images(&[user_with(vec![jpeg(&over)])]).unwrap_err();
        assert!(e.contains("exceeds"), "{e}");
    }

    #[test]
    fn text_only_projection_drops_image_parts_and_keeps_text() {
        let msgs = vec![(user_with(vec![jpeg(b"x")]))];
        let projected = text_only(&msgs);
        assert!(!has_images(&projected));
        assert_eq!(projected[0].content, "read this card");
        assert_eq!(projected[0].role, "user");
    }

    #[test]
    fn fingerprint_distinguishes_different_images_under_the_same_prompt() {
        let a = vec![user_with(vec![jpeg(b"card-a")])];
        let b = vec![user_with(vec![jpeg(b"card-b")])];
        assert_ne!(
            fingerprint(&a),
            fingerprint(&b),
            "two captures with the same prompt must not share a cache key"
        );
        assert_eq!(
            fingerprint(&a),
            fingerprint(&a),
            "the same payload must hash identically"
        );
        // The text-only projection hashes the two identically - which is
        // exactly why the cache key must use `fingerprint`, not `text_only`.
        assert_eq!(fingerprint(&text_only(&a)), fingerprint(&text_only(&b)));
    }

    #[test]
    fn catalog_declares_vision_only_for_object_entries_with_vision_true() {
        let catalog = serde_json::json!([
            "deepseek-v4.1-flash",
            {"name": "gpt-vision", "vision": true},
            {"name": "text-only", "vision": false},
            {"name": "no-flag"},
            "plain-string"
        ]);
        let v = vision_models(&catalog);
        assert_eq!(v, vec!["gpt-vision".to_string()]);
        // A non-array catalog advertises nothing.
        assert!(vision_models(&serde_json::json!({"name": "x"})).is_empty());
        assert!(vision_models(&serde_json::Value::Null).is_empty());
    }
}
