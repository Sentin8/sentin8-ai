// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:AI
// SPDX-License-Identifier: Apache-2.0

//! Data residency for model inference (ai DESIGN.md §4.9).
//!
//! A provider row declares the region its endpoint physically serves; an
//! agent policy declares the regions its prompts may use. A request that
//! would cross a forbidden border is refused before any provider call.
//!
//! # Why this is a policy and not an `if`
//!
//! The platform's authorization model puts every access decision in Shield,
//! evaluated against live roles and attributes (principles §5.2). A residency
//! check written inline in the turn loop would be invisible to the policy
//! admin surface, untunable by a tenant, and unauditable in the policy store.
//! Here the *values* travel as evaluation attributes and Shield decides; this
//! module only assembles them and turns a deny into an actionable error.
//!
//! # Fail-closed
//!
//! A provider with no declared region cannot satisfy a policy that requires
//! one. Missing classification must never widen an obligation, so
//! [`check`] refuses rather than permits when the requirement is present and
//! the provider's region is absent.

use axum::http::StatusCode;

/// The regions a provider may be classified as.
///
/// A closed set: an arbitrary string would let a typo create a jurisdiction
/// no policy knows about, which reads as "unconstrained" and fails open.
pub const REGIONS: &[&str] = &["eu", "us", "uk", "ca", "au", "in", "jp", "global"];

/// Validate a region against the closed set.
///
/// # Errors
/// The message lists the accepted values, so the operator fixes the request
/// rather than guessing.
pub fn validate_region(region: &str) -> Result<(), (StatusCode, String)> {
    if REGIONS.contains(&region) {
        Ok(())
    } else {
        Err((
            StatusCode::BAD_REQUEST,
            format!(
                "region must be one of {} (got {region:?})",
                REGIONS.join("|")
            ),
        ))
    }
}

/// Whether a provider in `provider_region` may serve a request whose policy
/// allows `allowed_regions`.
///
/// `allowed_regions` empty means the policy imposes no constraint. This is the
/// one place the rule is expressed, so the primary route and the fallback
/// route cannot disagree - a fallback that silently crossed a border while the
/// primary obeyed it would be the most likely way to break this rule.
///
/// # Errors
/// A denial message naming the region and the permitted set. It is written for
/// the caller (an operator diagnosing a 422), never for the model.
pub fn permits(
    provider: &str,
    provider_region: Option<&str>,
    allowed_regions: &[String],
) -> Result<(), String> {
    if allowed_regions.is_empty() {
        return Ok(());
    }
    let Some(region) = provider_region.filter(|r| !r.is_empty()) else {
        // Fail closed: an unclassified provider cannot prove compliance.
        return Err(format!(
            "provider '{provider}' has no declared region, but this agent's \
             policy permits only [{}] - classify the provider with a region \
             before using it here",
            allowed_regions.join(", ")
        ));
    };
    // 'global' is an explicit declaration that the endpoint is not pinned to a
    // jurisdiction; it satisfies any policy because the provider row says so
    // deliberately. Everything else must match exactly.
    if region == "global" || allowed_regions.iter().any(|a| a == region) {
        return Ok(());
    }
    Err(format!(
        "provider '{provider}' serves region '{region}', but this agent's \
         policy permits only [{}]",
        allowed_regions.join(", ")
    ))
}

/// The residency requirement lives on `turn::TurnPolicy.allowed_regions`
/// rather than in a parallel struct here: a policy is the document that
/// already bounds an agent (models, turns, tokens, tool classes), and a second
/// place for the truth would let the two drift. This module owns only the
/// closed region set and the admission rule.

#[cfg(test)]
mod tests {
    //! Pins the three behaviours that matter: an unconstrained policy always
    //! permits, an unclassified provider fails closed, and the fallback path
    //! obeys the same rule as the primary.

    use super::{permits, validate_region};

    fn eu_only() -> Vec<String> {
        vec!["eu".to_string()]
    }

    #[test]
    fn an_unconstrained_policy_permits_anything() {
        assert!(permits("openai", None, &[]).is_ok());
        assert!(permits("openai", Some("us"), &[]).is_ok());
    }

    #[test]
    fn a_matching_region_is_permitted() {
        assert!(permits("mistral", Some("eu"), &eu_only()).is_ok());
    }

    #[test]
    fn a_crossing_region_is_refused_naming_both_sides() {
        let err = permits("openai", Some("us"), &eu_only()).expect_err("must refuse");
        assert!(err.contains("us"), "names the provider region: {err}");
        assert!(err.contains("eu"), "names the permitted set: {err}");
    }

    #[test]
    fn an_unclassified_provider_fails_closed_under_a_constraint() {
        // The important one: missing data must not read as permission.
        let err = permits("openai", None, &eu_only()).expect_err("must refuse");
        assert!(err.contains("no declared region"), "{err}");
        // And an empty-string region is the same as absent.
        assert!(permits("openai", Some(""), &eu_only()).is_err());
    }

    #[test]
    fn global_satisfies_a_constraint_by_declaration() {
        // 'global' is a deliberate statement that the endpoint is not pinned,
        // not an omission - it is allowed but visible in the provider row.
        assert!(permits("some-cdn", Some("global"), &eu_only()).is_ok());
    }

    #[test]
    fn a_fallback_route_obeys_the_same_rule() {
        // The fallback is checked by the same call; this test states that
        // explicitly so a future refactor cannot special-case it.
        assert!(permits("primary-eu", Some("eu"), &eu_only()).is_ok());
        assert!(permits("fallback-us", Some("us"), &eu_only()).is_err());
    }

    #[test]
    fn the_region_set_is_closed() {
        assert!(validate_region("eu").is_ok());
        assert!(validate_region("EU").is_err(), "case must be exact");
        assert!(validate_region("mars").is_err());
        let err = validate_region("mars").expect_err("reject");
        assert!(
            err.1.contains("eu|us"),
            "lists the accepted values: {}",
            err.1
        );
    }
}
