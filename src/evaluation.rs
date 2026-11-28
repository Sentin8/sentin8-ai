// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:AI
// SPDX-License-Identifier: Apache-2.0

//! Evaluation as a practice (ai DESIGN.md §4.10, AIFIRST-5).
//!
//! `ai.evaluations` scored cases by exact match or substring containment,
//! which proves a prompt runs and cannot decide whether a change is safe to
//! ship. This module adds the two things that make evaluation a gate:
//!
//! 1. **A judge metric** - a rubric scored by a model, run through the same
//!    inference path as production so it inherits budgets, moderation, and
//!    residency. An external Python evaluator calling the provider directly
//!    would bypass all three.
//! 2. **A baseline comparison** - a candidate prompt version is promoted only
//!    when it does not regress against the stored baseline for each metric.
//!    A version that was never evaluated cannot be promoted.
//!
//! # Why trajectory scoring exists
//!
//! "It still answers correctly" is weaker than "it still calls the same tools
//! in a sane order". An agent change that flips the tool sequence is a
//! regression even when the final string matches, so the ordered tool path is
//! scored as its own metric.

use serde::{Deserialize, Serialize};

/// How a metric scores a case.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetricKind {
    /// Exact string equality (deterministic prompts: classification,
    /// extraction). Retained because a case with one right answer should not
    /// be scored by a model.
    Exact,
    /// Case-insensitive substring containment.
    Contains,
    /// Regular-expression match.
    Regex,
    /// A rubric scored by a model (G-Eval style). The model returns a score in
    /// `[0, 1]`; the rubric is the metric definition.
    Judge,
    /// The ordered tool path, compared against an expected sequence.
    Trajectory,
}

impl MetricKind {
    /// Whether this kind requires a model call.
    ///
    /// Only a judge does. Keeping the distinction explicit means an evaluation
    /// run can report its cost before it spends anything.
    pub fn needs_model(self) -> bool {
        matches!(self, Self::Judge)
    }
}

/// One metric definition.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Metric {
    /// Stable name, unique per env (the baseline key).
    pub name: String,
    /// How it scores.
    pub kind: MetricKind,
    /// The rubric for `Judge`, the pattern for `Regex`; empty otherwise.
    pub criterion: String,
    /// Minimum score for a case to pass, in `[0, 1]`.
    pub threshold: f64,
}

impl Metric {
    /// Whether a score passes this metric.
    pub fn passes(&self, score: f64) -> bool {
        score.is_finite() && score >= self.threshold
    }
}

/// The result of scoring one case.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CaseScore {
    /// Metric name.
    pub metric: String,
    /// Score in `[0, 1]`.
    pub score: f64,
    /// Whether the score cleared the threshold.
    pub passed: bool,
    /// Why, for a judge; the mismatch, for a deterministic kind.
    pub reason: String,
}

/// Score a deterministic metric against an expected value.
///
/// # Errors
/// Returns a message for a kind that needs a model (`Judge`) - those must be
/// scored through the inference path, never locally, so the caller cannot
/// accidentally fabricate a judge score.
pub fn score_deterministic(
    metric: &Metric,
    actual: &str,
    expected: &str,
) -> Result<CaseScore, String> {
    let (score, reason) = match metric.kind {
        MetricKind::Exact => (
            if actual.trim() == expected.trim() {
                1.0
            } else {
                0.0
            },
            format!("expected {expected:?}, got {actual:?}"),
        ),
        MetricKind::Contains => {
            let hit = actual.to_lowercase().contains(&expected.to_lowercase());
            (
                if hit { 1.0 } else { 0.0 },
                format!("expected to contain {expected:?}"),
            )
        }
        MetricKind::Regex => match regex_lite_match(&metric.criterion, actual) {
            Ok(hit) => (
                if hit { 1.0 } else { 0.0 },
                format!("pattern {:?} did not match", metric.criterion),
            ),
            Err(e) => return Err(e),
        },
        MetricKind::Judge | MetricKind::Trajectory => {
            return Err(format!(
                "metric '{}' is {:?} and must be scored through the inference path or the \
                 trajectory comparator, not locally",
                metric.name, metric.kind
            ))
        }
    };
    Ok(CaseScore {
        metric: metric.name.clone(),
        score,
        passed: metric.passes(score),
        reason,
    })
}

/// Minimal anchored-substring pattern check.
///
/// A full regex engine is not a dependency of the evaluation plane and a
/// half-supported one would be worse than none, so `Regex` metrics support
/// exactly what is documented: the pattern is matched case-insensitively, and
/// a trailing `$` anchors the end. Anything else is a plain substring. The
/// limitation is stated rather than implied.
fn regex_lite_match(pattern: &str, text: &str) -> Result<bool, String> {
    if pattern.is_empty() {
        return Err("regex metric needs a non-empty pattern".into());
    }
    let (body, anchored_end) = match pattern.strip_suffix('$') {
        Some(b) => (b, true),
        None => (pattern, false),
    };
    let hay = text.to_lowercase();
    let needle = body.to_lowercase();
    Ok(if anchored_end {
        hay.ends_with(&needle)
    } else {
        hay.contains(&needle)
    })
}

/// Compare an ordered tool path against an expected one.
///
/// A trajectory score is the fraction of the expected sequence found in order.
/// Order matters: the same tools in a different order is a different
/// behaviour, and a subsequence match (rather than exact equality) tolerates
/// an extra exploratory call without hiding a reordering.
pub fn score_trajectory(metric: &Metric, actual: &[String], expected: &[String]) -> CaseScore {
    let score = if expected.is_empty() {
        // No expectation and no calls is a match; no expectation with calls
        // means the run did something the case did not anticipate.
        if actual.is_empty() {
            1.0
        } else {
            0.0
        }
    } else {
        let mut idx = 0usize;
        for call in actual {
            if idx < expected.len() && *call == expected[idx] {
                idx += 1;
            }
        }
        idx as f64 / expected.len() as f64
    };
    CaseScore {
        metric: metric.name.clone(),
        score,
        passed: metric.passes(score),
        reason: format!("expected path {expected:?}, observed {actual:?}"),
    }
}

/// A stored baseline for one (prompt, version, metric).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Baseline {
    /// Metric name.
    pub metric: String,
    /// Mean score observed when the baseline was recorded.
    pub score: f64,
}

/// Whether a candidate may be promoted over its baselines.
///
/// # Rules
/// - Every metric the candidate was scored on must have a baseline. A metric
///   with no baseline is an *unknown*, not a pass: promoting on partial
///   evidence is how a regression ships.
/// - A metric whose baseline is missing entirely from the candidate's scores
///   also blocks promotion, because the candidate was not evaluated for it.
/// - The candidate may not fall below `baseline - tolerance` on any metric.
///
/// # Errors
/// The list of blocking reasons, written for the operator who must fix it.
pub fn promotion_verdict(
    candidate: &[Baseline],
    stored: &[Baseline],
    tolerance: f64,
) -> Result<(), Vec<String>> {
    let mut blockers = Vec::new();
    if stored.is_empty() {
        blockers.push(
            "no baseline stored for this prompt version - evaluate it before promoting".into(),
        );
    }
    for c in candidate {
        let Some(base) = stored.iter().find(|b| b.metric == c.metric) else {
            blockers.push(format!(
                "metric '{}' has no baseline - it was never evaluated before",
                c.metric
            ));
            continue;
        };
        if c.score + tolerance < base.score {
            blockers.push(format!(
                "metric '{}' regressed: {} -> {} (tolerance {tolerance})",
                c.metric, base.score, c.score
            ));
        }
    }
    // A metric present in the baseline but absent from the candidate means the
    // candidate was not scored for something the previous version was - that
    // is a coverage regression even if the numbers look fine.
    for b in stored {
        if !candidate.iter().any(|c| c.metric == b.metric) {
            blockers.push(format!(
                "metric '{}' is missing from the candidate evaluation",
                b.metric
            ));
        }
    }
    if blockers.is_empty() {
        Ok(())
    } else {
        Err(blockers)
    }
}

#[cfg(test)]
mod tests {
    //! Pins the gate: deterministic scoring is exact, a judge cannot be
    //! faked locally, trajectory order matters, and no promotion happens on
    //! partial or missing evidence.

    use super::{
        promotion_verdict, score_deterministic, score_trajectory, Baseline, Metric, MetricKind,
    };

    fn metric(kind: MetricKind, criterion: &str, threshold: f64) -> Metric {
        Metric {
            name: "m".into(),
            kind,
            criterion: criterion.into(),
            threshold,
        }
    }

    fn baseline(metric: &str, score: f64) -> Baseline {
        Baseline {
            metric: metric.into(),
            score,
        }
    }

    #[test]
    fn exact_match_is_all_or_nothing() {
        let m = metric(MetricKind::Exact, "", 0.5);
        assert_eq!(
            score_deterministic(&m, "positive", "positive")
                .unwrap()
                .score,
            1.0
        );
        assert_eq!(
            score_deterministic(&m, "positive ", " positive")
                .unwrap()
                .score,
            1.0
        );
        assert!(
            !score_deterministic(&m, "negative", "positive")
                .unwrap()
                .passed
        );
    }

    #[test]
    fn contains_is_case_insensitive() {
        let m = metric(MetricKind::Contains, "", 0.5);
        assert!(
            score_deterministic(&m, "The Balance is 12", "balance")
                .unwrap()
                .passed
        );
        assert!(
            !score_deterministic(&m, "nothing here", "balance")
                .unwrap()
                .passed
        );
    }

    #[test]
    fn regex_supports_the_documented_subset() {
        let m = metric(MetricKind::Regex, "usd$", 0.5);
        assert!(score_deterministic(&m, "total 12 USD", "").unwrap().passed);
        assert!(!score_deterministic(&m, "USD 12", "").unwrap().passed);
        let unanchored = metric(MetricKind::Regex, "usd", 0.5);
        assert!(
            score_deterministic(&unanchored, "12 USD total", "")
                .unwrap()
                .passed
        );
    }

    #[test]
    fn an_empty_regex_pattern_is_an_error_not_a_pass() {
        // A silently-passing empty pattern would make the metric vacuous.
        let m = metric(MetricKind::Regex, "", 0.5);
        assert!(score_deterministic(&m, "anything", "").is_err());
    }

    #[test]
    fn a_judge_metric_cannot_be_scored_locally() {
        // The guard that stops a caller fabricating a model score.
        let m = metric(MetricKind::Judge, "is it helpful", 0.5);
        let err = score_deterministic(&m, "a", "b").expect_err("must refuse");
        assert!(err.contains("inference path"), "{err}");
        assert!(MetricKind::Judge.needs_model());
        assert!(!MetricKind::Exact.needs_model());
    }

    #[test]
    fn trajectory_requires_the_expected_order() {
        let m = metric(MetricKind::Trajectory, "", 0.99);
        let expected = vec!["lookup".to_string(), "charge".to_string()];
        let in_order = vec!["lookup".to_string(), "charge".to_string()];
        assert!(score_trajectory(&m, &in_order, &expected).passed);

        // A reordering is a regression. The subsequence rule gives partial
        // credit (only the first expected call is found in order) rather than
        // zero, which is the honest reading of "how much of the expected
        // sequence appeared in sequence" - and it still fails the threshold,
        // which is what the gate acts on.
        let reversed = vec!["charge".to_string(), "lookup".to_string()];
        let r = score_trajectory(&m, &reversed, &expected);
        assert!(!r.passed, "a reordering must not pass: {r:?}");
        assert_eq!(r.score, 0.5, "half the expected path was found in order");
    }

    #[test]
    fn trajectory_tolerates_an_extra_exploratory_call() {
        let m = metric(MetricKind::Trajectory, "", 0.99);
        let expected = vec!["lookup".to_string(), "charge".to_string()];
        let actual = vec![
            "lookup".to_string(),
            "notes".to_string(),
            "charge".to_string(),
        ];
        assert!(
            score_trajectory(&m, &actual, &expected).passed,
            "an inserted call between the expected ones keeps the subsequence"
        );
    }

    #[test]
    fn a_missing_expected_call_lowers_the_score() {
        let m = metric(MetricKind::Trajectory, "", 0.99);
        let expected = vec!["lookup".to_string(), "charge".to_string()];
        let actual = vec!["lookup".to_string()];
        let r = score_trajectory(&m, &actual, &expected);
        assert_eq!(r.score, 0.5);
        assert!(!r.passed);
    }

    #[test]
    fn no_expectation_and_no_calls_is_a_match() {
        let m = metric(MetricKind::Trajectory, "", 0.5);
        assert!(score_trajectory(&m, &[], &[]).passed);
        // Calls with no expectation means the run did something unanticipated.
        let r = score_trajectory(&m, &["x".to_string()], &[]);
        assert_eq!(r.score, 0.0);
        assert!(!r.passed);
    }

    #[test]
    fn promotion_requires_a_stored_baseline() {
        let err = promotion_verdict(&[baseline("a", 1.0)], &[], 0.0).expect_err("must block");
        assert!(err[0].contains("no baseline stored"), "{err:?}");
    }

    #[test]
    fn promotion_blocks_a_regression_beyond_tolerance() {
        let cand = vec![baseline("correctness", 0.70)];
        let stored = vec![baseline("correctness", 0.90)];
        let err = promotion_verdict(&cand, &stored, 0.05).expect_err("must block");
        assert!(err[0].contains("regressed"), "{err:?}");
    }

    #[test]
    fn promotion_allows_a_regression_within_tolerance() {
        let cand = vec![baseline("correctness", 0.87)];
        let stored = vec![baseline("correctness", 0.90)];
        assert!(promotion_verdict(&cand, &stored, 0.05).is_ok());
    }

    #[test]
    fn promotion_blocks_a_metric_the_candidate_never_scored() {
        let cand = vec![baseline("correctness", 0.95)];
        let stored = vec![baseline("correctness", 0.90), baseline("trajectory", 0.80)];
        let err = promotion_verdict(&cand, &stored, 0.0).expect_err("must block");
        assert!(
            err.iter()
                .any(|m| m.contains("trajectory") && m.contains("missing")),
            "{err:?}"
        );
    }

    #[test]
    fn promotion_blocks_a_candidate_metric_with_no_baseline() {
        // A brand-new metric on the candidate is an unknown, not a pass.
        let cand = vec![baseline("correctness", 0.95), baseline("toxicity", 0.10)];
        let stored = vec![baseline("correctness", 0.90)];
        let err = promotion_verdict(&cand, &stored, 0.0).expect_err("must block");
        assert!(
            err.iter()
                .any(|m| m.contains("toxicity") && m.contains("no baseline")),
            "{err:?}"
        );
    }

    #[test]
    fn a_clean_candidate_promotes() {
        let cand = vec![baseline("correctness", 0.92), baseline("trajectory", 1.0)];
        let stored = vec![baseline("correctness", 0.90), baseline("trajectory", 0.95)];
        assert!(promotion_verdict(&cand, &stored, 0.02).is_ok());
    }
}
