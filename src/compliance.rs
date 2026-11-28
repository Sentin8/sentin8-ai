// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:AI
// SPDX-License-Identifier: Apache-2.0

//! Regulatory evidence assembly (ai DESIGN.md §5, AIFIRST-10).
//!
//! The platform already records everything an EU AI Act Annex-IV style review
//! asks for: intended purpose (prompt + agent), model identity and region
//! (provider), data governance (filters, PII rules), human oversight (policy
//! plus the approval log), accuracy (evaluations), and logging (the audit
//! journal's `act` chain). What it could not do was *present* them as one
//! answerable artefact.
//!
//! # Why this is assembly and not a new store
//!
//! A separate compliance database would be a second copy of the truth, stale
//! the moment a run completes. Every field below is read from the live row
//! that already governs behaviour, so the evidence cannot disagree with what
//! the system actually did.
//!
//! # The differentiator
//!
//! Human oversight here is an *enforced* runtime gate, not a written policy:
//! an `irreversible` tool call cannot proceed without a recorded approver.
//! That is materially stronger evidence than a document stating the intent,
//! which is why [`OversightEvidence`] reports the gate and the log together.

use serde::Serialize;

/// One required-evidence field and whether it is present.
///
/// `present = false` is not an error: it is the finding. An evidence pack that
/// silently omits an absent field is worse than useless, because the reviewer
/// cannot tell "no incidents" from "no instrumentation".
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct EvidenceField {
    /// Annex-IV style field name.
    pub field: &'static str,
    /// Whether the underlying record exists.
    pub present: bool,
    /// Human-readable summary, or why it is absent.
    pub detail: String,
}

impl EvidenceField {
    /// A field backed by a real record.
    pub fn present(field: &'static str, detail: impl Into<String>) -> Self {
        Self {
            field,
            present: true,
            detail: detail.into(),
        }
    }

    /// A field the platform cannot attest to, with the reason.
    pub fn absent(field: &'static str, reason: impl Into<String>) -> Self {
        Self {
            field,
            present: false,
            detail: reason.into(),
        }
    }
}

/// Human-oversight evidence: the gate plus what the gate actually stopped.
#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct OversightEvidence {
    /// Whether an approval policy is in force for this environment.
    pub gate_enforced: bool,
    /// Tool classes that require a human decision.
    pub confirmation_classes: Vec<String>,
    /// Approvals recorded, by state.
    pub approvals: ApprovalCounts,
}

/// Approval counts by terminal state.
#[derive(Debug, Clone, Copy, Default, Serialize, PartialEq, Eq)]
pub struct ApprovalCounts {
    /// Waiting for a decision.
    pub pending: i64,
    /// Approved and executed.
    pub approved: i64,
    /// Denied by a human.
    pub denied: i64,
    /// Expired without a decision.
    pub expired: i64,
}

impl ApprovalCounts {
    /// Total approvals that reached a human decision.
    pub fn decided(&self) -> i64 {
        self.approved + self.denied
    }

    /// Whether the gate has ever been exercised.
    ///
    /// A gate that has never stopped anything is not evidence of oversight in
    /// operation; a reviewer is entitled to know the difference, so the pack
    /// reports it rather than implying activity.
    pub fn ever_exercised(&self) -> bool {
        self.pending > 0 || self.decided() > 0 || self.expired > 0
    }
}

/// The assembled pack.
#[derive(Debug, Clone, Serialize)]
pub struct EvidencePack {
    /// Environment the pack covers.
    pub env_id: String,
    /// Generated-at timestamp (RFC 3339).
    pub generated_at: String,
    /// Intended purpose and model identity.
    pub fields: Vec<EvidenceField>,
    /// Human oversight: the enforced gate plus its log.
    pub oversight: OversightEvidence,
    /// Fields the platform could not attest to.
    ///
    /// Empty means every annex-style field has a backing record. Non-empty is
    /// the reviewer's work list, and it is reported rather than hidden.
    pub gaps: Vec<&'static str>,
}

impl EvidencePack {
    /// Whether every attesting field is present.
    pub fn is_complete(&self) -> bool {
        self.gaps.is_empty()
    }

    /// The fields that are absent, with their reasons.
    pub fn missing(&self) -> Vec<&EvidenceField> {
        self.fields.iter().filter(|f| !f.present).collect()
    }
}

/// Collect gaps from the assembled fields.
///
/// Kept separate from assembly so the completeness rule is testable without a
/// database: a field is a gap exactly when `present` is false.
pub fn collect_gaps(fields: &[EvidenceField]) -> Vec<&'static str> {
    fields
        .iter()
        .filter(|f| !f.present)
        .map(|f| f.field)
        .collect()
}

#[cfg(test)]
mod tests {
    //! Pins the honesty rules: an absent field is reported as a gap rather
    //! than omitted, and a gate that never fired is not presented as oversight
    //! in operation.

    use super::{collect_gaps, ApprovalCounts, EvidenceField, EvidencePack, OversightEvidence};

    fn pack(fields: Vec<EvidenceField>, oversight: OversightEvidence) -> EvidencePack {
        let gaps = collect_gaps(&fields);
        EvidencePack {
            env_id: "00000000-0000-0000-0000-000000000001".into(),
            generated_at: "2026-11-28T00:00:00Z".into(),
            fields,
            oversight,
            gaps,
        }
    }

    fn oversight(gate: bool, counts: ApprovalCounts) -> OversightEvidence {
        OversightEvidence {
            gate_enforced: gate,
            confirmation_classes: vec!["irreversible".into()],
            approvals: counts,
        }
    }

    #[test]
    fn a_fully_attested_pack_is_complete() {
        let p = pack(
            vec![
                EvidenceField::present("intended_purpose", "demo-agent"),
                EvidenceField::present("model_identity", "ollama/deepseek-v4.1-flash"),
            ],
            oversight(true, ApprovalCounts::default()),
        );
        assert!(p.is_complete());
        assert!(p.gaps.is_empty());
        assert!(p.missing().is_empty());
    }

    #[test]
    fn an_absent_field_is_reported_as_a_gap_not_omitted() {
        // The failure this prevents: a pack that looks complete because the
        // missing evidence was silently dropped.
        let p = pack(
            vec![
                EvidenceField::present("intended_purpose", "demo-agent"),
                EvidenceField::absent("accuracy", "no evaluation has been run"),
            ],
            oversight(true, ApprovalCounts::default()),
        );
        assert!(!p.is_complete());
        assert_eq!(p.gaps, vec!["accuracy"]);
        assert_eq!(p.missing().len(), 1);
        assert!(p.missing()[0].detail.contains("no evaluation"));
    }

    #[test]
    fn gaps_follow_presence_exactly() {
        let fields = vec![
            EvidenceField::absent("a", "x"),
            EvidenceField::present("b", "y"),
            EvidenceField::absent("c", "z"),
        ];
        assert_eq!(collect_gaps(&fields), vec!["a", "c"]);
        assert_eq!(collect_gaps(&[]), Vec::<&'static str>::new());
    }

    #[test]
    fn approval_counts_separate_decided_from_pending() {
        let c = ApprovalCounts {
            pending: 2,
            approved: 5,
            denied: 1,
            expired: 3,
        };
        assert_eq!(c.decided(), 6, "approved + denied only");
        assert!(c.ever_exercised());
    }

    #[test]
    fn a_gate_that_never_fired_is_not_reported_as_exercised() {
        // Important honesty property: an enforced gate with no traffic is
        // policy in place, not oversight demonstrated.
        let c = ApprovalCounts::default();
        assert!(!c.ever_exercised());
        assert_eq!(c.decided(), 0);
    }

    #[test]
    fn an_expiry_alone_counts_as_exercised() {
        // An expired approval means the gate DID stop something.
        let c = ApprovalCounts {
            expired: 1,
            ..Default::default()
        };
        assert!(c.ever_exercised());
        assert_eq!(c.decided(), 0, "expired is not a human decision");
    }

    #[test]
    fn oversight_reports_the_gate_and_the_log_together() {
        let o = oversight(
            true,
            ApprovalCounts {
                approved: 2,
                ..Default::default()
            },
        );
        assert!(o.gate_enforced);
        assert_eq!(o.confirmation_classes, vec!["irreversible"]);
        assert_eq!(o.approvals.decided(), 2);
    }

    #[test]
    fn a_disabled_gate_is_visible_even_with_approvals_history() {
        // Historical approvals do not mean the gate is currently enforced.
        let o = oversight(
            false,
            ApprovalCounts {
                approved: 10,
                ..Default::default()
            },
        );
        assert!(!o.gate_enforced);
        assert_eq!(o.approvals.decided(), 10);
    }
}
