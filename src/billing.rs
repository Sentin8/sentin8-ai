// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:AI
// SPDX-License-Identifier: Apache-2.0

//! Cost attribution and settlement (ai DESIGN.md §5, AIFIRST-9).
//!
//! A run's charge is computed from its traces at close time and recorded in a
//! per-env ledger keyed to the caller's billing account. Pricing is data
//! (`ai.price_book`), not code, so a provider price change is a row and not a
//! deploy.
//!
//! # Why a ledger and not a query
//!
//! `ai.traces` already carries tokens, so a cost report can be computed on
//! demand. The ledger exists because a charge must be *immutable and
//! settleable*: a report recomputed next month cannot answer "was this
//! invoiced", and a price change would silently rewrite history. The ledger
//! pins the amount at the moment it was incurred.
//!
//! # Settlement is not a request-path call
//!
//! Posting to the billing service is a Bus-consumer reaction to
//! `sentin8:ai:run:completed` (AGENTS.md rule 3). `settled` flips only after
//! the billing service acknowledges, so a billing outage loses no charge - it
//! delays one.

use uuid::Uuid;

/// A resolved price for one model.
///
/// Both sides are per 1,000 tokens because that is how providers quote, and
/// converting at ingest keeps the arithmetic visible in one place.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelPrice {
    /// Cost per 1,000 input tokens.
    pub input_per_1k: f64,
    /// Cost per 1,000 output tokens.
    pub output_per_1k: f64,
}

/// Compute the charge for one inference.
///
/// Rounded to 6 decimal places (micro-dollars). Rounding here rather than at
/// report time means the ledger and the invoice agree; floating point drift
/// accumulated over thousands of runs is the classic way a ledger stops
/// reconciling.
///
/// A model with no price row yields `0.0`, not an error: an unpriced model is
/// an operator omission, and refusing inference over it would take the platform
/// down for a bookkeeping gap. The gap is visible because `cost_usd` is 0 while
/// tokens are non-zero.
pub fn charge_for(price: Option<ModelPrice>, input_tokens: i64, output_tokens: i64) -> f64 {
    let Some(p) = price else {
        return 0.0;
    };
    let raw = (input_tokens.max(0) as f64) * p.input_per_1k / 1000.0
        + (output_tokens.max(0) as f64) * p.output_per_1k / 1000.0;
    if !raw.is_finite() || raw < 0.0 {
        return 0.0;
    }
    (raw * 1_000_000.0).round() / 1_000_000.0
}

/// The billing account a run's charge is attributed to.
///
/// Sourced from the caller's live Shield attributes, never from a request
/// parameter: a caller able to name its own billing account could bill another
/// tenant. When the attribute is absent the charge still lands in the ledger
/// (attributed to the env), because an unattributed cost is recoverable and a
/// lost charge is not.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Attribution {
    /// The platform billing account, or `None` when the caller carries none.
    pub billing_account: Option<String>,
    /// The cost centre, if the caller declares one.
    pub cost_center: Option<String>,
}

impl Attribution {
    /// Attribution from a space-separated scope/attribute claim string.
    ///
    /// Attributes are `attr:billing_account=<value>` entries inside the
    /// principal attribute set, so this parses the same claim shape Shield
    /// evaluates. An absent value stays absent - a default would silently
    /// pool every unattributed charge onto one account.
    pub fn from_attrs(attrs: &str) -> Self {
        let mut billing_account = None;
        let mut cost_center = None;
        for token in attrs.split_whitespace() {
            if let Some(v) = token.strip_prefix("billing_account=") {
                if !v.is_empty() {
                    billing_account = Some(v.to_string());
                }
            } else if let Some(v) = token.strip_prefix("cost_center=") {
                if !v.is_empty() {
                    cost_center = Some(v.to_string());
                }
            }
        }
        Self {
            billing_account,
            cost_center,
        }
    }

    /// Whether a charge can be settled against an account.
    pub fn is_billable(&self) -> bool {
        self.billing_account.is_some()
    }
}

/// One ledger row, as written at run close.
#[derive(Debug, Clone, PartialEq)]
pub struct Charge {
    /// The environment the run belongs to (the tenant key).
    pub env_id: Uuid,
    /// The run this charge settles.
    pub run_id: Uuid,
    /// The model that produced the inference.
    pub model: String,
    /// Input tokens across the run's traces.
    pub input_tokens: i64,
    /// Output tokens across the run's traces.
    pub output_tokens: i64,
    /// The computed amount, already rounded.
    pub amount: f64,
    /// Currency of the price book entry.
    pub currency: String,
    /// Where the charge is attributed.
    pub attribution: Attribution,
}

impl Charge {
    /// Build a charge for a run from its aggregated tokens and price.
    pub fn for_run(
        env_id: Uuid,
        run_id: Uuid,
        model: &str,
        input_tokens: i64,
        output_tokens: i64,
        price: Option<ModelPrice>,
    ) -> Self {
        Self {
            env_id,
            run_id,
            model: model.to_string(),
            input_tokens,
            output_tokens,
            amount: charge_for(price, input_tokens, output_tokens),
            currency: "USD".into(),
            attribution: Attribution {
                billing_account: None,
                cost_center: None,
            },
        }
    }

    /// Attach attribution, replacing the unset default.
    pub fn with_attribution(mut self, a: Attribution) -> Self {
        self.attribution = a;
        self
    }

    /// Whether this charge is worth sending to the billing service.
    ///
    /// A zero-amount charge with zero tokens is a no-op inference (a cached
    /// response, a guard trip) and must not create an invoice line. A
    /// zero-amount charge WITH tokens is an unpriced model: it is recorded
    /// (so the gap is visible) but not settled, because there is nothing to
    /// bill.
    pub fn is_settleable(&self) -> bool {
        self.attribution.is_billable() && self.amount > 0.0
    }
}

#[cfg(test)]
mod tests {
    //! Pins the arithmetic, the rounding contract, and the two attribution
    //! rules that matter: an absent account never invents one, and an unpriced
    //! model records without settling.

    use super::{charge_for, Attribution, Charge, ModelPrice};
    use uuid::Uuid;

    fn price() -> ModelPrice {
        // $3 / 1M input, $15 / 1M output - the shape providers quote.
        ModelPrice {
            input_per_1k: 0.003,
            output_per_1k: 0.015,
        }
    }

    #[test]
    fn charge_uses_both_token_directions() {
        // 1000 input at $0.003/1k = $0.003; 1000 output at $0.015/1k = $0.015.
        let c = charge_for(Some(price()), 1000, 1000);
        assert!((c - 0.018).abs() < 1e-9, "got {c}");
    }

    #[test]
    fn zero_tokens_is_free() {
        assert_eq!(charge_for(Some(price()), 0, 0), 0.0);
    }

    #[test]
    fn an_unpriced_model_records_zero_rather_than_failing() {
        // An operator omission must not take inference down.
        assert_eq!(charge_for(None, 500, 500), 0.0);
    }

    #[test]
    fn negative_tokens_are_clamped_not_subtracted() {
        // A negative usage count is a provider bug; it must not credit money.
        assert_eq!(charge_for(Some(price()), -1000, 0), 0.0);
        assert!(charge_for(Some(price()), 1000, -5000) > 0.0);
    }

    #[test]
    fn rounding_is_stable_to_micro_dollars() {
        // 1 input token at $0.003/1k = $0.000003.
        let c = charge_for(Some(price()), 1, 0);
        assert_eq!(c, 0.000_003);
        // A rate that would produce sub-micro drift still lands on 6 dp.
        let tiny = ModelPrice {
            input_per_1k: 0.000_001,
            output_per_1k: 0.0,
        };
        assert_eq!(charge_for(Some(tiny), 1, 0), 0.0);
    }

    #[test]
    fn accumulation_matches_per_call_summation() {
        // The ledger/invoice reconciliation property: charging 100 runs
        // individually equals charging their aggregate, at this precision.
        let per: f64 = (0..100)
            .map(|_| charge_for(Some(price()), 137, 29))
            .sum();
        let agg = charge_for(Some(price()), 137 * 100, 29 * 100);
        assert!((per - agg).abs() < 1e-6, "per={per} agg={agg}");
    }

    #[test]
    fn attribution_parses_declared_accounts() {
        let a = Attribution::from_attrs("billing_account=ACC-9 cost_center=CC-EU");
        assert_eq!(a.billing_account.as_deref(), Some("ACC-9"));
        assert_eq!(a.cost_center.as_deref(), Some("CC-EU"));
        assert!(a.is_billable());
    }

    #[test]
    fn attribution_never_invents_an_account() {
        // A default would pool every unattributed charge onto one account.
        let a = Attribution::from_attrs("billing_account= cost_center=");
        assert_eq!(a.billing_account, None);
        assert!(!a.is_billable());
        let empty = Attribution::from_attrs("");
        assert!(!empty.is_billable());
    }

    #[test]
    fn an_unbillable_charge_is_recorded_but_not_settled() {
        let env = Uuid::new_v4();
        let c = Charge::for_run(env, Uuid::new_v4(), "ollama/m", 1000, 1000, Some(price()));
        assert!(!c.is_settleable(), "no account means nothing to bill");
        assert!(c.amount > 0.0, "the charge is still recorded");
    }

    #[test]
    fn an_unpriced_but_attributed_charge_does_not_settle() {
        let env = Uuid::new_v4();
        let c = Charge::for_run(env, Uuid::new_v4(), "unknown", 1000, 100, None)
            .with_attribution(Attribution::from_attrs("billing_account=ACC-1"));
        assert_eq!(c.amount, 0.0);
        assert!(
            !c.is_settleable(),
            "zero amount must not create an invoice line"
        );
    }

    #[test]
    fn a_priced_and_attributed_charge_settles() {
        let env = Uuid::new_v4();
        let run = Uuid::new_v4();
        let c = Charge::for_run(env, run, "ollama/m", 1000, 1000, Some(price()))
            .with_attribution(Attribution::from_attrs("billing_account=ACC-1"));
        assert!(c.is_settleable());
        assert_eq!(c.run_id, run);
        assert_eq!(c.env_id, env);
        assert_eq!(c.currency, "USD");
    }
}
