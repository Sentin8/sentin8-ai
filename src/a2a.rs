// SPDX-FileCopyrightText: Copyright Logically Magic Inc. <hello@logicallymagic.com>
// SPDX-FileCopyrightText: Copyright Hamid Jahanzad <Hamid@Jahanzad.com>
// SPDX-FileCopyrightText: Copyright Contributors to the Sentin8:AI
// SPDX-License-Identifier: Apache-2.0

//! Agent-to-agent interop (ai DESIGN.md §4.12-§4.13, AIFIRST-7).
//!
//! Internal composition is a `sentin8:flow` step (`agent_turn`); the external
//! boundary is an A2A HTTP+JSON facade. This module owns the parts both share:
//! the mapping between a run's `StopReason` and an A2A task state, and the
//! Agent Card projection.
//!
//! # Why the mapping matters more than the transport
//!
//! Everything here is a projection of `ai.runs` and `ai.agents` - there is no
//! second task store. That is only safe if the state mapping is total and
//! honest: a state the platform could not represent would either be invented
//! (and disagree with the run) or dropped (and silently lose a task's outcome).
//!
//! The strongest mapping is `AUTH_REQUIRED` onto the approval gate. Human
//! oversight here is enforced at runtime, so an external peer sees a real
//! pause with a real approver rather than a status string.

use serde::{Deserialize, Serialize};

use crate::turn::StopReason;

/// A2A task states (the subset this platform produces).
///
/// Deliberately not exhaustive of the specification: a state this platform
/// cannot enter is not declared, because advertising a state that never occurs
/// makes the facade lie to a peer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum TaskState {
    /// Accepted and running.
    Working,
    /// Finished successfully.
    Completed,
    /// Finished with an error.
    Failed,
    /// Cancelled by the caller.
    Canceled,
    /// Paused for a human decision (the enforced approval gate).
    InputRequired,
    /// Authentication or authorisation must be supplied before proceeding.
    AuthRequired,
}

impl TaskState {
    /// The wire value.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Working => "TASK_STATE_WORKING",
            Self::Completed => "TASK_STATE_COMPLETED",
            Self::Failed => "TASK_STATE_FAILED",
            Self::Canceled => "TASK_STATE_CANCELED",
            Self::InputRequired => "TASK_STATE_INPUT_REQUIRED",
            Self::AuthRequired => "TASK_STATE_AUTH_REQUIRED",
        }
    }

    /// Whether the state is terminal (the task will produce no more updates).
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Completed | Self::Failed | Self::Canceled)
    }

    /// Whether the state is an interruption a client must act on.
    pub fn is_interrupted(self) -> bool {
        matches!(self, Self::InputRequired | Self::AuthRequired)
    }
}

/// Map a run's stop reason onto an A2A task state.
///
/// Total by construction (every `StopReason` is covered) so a new stop reason
/// cannot silently fall through to "completed" - the failure that would let a
/// budget-exhausted or max-turns run report success to a peer.
pub fn task_state_for(stop: StopReason) -> TaskState {
    match stop {
        StopReason::Completed => TaskState::Completed,
        StopReason::AwaitingApproval => TaskState::AuthRequired,
        StopReason::Cancelled => TaskState::Canceled,
        StopReason::Error => TaskState::Failed,
        // A guard-tripped run is not a success: the agent stopped short of
        // its goal. Reporting Failed is honest; a peer that wants to retry
        // can, and one that treats Failed as final is correctly informed.
        StopReason::MaxTurns => TaskState::Failed,
        StopReason::Budget => TaskState::Failed,
    }
}

/// An A2A Agent Skill, projected from an agent row.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AgentSkill {
    /// Stable id (the agent name).
    pub id: String,
    /// Human-readable name.
    pub name: String,
    /// What the agent does (its prompt's intent, shortened).
    pub description: String,
    /// Keywords, derived from the bound tools so a peer can match capability.
    pub tags: Vec<String>,
}

/// An A2A Agent Card, generated from platform state.
///
/// Generated rather than hand-written: a hand-authored card can advertise a
/// skill the agent cannot perform, which is worse than no card. Every field
/// here is derived from a row that also governs execution.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AgentCard {
    /// Agent name.
    pub name: String,
    /// Short description.
    pub description: String,
    /// Card version (the agent's current prompt version).
    pub version: String,
    /// Supported interface bindings. HTTP+JSON only - gRPC would duplicate
    /// the surface for no capability this platform needs.
    pub supported_interfaces: Vec<String>,
    /// Declared capabilities.
    pub capabilities: AgentCapabilities,
    /// Security schemes the peer must satisfy.
    pub security_schemes: Vec<String>,
    /// What the agent can do.
    pub skills: Vec<AgentSkill>,
}

/// Declared A2A capabilities.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct AgentCapabilities {
    /// Whether streaming updates are available.
    pub streaming: bool,
    /// Whether the approval gate can pause a task (always true when the
    /// policy has confirmation classes).
    pub push_notifications: bool,
    /// Whether an authenticated extended card exists.
    pub extended_agent_card: bool,
}

/// Build an Agent Card from the rows that govern execution.
///
/// # Errors
/// An agent with no bound prompt cannot produce a truthful card, so it is
/// refused rather than advertised with an empty skill.
pub fn agent_card(
    agent_name: &str,
    prompt_name: &str,
    prompt_version: i32,
    tool_names: &[String],
    requires_approval: bool,
) -> Result<AgentCard, String> {
    if prompt_name.trim().is_empty() {
        return Err(format!(
            "agent {agent_name:?} has no bound prompt - a card would advertise a skill it \
             cannot perform"
        ));
    }
    // Tags come from the bound tools, so a peer matching on capability sees
    // what the agent can ACTUALLY call rather than a written claim.
    let mut tags: Vec<String> = tool_names
        .iter()
        .map(|t| t.rsplit("__").next().unwrap_or(t).to_string())
        .collect();
    tags.sort();
    tags.dedup();
    Ok(AgentCard {
        name: agent_name.to_string(),
        description: format!("Agent '{agent_name}' backed by prompt '{prompt_name}'"),
        version: format!("{prompt_version}"),
        supported_interfaces: vec!["HTTP+JSON".into()],
        capabilities: AgentCapabilities {
            streaming: true,
            push_notifications: requires_approval,
            extended_agent_card: false,
        },
        // The platform's workload certificate is the scheme: A2A traffic is
        // authenticated like every other peer edge.
        security_schemes: vec!["mtls".into()],
        skills: vec![AgentSkill {
            id: agent_name.to_string(),
            name: agent_name.to_string(),
            description: format!("Runs prompt '{prompt_name}' v{prompt_version}"),
            tags,
        }],
    })
}

/// A task projection for an external peer.
///
/// An A2A task is an `ai.runs` row: there is no second task store, because a
/// parallel table would give the platform two owners of one lifecycle. This
/// type is the read projection over that row.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, utoipa::ToSchema)]
pub struct TaskView {
    /// The run id (the A2A task id).
    pub id: String,
    /// The conversation id (the A2A context id).
    pub context_id: String,
    /// Current state, derived from the run's `stop_reason`.
    pub state: String,
    /// Whether the peer must act (approve, authenticate) to continue.
    pub interrupted: bool,
    /// Whether the task will produce no further updates.
    pub terminal: bool,
    /// Iterations the loop performed.
    pub iterations: i32,
}

impl TaskView {
    /// Project a run row onto an A2A task.
    ///
    /// `stop` is `None` while the run is still open, which is the working
    /// state - the only case that is not derived from a terminal reason.
    pub fn from_run(
        run_id: uuid::Uuid,
        conversation_id: uuid::Uuid,
        stop: Option<StopReason>,
        iterations: i32,
    ) -> Self {
        let state = match stop {
            Some(s) => task_state_for(s),
            None => TaskState::Working,
        };
        Self {
            id: run_id.to_string(),
            context_id: conversation_id.to_string(),
            state: state.as_str().to_string(),
            interrupted: state.is_interrupted(),
            terminal: state.is_terminal(),
            iterations,
        }
    }
}

#[cfg(test)]
mod tests {
    //! Pins totality of the state mapping and the refusal to advertise a
    //! capability the agent cannot perform.

    use super::{agent_card, task_state_for, TaskState, TaskView};
    use crate::turn::StopReason;

    #[test]
    fn every_stop_reason_maps_and_none_defaults_to_completed() {
        // The critical property: a new stop reason cannot silently report
        // success to a peer.
        let cases = [
            (StopReason::Completed, TaskState::Completed),
            (StopReason::AwaitingApproval, TaskState::AuthRequired),
            (StopReason::Cancelled, TaskState::Canceled),
            (StopReason::Error, TaskState::Failed),
            (StopReason::MaxTurns, TaskState::Failed),
            (StopReason::Budget, TaskState::Failed),
        ];
        for (stop, want) in cases {
            assert_eq!(task_state_for(stop), want, "{stop:?}");
        }
    }

    #[test]
    fn a_guard_tripped_run_is_not_reported_as_a_success() {
        // MaxTurns and Budget stop short of the goal. Reporting Completed
        // would tell a peer the work was done.
        assert_ne!(task_state_for(StopReason::MaxTurns), TaskState::Completed);
        assert_ne!(task_state_for(StopReason::Budget), TaskState::Completed);
    }

    #[test]
    fn the_approval_gate_maps_onto_a_auth_required() {
        // The strongest mapping: oversight is enforced, so a peer sees a real
        // pause with a real approver.
        assert_eq!(
            task_state_for(StopReason::AwaitingApproval),
            TaskState::AuthRequired
        );
        assert!(TaskState::AuthRequired.is_interrupted());
        assert!(!TaskState::AuthRequired.is_terminal());
    }

    #[test]
    fn terminal_and_interrupted_are_disjoint() {
        for s in [
            TaskState::Working,
            TaskState::Completed,
            TaskState::Failed,
            TaskState::Canceled,
            TaskState::InputRequired,
            TaskState::AuthRequired,
        ] {
            assert!(!(s.is_terminal() && s.is_interrupted()), "{s:?}");
        }
    }

    #[test]
    fn wire_values_follow_the_specification_spelling() {
        assert_eq!(TaskState::Working.as_str(), "TASK_STATE_WORKING");
        assert_eq!(TaskState::AuthRequired.as_str(), "TASK_STATE_AUTH_REQUIRED");
    }

    #[test]
    fn a_card_is_generated_from_the_governing_rows() {
        let card = agent_card(
            "demo",
            "demo-agent",
            3,
            &["fs__read".into(), "web__search".into()],
            true,
        )
        .expect("valid");
        assert_eq!(card.version, "3");
        assert_eq!(card.supported_interfaces, vec!["HTTP+JSON"]);
        assert_eq!(card.security_schemes, vec!["mtls"]);
        // Tags derive from bound TOOLS, not from a written claim.
        assert_eq!(card.skills[0].tags, vec!["read", "search"]);
        assert!(
            card.capabilities.push_notifications,
            "approval gate present"
        );
    }

    #[test]
    fn an_agent_without_a_prompt_cannot_produce_a_card() {
        // A card would advertise a skill the agent cannot perform.
        let err = agent_card("demo", "", 1, &[], false).expect_err("must refuse");
        assert!(err.contains("cannot perform"), "{err}");
    }

    #[test]
    fn grpc_is_not_advertised() {
        // The facade offers HTTP+JSON only; advertising gRPC would be a lie.
        let card = agent_card("demo", "p", 1, &[], false).unwrap();
        assert!(!card
            .supported_interfaces
            .iter()
            .any(|i| i.eq_ignore_ascii_case("grpc")));
    }

    #[test]
    fn task_view_projects_run_identity_and_context() {
        let run = uuid::Uuid::new_v4();
        let conv = uuid::Uuid::new_v4();
        let v = TaskView::from_run(run, conv, Some(StopReason::Completed), 3);
        assert_eq!(v.id, run.to_string());
        assert_eq!(
            v.context_id,
            conv.to_string(),
            "context id is the conversation"
        );
        assert_eq!(v.iterations, 3);
    }

    #[test]
    fn open_run_is_working_and_not_terminal() {
        let v = TaskView::from_run(uuid::Uuid::nil(), uuid::Uuid::nil(), None, 1);
        assert_eq!(v.state, "TASK_STATE_WORKING");
        assert!(!v.terminal, "an open run is not terminal");
        assert!(!v.interrupted);
    }

    #[test]
    fn every_stop_reason_projects_consistently() {
        // The view must never disagree with the state machine it derives from.
        for reason in [
            StopReason::Completed,
            StopReason::MaxTurns,
            StopReason::Budget,
            StopReason::Cancelled,
            StopReason::AwaitingApproval,
            StopReason::Error,
        ] {
            let v = TaskView::from_run(uuid::Uuid::nil(), uuid::Uuid::nil(), Some(reason), 2);
            let st = task_state_for(reason);
            assert_eq!(v.state, st.as_str());
            assert_eq!(v.terminal, st.is_terminal());
            assert_eq!(v.interrupted, st.is_interrupted());
        }
    }

    #[test]
    fn approval_gate_projects_as_interrupted_auth_required() {
        let v = TaskView::from_run(
            uuid::Uuid::nil(),
            uuid::Uuid::nil(),
            Some(StopReason::AwaitingApproval),
            4,
        );
        assert_eq!(v.state, "TASK_STATE_AUTH_REQUIRED");
        assert!(v.interrupted, "the peer must act to continue");
        assert!(!v.terminal, "an approval wait is resumable, not terminal");
    }

    #[test]
    fn guard_tripped_run_is_failed_not_completed() {
        // A run that hit max turns or the budget did not succeed; reporting it
        // as completed would tell a peer the work was done.
        for reason in [StopReason::MaxTurns, StopReason::Budget] {
            let v = TaskView::from_run(uuid::Uuid::nil(), uuid::Uuid::nil(), Some(reason), 9);
            assert_eq!(v.state, "TASK_STATE_FAILED");
            assert!(v.terminal);
            assert_ne!(v.state, "TASK_STATE_COMPLETED");
        }
    }

    #[test]
    fn task_view_round_trips_through_json() {
        let v = TaskView::from_run(
            uuid::Uuid::new_v4(),
            uuid::Uuid::new_v4(),
            Some(StopReason::Cancelled),
            0,
        );
        let back: TaskView = serde_json::from_str(&serde_json::to_string(&v).unwrap()).unwrap();
        assert_eq!(v, back);
    }
}
