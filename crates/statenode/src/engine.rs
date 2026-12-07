//! The engine: compiled graphs and how they run.
//!
//! A run applies its input in its own barrier, then repeats supersteps until
//! no node is planned. Each superstep has three phases:
//!
//! 1. **Plan** the step's tasks ([`Scheduler::plan`]).
//! 2. **Execute** them concurrently, against one immutable snapshot of the
//!    state, and wait for every one to finish. A task runs its node, then
//!    the routers of its node's branches, which choose where the run goes
//!    from the snapshot and the node's own update.
//! 3. **Apply** their updates in task-path order with
//!    [`State::apply_step`], then close the step ([`Scheduler::barrier`]),
//!    recording what it wrote, and which joins its tasks arrived at, so the
//!    next step can plan from it.
//!
//! Which tasks a step plans is decided by the scheduler in [`pregel`], the
//! one part of the engine tied to the scheduling algorithm.
//!
//! The tasks of a step are polled together on the run's own task: this is
//! concurrency, not parallelism. Nodes that wait, on a model or a tool, overlap;
//! nodes that compute run one after another. A node that needs a thread of
//! its own spawns one.
//!
//! Planning and execution change nothing, and the barrier runs only after the
//! updates were applied, so a failing step leaves the scheduling state as it
//! was, and the routes its tasks chose count for nothing.
//!
//! A failed run is reported as a [`RunError`].

mod pregel;

use std::fmt;
use std::num::NonZeroU32;
use std::sync::Arc;

use futures_util::future::join_all;
use tower::ServiceExt as _;

use crate::branch::{BoxRouter, Routing};
use crate::builder::ValidTopology;
use crate::config::RunConfig;
use crate::node::{BoxError, BoxNode, NodeContext, NodeError, NodeInput};
use crate::state::{ReduceError, State};
use crate::task::{TaskKind, TaskPath};
use pregel::{Scheduler, Wiring};

/// A validated, immutable graph, ready to run.
///
/// Cloning is cheap and clones share the graph, so one compiled graph can
/// serve many concurrent runs.
pub struct CompiledGraph<S: State, C = ()> {
    /// The shared graph.
    inner: Arc<Inner<S, C>>,
}

/// What a [`CompiledGraph`] shares between its clones.
struct Inner<S: State, C> {
    /// The state every run starts from, before its input is applied.
    initial: S,
    /// The nodes, by node index.
    nodes: Vec<BoxNode<S, C>>,
    /// The branches' routers, by branch index.
    routers: Vec<BoxRouter<S, C>>,
    /// The topology, lowered for the scheduler.
    wiring: Wiring,
}

impl<S: State, C> Clone for CompiledGraph<S, C> {
    /// Another handle to the same graph.
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<S: State, C: Send + Sync + 'static> CompiledGraph<S, C> {
    /// A compiled graph from validated parts.
    pub(crate) fn new(
        initial: S,
        nodes: Vec<BoxNode<S, C>>,
        routers: Vec<BoxRouter<S, C>>,
        topology: ValidTopology,
    ) -> Self {
        Self {
            inner: Arc::new(Inner {
                initial,
                nodes,
                routers,
                wiring: Wiring::new(topology),
            }),
        }
    }

    /// Runs the graph: applies `input` to the initial state, runs supersteps
    /// until no node is planned, and returns the final state.
    ///
    /// # Errors
    ///
    /// Returns:
    ///
    /// - [`RunError::Node`] if a node fails;
    /// - [`RunError::Router`] if a router fails, and
    ///   [`RunError::UnknownRoute`] if it returns a key its branch does not
    ///   map;
    /// - [`RunError::Reduce`] if the state rejects an update, including the
    ///   input;
    /// - [`RunError::RecursionLimit`] if a node is planned for the superstep
    ///   the recursion limit forbids.
    ///
    /// Within a step, the error reported is the first failing task's, by
    /// node name, whether its node or one of its routers failed; a step whose
    /// tasks failed applies no update. The routers of [`START`](crate::START)
    /// branches run before the input is applied, so their failure is reported
    /// before a rejected input.
    pub async fn invoke(&self, input: S::Update, config: RunConfig<C>) -> Result<S, RunError> {
        let inner = &*self.inner;
        let limit = config.recursion_limit;
        let context: &C = &config.context;
        let input_path = TaskPath::input();
        let start_routed = route(
            &inner.routers,
            &inner.wiring,
            &inner.wiring.start_branches,
            &Routing::new(
                &inner.initial,
                Some(&input),
                u64::from(limit.get()),
                context,
                &input_path,
            ),
        )?;
        let mut state = Arc::new(inner.initial.clone());
        Arc::make_mut(&mut state)
            .apply_step(vec![(input_path, input)])
            .map_err(RunError::Reduce)?;
        let mut scheduler = Scheduler::new(&inner.wiring);
        let mut written = inner.wiring.start_targets.clone();
        written.extend(start_routed);
        scheduler.barrier(&[], written);

        let mut step: u64 = 0;
        loop {
            let tasks = scheduler.plan();
            if tasks.is_empty() {
                return Ok(Arc::unwrap_or_clone(state));
            }
            if step >= u64::from(limit.get()) {
                return Err(RunError::RecursionLimit { limit });
            }
            let remaining_steps = u64::from(limit.get()) - step - 1;

            // One future per task, polled together. `join_all` returns their
            // results in plan order, which is task-path order, so the first
            // error collected is the first failing task by name, and the
            // updates arrive sorted.
            let snapshot: &S = &state;
            let runs = tasks
                .iter()
                .filter_map(|&index| {
                    inner
                        .nodes
                        .get(index)
                        .zip(inner.wiring.names.get(index))
                        .map(|(node, name)| (index, node, name))
                })
                .map(|(index, node, name)| {
                    let task_path = TaskPath::pull(step, name.clone());
                    let ctx = NodeContext::new(
                        task_path.clone(),
                        name.clone(),
                        remaining_steps,
                        Arc::clone(&config.context),
                    );
                    let input = NodeInput {
                        state: Arc::clone(&state),
                        ctx,
                    };
                    async move {
                        let output = node.clone().oneshot(input).await.map_err(|source| {
                            RunError::Node(NodeError::new(name.clone(), task_path.clone(), source))
                        })?;
                        // Synchronous, so the view, which need not be `Send`,
                        // is never held across an await.
                        let routed = route(
                            &inner.routers,
                            &inner.wiring,
                            inner.wiring.branches_of(index),
                            &Routing::new(
                                snapshot,
                                output.update_ref(),
                                remaining_steps,
                                context,
                                &task_path,
                            ),
                        )?;
                        Ok::<_, RunError>((task_path, output, routed))
                    }
                });
            let outputs = join_all(runs)
                .await
                .into_iter()
                .collect::<Result<Vec<_>, RunError>>()?;
            let mut updates = Vec::with_capacity(outputs.len());
            let mut routed = Vec::new();
            for (task_path, output, channels) in outputs {
                updates.extend(output.into_update().map(|update| (task_path, update)));
                routed.extend(channels);
            }

            Arc::make_mut(&mut state)
                .apply_step(updates)
                .map_err(RunError::Reduce)?;
            let written = scheduler.written_by(&tasks, routed);
            scheduler.barrier(&tasks, written);
            step += 1;
        }
    }
}

/// The trigger channels the routers of `branches` choose from `view`, in
/// order: each router runs in turn, and the first to fail, or to return a
/// key its branch does not map, stops the rest.
///
/// # Errors
///
/// Returns [`RunError::Router`] for a router's error, or
/// [`RunError::UnknownRoute`] for a key its branch does not map.
fn route<S: State, C>(
    routers: &[BoxRouter<S, C>],
    wiring: &Wiring,
    branches: &[usize],
    view: &Routing<'_, S, C>,
) -> Result<Vec<usize>, RunError> {
    let mut routed = Vec::new();
    for (branch, router) in branches
        .iter()
        .filter_map(|&branch| routers.get(branch).map(|router| (branch, router)))
    {
        let chosen = router(view).map_err(|source| router_error(view.task_path(), source))?;
        let channels = wiring
            .resolve(branch, &chosen)
            .map_err(|key| unknown_route(view.task_path(), key))?;
        routed.extend(channels);
    }
    Ok(routed)
}

/// [`RunError::Router`] for the router of `task_path` that failed with
/// `source`.
fn router_error(task_path: &TaskPath, source: BoxError) -> RunError {
    RunError::Router {
        task_path: task_path.clone(),
        source,
    }
}

/// [`RunError::UnknownRoute`] for the router of `task_path` that returned
/// `key`.
fn unknown_route(task_path: &TaskPath, key: String) -> RunError {
    RunError::UnknownRoute {
        task_path: task_path.clone(),
        key,
    }
}

/// A run failed.
#[derive(Debug)]
#[non_exhaustive]
pub enum RunError {
    /// A task was planned for the superstep the recursion limit forbids.
    ///
    /// Non-exhaustive, so the error can gain fields without a breaking change.
    #[non_exhaustive]
    RecursionLimit {
        /// The limit the run was configured with.
        limit: NonZeroU32,
    },
    /// A node returned an error.
    ///
    /// Every task of the step ran to completion. If several failed, this is
    /// the first by task path, so by node name, whatever order they finished
    /// in.
    Node(NodeError),
    /// The state rejected an update.
    Reduce(ReduceError),
    /// A router returned an error.
    ///
    /// Like a node's failure, the first by task path if several tasks of a
    /// step failed. Its source is the router's own error.
    ///
    /// Non-exhaustive, so the error can gain fields without a breaking change.
    #[non_exhaustive]
    Router {
        /// The task whose router failed: its node's, or the input's for a
        /// [`START`](crate::START) branch.
        task_path: TaskPath,
        /// The router's error.
        source: BoxError,
    },
    /// A router returned a key its branch does not map.
    ///
    /// A router whose keys are a [`Route`](trait@crate::Route) type returns one
    /// only if the type's [`KEYS`](trait@crate::Route#associatedconstant.KEYS) leaves out a key.
    ///
    /// Non-exhaustive, so the error can gain fields without a breaking change.
    #[non_exhaustive]
    UnknownRoute {
        /// The task whose router returned the key: its node's, or the
        /// input's for a [`START`](crate::START) branch.
        task_path: TaskPath,
        /// The key.
        key: String,
    },
}

/// Who a router ran for, as the router errors name it: `START`, or the node
/// with the step it ran in.
struct RouterOf<'a>(&'a TaskPath);

impl RouterOf<'_> {
    /// The task, as a sentence's subject: "START", or "node `n`".
    fn subject(&self) -> String {
        match self.0.kind() {
            TaskKind::Input => "START".to_owned(),
            TaskKind::Pull { node } => format!("node `{node}`"),
        }
    }

    /// The step, as a closing phrase: nothing for `START`, " in step 2" for
    /// a node.
    fn step(&self) -> String {
        match self.0.kind() {
            TaskKind::Input => String::new(),
            TaskKind::Pull { .. } => format!(" in step {}", self.0.step()),
        }
    }
}

impl fmt::Display for RunError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RecursionLimit { limit } => write!(
                f,
                "the run reached its recursion limit of {limit} supersteps"
            ),
            Self::Node(e) => fmt::Display::fmt(e, f),
            Self::Reduce(e) => fmt::Display::fmt(e, f),
            Self::Router { task_path, .. } => {
                let of = RouterOf(task_path);
                write!(f, "a router of {} failed{}", of.subject(), of.step())
            }
            Self::UnknownRoute { task_path, key } => {
                let of = RouterOf(task_path);
                write!(
                    f,
                    "{} routed to unknown key {key:?}{}",
                    of.subject(),
                    of.step()
                )
            }
        }
    }
}

impl std::error::Error for RunError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::RecursionLimit { .. } | Self::UnknownRoute { .. } => None,
            Self::Node(e) => e.source(),
            Self::Reduce(e) => e.source(),
            Self::Router { source, .. } => Some(&**source),
        }
    }
}

#[cfg(test)]
mod tests {
    //! Tests for compiled graphs and run errors.

    use std::any::TypeId;
    use std::error::Error as _;

    use super::*;
    use crate::builder::{END, GraphBuilder, START};
    use crate::name::NodeName;
    use crate::node;
    use crate::testing::{Counter, noop};

    // --- CompiledGraph -------------------------------------------------------

    /// A compiled graph without a run context never has to name `C`: it
    /// defaults to `()`.
    #[test]
    fn the_context_defaults_to_unit() {
        assert_eq!(
            TypeId::of::<CompiledGraph<Counter>>(),
            TypeId::of::<CompiledGraph<Counter, ()>>()
        );
    }

    /// `invoke`'s future is `Send`, so a run that owns its graph can be
    /// spawned, and compiled graphs are `Send + Sync`.
    ///
    /// This is the only test that runs the shared [`noop`] node and
    /// `Counter::apply_step`, so it is what covers them; the builder's tests
    /// add `noop` without running it.
    #[tokio::test]
    async fn invoke_returns_a_send_future_and_graphs_are_shareable() {
        // Users spawn runs onto multi-threaded runtimes and share graphs
        // across tasks, so these bounds are part of the API.
        /// Compiles only if `T` is `Send + 'static`.
        fn assert_send<T: Send + 'static>(_: &T) {}
        /// Compiles only if `T` is `Send + Sync`.
        fn assert_send_sync<T: Send + Sync + 'static>() {}

        let mut g = GraphBuilder::<Counter>::new();
        let n = g.add_node("n", node::from_fn(noop)).unwrap();
        g.add_edge(START, n).unwrap();
        g.add_edge(n, END).unwrap();
        let graph = g.compile().unwrap();
        assert_send_sync::<CompiledGraph<Counter>>();
        let run = async move { graph.invoke(41, RunConfig::default()).await };
        assert_send(&run);
        assert_eq!(run.await.unwrap().count, 41);
    }

    // --- RunError ------------------------------------------------------------

    /// The recursion limit names the limit and has no source; node and reduce
    /// errors forward both their message and their source unchanged.
    #[test]
    fn error_messages_name_the_problem() {
        let limit = RunError::RecursionLimit {
            limit: NonZeroU32::new(25).unwrap(),
        };
        assert_eq!(
            limit.to_string(),
            "the run reached its recursion limit of 25 supersteps"
        );
        assert!(limit.source().is_none());

        let name = NodeName::new("n").unwrap();
        let node = RunError::Node(NodeError::new(
            name.clone(),
            TaskPath::pull(2, name),
            "boom".into(),
        ));
        assert_eq!(node.to_string(), "node `n` failed in step 2");
        assert_eq!(node.source().unwrap().to_string(), "boom");

        let reduce = RunError::Reduce(ReduceError::new("count", "must not be negative"));
        assert_eq!(reduce.to_string(), "channel `count` rejected an update");
        assert_eq!(reduce.source().unwrap().to_string(), "must not be negative");
    }

    /// Router errors name the task, `START` or the node and its step, and an
    /// unknown key quoted and escaped; a router's failure has the router's
    /// error as its source, and an unknown key none.
    #[test]
    fn router_error_messages_name_the_task() {
        let name = NodeName::new("plan").unwrap();
        let cases = [
            (
                RunError::Router {
                    task_path: TaskPath::pull(2, name.clone()),
                    source: "no model".into(),
                },
                "a router of node `plan` failed in step 2",
                Some("no model"),
            ),
            (
                RunError::Router {
                    task_path: TaskPath::input(),
                    source: "no input".into(),
                },
                "a router of START failed",
                Some("no input"),
            ),
            (
                RunError::UnknownRoute {
                    task_path: TaskPath::pull(3, name),
                    key: "tool \"x\"".to_owned(),
                },
                "node `plan` routed to unknown key \"tool \\\"x\\\"\" in step 3",
                None,
            ),
            (
                RunError::UnknownRoute {
                    task_path: TaskPath::input(),
                    key: "done".to_owned(),
                },
                "START routed to unknown key \"done\"",
                None,
            ),
        ];
        for (error, message, source) in cases {
            assert_eq!(error.to_string(), message);
            assert_eq!(error.source().map(ToString::to_string).as_deref(), source);
        }
    }
}
