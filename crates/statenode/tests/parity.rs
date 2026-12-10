//! Parity: the engine against the naive reference interpreter.

use std::collections::BTreeSet;

use proptest::prelude::*;
use test_strategy::{Arbitrary, proptest};

use statenode::RunError;
#[cfg(feature = "dynamic")]
use statenode::dynamic::{DynChannel, DynReducer};
#[cfg(feature = "dynamic")]
use statenode::serde_json::Value;
#[cfg(feature = "dynamic")]
use statenode::{BoxError, DynState, DynUpdate};

/// Helpers shared with the other test binaries.
mod support {
    pub mod common;
}

#[cfg(feature = "dynamic")]
use crate::support::common::TraceState;
use crate::support::common::{GraphSpec, RoutedSpec, RouterSpec, sorted};

/// A graph of up to 16 nodes in which every node is reachable: each node but
/// the first in `order` has an edge from a node before it, or, if `joined`
/// says so and two nodes come before it, a join of two of them instead, so
/// some nodes are reached only through a join, or, if `routed` says so,
/// through a branch of its parent, so some are reached only when a router
/// chooses them. On top of those, any node may fan out to more nodes or to
/// `END`, including back to earlier nodes, so cycles appear; `START` may lead
/// to more nodes; more joins may lead anywhere; and more branches may leave
/// any node or `START`, beside its edges. Each node yields a random number of
/// times, so the tasks of a step complete in varying orders. No edge or join is
/// listed twice, since every list of them is a set.
#[derive(Debug, Arbitrary)]
struct Case {
    /// The number of nodes.
    #[strategy(1usize..=16)]
    len: usize,
    /// The nodes, in the order they are reached: `START` leads to the first.
    #[strategy(Just((0..#len).collect::<Vec<usize>>()).prop_shuffle())]
    order: Vec<usize>,
    /// For the `i`th node in `order`, which of the nodes before it leads to
    /// it (ignored for the first).
    #[strategy(prop::collection::vec(any::<prop::sample::Index>(), #len))]
    parents: Vec<prop::sample::Index>,
    /// For the `i`th node in `order`, whether it is reached through a join
    /// of its parent and a second earlier node instead (from the third node
    /// on).
    #[strategy(prop::collection::vec(any::<bool>(), #len))]
    joined: Vec<bool>,
    /// For the `i`th node in `order`, which earlier node joins its parent,
    /// when it is reached through a join.
    #[strategy(prop::collection::vec(any::<prop::sample::Index>(), #len))]
    co_parents: Vec<prop::sample::Index>,
    /// For the `i`th node in `order`, whether its parent reaches it through
    /// a branch instead of a plain edge, when it is not reached through a
    /// join.
    #[strategy(prop::collection::vec(any::<bool>(), #len))]
    routed: Vec<bool>,
    /// For each node, how the router of the branch to the nodes it reaches
    /// that way chooses: its stride, and the most keys it chooses.
    #[strategy(prop::collection::vec((1usize..5, 0usize..4), #len))]
    routers: Vec<(usize, usize)>,
    /// More branches, each its source (0 is `START`, `k` is node `k - 1`),
    /// its destinations (0 is `END`), and its router's stride and most keys.
    #[strategy(prop::collection::vec(
        (0..=#len, prop::collection::vec(0..=#len, 1..4), 1usize..5, 0usize..4),
        0..3
    ))]
    extra_branches: Vec<(usize, Vec<usize>, usize, usize)>,
    /// More joins, each its sources and target by node index; those with
    /// fewer than two sources are dropped.
    #[strategy(prop::collection::btree_set(
        (prop::collection::btree_set(0..#len, 0..=3), 0..#len),
        0..3
    ))]
    extra_joins: BTreeSet<(BTreeSet<usize>, usize)>,
    /// More edges from each node, by node index: 0 is `END`, `k` is node
    /// `k - 1`.
    #[strategy(prop::collection::vec(prop::collection::btree_set(0..=#len, 0..3), #len))]
    extra: Vec<BTreeSet<usize>>,
    /// More edges from `START`, in the same encoding.
    #[strategy(prop::collection::btree_set(0..=#len, 0..3))]
    extra_start: BTreeSet<usize>,
    /// How many times each node yields before it finishes.
    #[strategy(prop::collection::vec(0..4usize, #len))]
    yields: Vec<usize>,
    /// The recursion limit.
    #[strategy(1u32..=40)]
    limit: u32,
}

impl Case {
    /// The graph this case describes.
    fn spec(&self) -> GraphSpec {
        let end = |k: usize| k.checked_sub(1);
        let mut successors: Vec<BTreeSet<Option<usize>>> = self
            .extra
            .iter()
            .map(|ends| ends.iter().map(|&k| end(k)).collect())
            .collect();
        let mut joins: BTreeSet<(BTreeSet<usize>, usize)> = self
            .extra_joins
            .iter()
            .filter(|(sources, _)| sources.len() >= 2)
            .cloned()
            .collect();
        let mut branched: Vec<Vec<Option<usize>>> = vec![Vec::new(); self.len];
        for (i, parent) in self.parents.iter().enumerate().skip(1) {
            let (Some(&parent), Some(&child)) =
                (self.order.get(parent.index(i)), self.order.get(i))
            else {
                continue;
            };
            let co_parent = self
                .co_parents
                .get(i)
                .and_then(|co| self.order.get(co.index(i)))
                .copied()
                .filter(|&co| co != parent);
            match (self.joined.get(i), co_parent) {
                (Some(true), Some(co)) => {
                    joins.insert((BTreeSet::from([parent, co]), child));
                }
                _ if self.routed.get(i) == Some(&true) => {
                    if let Some(dests) = branched.get_mut(parent) {
                        dests.push(Some(child));
                    }
                }
                _ => {
                    if let Some(ends) = successors.get_mut(parent) {
                        ends.insert(Some(child));
                    }
                }
            }
        }
        let start: BTreeSet<Option<usize>> = self
            .order
            .first()
            .map(|&first| Some(first))
            .into_iter()
            .chain(self.extra_start.iter().map(|&k| end(k)))
            .collect();
        GraphSpec {
            len: self.len,
            start: start.into_iter().collect(),
            successors: successors
                .into_iter()
                .map(|ends| ends.into_iter().collect())
                .collect(),
            joins: joins
                .into_iter()
                .map(|(sources, target)| (sources.into_iter().collect(), target))
                .collect(),
            yields: self.yields.clone(),
            branches: self.branches(branched),
        }
    }

    /// The branches: from each node, one to the nodes it reaches through a
    /// branch, and to `END`; then the extra ones.
    fn branches(&self, branched: Vec<Vec<Option<usize>>>) -> Vec<RoutedSpec> {
        let router = |(stride, max): (usize, usize)| RouterSpec { stride, max };
        branched
            .into_iter()
            .zip(&self.routers)
            .enumerate()
            .filter(|(_, (dests, _))| !dests.is_empty())
            .map(|(from, (mut dests, &spec))| {
                dests.push(None);
                RoutedSpec {
                    from: Some(from),
                    dests,
                    router: router(spec),
                }
            })
            .chain(
                self.extra_branches
                    .iter()
                    .map(|(from, dests, stride, max)| RoutedSpec {
                        from: from.checked_sub(1),
                        dests: dests.iter().map(|&k| k.checked_sub(1)).collect(),
                        router: router((*stride, *max)),
                    }),
            )
            .collect()
    }
}

/// For every generated graph, limit and completion order, the engine visits
/// exactly the nodes, steps and remaining-step counts the reference visits,
/// finishes with the reference's trace, and fails with the recursion limit
/// exactly when the reference does. The reference ignores `yields`, so this
/// is also the property that results never depend on completion order.
#[proptest(async = "tokio", cases = 256)]
async fn invoke_matches_the_reference_interpreter(case: Case) {
    let spec = case.spec();
    let (result, visits) = spec.run(case.limit).await.unwrap();
    let expected = spec.interpret(case.limit);
    prop_assert_eq!(sorted(visits), expected.visits);
    match result {
        Ok(trace) => {
            prop_assert!(!expected.limited);
            prop_assert_eq!(trace.visits, expected.trace);
        }
        Err(RunError::RecursionLimit { limit, .. }) => {
            prop_assert!(expected.limited);
            prop_assert_eq!(limit.get(), case.limit);
        }
        Err(other) => prop_assert!(false, "unexpected error {:?}", other),
    }
}

/// Building the same graph twice, so with two different builder tags, gives
/// identical runs.
#[proptest(async = "tokio", cases = 64)]
async fn runs_do_not_depend_on_the_builder(case: Case) {
    let spec = case.spec();
    let (first, first_visits) = spec.run(case.limit).await.unwrap();
    let (second, second_visits) = spec.run(case.limit).await.unwrap();
    prop_assert_eq!(sorted(first_visits), sorted(second_visits));
    prop_assert_eq!(first.ok(), second.ok());
}

/// A run over a `DynState` whose one append channel records the visits,
/// built at run time, matches the reference interpreter as a typed state's
/// run does.
#[cfg(feature = "dynamic")]
#[proptest(async = "tokio", cases = 64)]
async fn a_dynamic_state_matches_the_reference_interpreter(case: Case) {
    let spec = case.spec();
    let (result, visits) = spec.run_over::<DynState>(case.limit).await.unwrap();
    let expected = spec.interpret(case.limit);
    prop_assert_eq!(sorted(visits), expected.visits);
    match result {
        Ok(state) => {
            prop_assert!(!expected.limited);
            prop_assert_eq!(state.visits(), expected.trace);
        }
        Err(RunError::RecursionLimit { limit, .. }) => {
            prop_assert!(expected.limited);
            prop_assert_eq!(limit.get(), case.limit);
        }
        Err(other) => prop_assert!(false, "unexpected error {:?}", other),
    }
}

/// The visits as a `DynState`'s append channel, `visits`, of names.
#[cfg(feature = "dynamic")]
impl TraceState for DynState {
    fn initial() -> Result<Self, BoxError> {
        let visits = DynChannel::new("visits", DynReducer::Append)?;
        Ok(DynState::new([visits])?)
    }

    fn visit(name: String) -> DynUpdate {
        DynUpdate::new().write("visits", vec![name])
    }

    fn visits(&self) -> Vec<String> {
        self.get("visits")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(ToOwned::to_owned)
            .collect()
    }

    fn recorded(update: &DynUpdate) -> usize {
        update
            .get("visits")
            .and_then(Value::as_array)
            .and_then(|names| names.first())
            .and_then(Value::as_str)
            .map_or(0, str::len)
    }
}
