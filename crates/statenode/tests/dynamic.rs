//! Graphs over a `DynState`: parallel appends, routers reading the state
//! and their own update, and an input of the wrong kind.

use std::error::Error as _;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use proptest::prelude::*;
use test_strategy::proptest;

use statenode::dynamic::{DynChannel, DynReducer, Kind, SchemaError, WriteError};
use statenode::serde_json::{Value, json};
use statenode::{
    Branch, DynState, DynUpdate, END, GraphBuilder, NodeContext, Routing, RunConfig, RunError,
    START, Sources, TaskKind, node,
};

/// A state with an append channel, `log`, and an integer counter, `count`.
///
/// # Errors
///
/// If the state cannot be built.
fn log_and_count() -> Result<DynState, SchemaError> {
    DynState::new([
        DynChannel::new("log", DynReducer::Append)?,
        DynChannel::new("count", DynReducer::LastValue(Kind::Integer))?,
    ])
}

/// Nodes fanned out from `START` append their names to one channel in
/// task-path order, which is name order, whatever order they finish in, and
/// a join after them sees every append.
#[proptest(async = "tokio", cases = 64)]
async fn parallel_appends_land_in_task_path_order(
    /// How many times each of the four nodes yields before it finishes.
    #[strategy(prop::collection::vec(0usize..4, 4))]
    yields: Vec<usize>,
) {
    let mut g = GraphBuilder::<DynState>::with_initial_state(log_and_count().unwrap());
    let names = ["a", "b", "c", "d"];
    let ids: Vec<_> = names
        .iter()
        .zip(&yields)
        .map(|(name, &yields)| {
            g.add_node(
                name,
                node::from_fn(move |_s, ctx: NodeContext| async move {
                    for _ in 0..yields {
                        tokio::task::yield_now().await;
                    }
                    Ok(DynUpdate::new().write("log", json!([ctx.name().as_str()])))
                }),
            )
            .unwrap()
        })
        .collect();
    let total = g
        .add_node(
            "total",
            node::from_fn(|s: Arc<DynState>, _ctx| async move {
                let seen = s.get("log").and_then(Value::as_array).map_or(0, Vec::len);
                Ok(DynUpdate::new().write("count", seen))
            }),
        )
        .unwrap();
    for &id in &ids {
        g.add_edge(START, id).unwrap();
    }
    g.add_edge(Sources::from(ids.as_slice()), total).unwrap();
    g.add_edge(total, END).unwrap();
    let out = g
        .compile()
        .unwrap()
        .invoke(
            DynUpdate::new().write("log", json!(["input"])),
            RunConfig::default(),
        )
        .await
        .unwrap();
    prop_assert_eq!(out.get("log"), Some(&json!(["input", "a", "b", "c", "d"])));
    prop_assert_eq!(out.get("count"), Some(&json!(5)));
}

/// A router reads the state and its own task's update: a node counts up
/// from the channel's zero, and its router loops back until the count it
/// just wrote reaches the goal held in the state, then ends the run.
#[proptest(async = "tokio", cases = 32)]
async fn a_router_loops_on_the_state_until_done(#[strategy(1i64..20)] goal: i64) {
    let state = DynState::new([
        DynChannel::new("count", DynReducer::LastValue(Kind::Integer)).unwrap(),
        DynChannel::new("goal", DynReducer::LastValue(Kind::Integer))
            .unwrap()
            .with_initial(goal)
            .unwrap(),
        DynChannel::new("done", DynReducer::Or).unwrap(),
    ])
    .unwrap();
    let mut g = GraphBuilder::<DynState>::with_initial_state(state);
    let step = g
        .add_node(
            "step",
            node::from_fn(|s: Arc<DynState>, _ctx| async move {
                let count = s.get("count").and_then(Value::as_i64).unwrap_or_default();
                Ok(DynUpdate::new().write("count", count + 1))
            }),
        )
        .unwrap();
    let finish = g
        .add_node(
            "finish",
            node::from_fn(|_s, _ctx| async move { Ok(DynUpdate::new().write("done", true)) }),
        )
        .unwrap();
    g.add_edge(START, step).unwrap();
    g.add_edge(
        step,
        Branch::new(|r: &Routing<DynState>| {
            let goal = r.state().get("goal").and_then(Value::as_i64);
            let count = r
                .update()
                .and_then(|u| u.get("count"))
                .and_then(Value::as_i64);
            if count >= goal { "done" } else { "again" }
        })
        .to("again", step)
        .to("done", finish),
    )
    .unwrap();
    g.add_edge(finish, END).unwrap();
    let out = g
        .compile()
        .unwrap()
        .invoke(DynUpdate::new(), RunConfig::default())
        .await
        .unwrap();
    prop_assert_eq!(out.get("count"), Some(&json!(goal)));
    prop_assert_eq!(out.get("done"), Some(&json!(true)));
}

/// An input that writes a value of the wrong kind, or to a channel the
/// state does not have, fails the run before any node runs, with a reduce
/// error naming the channel whose source is the write error, blaming the
/// input.
#[proptest(async = "tokio", cases = 32)]
async fn a_bad_input_fails_the_run(
    /// A value that is not an integer, with its kind.
    #[strategy(prop_oneof![
        Just((Kind::Null, Value::Null)),
        any::<bool>().prop_map(|b| (Kind::Bool, Value::Bool(b))),
        "\\PC{0,6}".prop_map(|s| (Kind::String, Value::String(s))),
        Just((Kind::Number, json!(1.5))),
        Just((Kind::Array, json!([]))),
    ])]
    input: (Kind, Value),
) {
    let (kind, value) = input;
    let runs = Arc::new(AtomicUsize::new(0));
    let mut g = GraphBuilder::<DynState>::with_initial_state(log_and_count().unwrap());
    let counted = Arc::clone(&runs);
    let id = g
        .add_node(
            "n",
            node::from_fn(move |_s, _ctx| {
                counted.fetch_add(1, Ordering::SeqCst);
                async move { Ok(()) }
            }),
        )
        .unwrap();
    g.add_edge(START, id).unwrap();
    g.add_edge(id, END).unwrap();
    let graph = g.compile().unwrap();
    for (channel, expected_kind) in [("count", Some(kind)), ("missing", None)] {
        let input = DynUpdate::new().write(channel, value.clone());
        let error = graph.invoke(input, RunConfig::default()).await.unwrap_err();
        let RunError::Reduce(reduce) = &error else {
            return Err(TestCaseError::fail(format!("unexpected error {error:?}")));
        };
        prop_assert_eq!(reduce.channel(), channel);
        let source = reduce
            .source()
            .and_then(|s| s.downcast_ref::<WriteError>())
            .unwrap();
        prop_assert_eq!(source.task_path().kind(), &TaskKind::Input);
        let found = match source {
            WriteError::WrongKind {
                expected: Kind::Integer,
                found,
                ..
            } => Some(*found),
            WriteError::UnknownChannel { .. } => None,
            other => return Err(TestCaseError::fail(format!("unexpected error {other:?}"))),
        };
        prop_assert_eq!(found, expected_kind);
    }
    prop_assert_eq!(runs.load(Ordering::SeqCst), 0);
}
