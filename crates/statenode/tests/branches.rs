//! Branches: what a router sees, how its keys route, and how it fails.
//!
//! Written without `#[derive(Route)]`, so the binary runs without the
//! `derive` feature.

use std::sync::{Arc, Mutex};

use proptest::prelude::*;
use test_strategy::proptest;

use statenode::{
    BoxError, Branch, BuildError, ChannelSpec, CompiledGraph, END, Edge, GraphBuilder, NameError,
    NodeId, ReduceError, Route, Routing, RunConfig, RunError, START, State, TaskKind, TaskPath,
    node,
};

/// A state that records every node that ran, in task-path order.
#[derive(Debug, Clone, Default)]
struct Visits {
    /// The names, in task-path order, one step after another.
    names: Vec<String>,
}

impl State for Visits {
    type Update = String;

    fn channels(&self) -> Result<Vec<ChannelSpec>, NameError> {
        Ok(vec![ChannelSpec::new("names")?])
    }

    fn apply_step(&mut self, updates: Vec<(TaskPath, String)>) -> Result<(), ReduceError> {
        self.names.extend(updates.into_iter().map(|(_, name)| name));
        Ok(())
    }
}

/// A node that records its own name, if `speaks`, or returns nothing.
fn visit(
    name: &'static str,
    speaks: bool,
) -> impl tower::Service<
    statenode::NodeInput<Visits>,
    Response = statenode::NodeOutput<Visits>,
    Error = BoxError,
    Future: Send,
> + Clone
+ Send
+ Sync
+ 'static {
    node::from_fn(move |_s, _ctx| async move { Ok(speaks.then(|| name.to_owned())) })
}

/// Node names, so generated graphs can name up to eight nodes.
const NAMES: [&str; 8] = ["n0", "n1", "n2", "n3", "n4", "n5", "n6", "n7"];

/// What each router saw: the task it ran for, and its update.
type Seen = Arc<Mutex<Vec<(String, Option<String>)>>>;

/// The name of the node a task ran, or `START` for the input.
fn task_name(path: &TaskPath) -> String {
    match path.kind() {
        TaskKind::Pull { node, .. } => node.as_str().to_owned(),
        _ => "START".to_owned(),
    }
}

// --- What a router sees ------------------------------------------------------

/// A router sees its own task's update, never a sibling's, and `None` when
/// its node returned nothing; a `START` router sees the input.
#[proptest(async = "tokio")]
async fn a_router_sees_only_its_own_update(
    #[strategy(prop::collection::vec(any::<bool>(), 1..=NAMES.len()))] speaks: Vec<bool>,
) {
    let seen: Seen = Arc::default();
    let record = |seen: &Seen| {
        let seen = Arc::clone(seen);
        Branch::new(move |r: &Routing<Visits>| {
            let entry = (task_name(r.task_path()), r.update().cloned());
            seen.lock().expect("not poisoned").push(entry);
            None::<&str>
        })
    };
    let mut g = GraphBuilder::<Visits>::new();
    let mut ids = Vec::new();
    for (name, &speaks) in NAMES.iter().zip(&speaks) {
        let id = g.add_node(name, visit(name, speaks)).unwrap();
        g.add_edge(START, id).unwrap();
        g.add_edge(id, record(&seen).to("unused", END)).unwrap();
        ids.push(id);
    }
    g.add_edge(START, record(&seen).to("unused", END)).unwrap();
    let out = g
        .compile()
        .unwrap()
        .invoke("input".to_owned(), RunConfig::default())
        .await
        .unwrap();
    let mut seen = seen.lock().expect("not poisoned").clone();
    seen.sort();
    let mut expected: Vec<(String, Option<String>)> = NAMES
        .iter()
        .zip(&speaks)
        .map(|(name, &speaks)| ((*name).to_owned(), speaks.then(|| (*name).to_owned())))
        .chain([("START".to_owned(), Some("input".to_owned()))])
        .collect();
    expected.sort();
    prop_assert_eq!(seen, expected);
    prop_assert_eq!(out.names.len(), speaks.iter().filter(|&&s| s).count() + 1);
}

// --- How keys route ----------------------------------------------------------

/// A graph whose `START` branch routes, by `keys`, to the first `len`
/// nodes, each mapped by its own name, and to `END` by `"end"`; every node
/// records its name.
fn fanned(len: usize, keys: Vec<String>) -> Result<CompiledGraph<Visits>, BuildError> {
    let mut g = GraphBuilder::<Visits>::new();
    let ids: Vec<NodeId> = NAMES
        .iter()
        .take(len)
        .map(|name| g.add_node(name, visit(name, true)))
        .collect::<Result<_, _>>()?;
    let mut branch = Branch::new(move |_r: &Routing<Visits>| keys.clone()).to("end", END);
    for (name, &id) in NAMES.iter().zip(&ids) {
        branch = branch.to(*name, id);
        g.add_edge(id, END)?;
    }
    g.add_edge(START, branch)?;
    g.compile()
}

/// The keys a router returns, with repeats and `END`'s among them, run
/// exactly their destinations in the next step, each once, in name order;
/// no keys run nothing.
#[proptest(async = "tokio")]
async fn routes_run_exactly_their_destinations(
    #[strategy(1..=NAMES.len())] len: usize,
    #[strategy(prop::collection::vec(0..=#len, 0..12))] picks: Vec<usize>,
) {
    let keys: Vec<String> = picks
        .iter()
        .map(|&pick| {
            NAMES
                .get(pick)
                .filter(|_| pick < len)
                .map_or("end", |name| name)
                .to_owned()
        })
        .collect();
    let mut expected: Vec<String> = keys.iter().filter(|key| *key != "end").cloned().collect();
    expected.sort();
    expected.dedup();
    let out = fanned(len, keys)
        .unwrap()
        .invoke("input".to_owned(), RunConfig::default())
        .await
        .unwrap();
    let mut names = vec!["input".to_owned()];
    names.extend(expected);
    prop_assert_eq!(out.names, names);
}

/// A router that returns every key at once, in any order and each any
/// number of times, `END`'s among them, runs every destination once, in name
/// order, however many there are.
#[proptest(async = "tokio")]
async fn every_key_at_once_runs_every_destination_once(
    #[strategy(1..=NAMES.len())] len: usize,
    /// How many times the router returns each key, `END`'s last.
    #[strategy(prop::collection::vec(1..4_usize, #len + 1))]
    repeats: Vec<usize>,
    /// The order the router returns them in.
    #[strategy(Just(#repeats.iter().sum::<usize>()).prop_flat_map(|n| Just((0..n).collect::<Vec<usize>>()).prop_shuffle()))]
    order: Vec<usize>,
) {
    let all: Vec<String> = NAMES
        .iter()
        .take(len)
        .copied()
        .chain(["end"])
        .zip(&repeats)
        .flat_map(|(key, &n)| std::iter::repeat_n(key.to_owned(), n))
        .collect();
    let keys: Vec<String> = order.iter().map(|&i| all[i].clone()).collect();
    let out = fanned(len, keys)
        .unwrap()
        .invoke("input".to_owned(), RunConfig::default())
        .await
        .unwrap();
    let mut expected = vec!["input".to_owned()];
    expected.extend(NAMES.iter().take(len).map(|n| (*n).to_owned()));
    prop_assert_eq!(out.names, expected);
}

/// Unusual keys, empty or of any Unicode, route like any other, and are
/// quoted and escaped in errors.
#[proptest(async = "tokio")]
async fn any_string_is_a_key(#[strategy("\\PC{0,8}")] key: String) {
    let mut g = GraphBuilder::<Visits>::new();
    let id = g.add_node("n0", visit("n0", true)).unwrap();
    let k = key.clone();
    g.add_edge(
        START,
        Branch::new(move |_r: &Routing<Visits>| k.clone()).to(key.clone(), id),
    )
    .unwrap();
    g.add_edge(id, END).unwrap();
    prop_assert_eq!(
        g.add_edge(
            id,
            Branch::new(|_r: &Routing<Visits>| "x")
                .to(key.clone(), END)
                .to(key.clone(), END)
        ),
        Err(BuildError::DuplicateRoute { key: key.clone() })
    );
    let out = g
        .compile()
        .unwrap()
        .invoke("input".to_owned(), RunConfig::default())
        .await
        .unwrap();
    prop_assert_eq!(out.names, ["input", "n0"]);
    let error = BuildError::DuplicateRoute { key: key.clone() };
    prop_assert_eq!(
        error.to_string(),
        format!("a branch maps the key {key:?} twice")
    );
}

// --- How routers fail --------------------------------------------------------

/// Route keys whose `KEYS` leaves out `Hidden`, as a careless hand-written
/// impl might.
#[derive(Debug, Clone, Copy)]
enum Partial {
    /// A declared key.
    Shown,
    /// A key `KEYS` leaves out.
    Hidden,
}

impl Route for Partial {
    const KEYS: &'static [&'static str] = &["shown"];

    fn key(&self) -> &'static str {
        match self {
            Self::Shown => "shown",
            Self::Hidden => "hidden",
        }
    }
}

/// A key its branch does not map, from a string router or from a typed one
/// whose `KEYS` leaves it out, always fails the run with `UnknownRoute`,
/// naming the key and the task, from a node or `START`.
#[proptest(async = "tokio")]
async fn an_unknown_key_always_fails(
    #[strategy("[a-z]{1,6}".prop_filter("not a mapped key", |k| k != "shown"))] key: String,
) {
    let typed =
        || Edge::from(Branch::new(|_r: &Routing<Visits>| Partial::Hidden).to(Partial::Shown, END));
    let k = key.clone();
    let string = move || {
        let k = k.clone();
        Edge::from(Branch::new(move |_r: &Routing<Visits>| k.clone()).to("shown", END))
    };
    for (branch, expected, from_start) in [
        (typed(), "hidden".to_owned(), true),
        (typed(), "hidden".to_owned(), false),
        (string(), key.clone(), true),
        (string(), key.clone(), false),
    ] {
        let mut g = GraphBuilder::<Visits>::new();
        let id = g.add_node("n0", visit("n0", true)).unwrap();
        if from_start {
            g.add_edge(START, branch).unwrap();
            g.add_edge(START, id).unwrap();
        } else {
            g.add_edge(START, id).unwrap();
            g.add_edge(id, branch).unwrap();
        }
        let error = g
            .compile()
            .unwrap()
            .invoke("input".to_owned(), RunConfig::default())
            .await
            .unwrap_err();
        let RunError::UnknownRoute { task_path, key, .. } = &error else {
            panic!("expected an unknown route, got {error:?}");
        };
        prop_assert_eq!(key, &expected);
        let task = if from_start { "START" } else { "n0" };
        prop_assert_eq!(task_name(task_path), task);
    }
}

/// A failing router fails the run with `Router`, carrying its error and
/// naming its task, from a node or `START`.
#[proptest(async = "tokio")]
async fn a_failing_router_fails_with_its_error(#[strategy("[a-z ]{1,12}")] message: String) {
    for from_start in [true, false] {
        let m = message.clone();
        let failing =
            Branch::new(move |_r: &Routing<Visits>| Err::<&str, BoxError>(m.clone().into()))
                .to("x", END);
        let mut g = GraphBuilder::<Visits>::new();
        let id = g.add_node("n0", visit("n0", true)).unwrap();
        g.add_edge(START, id).unwrap();
        if from_start {
            g.add_edge(START, failing).unwrap();
        } else {
            g.add_edge(id, failing).unwrap();
        }
        let error = g
            .compile()
            .unwrap()
            .invoke("input".to_owned(), RunConfig::default())
            .await
            .unwrap_err();
        let RunError::Router {
            task_path, source, ..
        } = &error
        else {
            panic!("expected a router error, got {error:?}");
        };
        prop_assert_eq!(source.to_string(), message.clone());
        let task = if from_start { "START" } else { "n0" };
        prop_assert_eq!(task_name(task_path), task);
    }
}

// --- Branches beside other edges ---------------------------------------------

/// A branch and a plain edge from one node both fire, and a branch routing
/// to `END` beside one routing to a node runs only the node.
#[tokio::test]
async fn a_branch_beside_a_plain_edge_both_fire() {
    let mut g = GraphBuilder::<Visits>::new();
    let a = g.add_node("a", visit("a", true)).unwrap();
    let b = g.add_node("b", visit("b", true)).unwrap();
    let c = g.add_node("c", visit("c", true)).unwrap();
    g.add_edge(START, a).unwrap();
    g.add_edge(a, b).unwrap();
    g.add_edge(
        a,
        Branch::new(|_r: &Routing<Visits>| ["c", "end"])
            .to("c", c)
            .to("end", END),
    )
    .unwrap();
    g.add_edge(b, END).unwrap();
    g.add_edge(c, END).unwrap();
    let out = g
        .compile()
        .unwrap()
        .invoke("input".to_owned(), RunConfig::default())
        .await
        .unwrap();
    assert_eq!(out.names, ["input", "a", "b", "c"]);
}
