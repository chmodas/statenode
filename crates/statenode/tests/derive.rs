//! `#[derive(State)]`: the code it generates, run in graphs, against a
//! hand-written twin and on its own.

use std::collections::BTreeSet;
use std::error::Error as _;
use std::mem;
use std::sync::Arc;

use proptest::prelude::*;
use test_strategy::{Arbitrary, proptest};

use statenode::{
    BoxError, BuildError, ChannelSpec, END, GraphBuilder, NameError, NodeId, ReduceError,
    RunConfig, RunError, START, State, TaskPath, node, reducer,
};

// --- Parity with a hand-written state ----------------------------------------

/// A state with one channel per reducer, derived.
#[derive(Debug, Clone, Default, PartialEq, Eq, State)]
struct Derived {
    /// The latest note, which one task at most may write per step.
    note: u8,
    /// Every logged byte, in task-path order.
    #[reducer(append)]
    log: Vec<u8>,
    /// The sum of every write.
    #[reducer(combine = |total, value| *total += value)]
    total: u64,
    /// The tags, changed by tag operations, which may fail.
    #[reducer(fold = apply_op, update = Op)]
    tags: BTreeSet<u8>,
}

/// [`Derived`], written by hand with the `reducer` helpers.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Twin {
    /// As [`Derived::note`].
    note: u8,
    /// As [`Derived::log`].
    log: Vec<u8>,
    /// As [`Derived::total`].
    total: u64,
    /// As [`Derived::tags`].
    tags: BTreeSet<u8>,
}

/// An update to [`Twin`], with the slots `#[derive(State)]` would give it.
#[derive(Debug, Default)]
struct TwinUpdate {
    /// A note to write.
    note: Option<u8>,
    /// Bytes to log.
    log: Vec<u8>,
    /// A value to add.
    total: Option<u64>,
    /// Tag operations to apply.
    tags: Vec<Op>,
}

impl State for Twin {
    type Update = TwinUpdate;

    fn channels(&self) -> Result<Vec<ChannelSpec>, NameError> {
        Ok(vec![
            ChannelSpec::new("note")?,
            ChannelSpec::new("log")?,
            ChannelSpec::new("total")?,
            ChannelSpec::new("tags")?,
        ])
    }

    fn apply_step(&mut self, mut updates: Vec<(TaskPath, TwinUpdate)>) -> Result<(), ReduceError> {
        let notes = updates.iter().filter_map(|(p, u)| u.note.map(|n| (p, n)));
        reducer::replace("note", &mut self.note, notes)?;
        let logs = updates
            .iter_mut()
            .map(|(p, u)| (&*p, mem::take(&mut u.log)));
        reducer::append(&mut self.log, logs);
        let totals = updates.iter().filter_map(|(p, u)| u.total.map(|t| (p, t)));
        reducer::combine(&mut self.total, totals, |total, value| *total += value);
        let tags = updates.iter_mut().flat_map(|(p, u)| {
            let p: &TaskPath = p;
            mem::take(&mut u.tags).into_iter().map(move |op| (p, op))
        });
        reducer::fold("tags", &mut self.tags, tags, apply_op)
    }
}

/// An operation on a set of tags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Arbitrary)]
enum Op {
    /// Adds a tag.
    Add(#[strategy(0_u8..4)] u8),
    /// Removes a tag, which must be present.
    Remove(#[strategy(0_u8..4)] u8),
}

/// Applies one tag operation; removing a missing tag is an error.
fn apply_op(tags: &mut BTreeSet<u8>, op: Op) -> Result<(), BoxError> {
    match op {
        Op::Add(tag) => {
            tags.insert(tag);
            Ok(())
        }
        Op::Remove(tag) if tags.remove(&tag) => Ok(()),
        Op::Remove(tag) => Err(format!("no tag {tag} to remove").into()),
    }
}

/// One task's writes, as either state's update.
#[derive(Debug, Clone, Arbitrary)]
struct Write {
    /// A note to write.
    #[strategy(prop::option::of(any::<u8>()))]
    note: Option<u8>,
    /// Bytes to log.
    #[strategy(prop::collection::vec(any::<u8>(), 0..3))]
    log: Vec<u8>,
    /// A value to add.
    #[strategy(prop::option::of(0_u64..100))]
    total: Option<u64>,
    /// Tag operations to apply.
    #[strategy(prop::collection::vec(any::<Op>(), 0..3))]
    tags: Vec<Op>,
}

impl Write {
    /// The write as an update to [`Derived`], built from its public slots.
    fn derived(&self) -> DerivedUpdate {
        DerivedUpdate {
            note: self.note,
            log: self.log.clone(),
            total: self.total,
            tags: self.tags.clone(),
        }
    }

    /// The write as an update to [`Twin`].
    fn twin(&self) -> TwinUpdate {
        TwinUpdate {
            note: self.note,
            log: self.log.clone(),
            total: self.total,
            tags: self.tags.clone(),
        }
    }
}

/// A run: an input, then layers of branches, each layer joined into every
/// branch of the next, and each branch writing its own update.
#[derive(Debug, Arbitrary)]
struct Case {
    /// The run's input.
    input: Write,
    /// The layers, each a list of branches' writes.
    #[strategy(prop::collection::vec(prop::collection::vec(any::<Write>(), 1..=4), 1..=3))]
    layers: Vec<Vec<Write>>,
}

/// The final channels of a run, or the channel and message of the error
/// that failed it.
type Outcome = Result<(u8, Vec<u8>, u64, BTreeSet<u8>), (String, String)>;

/// Runs `case` on the state `S`, with `update` turning each write into an
/// update: the run's result, or the error that kept the graph from building.
async fn run<S: State + Default>(
    case: &Case,
    update: fn(&Write) -> S::Update,
) -> Result<Result<S, RunError>, BuildError> {
    let mut g = GraphBuilder::<S>::new();
    let mut previous: Vec<NodeId> = Vec::new();
    for (layer, writes) in case.layers.iter().enumerate() {
        let mut ids = Vec::new();
        for (branch, write) in writes.iter().enumerate() {
            let write = write.clone();
            ids.push(g.add_node(
                &format!("n{layer}_{branch}"),
                node::from_fn(move |_s: Arc<S>, _ctx| {
                    let update = update(&write);
                    async move { Ok(Some(update)) }
                }),
            )?);
        }
        for &id in &ids {
            match previous.as_slice() {
                [] => g.add_edge(START, id)?,
                &[source] => g.add_edge(source, id)?,
                sources => g.add_edge(sources, id)?,
            }
        }
        previous = ids;
    }
    for id in previous {
        g.add_edge(id, END)?;
    }
    let graph = g.compile()?;
    Ok(graph
        .invoke(update(&case.input), RunConfig::default())
        .await)
}

/// A run's outcome, with the error reduced to what both states share.
fn outcome<S>(
    result: Result<S, RunError>,
    channels: impl FnOnce(S) -> (u8, Vec<u8>, u64, BTreeSet<u8>),
) -> Outcome {
    result.map(channels).map_err(|error| match error {
        RunError::Reduce(error) => (
            error.channel().to_owned(),
            error.source().map(ToString::to_string).unwrap_or_default(),
        ),
        other => (String::new(), other.to_string()),
    })
}

/// A derived state and its hand-written twin end every run alike: the same
/// channels, or the same error, from the same channel, for the same reason.
#[proptest(async = "tokio")]
async fn a_derived_state_applies_updates_as_its_hand_written_twin(case: Case) {
    let derived = outcome(run::<Derived>(&case, Write::derived).await.unwrap(), |s| {
        (s.note, s.log, s.total, s.tags)
    });
    let twin = outcome(run::<Twin>(&case, Write::twin).await.unwrap(), |s| {
        (s.note, s.log, s.total, s.tags)
    });
    prop_assert_eq!(derived, twin);
}

// --- The generated items -----------------------------------------------------

/// A write that writes nothing: [`DerivedUpdate::default`]'s slots.
fn nothing() -> Write {
    Write {
        note: None,
        log: Vec::new(),
        total: None,
        tags: Vec::new(),
    }
}

/// What a run leaves after applying only `input` to a default state: its
/// channels, or the error its first failing tag operation gives.
fn after(input: &Write) -> Outcome {
    let mut tags = BTreeSet::new();
    for &op in &input.tags {
        apply_op(&mut tags, op).map_err(|error| ("tags".to_owned(), error.to_string()))?;
    }
    Ok((
        input.note.unwrap_or_default(),
        input.log.clone(),
        input.total.unwrap_or_default(),
        tags,
    ))
}

/// Updates that write nothing change nothing, however many there are and
/// however they are arranged: a run whose branches all write nothing ends
/// as its input alone leaves the state, or fails as the input does.
#[proptest(async = "tokio")]
async fn updates_that_write_nothing_change_nothing(
    input: Write,
    #[strategy(prop::collection::vec(1_usize..=4, 1..=3))] layers: Vec<usize>,
) {
    let expected = after(&input);
    let case = Case {
        input,
        layers: layers.iter().map(|&n| vec![nothing(); n]).collect(),
    };
    let result = run::<Derived>(&case, Write::derived).await.unwrap();
    prop_assert_eq!(
        outcome(result, |s| (s.note, s.log, s.total, s.tags)),
        expected
    );
}

/// One setter call on a [`DerivedUpdate`].
#[derive(Debug, Clone, Arbitrary)]
enum Call {
    /// `note(value)`.
    Note(u8),
    /// `log(items)`, with a `Vec`.
    LogMany(#[strategy(prop::collection::vec(any::<u8>(), 0..3))] Vec<u8>),
    /// `log(item)`, with an `Option`.
    LogOne(Option<u8>),
    /// `total(value)`.
    Total(u64),
    /// `tags(op)`.
    Tag(Op),
}

/// Every setter writes its slot as its reducer says, whatever the calls and
/// their order: `replace` and `combine` slots hold the last value set,
/// `append` slots every item in call order, whether given as a `Vec` or an
/// `Option`, and `fold` slots every operation in call order.
#[proptest]
fn setters_fill_the_slots(calls: Vec<Call>) {
    let update = calls
        .iter()
        .cloned()
        .fold(DerivedUpdate::default(), |update, call| match call {
            Call::Note(value) => update.note(value),
            Call::LogMany(items) => update.log(items),
            Call::LogOne(item) => update.log(item),
            Call::Total(value) => update.total(value),
            Call::Tag(op) => update.tags(op),
        });
    let mut expected = TwinUpdate::default();
    for call in calls {
        match call {
            Call::Note(value) => expected.note = Some(value),
            Call::LogMany(items) => expected.log.extend(items),
            Call::LogOne(item) => expected.log.extend(item),
            Call::Total(value) => expected.total = Some(value),
            Call::Tag(op) => expected.tags.push(op),
        }
    }
    prop_assert_eq!(update.note, expected.note);
    prop_assert_eq!(update.log, expected.log);
    prop_assert_eq!(update.total, expected.total);
    prop_assert_eq!(update.tags, expected.tags);
}

/// A node returns its update directly, through the generated conversion
/// into `NodeOutput`, and the update applies as a run's input too.
#[tokio::test]
async fn a_node_returns_its_update_directly() {
    let mut g = GraphBuilder::<Derived>::new();
    let write = g
        .add_node(
            "write",
            node::from_fn(async |_s: Arc<Derived>, _ctx| {
                Ok(DerivedUpdate::default().log([2]).total(5).tags(Op::Add(1)))
            }),
        )
        .unwrap();
    g.add_edge(START, write).unwrap();
    g.add_edge(write, END).unwrap();
    let out = g
        .compile()
        .unwrap()
        .invoke(
            DerivedUpdate::default().note(9).log([1]).total(1),
            RunConfig::default(),
        )
        .await
        .unwrap();
    assert_eq!(
        out,
        Derived {
            note: 9,
            log: vec![1, 2],
            total: 6,
            tags: BTreeSet::from([1]),
        }
    );
}

/// A state whose field names need care: a raw identifier, and names in an
/// order that is not alphabetical.
#[derive(Clone, Default, State)]
struct Named {
    /// A raw identifier, whose channel is `type`.
    r#type: u8,
    /// A channel listed before `alpha`.
    zeta: u8,
    /// A channel listed after `zeta`.
    alpha: u8,
}

/// The channels are the fields, in declaration order, named without `r#`.
#[test]
fn channels_are_the_fields_in_declaration_order() {
    let names: Vec<String> = Named::default()
        .channels()
        .unwrap()
        .iter()
        .map(|spec| spec.name().to_owned())
        .collect();
    assert_eq!(names, ["type", "zeta", "alpha"]);
    let update = NamedUpdate::default().r#type(1).zeta(2).alpha(3);
    assert_eq!(
        (update.r#type, update.zeta, update.alpha),
        (Some(1), Some(2), Some(3))
    );
}

/// A state with a field named against the naming rules.
#[derive(Clone, Default, State)]
struct Reserved {
    /// A name with the reserved prefix `__`.
    __hidden: u8,
}

/// A field whose name breaks the naming rules fails `compile()`, as the same
/// channel in a hand-written state does.
#[test]
fn a_field_named_against_the_rules_fails_compile() {
    let mut g = GraphBuilder::<Reserved>::new();
    let id = g
        .add_node(
            "noop",
            node::from_fn(async |_s: Arc<Reserved>, _ctx| Ok(())),
        )
        .unwrap();
    g.add_edge(START, id).unwrap();
    g.add_edge(id, END).unwrap();
    assert!(matches!(
        g.compile(),
        Err(BuildError::InvalidChannelName(
            NameError::ReservedPrefix { .. }
        ))
    ));
    assert_eq!(ReservedUpdate::default().__hidden(1).__hidden, Some(1));
}

/// A state whose update type is renamed.
#[derive(Clone, Default, State)]
#[state(update = Edit)]
struct Page {
    /// The page's title.
    title: String,
}

/// `#[state(update = …)]` names the update type, which a node returns and a
/// run takes as its input.
#[tokio::test]
async fn the_update_type_can_be_renamed() {
    let mut g = GraphBuilder::<Page>::new();
    let id = g
        .add_node(
            "edit",
            node::from_fn(async |s: Arc<Page>, _ctx| {
                Ok(Edit::default().title(format!("{} page", s.title)))
            }),
        )
        .unwrap();
    g.add_edge(START, id).unwrap();
    g.add_edge(id, END).unwrap();
    let input: Edit = Edit::default().title("Home".to_owned());
    let out = g
        .compile()
        .unwrap()
        .invoke(input, RunConfig::default())
        .await
        .unwrap();
    assert_eq!(out.title, "Home page");
}

/// A state with no fields.
#[derive(Clone, Default, State)]
struct Empty {}

/// A state with no fields has no channels, and runs.
#[tokio::test]
async fn a_state_with_no_fields_runs() {
    assert!(Empty::default().channels().unwrap().is_empty());
    let mut g = GraphBuilder::<Empty>::new();
    let id = g
        .add_node(
            "noop",
            node::from_fn(async |_s: Arc<Empty>, _ctx| Ok(EmptyUpdate::default())),
        )
        .unwrap();
    g.add_edge(START, id).unwrap();
    g.add_edge(id, END).unwrap();
    let graph = g.compile().unwrap();
    assert!(
        graph
            .invoke(EmptyUpdate::default(), RunConfig::default())
            .await
            .is_ok()
    );
}

// --- Generics ----------------------------------------------------------------

/// A generic state, whose `T` appears only in a `fold` channel's field, so
/// its update needs the marker to use `T`. No `Clone`, `Send`, `Sync` or
/// `'static` bounds are written: the derive adds them to its impls.
#[derive(Debug, Clone, Default, State)]
struct Wrapped<T: From<u8>, const N: usize> {
    /// Items filled by count, at most `N`.
    #[reducer(fold = fill::<T, N>, update = u8)]
    items: Vec<T>,
}

/// Adds `count` items, numbered from 0; more than `N` in all is an error.
fn fill<T: From<u8>, const N: usize>(items: &mut Vec<T>, count: u8) -> Result<(), BoxError> {
    for i in 0..count {
        if items.len() == N {
            return Err(format!("more than {N} items").into());
        }
        items.push(T::from(i));
    }
    Ok(())
}

/// Runs a [`Wrapped`] graph whose one node fills `count` items: the run's
/// result, or the error that kept the graph from building.
async fn run_wrapped(count: u8) -> Result<Result<Wrapped<u32, 3>, RunError>, BuildError> {
    let mut g = GraphBuilder::<Wrapped<u32, 3>>::new();
    let id = g.add_node(
        "fill",
        node::from_fn(move |_s: Arc<Wrapped<u32, 3>>, _ctx| async move {
            Ok(WrappedUpdate::default().items(count))
        }),
    )?;
    g.add_edge(START, id)?;
    g.add_edge(id, END)?;
    let graph = g.compile()?;
    Ok(graph
        .invoke(WrappedUpdate::default(), RunConfig::default())
        .await)
}

/// A generic state runs on either side of its bound: up to `N` items fill
/// in order, and one more makes its `fold` operator fail the run, on its
/// channel.
#[proptest(async = "tokio")]
async fn a_generic_state_fills_up_to_its_bound(#[strategy(0_u8..=6)] count: u8) {
    let result = run_wrapped(count).await.unwrap();
    if count <= 3 {
        let items: Vec<u32> = (0..u32::from(count)).collect();
        prop_assert_eq!(result.unwrap().items, items);
    } else {
        let error = result.unwrap_err();
        prop_assert!(
            matches!(&error, RunError::Reduce(e) if e.channel() == "items"),
            "{}",
            error
        );
    }
}

// --- Hygiene -----------------------------------------------------------------

/// Items that shadow the names the generated code could use unqualified.
mod hygiene {
    use statenode::State;

    /// Shadows the prelude's `Option`.
    pub struct Option;
    /// Shadows the prelude's `Result`.
    pub struct Result;
    /// Shadows the prelude's `Vec`.
    pub struct Vec;

    /// A state whose fields share the names of the generated code's locals,
    /// and whose `combine` operator is a function that shares one too.
    #[derive(Clone, Default, State)]
    pub struct Shadowed {
        /// Named like a local.
        pub paths: u8,
        /// Named like a local.
        pub path: u8,
        /// Named like a local.
        pub update: u8,
        /// Named like a local, and combined by a function of the same name.
        #[reducer(combine = updates)]
        pub updates: u8,
        /// Named like a local, and combined by a closure.
        #[reducer(combine = |a: &mut u8, b| *a = (*a).max(b))]
        pub item: u8,
        /// Named like a setter's parameter, and combined by a closure whose
        /// parameter shares that name too.
        #[reducer(combine = |value: &mut u8, add| *value += add)]
        pub value: u8,
    }

    /// Adds `value` to `total`; named like a local of the generated code.
    fn updates(total: &mut u8, value: u8) {
        *total += value;
    }
}

/// Generated code resolves nothing through the user's scope: prelude names
/// shadowed in the module, and fields and an operator named like its locals,
/// change nothing.
#[tokio::test]
async fn generated_code_is_hygienic() {
    assert_eq!(
        size_of::<(hygiene::Option, hygiene::Result, hygiene::Vec)>(),
        0,
        "the shadowing items are unit structs"
    );
    let names: Vec<String> = hygiene::Shadowed::default()
        .channels()
        .unwrap()
        .iter()
        .map(|spec| spec.name().to_owned())
        .collect();
    assert_eq!(
        names,
        ["paths", "path", "update", "updates", "item", "value"]
    );
    let mut g = GraphBuilder::<hygiene::Shadowed>::new();
    let id = g
        .add_node(
            "write",
            node::from_fn(async |_s: Arc<hygiene::Shadowed>, _ctx| {
                Ok(hygiene::ShadowedUpdate::default()
                    .updates(10)
                    .item(1)
                    .value(2))
            }),
        )
        .unwrap();
    g.add_edge(START, id).unwrap();
    g.add_edge(id, END).unwrap();
    let input = hygiene::ShadowedUpdate::default()
        .paths(1)
        .path(2)
        .update(3)
        .updates(4)
        .item(5)
        .value(6);
    let out = g
        .compile()
        .unwrap()
        .invoke(input, RunConfig::default())
        .await
        .unwrap();
    assert_eq!(
        (
            out.paths,
            out.path,
            out.update,
            out.updates,
            out.item,
            out.value
        ),
        (1, 2, 3, 14, 5, 8)
    );
}

/// Declares a derived state whose fields arrive as token trees, the way a
/// `macro_rules!` forwards them.
macro_rules! forwarded_state {
    ($($fields:tt)*) => {
        /// A state declared through [`forwarded_state`].
        #[derive(Debug, Clone, Default, State)]
        struct Forwarded {
            $($fields)*
        }
    };
}

forwarded_state!(
    /// Items, appended.
    #[reducer(append)]
    items: Vec<u8>,
    /// A count, replaced.
    count: u8,
);

/// A state whose fields a `macro_rules!` forwards as token trees compiles
/// and runs: the generated code's `self` keeps the derive's hygiene, not the
/// fields'.
#[tokio::test]
async fn a_state_declared_through_a_macro_runs() {
    let mut g = GraphBuilder::<Forwarded>::new();
    let id = g
        .add_node(
            "write",
            node::from_fn(async |_s: Arc<Forwarded>, _ctx| {
                Ok(ForwardedUpdate::default().items([2]).count(3))
            }),
        )
        .unwrap();
    g.add_edge(START, id).unwrap();
    g.add_edge(id, END).unwrap();
    let out = g
        .compile()
        .unwrap()
        .invoke(ForwardedUpdate::default().items([1]), RunConfig::default())
        .await
        .unwrap();
    assert_eq!((out.items, out.count), (vec![1, 2], 3));
}
