//! Branches: conditional edges whose router chooses, at run time, which of
//! their declared destinations run next.
//!
//! A [`Branch`] pairs a router, a function of a [`Routing`] view, with a path
//! map from route keys to destinations. It is added with
//! [`GraphBuilder::add_edge`](crate::GraphBuilder::add_edge), like any other
//! edge, and its keys and destinations are checked there.
//!
//! The generic pieces are thin: a router is boxed as soon as the branch is
//! built, and the path map, which every check reads, is not generic.

use std::borrow::Cow;
use std::marker::PhantomData;

use crate::builder::{End, NodeId, Target};
use crate::node::BoxError;
use crate::state::State;
use crate::task::TaskPath;

/// What a router sees: the step's state, its own task's update, and the
/// run's limit, context and task.
///
/// A router of a node's branch runs once its node has returned, and sees
/// the state the node saw, before any update of the step is applied, plus
/// the node's own update. It never sees a sibling task's update, so its
/// routes do not depend on the order in which the step's tasks finish.
///
/// A router of a [`START`](crate::START) branch runs when the run's input
/// arrives, and sees the initial state, plus the input as its update.
#[non_exhaustive]
pub struct Routing<'a, S: State, C = ()> {
    /// The step's snapshot.
    state: &'a S,
    /// The task's own update, if it returned one.
    update: Option<&'a S::Update>,
    /// How many supersteps may still run after this one.
    remaining_steps: u64,
    /// The run's context.
    context: &'a C,
    /// The task the router runs for.
    task_path: &'a TaskPath,
}

impl<'a, S: State, C> Routing<'a, S, C> {
    /// A view over `state`, `update`, `remaining_steps`, `context` and
    /// `task_path`.
    pub(crate) const fn new(
        state: &'a S,
        update: Option<&'a S::Update>,
        remaining_steps: u64,
        context: &'a C,
        task_path: &'a TaskPath,
    ) -> Self {
        Self {
            state,
            update,
            remaining_steps,
            context,
            task_path,
        }
    }

    /// The state of the step: what the node saw, before any update of the
    /// step is applied. For a [`START`](crate::START) branch, the initial
    /// state, before the input is applied.
    #[must_use]
    pub const fn state(&self) -> &S {
        self.state
    }

    /// The task's own update, or `None` if its node returned none. For a
    /// [`START`](crate::START) branch, the run's input.
    #[must_use]
    pub const fn update(&self) -> Option<&S::Update> {
        self.update
    }

    /// How many supersteps may still run after this one before the run hits
    /// its recursion limit, as [`NodeContext::remaining_steps`] counts them.
    /// It is 0 in the last superstep the limit allows, so a router can end a
    /// loop by routing to [`END`](crate::END) instead of failing with
    /// [`RunError::RecursionLimit`](crate::RunError::RecursionLimit). For a
    /// [`START`](crate::START) branch, it is the full limit, since the input
    /// does not count against it.
    ///
    /// [`NodeContext::remaining_steps`]: crate::NodeContext::remaining_steps
    #[must_use]
    pub const fn remaining_steps(&self) -> u64 {
        self.remaining_steps
    }

    /// The run's context, as given to
    /// [`RunConfig::new`](crate::RunConfig::new).
    #[must_use]
    pub const fn context(&self) -> &C {
        self.context
    }

    /// The task the router runs for: its node's task, or, for a
    /// [`START`](crate::START) branch, the input's.
    #[must_use]
    pub const fn task_path(&self) -> &TaskPath {
        self.task_path
    }
}

/// The keys a router chose, in the order it returned them.
///
/// Built by [`IntoRoutes`] from whatever a router returns. Order and
/// duplicates are kept; a destination several keys lead to still runs once.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Routes {
    /// The keys, in order.
    keys: Vec<Cow<'static, str>>,
}

impl Routes {
    /// No keys: the router sends the run nowhere.
    pub(crate) const fn empty() -> Self {
        Self { keys: Vec::new() }
    }

    /// The one key `key`.
    pub(crate) fn one(key: Cow<'static, str>) -> Self {
        Self { keys: vec![key] }
    }

    /// Every key of `parts`, in order.
    pub(crate) fn concat(parts: Vec<Self>) -> Self {
        Self {
            keys: parts.into_iter().flat_map(|part| part.keys).collect(),
        }
    }

    /// The keys, in order.
    pub(crate) fn iter(&self) -> impl Iterator<Item = &str> {
        self.keys.iter().map(AsRef::as_ref)
    }
}

/// A type whose values are route keys, as [`Branch::to`] takes them.
///
/// Implemented for strings, as [`Cow<'static, str>`], and for every
/// [`Route`](trait@Route). A branch's key type is its router's [`IntoRoutes::Key`].
pub trait RouteKey {
    /// Every key of the type, for a branch to map in full, or `None` when
    /// the keys are open-ended, as strings are.
    const EXPECTED: Option<&'static [&'static str]>;

    /// The key as a string.
    fn into_key(self) -> Cow<'static, str>;
}

impl RouteKey for Cow<'static, str> {
    const EXPECTED: Option<&'static [&'static str]> = None;

    fn into_key(self) -> Cow<'static, str> {
        self
    }
}

impl<R: Route> RouteKey for R {
    const EXPECTED: Option<&'static [&'static str]> = Some(R::KEYS);

    fn into_key(self) -> Cow<'static, str> {
        Cow::Borrowed(self.key())
    }
}

/// What a router may return: zero or more route keys, or an error.
///
/// | Returned | Routes |
/// |---|---|
/// | `&'static str`, `String`, `Cow<'static, str>`, a [`Route`](trait@Route) | that key |
/// | `Option<T>` | `T`'s keys, or none |
/// | `Vec<T>`, `[T; N]` | every element's keys, in order |
/// | `Result<T, BoxError>` | `T`'s keys, or the router's error |
/// | [`Routes`] | its keys |
///
/// Any of these nest, so a router may return a `Vec` of `Result`s; its first
/// error, in order, fails the router. A key must be owned or `'static`: a
/// string read from the state is converted with `.to_owned()`.
pub trait IntoRoutes {
    /// The branch's key type: [`Cow<'static, str>`] for string keys, or the
    /// [`Route`](trait@Route) type the router returns.
    type Key: RouteKey;

    /// The keys, or the router's error.
    ///
    /// # Errors
    ///
    /// Returns the error the router returned, if any.
    fn into_routes(self) -> Result<Routes, BoxError>;
}

impl IntoRoutes for &'static str {
    type Key = Cow<'static, str>;

    fn into_routes(self) -> Result<Routes, BoxError> {
        Ok(Routes::one(Cow::Borrowed(self)))
    }
}

impl IntoRoutes for String {
    type Key = Cow<'static, str>;

    fn into_routes(self) -> Result<Routes, BoxError> {
        Ok(Routes::one(Cow::Owned(self)))
    }
}

impl IntoRoutes for Cow<'static, str> {
    type Key = Self;

    fn into_routes(self) -> Result<Routes, BoxError> {
        Ok(Routes::one(self))
    }
}

impl IntoRoutes for Routes {
    type Key = Cow<'static, str>;

    fn into_routes(self) -> Result<Routes, BoxError> {
        Ok(self)
    }
}

impl<R: Route> IntoRoutes for R {
    type Key = Self;

    fn into_routes(self) -> Result<Routes, BoxError> {
        Ok(Routes::one(Cow::Borrowed(self.key())))
    }
}

impl<T: IntoRoutes> IntoRoutes for Option<T> {
    type Key = T::Key;

    fn into_routes(self) -> Result<Routes, BoxError> {
        self.map_or_else(|| Ok(Routes::empty()), T::into_routes)
    }
}

impl<T: IntoRoutes> IntoRoutes for Vec<T> {
    type Key = T::Key;

    fn into_routes(self) -> Result<Routes, BoxError> {
        self.into_iter()
            .map(T::into_routes)
            .collect::<Result<Vec<_>, _>>()
            .map(Routes::concat)
    }
}

impl<T: IntoRoutes, const N: usize> IntoRoutes for [T; N] {
    type Key = T::Key;

    fn into_routes(self) -> Result<Routes, BoxError> {
        self.into_iter()
            .map(T::into_routes)
            .collect::<Result<Vec<_>, _>>()
            .map(Routes::concat)
    }
}

impl<T: IntoRoutes> IntoRoutes for Result<T, BoxError> {
    type Key = T::Key;

    fn into_routes(self) -> Result<Routes, BoxError> {
        self.and_then(T::into_routes)
    }
}

/// A closed set of route keys, usually an enum with one variant per key,
/// whose values a router returns and [`Branch::to`] maps.
///
/// With the `derive` feature, `#[derive(Route)]` implements it for a
/// fieldless enum, keying each variant by its name in snake case.
///
/// A branch whose router returns a `Route` must map every key in
/// [`KEYS`](Self::KEYS), or
/// [`add_edge`](crate::GraphBuilder::add_edge) rejects it with
/// [`BuildError::MissingRoute`](crate::BuildError::MissingRoute). A
/// handwritten `KEYS` that leaves out a key [`key`](Self::key) can return
/// defeats that check: the key then fails the run with
/// [`RunError::UnknownRoute`](crate::RunError::UnknownRoute).
///
/// Every `Route` is [`IntoRoutes`], so a `Route` type cannot implement
/// [`IntoRoutes`] itself.
pub trait Route {
    /// Every key [`key`](Self::key) can return.
    const KEYS: &'static [&'static str];

    /// The key this value routes by.
    fn key(&self) -> &'static str;
}

/// A router, boxed: a function of the view, returning its keys or an error.
pub(crate) type BoxRouter<S, C> =
    Box<dyn Fn(&Routing<'_, S, C>) -> Result<Routes, BoxError> + Send + Sync>;

/// A branch's keys and their destinations, in the order they were mapped,
/// and the keys it must map, if its key type is closed.
#[derive(Debug, Clone, Default)]
pub(crate) struct PathMap {
    /// Each key and its destination, in the order they were mapped.
    pub(crate) entries: Vec<(Cow<'static, str>, Target)>,
    /// Every key the branch must map, in order, or `None` for string keys.
    pub(crate) expected: Option<&'static [&'static str]>,
}

impl PathMap {
    /// An empty map that must come to map every key in `expected`.
    const fn new(expected: Option<&'static [&'static str]>) -> Self {
        Self {
            entries: Vec::new(),
            expected,
        }
    }

    /// Maps `key` to `to`. Every check waits for
    /// [`add_edge`](crate::GraphBuilder::add_edge).
    fn push(&mut self, key: Cow<'static, str>, to: Target) {
        self.entries.push((key, to));
    }
}

/// A conditional edge: a router that chooses, each time its source
/// completes, which of the branch's destinations run next.
///
/// Build one with [`Branch::new`], map its keys with [`to`](Self::to), and
/// add it with [`GraphBuilder::add_edge`](crate::GraphBuilder::add_edge),
/// from a node or from [`START`](crate::START). Its key type `K` is
/// [`Cow<'static, str>`] for a router that returns strings, or the
/// [`Route`](trait@Route) type it returns.
///
/// # Examples
///
/// A loop that revises a draft until it is good enough, or until the
/// recursion limit is one step away:
///
/// ```
/// use statenode::{Branch, END, GraphBuilder, RunConfig, Routing, START, node};
/// # use statenode::{ChannelSpec, NameError, ReduceError, State, TaskPath};
/// # #[derive(Clone, Default)]
/// # struct Draft { score: u32 }
/// # impl State for Draft {
/// #     type Update = u32;
/// #     fn channels(&self) -> Result<Vec<ChannelSpec>, NameError> { Ok(vec![ChannelSpec::new("score")?]) }
/// #     fn apply_step(&mut self, updates: Vec<(TaskPath, u32)>) -> Result<(), ReduceError> {
/// #         if let Some((_, score)) = updates.into_iter().last() { self.score = score; }
/// #         Ok(())
/// #     }
/// # }
///
/// # #[tokio::main(flavor = "current_thread")]
/// # async fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let mut g = GraphBuilder::<Draft>::new();
/// let revise = g.add_node(
///     "revise",
///     node::from_fn(|s: std::sync::Arc<Draft>, _ctx| async move { Ok(Some(s.score + 1)) }),
/// )?;
/// g.add_edge(START, revise)?;
/// g.add_edge(
///     revise,
///     Branch::new(|r: &Routing<Draft>| {
///         let score = r.update().copied().unwrap_or_default();
///         if score >= 3 || r.remaining_steps() == 0 { "done" } else { "again" }
///     })
///     .to("again", revise)
///     .to("done", END),
/// )?;
/// let draft = g.compile()?.invoke(0, RunConfig::default()).await?;
/// assert_eq!(draft.score, 3);
/// # Ok(())
/// # }
/// ```
pub struct Branch<S: State, C = (), K = Cow<'static, str>> {
    /// The router, boxed.
    router: BoxRouter<S, C>,
    /// The keys mapped so far, and the keys the branch must map.
    map: PathMap,
    /// The key type, which only [`to`](Self::to) uses.
    key: PhantomData<fn(K)>,
}

impl<S: State, C> Branch<S, C> {
    /// A branch whose router is `router`, with no keys mapped yet.
    ///
    /// The router runs each time the branch's source completes, sees a
    /// [`Routing`] view, and returns anything [`IntoRoutes`]: one key, none,
    /// several, or an error, which fails the run with
    /// [`RunError::Router`](crate::RunError::Router). Its return type sets
    /// the branch's key type: strings, or the [`Route`](trait@Route) type it returns.
    ///
    /// Annotate the view, as `|r: &Routing<MyState>|`, when the router
    /// reads the state or a non-unit context through it, as with
    /// [`node::from_fn`](crate::node::from_fn). A router runs synchronously
    /// on the run's task, so it should be cheap.
    ///
    /// # Examples
    ///
    /// A router that returns several typed keys, so the branch's keys are
    /// that type, and every one of its keys must be mapped:
    ///
    /// ```
    /// use statenode::{Branch, END, GraphBuilder, Route, Routing, START, node};
    /// # use statenode::{ChannelSpec, NameError, ReduceError, State, TaskPath};
    /// # #[derive(Clone, Default)]
    /// # struct Job { attempts: String }
    /// # impl State for Job {
    /// #     type Update = ();
    /// #     fn channels(&self) -> Result<Vec<ChannelSpec>, NameError> { Ok(Vec::new()) }
    /// #     fn apply_step(&mut self, _: Vec<(TaskPath, ())>) -> Result<(), ReduceError> { Ok(()) }
    /// # }
    ///
    /// #[derive(Clone, Copy)]
    /// enum Next { Retry, Report }
    ///
    /// impl Route for Next {
    ///     const KEYS: &'static [&'static str] = &["retry", "report"];
    ///     fn key(&self) -> &'static str {
    ///         match self { Self::Retry => "retry", Self::Report => "report" }
    ///     }
    /// }
    ///
    /// let mut g = GraphBuilder::<Job>::new();
    /// let run = g.add_node("run", node::from_fn(|_s, _ctx| async move { Ok(()) }))?;
    /// let report = g.add_node("report", node::from_fn(|_s, _ctx| async move { Ok(()) }))?;
    /// g.add_edge(START, run)?;
    /// g.add_edge(
    ///     run,
    ///     Branch::new(|r: &Routing<Job>| {
    ///         if r.remaining_steps() > 0 { vec![Next::Retry, Next::Report] } else { vec![Next::Report] }
    ///     })
    ///     .to(Next::Retry, run)
    ///     .to(Next::Report, report),
    /// )?;
    /// g.add_edge(report, END)?;
    /// # Ok::<(), statenode::BuildError>(())
    /// ```
    ///
    /// A router that can fail, with `?` on any error that converts into a
    /// [`BoxError`]; its error fails the run:
    ///
    /// ```
    /// use statenode::{Branch, END, GraphBuilder, Routing, START, node};
    /// # use statenode::{ChannelSpec, NameError, ReduceError, State, TaskPath};
    /// # #[derive(Clone, Default)]
    /// # struct Job { attempts: String }
    /// # impl State for Job {
    /// #     type Update = ();
    /// #     fn channels(&self) -> Result<Vec<ChannelSpec>, NameError> { Ok(Vec::new()) }
    /// #     fn apply_step(&mut self, _: Vec<(TaskPath, ())>) -> Result<(), ReduceError> { Ok(()) }
    /// # }
    ///
    /// let mut g = GraphBuilder::<Job>::new();
    /// let run = g.add_node("run", node::from_fn(|_s, _ctx| async move { Ok(()) }))?;
    /// g.add_edge(START, run)?;
    /// g.add_edge(
    ///     run,
    ///     Branch::new(|r: &Routing<Job>| {
    ///         let attempts: u32 = r.state().attempts.parse()?;
    ///         Ok(if attempts < 3 { "again" } else { "stop" })
    ///     })
    ///     .to("again", run)
    ///     .to("stop", END),
    /// )?;
    /// # Ok::<(), statenode::BuildError>(())
    /// ```
    ///
    /// A key must be owned or `'static`, so a router cannot return a string
    /// it borrows from the view; it returns `.to_owned()` instead:
    ///
    /// ```compile_fail
    /// use statenode::{Branch, Routing};
    /// # use statenode::{ChannelSpec, NameError, ReduceError, State, TaskPath};
    /// # #[derive(Clone, Default)]
    /// # struct Job { attempts: String }
    /// # impl State for Job {
    /// #     type Update = ();
    /// #     fn channels(&self) -> Result<Vec<ChannelSpec>, NameError> { Ok(Vec::new()) }
    /// #     fn apply_step(&mut self, _: Vec<(TaskPath, ())>) -> Result<(), ReduceError> { Ok(()) }
    /// # }
    ///
    /// let branch = Branch::new(|r: &Routing<Job>| r.state().attempts.as_str());
    /// ```
    ///
    /// A branch's run context is the builder's, so a router typed for
    /// another context is rejected:
    ///
    /// ```compile_fail
    /// use statenode::{Branch, END, GraphBuilder, Routing, START};
    /// # use statenode::{ChannelSpec, NameError, ReduceError, State, TaskPath};
    /// # #[derive(Clone, Default)]
    /// # struct Job { attempts: String }
    /// # impl State for Job {
    /// #     type Update = ();
    /// #     fn channels(&self) -> Result<Vec<ChannelSpec>, NameError> { Ok(Vec::new()) }
    /// #     fn apply_step(&mut self, _: Vec<(TaskPath, ())>) -> Result<(), ReduceError> { Ok(()) }
    /// # }
    /// struct Ctx;
    ///
    /// let mut g = GraphBuilder::<Job>::new();
    /// g.add_edge(START, Branch::new(|_r: &Routing<Job, Ctx>| "a").to("a", END))?;
    /// # Ok::<(), statenode::BuildError>(())
    /// ```
    #[must_use]
    pub fn new<F, R>(router: F) -> Branch<S, C, R::Key>
    where
        F: Fn(&Routing<'_, S, C>) -> R + Send + Sync + 'static,
        R: IntoRoutes,
    {
        Branch {
            router: Box::new(move |view| router(view).into_routes()),
            map: PathMap::new(<R::Key as RouteKey>::EXPECTED),
            key: PhantomData,
        }
    }
}

impl<S: State, C, K: RouteKey> Branch<S, C, K> {
    /// Maps `key` to the destination `to`: a node, or [`END`](crate::END).
    ///
    /// Nothing is checked here. [`add_edge`](crate::GraphBuilder::add_edge)
    /// rejects a branch that maps a key twice, maps no key, misses a key its
    /// [`Route`](trait@Route) type declares, or names a node of another builder.
    #[must_use]
    pub fn to(mut self, key: impl Into<K>, to: impl Into<Target>) -> Self {
        self.map.push(key.into().into_key(), to.into());
        self
    }
}

/// What an edge leads to: a fixed [`Target`], or a [`Branch`].
///
/// [`GraphBuilder::add_edge`](crate::GraphBuilder::add_edge) takes anything
/// that converts into one: a [`NodeId`], [`END`](crate::END), a [`Target`]
/// or a [`Branch`].
pub struct Edge<S: State, C = ()>(pub(crate) EdgeKind<S, C>);

/// The two kinds of [`Edge`].
pub(crate) enum EdgeKind<S: State, C> {
    /// A fixed target.
    Target(Target),
    /// A branch: its router and its path map.
    Branch(BoxRouter<S, C>, PathMap),
}

impl<S: State, C> From<Target> for Edge<S, C> {
    fn from(target: Target) -> Self {
        Self(EdgeKind::Target(target))
    }
}

impl<S: State, C> From<NodeId> for Edge<S, C> {
    fn from(node: NodeId) -> Self {
        Self(EdgeKind::Target(node.into()))
    }
}

impl<S: State, C> From<End> for Edge<S, C> {
    fn from(end: End) -> Self {
        Self(EdgeKind::Target(end.into()))
    }
}

impl<S: State, C, K> From<Branch<S, C, K>> for Edge<S, C> {
    fn from(branch: Branch<S, C, K>) -> Self {
        Self(EdgeKind::Branch(branch.router, branch.map))
    }
}

#[cfg(test)]
mod tests {
    //! Tests for route outputs, keys, path maps and the router view.

    use proptest::prelude::*;
    use proptest::sample::select;
    use test_strategy::proptest;

    use super::*;
    use crate::name::NodeName;
    use crate::testing::{Counter, noop, valid_name};
    use crate::{GraphBuilder, MAX_NAME_LEN, node};

    /// The keys of `routes`, as owned strings.
    fn keys(routes: &Routes) -> Vec<String> {
        routes.iter().map(ToOwned::to_owned).collect()
    }

    /// A branch edge's router and path map, or `None` for a fixed target.
    fn branch_parts(edge: Edge<Counter>) -> Option<(BoxRouter<Counter, ()>, PathMap)> {
        match edge.0 {
            EdgeKind::Branch(router, map) => Some((router, map)),
            EdgeKind::Target(_) => None,
        }
    }

    /// The keys `value` routes to, or its error's message.
    fn routed(value: impl IntoRoutes) -> Result<Vec<String>, String> {
        value
            .into_routes()
            .map(|routes| keys(&routes))
            .map_err(|error| error.to_string())
    }

    /// A route key, from a small alphabet so that duplicates are common.
    fn key() -> impl Strategy<Value = String> {
        "[a-c]"
    }

    /// A router's error message.
    fn message() -> impl Strategy<Value = String> {
        "[x-z]{1,4}"
    }

    /// Three nodes of one builder, then `END`: the destinations a branch is
    /// tried with, picked by index.
    fn destinations() -> Vec<Target> {
        let mut g = GraphBuilder::<Counter>::new();
        ["a", "b", "c"]
            .into_iter()
            .map(|name| Target::from(g.add_node(name, node::from_fn(noop)).expect("a valid name")))
            .chain([Target::End])
            .collect()
    }

    /// A closed key set of two keys, written by hand.
    #[derive(Debug, Clone, Copy)]
    enum Next {
        /// The key `tools`.
        Tools,
        /// The key `done`.
        Done,
    }

    impl Route for Next {
        const KEYS: &'static [&'static str] = &["tools", "done"];

        fn key(&self) -> &'static str {
            match self {
                Self::Tools => "tools",
                Self::Done => "done",
            }
        }
    }

    /// Any `Next`.
    fn next() -> impl Strategy<Value = Next> {
        select(vec![Next::Tools, Next::Done])
    }

    // --- Routing -------------------------------------------------------------

    /// The view hands back what it was built from, for the input task and
    /// for a node's task alike.
    #[proptest]
    fn the_view_hands_back_its_parts(
        count: i64,
        update: Option<i64>,
        remaining: u64,
        label: u8,
        step: u64,
        #[strategy(valid_name(MAX_NAME_LEN))] name: String,
    ) {
        let state = Counter {
            count,
            ..Counter::default()
        };
        let node = NodeName::new(&name).expect("a valid name");
        for path in [TaskPath::input(), TaskPath::pull(step, node)] {
            let view = Routing::new(&state, update.as_ref(), remaining, &label, &path);
            prop_assert_eq!(view.state().count, count);
            prop_assert_eq!(view.update(), update.as_ref());
            prop_assert_eq!(view.remaining_steps(), remaining);
            prop_assert_eq!(*view.context(), label);
            prop_assert_eq!(view.task_path(), &path);
        }
    }

    // --- Routes --------------------------------------------------------------

    /// Concatenating keeps every key, in order, duplicates included, and
    /// no keys at all is the default. A key and an empty part lead every
    /// case.
    #[proptest]
    fn concatenation_keeps_order_and_duplicates(
        #[strategy(prop::collection::vec(prop::collection::vec(key(), 0..4), 0..4))] parts: Vec<
            Vec<String>,
        >,
    ) {
        let parts: Vec<Vec<String>> = [vec!["a".to_owned()], Vec::new()]
            .into_iter()
            .chain(parts)
            .collect();
        let routes = Routes::concat(
            parts
                .iter()
                .map(|part| {
                    Routes::concat(
                        part.iter()
                            .cloned()
                            .map(|k| Routes::one(k.into()))
                            .collect(),
                    )
                })
                .collect(),
        );
        prop_assert_eq!(keys(&routes), parts.concat());
        prop_assert_eq!(Routes::empty(), Routes::default());
    }

    // --- RouteKey ------------------------------------------------------------

    /// A string key is itself and expects nothing; a `Route`'s key is its
    /// `key`, and it expects every key its type declares.
    #[proptest]
    fn keys_name_what_a_branch_must_map(text: String, #[strategy(next())] next: Next) {
        prop_assert_eq!(<Cow<'static, str> as RouteKey>::EXPECTED, None);
        prop_assert_eq!(Cow::<'static, str>::Owned(text.clone()).into_key(), text);
        prop_assert_eq!(<Next as RouteKey>::EXPECTED, Some(Next::KEYS));
        prop_assert_eq!(next.into_key(), next.key());
    }

    // --- IntoRoutes ----------------------------------------------------------

    /// Every kind of string routes to itself, a `Route` to its key, and
    /// `Routes` to its own keys, unchanged. A key leads the `Routes`.
    #[proptest]
    fn single_keys_and_routes_route_to_themselves(
        text: String,
        #[strategy(next())] next: Next,
        #[strategy(prop::collection::vec(any::<String>(), 0..5))] many: Vec<String>,
    ) {
        prop_assert_eq!(routed("a"), Ok(vec!["a".to_owned()]));
        prop_assert_eq!(routed(text.clone()), Ok(vec![text.clone()]));
        prop_assert_eq!(
            routed(Cow::<'static, str>::Owned(text.clone())),
            Ok(vec![text])
        );
        prop_assert_eq!(routed(next), Ok(vec![next.key().to_owned()]));
        let many: Vec<String> = ["a".to_owned()].into_iter().chain(many).collect();
        let routes = Routes::concat(
            many.iter()
                .cloned()
                .map(|k| Routes::one(k.into()))
                .collect(),
        );
        prop_assert_eq!(routed(routes), Ok(many));
    }

    /// A `Vec` of `Option`s of `Result`s routes to every key it holds, in
    /// order, duplicates included, or fails with its first error. A fixed
    /// `Vec` holding every kind of element is walked first.
    #[proptest]
    fn a_nested_vec_routes_in_order_or_fails_at_its_first_error(
        #[strategy(prop::collection::vec(
            prop::option::of(prop::result::maybe_ok(key(), message())),
            0..6,
        ))]
        values: Vec<Option<Result<String, String>>>,
    ) {
        let every_kind = vec![
            Some(Ok("a".to_owned())),
            None,
            Some(Err("x".to_owned())),
            Some(Err("y".to_owned())),
        ];
        for values in [every_kind, values] {
            let expected: Result<Vec<String>, String> = values.iter().flatten().cloned().collect();
            let router: Vec<Option<Result<String, BoxError>>> = values
                .into_iter()
                .map(|value| value.map(|result| result.map_err(BoxError::from)))
                .collect();
            prop_assert_eq!(routed(router), expected);
        }
    }

    /// An array of `Result`s of `Option`s routes to every key it holds, in
    /// order, or fails with its first error. A fixed array holding every
    /// kind of element is walked first.
    #[proptest]
    fn a_nested_array_routes_in_order_or_fails_at_its_first_error(
        #[strategy(prop::array::uniform3(prop::result::maybe_ok(
            prop::option::of(key()),
            message(),
        )))]
        values: [Result<Option<String>, String>; 3],
    ) {
        let every_kind = [Ok(Some("a".to_owned())), Ok(None), Err("x".to_owned())];
        for values in [every_kind, values] {
            let expected: Result<Vec<String>, String> = values
                .iter()
                .cloned()
                .filter_map(Result::transpose)
                .collect();
            let router = values.map(|value| {
                value
                    .map(|held| held.map(Cow::Owned))
                    .map_err(BoxError::from)
            });
            prop_assert_eq!(routed(router), expected);
        }
    }

    // --- Branch --------------------------------------------------------------

    /// A branch records every key and destination exactly as mapped, in
    /// order and duplicates included, since nothing is checked until
    /// `add_edge`; string keys expect nothing, and `Route` keys expect every
    /// key their type declares. A repeated string key and a `Next` key lead
    /// every case.
    #[proptest]
    fn a_branch_records_every_mapping_as_given(
        /// String keys, each with the index of its destination.
        #[strategy(prop::collection::vec((key(), 0..4_usize), 0..6))]
        strings: Vec<(String, usize)>,
        /// `Next` keys, each with the index of its destination.
        #[strategy(prop::collection::vec((next(), 0..4_usize), 0..6))]
        typed: Vec<(Next, usize)>,
    ) {
        let to = destinations();
        let strings: Vec<(String, usize)> = [("a".to_owned(), 0), ("a".to_owned(), 3)]
            .into_iter()
            .chain(strings)
            .collect();
        let branch = strings
            .iter()
            .fold(Branch::<Counter>::new(|_view| "a"), |branch, (key, at)| {
                branch.to(key.clone(), to[*at])
            });
        let expected: Vec<(Cow<'static, str>, Target)> = strings
            .into_iter()
            .map(|(key, at)| (Cow::Owned(key), to[at]))
            .collect();
        prop_assert_eq!(&branch.map.entries, &expected);
        prop_assert_eq!(branch.map.expected, None);

        let typed: Vec<(Next, usize)> = [(Next::Tools, 1)].into_iter().chain(typed).collect();
        let branch = typed.iter().fold(
            Branch::new(|_view: &Routing<Counter>| Next::Done),
            |branch, (key, at)| branch.to(*key, to[*at]),
        );
        let expected: Vec<(Cow<'static, str>, Target)> = typed
            .into_iter()
            .map(|(key, at)| (Cow::Borrowed(key.key()), to[at]))
            .collect();
        prop_assert_eq!(&branch.map.entries, &expected);
        prop_assert_eq!(branch.map.expected, Some(Next::KEYS));
    }

    /// A branch's edge holds a router that sees the view it is given and
    /// returns what the router returns, keys or error. A fixed key and a
    /// fixed error are walked first.
    #[proptest]
    fn a_branch_routes_as_its_router_does(
        count: i64,
        /// What the router returns: a key it extends with the state's count,
        /// or an error.
        #[strategy(prop::result::maybe_ok(key(), message()))]
        outcome: Result<String, String>,
    ) {
        let state = Counter {
            count,
            ..Counter::default()
        };
        let path = TaskPath::input();
        let view = Routing::new(&state, None, 0, &(), &path);
        for outcome in [Ok("a".to_owned()), Err("x".to_owned()), outcome] {
            let returned = outcome.clone();
            let branch = Branch::<Counter>::new(move |view| {
                returned
                    .clone()
                    .map(|key| format!("{key}{}", view.state().count))
                    .map_err(BoxError::from)
            });
            let (router, _) = branch_parts(Edge::from(branch)).expect("a branch edge");
            prop_assert_eq!(
                routed(router(&view)),
                outcome.map(|key| vec![format!("{key}{count}")])
            );
        }
    }

    /// A fixed target, however it is given, converts into an edge with no
    /// branch.
    #[test]
    fn a_fixed_target_is_no_branch() {
        let node = destinations()[0];
        assert!(branch_parts(Edge::from(crate::END)).is_none());
        assert!(branch_parts(Edge::from(Target::End)).is_none());
        assert!(branch_parts(Edge::from(node)).is_none());
    }
}
