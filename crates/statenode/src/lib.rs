//! A typed graph runtime for LLM agent workflows, using a Bulk Synchronous
//! Parallel (BSP) execution model: a run proceeds in supersteps.
//!
//! A graph is a typed [`State`], a set of nodes that read a snapshot of the
//! state and return updates, and edges between them. In each superstep, the
//! nodes an edge leads to from the nodes that completed in the previous one,
//! the nodes whose joins (`add_edge([a, b], c)`) have heard from every
//! source, and the nodes a [`Branch`]'s router chose, run against the same
//! snapshot, and their updates are applied together, in [`TaskPath`] order.
//!
//! A branch makes an edge conditional: its router reads the state and its
//! own task's update, and returns route keys, each mapped to a declared
//! destination, so a run can loop until it is done, or end early.
#![cfg_attr(
    feature = "derive",
    doc = r#"
A state is a struct whose fields are its channels. `#[derive(State)]`
writes its update type and its [`State`](trait@State) implementation, which
the trait's own documentation shows written by hand:

```
use std::sync::Arc;

use statenode::{END, GraphBuilder, RunConfig, START, State, node};

/// A state with one channel, `count`.
#[derive(Clone, Default, State)]
struct Counter {
    /// The current count.
    count: i64,
}

# #[tokio::main]
# async fn main() -> Result<(), Box<dyn std::error::Error>> {
let mut g = GraphBuilder::<Counter>::new();
let increment = g.add_node(
    "increment",
    node::from_fn(async |s: Arc<Counter>, _ctx| {
        Ok(CounterUpdate::default().count(s.count + 1))
    }),
)?;
g.add_edge(START, increment)?;
g.add_edge(increment, END)?;
let graph = g.compile()?;

let out = graph
    .invoke(CounterUpdate::default().count(41), RunConfig::default())
    .await?;
assert_eq!(out.count, 42);
# Ok(())
# }
```
"#
)]
#![cfg_attr(
    not(feature = "derive"),
    doc = "
A state implements [`State`], whose documentation shows how; the `derive`
feature, on by default, adds `#[derive(State)]`, which writes the
implementation for a struct.
"
)]
#![cfg_attr(
    feature = "dynamic",
    doc = "
A state whose channels are only known at run time, such as one read from a
specification, is a [`DynState`]: its channels hold JSON values, each of
one kind, and combine their writes with reducers chosen from a fixed set.
See [`dynamic`].
"
)]
#![cfg_attr(
    not(feature = "dynamic"),
    doc = "
The `dynamic` feature, on by default, adds `DynState`, a state whose
channels are only known at run time and hold JSON values.
"
)]
//!
//! A capturing `async` closure does not implement `Fn`, so it cannot be a
//! node; clone the captures into an `async move` block instead:
//!
//! ```compile_fail
//! # use std::sync::Arc;
//! # use statenode::{ChannelSpec, GraphBuilder, ReduceError, State, TaskPath, node};
//! # #[derive(Clone, Default)]
//! # struct Empty;
//! # impl State for Empty {
//! #     type Update = ();
//! #     fn channels(&self) -> Result<Vec<ChannelSpec>, statenode::NameError> { Ok(Vec::new()) }
//! #     fn apply_step(&mut self, _: Vec<(TaskPath, ())>) -> Result<(), ReduceError> { Ok(()) }
//! # }
//! let mut g = GraphBuilder::<Empty>::new();
//! let greeting = String::from("hello");
//! g.add_node("greet", node::from_fn(async move |_s: Arc<Empty>, _ctx| {
//!     println!("{greeting}");
//!     Ok(())
//! }));
//! ```

mod branch;
mod builder;
mod config;
#[cfg(feature = "dynamic")]
pub mod dynamic;
mod engine;
mod name;
pub mod node;
pub mod reducer;
mod state;
mod task;
#[cfg(test)]
mod testing;

pub use branch::{Branch, Edge, IntoRoutes, Route, RouteKey, Routes, Routing};
pub use builder::{
    BuildError, END, End, GraphBuilder, NodeId, START, Source, Sources, Start, Target,
};
pub use config::{DEFAULT_RECURSION_LIMIT, RunConfig};
#[cfg(feature = "dynamic")]
pub use dynamic::{DynState, DynUpdate};
pub use engine::{CompiledGraph, RunError};
pub use name::{MAX_NAME_LEN, NameError, NodeName};
#[doc(inline)]
pub use node::{BoxError, NodeContext, NodeError, NodeInput, NodeOutput};
/// The `serde_json` crate, whose `Value` and `Map` are part of the
/// [`dynamic`] API, so callers use the same version.
#[cfg(feature = "dynamic")]
pub use serde_json;
pub use state::{ChannelSpec, ReduceError, State};
/// Derives [`Route`](trait@Route) for an enum whose variants have no
/// fields, so a [`Branch`]'s router can return its variants as route keys.
///
/// Each variant is one key: its name in snake case, without any `r#`, or the
/// string `#[route(key = "..")]` on the variant gives. In snake case, an `_`
/// goes before an uppercase character that follows a lowercase letter or a
/// digit, or that follows an uppercase one and precedes a lowercase one, and
/// everything is lowercased: `Tools` is `tools`, `HTTPRequest` is
/// `http_request`, and `V2Beta` is `v2_beta`. `KEYS` lists every key in
/// declaration order, so a branch over the enum must map them all.
///
/// Discriminants are allowed and ignored, and const parameters are kept.
///
/// # Example
///
/// ```
/// use statenode::{Branch, BuildError, END, GraphBuilder, Route, Routing, START, node};
/// # use statenode::{ChannelSpec, ReduceError, State, TaskPath};
/// # #[derive(Clone, Default)]
/// # struct Agent { tool_calls: u32 }
/// # impl State for Agent {
/// #     type Update = ();
/// #     fn channels(&self) -> Result<Vec<ChannelSpec>, statenode::NameError> { Ok(Vec::new()) }
/// #     fn apply_step(&mut self, _: Vec<(TaskPath, ())>) -> Result<(), ReduceError> { Ok(()) }
/// # }
///
/// #[derive(Route)]
/// enum Next {
///     CallTools,
///     #[route(key = "finish")]
///     Done,
/// }
///
/// assert_eq!(Next::KEYS, ["call_tools", "finish"]);
///
/// let mut g = GraphBuilder::<Agent>::new();
/// let agent = g.add_node("agent", node::from_fn(|_s, _ctx| async move { Ok(()) }))?;
/// let tools = g.add_node("tools", node::from_fn(|_s, _ctx| async move { Ok(()) }))?;
/// g.add_edge(START, agent)?;
/// g.add_edge(tools, agent)?;
/// let route = |r: &Routing<Agent>| {
///     if r.state().tool_calls > 0 { Next::CallTools } else { Next::Done }
/// };
/// // Every key must be mapped.
/// assert_eq!(
///     g.add_edge(agent, Branch::new(route).to(Next::Done, END)),
///     Err(BuildError::MissingRoute { key: "call_tools".to_owned() })
/// );
/// g.add_edge(agent, Branch::new(route).to(Next::CallTools, tools).to(Next::Done, END))?;
/// let graph = g.compile()?;
/// # Ok::<(), BuildError>(())
/// ```
///
/// # Compile errors
///
/// Every problem is reported at once, each at the input it is about. The
/// derive takes only an enum:
///
/// ```compile_fail
/// #[derive(statenode::Route)]
/// struct Next;
/// ```
///
/// whose variants have no fields:
///
/// ```compile_fail
/// #[derive(statenode::Route)]
/// enum Next {
///     Tool(String),
/// }
/// ```
///
/// `#[route]` goes on a variant, and names one key, as a string:
///
/// ```compile_fail
/// #[derive(statenode::Route)]
/// #[route(key = "next")]
/// enum Next {
///     Done,
/// }
/// ```
///
/// ```compile_fail
/// #[derive(statenode::Route)]
/// enum Next {
///     #[route(name = "done")]
///     Done,
/// }
/// ```
///
/// ```compile_fail
/// #[derive(statenode::Route)]
/// enum Next {
///     #[route(key = done)]
///     Done,
/// }
/// ```
///
/// ```compile_fail
/// #[derive(statenode::Route)]
/// enum Next {
///     #[route(key = "done", key = "finish")]
///     Done,
/// }
/// ```
///
/// ```compile_fail
/// #[derive(statenode::Route)]
/// enum Next {
///     #[route()]
///     Done,
/// }
/// ```
///
/// Two variants cannot share a key, whether written or derived from their
/// names:
///
/// ```compile_fail
/// #[derive(statenode::Route)]
/// enum Next {
///     HttpRequest,
///     HTTPRequest,
/// }
/// ```
#[cfg(feature = "derive")]
pub use statenode_macros::Route;
/// Derives [`State`](trait@State) for a struct with named fields, with its
/// update type and the conversion of an update into a [`NodeOutput`].
///
/// Each field is one channel, named after the field without any `r#`, in
/// declaration order. A field's `#[reducer]` attribute says how the writes to
/// its channel apply, through a helper from [`reducer`]:
///
/// | Attribute | Applied with | Slot in the update |
/// |---|---|---|
/// | none, or `#[reducer(replace)]` | [`reducer::replace`] | `Option<T>` |
/// | `#[reducer(append)]` | [`reducer::append`] | the field's type |
/// | `#[reducer(combine = op)]` | [`reducer::combine`] | `Option<T>` |
/// | `#[reducer(fold = op, update = U)]` | [`reducer::fold`] | `Vec<U>` |
///
/// `op` is any expression the helper takes as its operator, such as a
/// function's path or a closure. It is passed to the helper as written, so a
/// closure's parameter types are inferred.
///
/// # Generated items
///
/// For a state `S`, the derive generates:
///
/// - **`SUpdate`**, or the name `#[state(update = Name)]` on the struct gives
///   it. It has the state's visibility and generics, and one slot per field,
///   with the field's visibility and doc comments; an empty slot (`None`, or
///   an empty list) leaves its channel unwritten. It implements `Default`, an
///   update that writes nothing, and has one chainable setter per slot, named
///   after the field: a `replace` or `combine` setter sets the value, an
///   `append` setter adds any iterable of items, and a `fold` setter adds one
///   write. It derives nothing else; implement `Debug` or `Clone` for it by
///   hand if needed.
/// - **`impl State for S`**. `channels()` lists the fields; `apply_step`
///   moves every write out of the updates, never cloning one, and applies
///   each channel's writes in declaration order. A field whose name breaks
///   the [naming rules](crate::NodeName#naming-rules), such as one starting
///   with `__`, fails [`GraphBuilder::compile`] with
///   [`BuildError::InvalidChannelName`], as it would in a hand-written state.
/// - **`impl From<SUpdate> for NodeOutput<S>`**, so a node returns its update
///   directly: `Ok(update)`.
///
/// # Generics
///
/// Type and const parameters are supported; lifetime parameters are not,
/// because a state is `'static`. The generated `State` impl requires
/// `S: Clone + Send + Sync + 'static` and `SUpdate: Send + 'static` itself,
/// so the struct needs no bounds for them, only those its operators use.
///
/// The update of a generic state also holds a hidden `__state` marker, since
/// a parameter may appear only in a `fold` field, whose slot does not use it.
/// Build such an update with `Default::default()` and the setters, or with
/// `..Default::default()`. A generic state cannot have a field of its own
/// named `__state`.
///
/// # Example
///
/// Two branches write the same channels in one step, and each channel's
/// reducer merges their writes in task-path order:
///
/// ```
/// use std::collections::BTreeSet;
/// use std::sync::Arc;
///
/// use statenode::{BoxError, END, GraphBuilder, RunConfig, START, State, node};
///
/// /// A research state that parallel branches write.
/// #[derive(Clone, Default, State)]
/// struct Research {
///     /// The question, written once.
///     question: String,
///     /// What the branches found, in task-path order.
///     #[reducer(append)]
///     findings: Vec<String>,
///     /// What the branches cost, summed.
///     #[reducer(combine = |total, cost| *total += cost)]
///     cost: u64,
///     /// The tags, each added once.
///     #[reducer(fold = add_tag, update = String)]
///     tags: BTreeSet<String>,
/// }
///
/// /// Adds a tag; adding one twice is an error.
/// fn add_tag(tags: &mut BTreeSet<String>, tag: String) -> Result<(), BoxError> {
///     if tags.insert(tag.clone()) {
///         Ok(())
///     } else {
///         Err(format!("`{tag}` is already a tag").into())
///     }
/// }
///
/// # #[tokio::main]
/// # async fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let mut g = GraphBuilder::<Research>::new();
/// let web = g.add_node(
///     "web",
///     node::from_fn(async |_s: Arc<Research>, _ctx| {
///         Ok(ResearchUpdate::default()
///             .findings(["a blog post".to_owned()])
///             .cost(3)
///             .tags("web".to_owned()))
///     }),
/// )?;
/// let papers = g.add_node(
///     "papers",
///     node::from_fn(async |_s: Arc<Research>, _ctx| {
///         Ok(ResearchUpdate::default()
///             .findings(["a paper".to_owned(), "another".to_owned()])
///             .cost(5)
///             .tags("papers".to_owned()))
///     }),
/// )?;
/// g.add_edge(START, web)?;
/// g.add_edge(START, papers)?;
/// g.add_edge(web, END)?;
/// g.add_edge(papers, END)?;
/// let graph = g.compile()?;
///
/// let input = ResearchUpdate::default().question("What is new?".to_owned());
/// let out = graph.invoke(input, RunConfig::default()).await?;
/// assert_eq!(out.question, "What is new?");
/// // `papers` sorts before `web`, so its findings come first.
/// assert_eq!(out.findings, ["a paper", "another", "a blog post"]);
/// assert_eq!(out.cost, 8);
/// assert_eq!(
///     out.tags,
///     BTreeSet::from(["papers".to_owned(), "web".to_owned()])
/// );
/// # Ok(())
/// # }
/// ```
///
/// # Compile errors
///
/// Every problem is reported at once, each at the input it is about. The
/// derive takes only a struct with named fields:
///
/// ```compile_fail
/// #[derive(Clone, statenode::State)]
/// struct Pair(u8, u8);
/// ```
///
/// with no lifetime parameters:
///
/// ```compile_fail
/// #[derive(Clone, statenode::State)]
/// struct Borrowed<'a> {
///     name: &'a str,
/// }
/// ```
///
/// A field takes one `#[reducer]`, naming one known reducer:
///
/// ```compile_fail
/// #[derive(Clone, Default, statenode::State)]
/// struct S {
///     #[reducer(sum)]
///     total: u64,
/// }
/// ```
///
/// ```compile_fail
/// #[derive(Clone, Default, statenode::State)]
/// struct S {
///     #[reducer(append)]
///     #[reducer(replace)]
///     items: Vec<u8>,
/// }
/// ```
///
/// ```compile_fail
/// #[derive(Clone, Default, statenode::State)]
/// struct S {
///     #[reducer()]
///     total: u64,
/// }
/// ```
///
/// `combine` and `fold` take an operator, and `update` goes with `fold`
/// alone, which needs it:
///
/// ```compile_fail
/// #[derive(Clone, Default, statenode::State)]
/// struct S {
///     #[reducer(combine)]
///     total: u64,
/// }
/// ```
///
/// ```compile_fail
/// # fn add(tags: &mut Vec<u8>, tag: u8) -> Result<(), statenode::BoxError> { Ok(()) }
/// #[derive(Clone, Default, statenode::State)]
/// struct S {
///     #[reducer(fold = add)]
///     tags: Vec<u8>,
/// }
/// ```
///
/// ```compile_fail
/// #[derive(Clone, Default, statenode::State)]
/// struct S {
///     #[reducer(append, update = u8)]
///     items: Vec<u8>,
/// }
/// ```
///
/// `#[state]` takes only `update`, and goes on the struct, as `#[reducer]`
/// goes on a field:
///
/// ```compile_fail
/// #[derive(Clone, Default, statenode::State)]
/// #[state(name = Edit)]
/// struct S {
///     total: u64,
/// }
/// ```
///
/// ```compile_fail
/// #[derive(Clone, Default, statenode::State)]
/// #[reducer(append)]
/// struct S {
///     items: Vec<u8>,
/// }
/// ```
///
/// A field cannot be named `default`, since its setter would shadow
/// `Default::default` on the update:
///
/// ```compile_fail
/// #[derive(Clone, Default, statenode::State)]
/// struct S {
///     default: u8,
/// }
/// ```
#[cfg(feature = "derive")]
pub use statenode_macros::State;
pub use task::{TaskKind, TaskPath};
