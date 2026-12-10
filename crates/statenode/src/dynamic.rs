//! Dynamic state: a [`State`] whose channels are named and typed at run time.
//!
//! A [`DynState`] holds one [`Value`] per channel. Each channel is declared
//! by a [`DynChannel`], with a [`DynReducer`] that decides how its writes
//! combine and which [`Kind`] of value it holds, and an optional initial
//! value. Nodes return a [`DynUpdate`], a list of writes by channel name, and
//! a write to an unknown channel or of the wrong kind fails the run with
//! a [`ReduceError`] whose source is a [`WriteError`].
//!
//! A typed state is checked by the compiler; a `DynState` is checked when
//! it is built and when each step is applied. Use it when the channels are
//! only known at run time, such as for a graph assembled from a
//! specification.
//!
//! ```
//! use std::sync::Arc;
//!
//! use statenode::dynamic::{DynChannel, DynReducer, Kind};
//! use statenode::serde_json::json;
//! use statenode::{Branch, DynState, DynUpdate, END, GraphBuilder, RunConfig, START, node};
//!
//! # #[tokio::main]
//! # async fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let state = DynState::new([
//!     DynChannel::new("drafts", DynReducer::Append)?,
//!     DynChannel::new("approved", DynReducer::Or)?,
//!     DynChannel::new("topic", DynReducer::LastValue(Kind::String))?.with_initial("rust")?,
//! ])?;
//!
//! let mut g = GraphBuilder::<DynState>::with_initial_state(state);
//! let write = g.add_node(
//!     "write",
//!     node::from_fn(|s: Arc<DynState>, _ctx| async move {
//!         let drafts = s
//!             .get("drafts")
//!             .and_then(|d| d.as_array())
//!             .map_or(0, Vec::len);
//!         let topic = s.get("topic").and_then(|t| t.as_str()).unwrap_or_default();
//!         Ok(DynUpdate::new()
//!             .write("drafts", json!([format!("{topic} draft {}", drafts + 1)]))
//!             .write("approved", drafts + 1 == 2))
//!     }),
//! )?;
//! g.add_edge(START, write)?;
//! g.add_edge(
//!     write,
//!     Branch::new(|r: &statenode::Routing<DynState>| {
//!         // The snapshot is the step's; the node's own writes are its update.
//!         let approved = r
//!             .update()
//!             .and_then(|u| u.get("approved"))
//!             .and_then(|a| a.as_bool());
//!         if approved == Some(true) {
//!             "done"
//!         } else {
//!             "again"
//!         }
//!     })
//!     .to("done", END)
//!     .to("again", write),
//! )?;
//! let graph = g.compile()?;
//!
//! let out = graph.invoke(DynUpdate::new(), RunConfig::default()).await?;
//! assert_eq!(
//!     out.get("drafts"),
//!     Some(&json!(["rust draft 1", "rust draft 2"]))
//! );
//! assert_eq!(out.get("approved"), Some(&json!(true)));
//! # Ok(())
//! # }
//! ```

use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use serde_json::{Map, Value};

use crate::name::NameError;
use crate::node::NodeOutput;
use crate::reducer::{self, Task};
use crate::state::{ChannelSpec, ReduceError, State};
use crate::task::TaskPath;

/// The kind of JSON value a channel holds.
///
/// Arrays and objects are not checked inside: an [`Array`](Self::Array)
/// channel holds any array.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Kind {
    /// Any value.
    Any,
    /// `null`.
    Null,
    /// `true` or `false`.
    Bool,
    /// A number written without a fraction or an exponent that fits an
    /// `i64` or a `u64`: `1` is an integer, `1.0` a [`Number`](Self::Number).
    ///
    /// With `serde_json`'s `arbitrary_precision` feature, which another crate
    /// in the build may enable, a parsed `-0` is an integer too.
    Integer,
    /// Any number, integers included.
    Number,
    /// A string.
    String,
    /// An array.
    Array,
    /// An object.
    Object,
}

impl Kind {
    /// The most specific kind of `value`: never [`Any`](Self::Any), and
    /// [`Integer`](Self::Integer) for a number held exactly as an `i64` or a
    /// `u64`, so `1.0` is a [`Number`](Self::Number).
    #[must_use]
    pub fn of(value: &Value) -> Self {
        match value {
            Value::Null => Self::Null,
            Value::Bool(_) => Self::Bool,
            Value::Number(n) if n.is_i64() || n.is_u64() => Self::Integer,
            Value::Number(_) => Self::Number,
            Value::String(_) => Self::String,
            Value::Array(_) => Self::Array,
            Value::Object(_) => Self::Object,
        }
    }

    /// Whether a channel of this kind accepts `value`: [`Any`](Self::Any)
    /// accepts every value, [`Number`](Self::Number) every number, and every
    /// other kind only values of itself.
    #[must_use]
    pub fn admits(self, value: &Value) -> bool {
        let found = Self::of(value);
        self == Self::Any || self == found || (self == Self::Number && found == Self::Integer)
    }

    /// The kind's zero: `null` for [`Any`](Self::Any) and
    /// [`Null`](Self::Null), `false`, `0`, `""`, `[]` or `{}`. A
    /// [`Number`](Self::Number)'s zero is the integer `0`, which it admits.
    #[must_use]
    pub fn zero(self) -> Value {
        match self {
            Self::Any | Self::Null => Value::Null,
            Self::Bool => Value::Bool(false),
            Self::Integer | Self::Number => Value::from(0),
            Self::String => Value::String(String::new()),
            Self::Array => Value::Array(Vec::new()),
            Self::Object => Value::Object(Map::new()),
        }
    }
}

impl fmt::Display for Kind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Any => "any",
            Self::Null => "null",
            Self::Bool => "bool",
            Self::Integer => "integer",
            Self::Number => "number",
            Self::String => "string",
            Self::Array => "array",
            Self::Object => "object",
        })
    }
}

/// How a channel combines its writes, which also fixes the [`Kind`] of
/// value it holds.
///
/// Writes are applied in task-path order, so the result does not depend on
/// which node finished first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum DynReducer {
    /// At most one write per step, which replaces the value; a second write
    /// in the same step is a [`ConflictingWrites`](reducer::ConflictingWrites)
    /// error. The channel holds values of the given kind.
    LastValue(Kind),
    /// Each write is an array whose items are appended to the channel's
    /// array.
    Append,
    /// Each write is a bool, and the channel stays `true` only while every
    /// write is `true`. It starts `true`, and once it is `false` it stays
    /// `false` for the rest of the run.
    And,
    /// Each write is a bool, and the channel becomes `true` once any write
    /// is. It starts `false`, and once it is `true` it stays `true` for the
    /// rest of the run.
    Or,
    /// Each write is an object whose entries are added to the channel's
    /// object, a later write's value replacing an earlier one's for the same
    /// key. A `null` value is stored, not a deletion.
    Merge,
}

impl DynReducer {
    /// The kind of value the channel holds: the given kind for
    /// [`LastValue`](Self::LastValue), and otherwise the one the reducer
    /// works on.
    #[must_use]
    pub const fn kind(self) -> Kind {
        match self {
            Self::LastValue(kind) => kind,
            Self::Append => Kind::Array,
            Self::And | Self::Or => Kind::Bool,
            Self::Merge => Kind::Object,
        }
    }

    /// The value a channel holds until it is written, unless it is given
    /// one: the kind's [zero](Kind::zero), except `true` for
    /// [`And`](Self::And), which `false` would leave `false` for ever.
    #[must_use]
    pub fn identity(self) -> Value {
        match self {
            Self::And => Value::Bool(true),
            other => other.kind().zero(),
        }
    }
}

/// The declaration of one channel of a [`DynState`]: its name, its
/// reducer, and the value it starts with.
#[derive(Debug, Clone, PartialEq)]
pub struct DynChannel {
    /// The channel's name.
    spec: ChannelSpec,
    /// How the channel combines its writes.
    reducer: DynReducer,
    /// The value the channel starts with.
    value: Value,
}

impl DynChannel {
    /// A channel named `name`, combining its writes with `reducer`, which
    /// starts with the reducer's [identity](DynReducer::identity).
    ///
    /// # Errors
    ///
    /// Returns [`SchemaError::InvalidName`] if `name` breaks the
    /// [naming rules](crate::NodeName#naming-rules), the same rules as for
    /// node names, so a channel's name can never clash with the engine's own.
    pub fn new(
        name: impl Into<Cow<'static, str>>,
        reducer: DynReducer,
    ) -> Result<Self, SchemaError> {
        Self::named(name.into(), reducer)
    }

    /// [`new`](Self::new), for a name already converted.
    fn named(name: Cow<'static, str>, reducer: DynReducer) -> Result<Self, SchemaError> {
        ChannelSpec::new(name)
            .map(|spec| Self {
                spec,
                reducer,
                value: reducer.identity(),
            })
            .map_err(SchemaError::InvalidName)
    }

    /// The channel, starting with `value` instead.
    ///
    /// # Errors
    ///
    /// Returns [`SchemaError::WrongKind`] if the channel's
    /// [kind](DynReducer::kind) does not [admit](Kind::admits) `value`.
    pub fn with_initial(self, value: impl Into<Value>) -> Result<Self, SchemaError> {
        self.starting_with(value.into())
    }

    /// [`with_initial`](Self::with_initial), for a value already converted.
    fn starting_with(self, value: Value) -> Result<Self, SchemaError> {
        let expected = self.reducer.kind();
        if expected.admits(&value) {
            Ok(Self { value, ..self })
        } else {
            Err(SchemaError::WrongKind {
                channel: self.spec.name().to_owned(),
                expected,
                found: Kind::of(&value),
            })
        }
    }

    /// The channel's name.
    #[must_use]
    pub fn name(&self) -> &str {
        self.spec.name()
    }

    /// How the channel combines its writes.
    #[must_use]
    pub const fn reducer(&self) -> DynReducer {
        self.reducer
    }

    /// The value the channel starts with.
    #[must_use]
    pub const fn initial(&self) -> &Value {
        &self.value
    }
}

/// An error in the declaration of a [`DynState`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum SchemaError {
    /// A channel's name breaks the [naming rules](crate::NodeName#naming-rules).
    InvalidName(NameError),
    /// Two channels have the same name.
    DuplicateChannel {
        /// The repeated name.
        name: String,
    },
    /// A channel's initial value is not of the kind the channel holds.
    WrongKind {
        /// The channel.
        channel: String,
        /// The kind the channel holds.
        expected: Kind,
        /// The kind of the value given.
        found: Kind,
    },
}

impl fmt::Display for SchemaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidName(e) => write!(f, "invalid channel name: {e}"),
            Self::DuplicateChannel { name } => {
                write!(f, "the state declares channel `{name}` more than once")
            }
            Self::WrongKind {
                channel,
                expected,
                found,
            } => write!(
                f,
                "channel `{channel}` holds {expected} values, but its initial value is {found}"
            ),
        }
    }
}

impl std::error::Error for SchemaError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidName(e) => Some(e),
            Self::DuplicateChannel { .. } | Self::WrongKind { .. } => None,
        }
    }
}

/// A write a [`DynState`] rejected: the source of the [`ReduceError`],
/// which names the channel.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum WriteError {
    /// The state has no channel of the written name.
    UnknownChannel {
        /// The task that wrote.
        task_path: TaskPath,
    },
    /// The value written is not of the kind the channel's reducer takes.
    WrongKind {
        /// The task that wrote.
        task_path: TaskPath,
        /// The kind the channel takes.
        expected: Kind,
        /// The kind of the value written.
        found: Kind,
    },
}

impl WriteError {
    /// The task that wrote.
    #[must_use]
    pub const fn task_path(&self) -> &TaskPath {
        match self {
            Self::UnknownChannel { task_path } | Self::WrongKind { task_path, .. } => task_path,
        }
    }
}

impl fmt::Display for WriteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let task = Task(self.task_path());
        let step = self.task_path().step();
        match self {
            Self::UnknownChannel { .. } => {
                write!(
                    f,
                    "{task} wrote in step {step}, but the state has no such channel"
                )
            }
            Self::WrongKind {
                expected, found, ..
            } => write!(
                f,
                "{task} wrote {found} in step {step}, but the channel takes {expected}"
            ),
        }
    }
}

impl std::error::Error for WriteError {}

/// The channels of a [`DynState`], shared by every clone of it.
#[derive(Debug, PartialEq)]
struct Schema {
    /// Each channel's name and reducer, in declaration order.
    channels: Vec<(ChannelSpec, DynReducer)>,
    /// Each channel's position, by name.
    index: HashMap<String, usize>,
}

/// A state whose channels are declared at run time, each holding a
/// [`serde_json::Value`] of one [`Kind`].
///
/// Clones share the declaration and copy only the values. Its update type is
/// [`DynUpdate`]. See the [module documentation](self) for an example.
#[derive(Debug, Clone, PartialEq)]
pub struct DynState {
    /// The channels.
    schema: Arc<Schema>,
    /// Each channel's value, in declaration order.
    values: Vec<Value>,
}

impl DynState {
    /// A state with `channels`, in order, each holding its initial value.
    /// A state with no channels is allowed.
    ///
    /// # Errors
    ///
    /// Returns [`SchemaError::DuplicateChannel`] for the first name that
    /// repeats an earlier channel's.
    pub fn new(channels: impl IntoIterator<Item = DynChannel>) -> Result<Self, SchemaError> {
        Self::from_channels(channels.into_iter().collect())
    }

    /// [`new`](Self::new), for channels already collected.
    fn from_channels(channels: Vec<DynChannel>) -> Result<Self, SchemaError> {
        let mut index = HashMap::with_capacity(channels.len());
        let mut declared = Vec::with_capacity(channels.len());
        let mut values = Vec::with_capacity(channels.len());
        for (position, channel) in channels.into_iter().enumerate() {
            let name = channel.spec.name().to_owned();
            if index.insert(name.clone(), position).is_some() {
                return Err(SchemaError::DuplicateChannel { name });
            }
            declared.push((channel.spec, channel.reducer));
            values.push(channel.value);
        }
        Ok(Self {
            schema: Arc::new(Schema {
                channels: declared,
                index,
            }),
            values,
        })
    }

    /// The value of the channel `name`, or `None` if there is no such
    /// channel.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&Value> {
        self.schema
            .index
            .get(name)
            .and_then(|&position| self.values.get(position))
    }

    /// Every channel's name and value, in declaration order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &Value)> {
        self.schema
            .channels
            .iter()
            .map(|(spec, _)| spec.name())
            .zip(&self.values)
    }

    /// The values as a JSON object, keyed by channel name. The order of its
    /// keys is not specified: it depends on `serde_json`'s features; use
    /// [`iter`](Self::iter) for declaration order.
    #[must_use]
    pub fn to_json(&self) -> Map<String, Value> {
        self.iter()
            .map(|(name, value)| (name.to_owned(), value.clone()))
            .collect()
    }
}

/// A list of writes to a [`DynState`]'s channels, by name, in the order
/// they were made.
///
/// A task may write a channel more than once: an append channel gains every
/// write's items, and a last-value channel rejects the second write.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DynUpdate {
    /// The writes, in order.
    writes: Vec<(String, Value)>,
}

impl DynUpdate {
    /// An update that writes nothing.
    #[must_use]
    pub const fn new() -> Self {
        Self { writes: Vec::new() }
    }

    /// The update, also writing `value` to the channel `channel`.
    ///
    /// The value is converted with [`Value::from`], which turns a float
    /// that is not finite into `null`: such a write to a number channel is
    /// rejected as the wrong kind.
    #[must_use]
    pub fn write(self, channel: impl Into<String>, value: impl Into<Value>) -> Self {
        self.push(channel.into(), value.into())
    }

    /// [`write`](Self::write), for a name and a value already converted.
    fn push(mut self, channel: String, value: Value) -> Self {
        self.writes.push((channel, value));
        self
    }

    /// The last value written to `channel`, if any.
    #[must_use]
    pub fn get(&self, channel: &str) -> Option<&Value> {
        self.writes
            .iter()
            .rev()
            .find(|(name, _)| name == channel)
            .map(|(_, value)| value)
    }

    /// Every write, as a channel name and a value, in order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &Value)> {
        self.writes
            .iter()
            .map(|(name, value)| (name.as_str(), value))
    }
}

impl From<DynUpdate> for NodeOutput<DynState> {
    /// The node's update, so a node can return `Ok(update)`.
    fn from(update: DynUpdate) -> Self {
        Self::update(update)
    }
}

/// A step's writes to one channel, with the task that made each, in
/// task-path order.
type Bucket<'a> = Vec<(&'a TaskPath, Value)>;

/// A reducer's operation on a channel's value for one write.
type Op = fn(&mut Value, &TaskPath, Value) -> Result<(), WriteError>;

impl State for DynState {
    type Update = DynUpdate;

    fn channels(&self) -> Result<Vec<ChannelSpec>, NameError> {
        Ok(self
            .schema
            .channels
            .iter()
            .map(|(spec, _)| spec.clone())
            .collect())
    }

    /// Applies one step's writes, in task-path order.
    ///
    /// # Errors
    ///
    /// Returns a [`ReduceError`] naming the channel, whose source is:
    ///
    /// 1. [`WriteError::UnknownChannel`] for the first write, in task-path
    ///    order, to a channel the state does not have;
    /// 2. otherwise, for the first channel in declaration order that rejects
    ///    its writes, [`WriteError::WrongKind`] for its first write of the
    ///    wrong kind, or else, for a
    ///    [`LastValue`](DynReducer::LastValue) channel written twice,
    ///    [`ConflictingWrites`](reducer::ConflictingWrites).
    fn apply_step(&mut self, mut updates: Vec<(TaskPath, DynUpdate)>) -> Result<(), ReduceError> {
        let schema = &*self.schema;
        let mut buckets: Vec<Bucket<'_>> = schema.channels.iter().map(|_| Vec::new()).collect();
        let writes = updates.iter_mut().flat_map(|(path, update)| {
            let path: &TaskPath = path;
            std::mem::take(&mut update.writes)
                .into_iter()
                .map(move |(name, value)| (path, name, value))
        });
        for (path, name, value) in writes {
            let position = schema.index.get(&name).copied().ok_or_else(|| {
                ReduceError::new(
                    name.as_str(),
                    WriteError::UnknownChannel {
                        task_path: path.clone(),
                    },
                )
            })?;
            let mut write = Some((path, value));
            buckets
                .get_mut(position)
                .into_iter()
                .for_each(|bucket| bucket.extend(write.take()));
        }
        self.values
            .iter_mut()
            .zip(&schema.channels)
            .zip(buckets)
            .try_for_each(|((value, (spec, reducer)), bucket)| {
                reduce(spec.name(), *reducer, value, bucket)
            })
    }
}

/// Applies `bucket`, one step's writes to the channel `name`, to its
/// `value` with `reducer`.
fn reduce(
    name: &str,
    reducer: DynReducer,
    value: &mut Value,
    bucket: Bucket<'_>,
) -> Result<(), ReduceError> {
    let op: Op = match reducer {
        DynReducer::LastValue(kind) => {
            let checked = bucket
                .into_iter()
                .map(|(path, write)| check(kind, path, write))
                .collect::<Result<Bucket<'_>, _>>()
                .map_err(|e| ReduceError::new(name, e))?;
            return reducer::replace(name, value, checked);
        }
        DynReducer::Append => append,
        DynReducer::And => and,
        DynReducer::Or => or,
        DynReducer::Merge => merge,
    };
    bucket
        .into_iter()
        .try_for_each(|(path, write)| op(value, path, write))
        .map_err(|e| ReduceError::new(name, e))
}

/// `write`, by `path`, if `kind` admits it.
fn check(kind: Kind, path: &TaskPath, write: Value) -> Result<(&TaskPath, Value), WriteError> {
    if kind.admits(&write) {
        Ok((path, write))
    } else {
        Err(wrong_kind(kind, path, &write))
    }
}

/// The error for `write`, by `path`, which is not of the `expected` kind.
fn wrong_kind(expected: Kind, path: &TaskPath, write: &Value) -> WriteError {
    WriteError::WrongKind {
        task_path: path.clone(),
        expected,
        found: Kind::of(write),
    }
}

/// Appends the items of `write`, an array, to `value`.
fn append(value: &mut Value, path: &TaskPath, write: Value) -> Result<(), WriteError> {
    match write {
        Value::Array(mut items) => {
            value
                .as_array_mut()
                .into_iter()
                .for_each(|held| held.append(&mut items));
            Ok(())
        }
        other => Err(wrong_kind(Kind::Array, path, &other)),
    }
}

/// `value` and `write`, a bool.
fn and(value: &mut Value, path: &TaskPath, write: Value) -> Result<(), WriteError> {
    match write {
        Value::Bool(write) => {
            *value = Value::Bool(value.as_bool().unwrap_or_default() && write);
            Ok(())
        }
        other => Err(wrong_kind(Kind::Bool, path, &other)),
    }
}

/// `value` or `write`, a bool.
fn or(value: &mut Value, path: &TaskPath, write: Value) -> Result<(), WriteError> {
    match write {
        Value::Bool(write) => {
            *value = Value::Bool(value.as_bool().unwrap_or_default() || write);
            Ok(())
        }
        other => Err(wrong_kind(Kind::Bool, path, &other)),
    }
}

/// Adds the entries of `write`, an object, to `value`, replacing those with
/// the same keys.
fn merge(value: &mut Value, path: &TaskPath, write: Value) -> Result<(), WriteError> {
    match write {
        Value::Object(mut entries) => {
            value
                .as_object_mut()
                .into_iter()
                .for_each(|held| held.append(&mut entries));
            Ok(())
        }
        other => Err(wrong_kind(Kind::Object, path, &other)),
    }
}

#[cfg(test)]
mod tests {
    //! Tests for kinds, reducers, channel declarations, the state and its
    //! updates, and how a step's writes are applied.

    use std::collections::BTreeMap;
    use std::error::Error as _;

    use proptest::prelude::*;
    use serde_json::json;
    use test_strategy::proptest;

    use super::*;
    use crate::MAX_NAME_LEN;
    use crate::name::{NodeName, validate_name};
    use crate::reducer::ConflictingWrites;
    use crate::testing::{invalid_name, valid_name};

    /// Every kind.
    const KINDS: [Kind; 8] = [
        Kind::Any,
        Kind::Null,
        Kind::Bool,
        Kind::Integer,
        Kind::Number,
        Kind::String,
        Kind::Array,
        Kind::Object,
    ];

    /// The boundary values of each kind they belong to: the integer
    /// extremes, a whole float, which is a number rather than an integer, a
    /// negative zero, and the non-finite floats, which become `null`.
    fn boundaries() -> Vec<(Kind, Value)> {
        vec![
            (Kind::Integer, json!(i64::MIN)),
            (Kind::Integer, json!(i64::MAX)),
            (Kind::Integer, json!(u64::MAX)),
            (Kind::Number, json!(1.0)),
            (Kind::Number, json!(-0.0)),
            (Kind::Null, Value::from(f64::NAN)),
            (Kind::Null, Value::from(f64::INFINITY)),
            (Kind::Null, Value::from(f64::NEG_INFINITY)),
            (Kind::String, json!("")),
            (Kind::Array, json!([[], {}])),
            (Kind::Object, json!({"": {"": []}})),
        ]
    }

    /// An integer, from the `i64` or the `u64` range.
    fn integer() -> impl Strategy<Value = Value> {
        prop_oneof![
            any::<i64>().prop_map(Value::from),
            any::<u64>().prop_map(Value::from)
        ]
    }

    /// A finite float, which `serde_json` never treats as an integer.
    fn float() -> impl Strategy<Value = Value> {
        (prop::num::f64::NORMAL | prop::num::f64::SUBNORMAL | prop::num::f64::ZERO)
            .prop_map(Value::from)
    }

    /// A value that is not an array or an object, boundary values included.
    fn leaf() -> impl Strategy<Value = Value> {
        let boundaries: Vec<Value> = boundaries().into_iter().map(|(_, v)| v).collect();
        prop_oneof![
            Just(Value::Null),
            any::<bool>().prop_map(Value::Bool),
            integer(),
            float(),
            "\\PC{0,4}".prop_map(Value::String),
            prop::sample::select(boundaries),
        ]
    }

    /// An object key: often one of a few letters, so writes share keys, and
    /// otherwise any short string.
    fn key() -> impl Strategy<Value = String> {
        prop_oneof!["[a-c]", "\\PC{0,3}"]
    }

    /// `entries` as a JSON object.
    fn to_map(entries: BTreeMap<String, Value>) -> Map<String, Value> {
        entries.into_iter().collect()
    }

    /// Any value, with arrays and objects nested up to four deep.
    fn value() -> impl Strategy<Value = Value> {
        leaf().prop_recursive(4, 32, 4, |inner| {
            prop_oneof![
                prop::collection::vec(inner.clone(), 0..4).prop_map(Value::Array),
                prop::collection::btree_map(key(), inner, 0..4)
                    .prop_map(to_map)
                    .prop_map(Value::Object),
            ]
        })
    }

    /// An array of any values.
    fn array() -> impl Strategy<Value = Vec<Value>> {
        prop::collection::vec(value(), 0..4)
    }

    /// An object of any values.
    fn object() -> impl Strategy<Value = Map<String, Value>> {
        prop::collection::btree_map(key(), value(), 0..4).prop_map(to_map)
    }

    /// A value that `kind` admits, and for every kind but `Any` and
    /// `Number` one of exactly that kind: the oracle for [`Kind::of`]. A
    /// `Number` is a finite float, never an integer.
    fn value_of(kind: Kind) -> BoxedStrategy<Value> {
        match kind {
            Kind::Any => value().boxed(),
            Kind::Null => Just(Value::Null).boxed(),
            Kind::Bool => any::<bool>().prop_map(Value::Bool).boxed(),
            Kind::Integer => integer().boxed(),
            Kind::Number => float().boxed(),
            Kind::String => "\\PC{0,8}".prop_map(Value::String).boxed(),
            Kind::Array => array().prop_map(Value::Array).boxed(),
            Kind::Object => object().prop_map(Value::Object).boxed(),
        }
    }

    /// One value of each kind but `Any`, as that kind.
    fn one_of_each() -> impl Strategy<Value = Vec<(Kind, Value)>> {
        KINDS[1..]
            .iter()
            .map(|&kind| value_of(kind).prop_map(move |value| (kind, value)))
            .collect::<Vec<_>>()
    }

    /// The task path of node `node`'s task in step `step`.
    fn pull(step: u64, node: &str) -> TaskPath {
        TaskPath::pull(step, NodeName::new(node).expect("a valid name"))
    }

    /// The write error behind `error`, if it is one.
    fn write_error(error: &ReduceError) -> Option<&WriteError> {
        error.source().and_then(|source| source.downcast_ref())
    }

    /// The conflict behind `error`, if it is one.
    fn conflict(error: &ReduceError) -> Option<&ConflictingWrites> {
        error.source().and_then(|source| source.downcast_ref())
    }

    /// Every reducer, `LastValue` with every kind.
    fn reducers() -> Vec<DynReducer> {
        KINDS
            .into_iter()
            .map(DynReducer::LastValue)
            .chain([
                DynReducer::Append,
                DynReducer::And,
                DynReducer::Or,
                DynReducer::Merge,
            ])
            .collect()
    }

    /// Any reducer, with an initial value of its kind.
    fn channel_parts() -> impl Strategy<Value = (DynReducer, Value)> {
        prop::sample::select(reducers()).prop_flat_map(|reducer| {
            value_of(reducer.kind()).prop_map(move |initial| (reducer, initial))
        })
    }

    /// Checks that `iter` gives `expected`'s names and values in order, and
    /// `get` and `to_json` the same by name, with nothing else.
    fn assert_reads(
        state: &DynState,
        expected: &[(String, DynReducer, Value)],
    ) -> Result<(), TestCaseError> {
        let held: Vec<(&str, &Value)> = state.iter().collect();
        let declared: Vec<(&str, &Value)> = expected
            .iter()
            .map(|(name, _, value)| (name.as_str(), value))
            .collect();
        prop_assert_eq!(held, declared);
        let json = state.to_json();
        prop_assert_eq!(json.len(), expected.len());
        for (name, _, value) in expected {
            prop_assert_eq!(state.get(name), Some(value));
            prop_assert_eq!(json.get(name), Some(value));
        }
        // Never a channel's name.
        prop_assert_eq!(state.get(""), None);
        Ok(())
    }

    // --- Kind ----------------------------------------------------------------

    /// The kinds a channel of `kind` admits: every kind for `Any`, integers
    /// as well for `Number`, and otherwise only itself.
    fn admitted(kind: Kind) -> Vec<Kind> {
        match kind {
            Kind::Any => KINDS.to_vec(),
            Kind::Number => vec![Kind::Number, Kind::Integer],
            other => vec![other],
        }
    }

    /// Every value is of its own kind, and is admitted by exactly the kinds
    /// that admit that kind, boundary values included.
    #[proptest]
    fn every_value_is_of_its_kind_and_admitted_as_the_table_says(
        #[strategy(one_of_each())] values: Vec<(Kind, Value)>,
    ) {
        for (kind, value) in values.into_iter().chain(boundaries()) {
            prop_assert_eq!(Kind::of(&value), kind, "{}", value);
            for channel in KINDS {
                prop_assert_eq!(
                    channel.admits(&value),
                    admitted(channel).contains(&kind),
                    "{} {}",
                    channel,
                    value
                );
            }
        }
    }

    /// Every kind admits its zero, and names itself in lowercase.
    #[test]
    fn every_kind_admits_its_zero_and_has_a_name() {
        let names: Vec<String> = KINDS.iter().map(ToString::to_string).collect();
        assert_eq!(
            names,
            [
                "any", "null", "bool", "integer", "number", "string", "array", "object"
            ]
        );
        for kind in KINDS {
            assert!(kind.admits(&kind.zero()), "{kind}");
        }
        let zeros: Vec<Value> = KINDS.iter().map(|kind| kind.zero()).collect();
        assert_eq!(
            zeros,
            [
                json!(null),
                json!(null),
                json!(false),
                json!(0),
                json!(0),
                json!(""),
                json!([]),
                json!({})
            ]
        );
    }

    // --- DynReducer ----------------------------------------------------------

    /// Each reducer holds its kind and starts at its identity: the kind's
    /// zero, except `true` for `And`.
    #[test]
    fn each_reducer_has_its_kind_and_identity() {
        for kind in KINDS {
            assert_eq!(DynReducer::LastValue(kind).kind(), kind);
            assert_eq!(DynReducer::LastValue(kind).identity(), kind.zero());
        }
        for (reducer, kind, identity) in [
            (DynReducer::Append, Kind::Array, json!([])),
            (DynReducer::And, Kind::Bool, json!(true)),
            (DynReducer::Or, Kind::Bool, json!(false)),
            (DynReducer::Merge, Kind::Object, json!({})),
        ] {
            assert_eq!(reducer.kind(), kind);
            assert_eq!(reducer.identity(), identity);
        }
    }

    // --- DynChannel ----------------------------------------------------------

    /// A channel with any valid name keeps its name and reducer and starts
    /// at the reducer's identity.
    #[proptest]
    fn a_valid_name_makes_a_channel(#[strategy(valid_name(MAX_NAME_LEN))] name: String) {
        for reducer in reducers() {
            let channel = DynChannel::new(name.clone(), reducer).expect("a valid name");
            prop_assert_eq!(channel.name(), name.as_str());
            prop_assert_eq!(channel.reducer(), reducer);
            prop_assert_eq!(channel.initial(), &reducer.identity());
        }
    }

    /// An invalid name is rejected with the error the naming rules give.
    #[proptest]
    fn an_invalid_name_is_rejected(#[strategy(invalid_name())] name: String) {
        prop_assert_eq!(
            DynChannel::new(name.clone(), DynReducer::Append),
            Err(SchemaError::InvalidName(validate_name(&name).unwrap_err()))
        );
    }

    /// An initial value is accepted exactly when the channel's kind admits
    /// it, and then replaces the channel's starting value, whether that was
    /// the reducer's identity or an initial value given before.
    #[proptest]
    fn an_initial_value_is_accepted_when_its_kind_is_admitted(
        #[strategy(one_of_each())] values: Vec<(Kind, Value)>,
    ) {
        let values: Vec<(Kind, Value)> = values.into_iter().chain(boundaries()).collect();
        for reducer in reducers() {
            let fresh = DynChannel::new("c", reducer).expect("a valid name");
            let given: Vec<DynChannel> = values
                .iter()
                .filter_map(|(_, value)| fresh.clone().with_initial(value.clone()).ok())
                .collect();
            for start in given.into_iter().chain([fresh]) {
                for (kind, value) in &values {
                    let expected = if reducer.kind().admits(value) {
                        Ok(value.clone())
                    } else {
                        Err(SchemaError::WrongKind {
                            channel: "c".to_owned(),
                            expected: reducer.kind(),
                            found: *kind,
                        })
                    };
                    prop_assert_eq!(
                        start
                            .clone()
                            .with_initial(value.clone())
                            .map(|c| c.initial().clone()),
                        expected
                    );
                }
            }
        }
    }

    // --- SchemaError and WriteError ------------------------------------------

    /// Each error's message names the channel, the task, the step and the
    /// kinds, and only a bad name's error has a source: the rule it breaks.
    #[proptest]
    fn error_messages_name_the_problem(
        #[strategy(invalid_name())] bad: String,
        #[strategy(valid_name(MAX_NAME_LEN))] channel: String,
        #[strategy(valid_name(MAX_NAME_LEN))] node: String,
        step: u64,
        #[strategy(prop::sample::select(KINDS.to_vec()))] expected: Kind,
        #[strategy(prop::sample::select(KINDS.to_vec()))] found: Kind,
    ) {
        let rule = validate_name(&bad).unwrap_err();
        let invalid = SchemaError::InvalidName(rule.clone());
        prop_assert_eq!(invalid.to_string(), format!("invalid channel name: {rule}"));
        prop_assert_eq!(
            invalid.source().map(ToString::to_string),
            Some(rule.to_string())
        );
        let duplicate = SchemaError::DuplicateChannel {
            name: channel.clone(),
        };
        prop_assert_eq!(
            duplicate.to_string(),
            format!("the state declares channel `{channel}` more than once")
        );
        let wrong = SchemaError::WrongKind {
            channel: channel.clone(),
            expected,
            found,
        };
        prop_assert_eq!(
            wrong.to_string(),
            format!(
                "channel `{channel}` holds {expected} values, but its initial value is {found}"
            )
        );
        for error in [duplicate, wrong] {
            prop_assert!(error.source().is_none());
        }
        for (task_path, task) in [
            (TaskPath::input(), "the input".to_owned()),
            (pull(step, &node), format!("node `{node}`")),
        ] {
            let step = task_path.step();
            prop_assert_eq!(
                WriteError::UnknownChannel {
                    task_path: task_path.clone()
                }
                .to_string(),
                format!("{task} wrote in step {step}, but the state has no such channel")
            );
            prop_assert_eq!(
                WriteError::WrongKind {
                    task_path,
                    expected,
                    found
                }
                .to_string(),
                format!("{task} wrote {found} in step {step}, but the channel takes {expected}")
            );
        }
    }

    // --- DynState ------------------------------------------------------------

    /// A state keeps its channels, whatever their names, reducers and
    /// initial values, in declaration order, each at its initial value,
    /// readable by name, with no others; a state with no channels is
    /// allowed.
    #[proptest]
    fn a_state_holds_its_channels_in_order(
        #[strategy(
            prop::collection::btree_set(valid_name(MAX_NAME_LEN), 1..6)
                .prop_map(Vec::from_iter)
                .prop_shuffle()
        )]
        names: Vec<String>,
        #[strategy(prop::collection::vec(channel_parts(), 6))] parts: Vec<(DynReducer, Value)>,
    ) {
        let channels: Vec<DynChannel> = names
            .iter()
            .zip(parts)
            .map(|(name, (reducer, initial))| {
                DynChannel::new(name.clone(), reducer)
                    .and_then(|c| c.with_initial(initial))
                    .expect("a valid channel")
            })
            .collect();
        let state = DynState::new(channels.clone()).expect("distinct names");
        let expected: Vec<(String, DynReducer, Value)> = channels
            .iter()
            .map(|c| (c.name().to_owned(), c.reducer(), c.initial().clone()))
            .collect();
        assert_reads(&state, &expected)?;
        let specs: Vec<ChannelSpec> = state.channels().expect("valid names");
        prop_assert_eq!(
            specs.iter().map(ChannelSpec::name).collect::<Vec<_>>(),
            names.iter().map(String::as_str).collect::<Vec<_>>()
        );
        assert_reads(&DynState::new([]).expect("no channels"), &[])?;
    }

    /// The first name that repeats an earlier one is rejected, however many
    /// names repeat, and names that never repeat make a state.
    #[proptest]
    fn the_first_repeated_name_is_rejected(
        #[strategy(prop::collection::vec("[a-d]", 0..8))] names: Vec<String>,
    ) {
        let fixed = [vec!["a", "b"], vec!["a", "b", "b", "a"]]
            .map(|names| names.into_iter().map(str::to_owned).collect::<Vec<_>>());
        for names in fixed.into_iter().chain([names]) {
            let first = (0..names.len())
                .find(|&i| names[..i].contains(&names[i]))
                .map(|i| SchemaError::DuplicateChannel {
                    name: names[i].clone(),
                });
            let channels = names.iter().map(|name| {
                DynChannel::new(name.clone(), DynReducer::Append).expect("a valid name")
            });
            prop_assert_eq!(DynState::new(channels).err(), first);
        }
    }

    // --- DynUpdate -----------------------------------------------------------

    /// An update keeps its writes in order, `get` gives a channel's last
    /// write, and it converts into a node output carrying it.
    #[proptest]
    fn an_update_keeps_its_writes_in_order(
        #[strategy(prop::collection::vec(("[a-c]", value()), 0..6))] writes: Vec<(String, Value)>,
    ) {
        let writes: Vec<(String, Value)> = [("a".to_owned(), json!(1))]
            .into_iter()
            .chain(writes)
            .collect();
        let update = writes
            .iter()
            .cloned()
            .fold(DynUpdate::new(), |update, (name, value)| {
                update.write(name, value)
            });
        let held: Vec<(&str, &Value)> = update.iter().collect();
        let expected: Vec<(&str, &Value)> = writes
            .iter()
            .map(|(name, value)| (name.as_str(), value))
            .collect();
        prop_assert_eq!(held, expected);
        for name in ["a", "b", "c", "d"] {
            let last = writes
                .iter()
                .filter(|(written, _)| written == name)
                .map(|(_, value)| value)
                .next_back();
            prop_assert_eq!(update.get(name), last);
        }
        prop_assert_eq!(
            NodeOutput::<DynState>::from(update.clone()).into_update(),
            Some(update)
        );
    }

    // --- State for DynState: the model ---------------------------------------

    /// Writes by tasks, as channel names and values.
    type Tasks = Vec<Vec<(String, Value)>>;

    /// A schema, as each channel's reducer and initial value, channel `i`
    /// being named `c{i}`, and steps of writes to it.
    type Scenario = (Vec<(DynReducer, Value)>, Vec<Tasks>);

    /// What a failed step reports: the channel, and the write error or the
    /// two tasks that conflicted.
    #[derive(Debug, PartialEq)]
    enum Failure {
        /// A write was rejected.
        Write(String, WriteError),
        /// A last-value channel was written twice.
        Conflict(String, TaskPath, TaskPath),
    }

    impl Failure {
        /// The failure `error` reports, if it is a write error or a
        /// conflict.
        fn of(error: &ReduceError) -> Option<Self> {
            let channel = error.channel().to_owned();
            write_error(error)
                .map(|e| Self::Write(channel.clone(), e.clone()))
                .or(conflict(error).map(|c| {
                    Self::Conflict(channel.clone(), c.first().clone(), c.second().clone())
                }))
        }
    }

    /// The reference: each channel's name, reducer and value, with a step
    /// applied by hand rather than through [`reducer`]'s helpers.
    #[derive(Debug)]
    struct Model(Vec<(String, DynReducer, Value)>);

    impl Model {
        /// Applies one step of tasks' writes, in order, or returns the
        /// failure the documentation promises, leaving the values as they
        /// were.
        fn apply(&mut self, tasks: &[(TaskPath, Vec<(String, Value)>)]) -> Result<(), Failure> {
            let mut buckets: Vec<Vec<(&TaskPath, &Value)>> = vec![Vec::new(); self.0.len()];
            for (path, writes) in tasks {
                for (name, value) in writes {
                    let Some(i) = self.0.iter().position(|(known, _, _)| known == name) else {
                        return Err(Failure::Write(
                            name.clone(),
                            WriteError::UnknownChannel {
                                task_path: path.clone(),
                            },
                        ));
                    };
                    buckets[i].push((path, value));
                }
            }
            let mut next = self.0.clone();
            for ((name, reducer, held), writes) in next.iter_mut().zip(buckets) {
                let expected = reducer.kind();
                let wrong = writes
                    .iter()
                    .find(|(_, value)| !admitted(expected).contains(&Kind::of(value)));
                if let Some((path, value)) = wrong {
                    return Err(Failure::Write(
                        name.clone(),
                        WriteError::WrongKind {
                            task_path: (*path).clone(),
                            expected,
                            found: Kind::of(value),
                        },
                    ));
                }
                match (*reducer, writes.as_slice()) {
                    (DynReducer::LastValue(_), [(first, _), (second, _), ..]) => {
                        return Err(Failure::Conflict(
                            name.clone(),
                            (*first).clone(),
                            (*second).clone(),
                        ));
                    }
                    (DynReducer::LastValue(_), one) => {
                        for (_, value) in one {
                            *held = (*value).clone();
                        }
                    }
                    (DynReducer::Append, _) => {
                        held.as_array_mut().into_iter().for_each(|items| {
                            items.extend(
                                writes
                                    .iter()
                                    .filter_map(|(_, value)| value.as_array())
                                    .flatten()
                                    .cloned(),
                            );
                        });
                    }
                    (DynReducer::And, _) => {
                        let flags = writes.iter().filter_map(|(_, value)| value.as_bool());
                        *held = Value::Bool(held.as_bool().into_iter().chain(flags).all(|b| b));
                    }
                    (DynReducer::Or, _) => {
                        let flags = writes.iter().filter_map(|(_, value)| value.as_bool());
                        *held = Value::Bool(held.as_bool().into_iter().chain(flags).any(|b| b));
                    }
                    (DynReducer::Merge, _) => {
                        held.as_object_mut().into_iter().for_each(|entries| {
                            writes
                                .iter()
                                .filter_map(|(_, value)| value.as_object())
                                .flatten()
                                .for_each(|(key, value)| {
                                    entries.insert(key.clone(), value.clone());
                                });
                        });
                    }
                }
            }
            self.0 = next;
            Ok(())
        }
    }

    /// A schema with one channel per kind of reducer, `c0` to `c5`, and
    /// steps that apply, then fail in each way the model predicts.
    fn fixed_scenario() -> Scenario {
        let schema = vec![
            (DynReducer::LastValue(Kind::Any), Value::Null),
            (DynReducer::LastValue(Kind::Integer), json!(0)),
            (DynReducer::Append, json!([])),
            (DynReducer::And, json!(true)),
            (DynReducer::Or, json!(false)),
            (DynReducer::Merge, json!({})),
        ];
        let steps: Vec<Vec<Vec<(&str, Value)>>> = vec![
            // Every channel, the bools flipping both ways and a key
            // written twice.
            vec![
                vec![
                    ("c0", json!("x")),
                    ("c1", json!(1)),
                    ("c2", json!([1])),
                    ("c3", json!(true)),
                    ("c4", json!(false)),
                    ("c5", json!({"k": 1})),
                ],
                vec![
                    ("c3", json!(false)),
                    ("c4", json!(true)),
                    ("c2", json!([2, 3])),
                ],
                vec![("c3", json!(true)), ("c5", json!({"k": null, "j": 2}))],
            ],
            // No tasks, and a task that writes nothing.
            vec![],
            vec![vec![]],
            // An unknown channel before a wrong kind, a conflict and a later
            // unknown channel.
            vec![
                vec![("c0", json!(1))],
                vec![("c1", json!("x")), ("nope", json!(1))],
                vec![("c0", json!(2)), ("later", json!(1))],
            ],
            // A conflict in one channel before a wrong kind in a later one.
            vec![
                vec![("c0", json!(1)), ("c2", json!("x"))],
                vec![("c0", json!(2))],
            ],
            // A wrong kind before a conflict in the same channel.
            vec![
                vec![("c1", json!(1))],
                vec![("c1", json!("two"))],
                vec![("c1", json!(false))],
            ],
            // A non-finite float, written as `null`.
            vec![vec![("c1", Value::from(f64::NAN))]],
            // A wrong kind for each folding reducer.
            vec![vec![("c2", json!("x"))]],
            vec![vec![("c3", json!(1))]],
            vec![vec![("c4", json!(null))]],
            vec![vec![("c5", json!([]))]],
        ];
        let steps = steps
            .into_iter()
            .map(|tasks| {
                tasks
                    .into_iter()
                    .map(|writes| {
                        writes
                            .into_iter()
                            .map(|(name, value)| (name.to_owned(), value))
                            .collect()
                    })
                    .collect()
            })
            .collect();
        (schema, steps)
    }

    /// A schema with every reducer, then up to three more, in any order,
    /// each channel starting at any value of its kind, and steps of tasks'
    /// writes to it: each to one of its channels or, rarely, to `nope`,
    /// which it lacks, and mostly of the channel's kind, so that both
    /// steps that apply and each kind of failure are common.
    fn scenario() -> impl Strategy<Value = Scenario> {
        prop::collection::vec(prop::sample::select(reducers()), 0..4)
            .prop_flat_map(|extra| {
                reducers()
                    .into_iter()
                    .chain(extra)
                    .map(|reducer| value_of(reducer.kind()).prop_map(move |v| (reducer, v)))
                    .collect::<Vec<_>>()
                    .prop_shuffle()
            })
            .prop_flat_map(|schema| {
                // Each channel four times to `nope`'s once.
                let targets: Vec<(String, Kind)> = (0..)
                    .zip(&schema)
                    .flat_map(|(i, (reducer, _))| {
                        std::iter::repeat_n((format!("c{i}"), reducer.kind()), 4)
                    })
                    .chain([("nope".to_owned(), Kind::Any)])
                    .collect();
                let write = prop::sample::select(targets).prop_flat_map(|(name, kind)| {
                    (Just(name), prop_oneof![19 => value_of(kind), 1 => value()])
                });
                let steps = prop::collection::vec(
                    prop::collection::vec(prop::collection::vec(write, 1..3), 1..4),
                    1..6,
                );
                (Just(schema), steps)
            })
    }

    /// Applying steps gives exactly what the model gives: the values,
    /// readable through `iter`, `get` and `to_json` alike, or the first
    /// failure, with its channel, task and kinds. A failed step is
    /// discarded, as the engine discards it, and the run goes on; applying
    /// a step to a clone never changes the original.
    #[proptest]
    fn applying_steps_matches_the_model(#[strategy(scenario())] random: Scenario) {
        for (schema, steps) in [fixed_scenario(), random] {
            let mut model = Model(
                (0..)
                    .zip(schema)
                    .map(|(i, (reducer, initial))| (format!("c{i}"), reducer, initial))
                    .collect(),
            );
            let channels = model.0.iter().map(|(name, reducer, initial)| {
                DynChannel::new(name.clone(), *reducer)
                    .and_then(|c| c.with_initial(initial.clone()))
                    .expect("a valid channel")
            });
            let mut state = DynState::new(channels).expect("distinct names");
            for (step, tasks) in (1..).zip(steps) {
                let tasks: Vec<(TaskPath, Vec<(String, Value)>)> = (0..)
                    .zip(tasks)
                    .map(|(i, writes)| (pull(step, &format!("t{i}")), writes))
                    .collect();
                let updates = tasks
                    .iter()
                    .map(|(path, writes)| {
                        let update = writes
                            .iter()
                            .cloned()
                            .fold(DynUpdate::new(), |u, (name, value)| u.write(name, value));
                        (path.clone(), update)
                    })
                    .collect();
                let before = state.clone();
                let mut next = state.clone();
                let applied = next.apply_step(updates).map_err(|e| Failure::of(&e));
                prop_assert_eq!(&state, &before);
                let expected = model.apply(&tasks).map_err(Some);
                let ok = expected.is_ok();
                prop_assert_eq!(applied, expected);
                if ok {
                    state = next;
                }
                assert_reads(&state, &model.0)?;
            }
        }
    }

    // --- State for DynState: algebra -----------------------------------------

    /// A state with one channel per folding reducer: `list`, `all`, `some`
    /// and `map`.
    fn folding() -> DynState {
        DynState::new([
            DynChannel::new("list", DynReducer::Append).expect("a valid name"),
            DynChannel::new("all", DynReducer::And).expect("a valid name"),
            DynChannel::new("some", DynReducer::Or).expect("a valid name"),
            DynChannel::new("map", DynReducer::Merge).expect("a valid name"),
        ])
        .expect("distinct names")
    }

    /// One write to one of [`folding`]'s channels, of the right kind.
    fn fold_write() -> impl Strategy<Value = (&'static str, Value)> {
        prop_oneof![
            (Just("list"), array().prop_map(Value::Array)),
            (Just("all"), any::<bool>().prop_map(Value::Bool)),
            (Just("some"), any::<bool>().prop_map(Value::Bool)),
            (Just("map"), object().prop_map(Value::Object)),
        ]
    }

    /// `state` after step `step`, in which task `t{i}` makes the `i`th list
    /// of writes, all of which must apply.
    fn after(state: &DynState, step: u64, tasks: Vec<Vec<(&'static str, Value)>>) -> DynState {
        let updates = (0..)
            .zip(tasks)
            .map(|(i, writes)| {
                let update = writes
                    .into_iter()
                    .fold(DynUpdate::new(), |u, (name, value)| u.write(name, value));
                (pull(step, &format!("t{i}")), update)
            })
            .collect();
        let mut next = state.clone();
        next.apply_step(updates).expect("writes of the right kinds");
        next
    }

    /// A task's writes to `all`, to `some`, and of entries to `map`.
    type Commuting = (Vec<bool>, Vec<bool>, BTreeMap<String, Value>);

    /// And, or, and merges of keys no other task writes commute: handing
    /// the tasks' writes to the tasks in reverse order changes nothing.
    #[proptest]
    fn and_or_and_disjoint_merges_commute(
        /// Each task's writes to `all`, to `some`, and to `map`.
        #[strategy(prop::collection::vec(
            (
                prop::collection::vec(any::<bool>(), 1..3),
                prop::collection::vec(any::<bool>(), 1..3),
                prop::collection::btree_map(key(), value(), 1..4),
            ),
            1..5,
        ))]
        tasks: Vec<Commuting>,
    ) {
        let tasks: Vec<Vec<(&'static str, Value)>> = (0..)
            .zip(tasks)
            .map(|(i, (all, some, entries))| {
                // The task's own keys.
                let entries = entries
                    .into_iter()
                    .map(|(key, value)| (format!("{i}/{key}"), value))
                    .collect();
                all.into_iter()
                    .map(|flag| ("all", Value::Bool(flag)))
                    .chain(some.into_iter().map(|flag| ("some", Value::Bool(flag))))
                    .chain([("map", Value::Object(entries))])
                    .collect()
            })
            .collect();
        let reversed = tasks.iter().rev().cloned().collect();
        prop_assert_eq!(after(&folding(), 1, reversed), after(&folding(), 1, tasks));
    }

    /// Appends and merges of a shared key follow task-path order: the list
    /// holds each task's items in task order, and the key the last task's
    /// value.
    #[proptest]
    fn appends_and_shared_keys_follow_task_order(
        /// Each task's items to append and value for the shared key.
        #[strategy(prop::collection::vec((array(), value()), 1..5))]
        tasks: Vec<(Vec<Value>, Value)>,
    ) {
        let shared =
            |value: &Value| Value::Object(Map::from_iter([("k".to_owned(), value.clone())]));
        let writes = tasks
            .iter()
            .map(|(items, value)| {
                vec![
                    ("list", Value::Array(items.clone())),
                    ("map", shared(value)),
                ]
            })
            .collect();
        let state = after(&folding(), 1, writes);
        let items: Vec<Value> = tasks.iter().flat_map(|(items, _)| items.clone()).collect();
        prop_assert_eq!(state.get("list"), Some(&Value::Array(items)));
        let last = tasks.last().map(|(_, value)| shared(value));
        prop_assert_eq!(state.get("map"), last.as_ref());
    }

    /// Writing the same values twice, in one task or in two, gives the same
    /// as writing them once for and, or and merge, but appends the items
    /// twice.
    #[proptest]
    fn and_or_and_merge_are_idempotent_but_append_is_not(
        #[strategy(array())] items: Vec<Value>,
        all: bool,
        some: bool,
        #[strategy(object())] entries: Map<String, Value>,
    ) {
        let once = vec![
            ("list", Value::Array(items.clone())),
            ("all", Value::Bool(all)),
            ("some", Value::Bool(some)),
            ("map", Value::Object(entries)),
        ];
        let single = after(&folding(), 1, vec![once.clone()]);
        let one_task = once.iter().chain(&once).cloned().collect();
        let twice_appended = Value::Array(items.iter().chain(&items).cloned().collect());
        for twice in [
            after(&folding(), 1, vec![one_task]),
            after(&folding(), 1, vec![once.clone(), once]),
        ] {
            for name in ["all", "some", "map"] {
                prop_assert_eq!(twice.get(name), single.get(name));
            }
            prop_assert_eq!(twice.get("list"), Some(&twice_appended));
        }
    }

    /// Splitting writes across tasks or steps changes nothing: a list of
    /// writes gives the same state from one task, from one task per write
    /// in one step, or from one step per write.
    #[proptest]
    fn splitting_writes_across_tasks_or_steps_changes_nothing(
        #[strategy(prop::collection::vec(fold_write(), 1..8))] writes: Vec<(&'static str, Value)>,
    ) {
        let start = folding();
        let one_task = after(&start, 1, vec![writes.clone()]);
        let task_each = after(&start, 1, writes.iter().map(|w| vec![w.clone()]).collect());
        let step_each = (1..).zip(&writes).fold(start, |state, (step, w)| {
            after(&state, step, vec![vec![w.clone()]])
        });
        prop_assert_eq!(&task_each, &one_task);
        prop_assert_eq!(&step_each, &one_task);
    }

    /// States and updates can cross threads.
    #[test]
    fn states_and_updates_are_send_and_sync() {
        /// Compiles only for a `Send + Sync` type.
        fn assert_send_sync<T: Send + Sync + 'static>() {}
        assert_send_sync::<DynState>();
        assert_send_sync::<DynUpdate>();
    }
}
