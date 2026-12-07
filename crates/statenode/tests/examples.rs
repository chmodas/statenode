//! Happy-path examples of the public API, written to be read.

use std::collections::BTreeSet;
use std::sync::Arc;

use statenode::{
    BoxError, Branch, ChannelSpec, END, GraphBuilder, NameError, NodeContext, ReduceError, Route,
    Routing, RunConfig, RunError, START, State, TaskPath, node, reducer,
};

/// Helpers shared with the other test binaries.
mod support {
    pub mod common;
}

use crate::support::common::{Counter, CounterUpdate};

/// A state with two channels, written by hand: it implements [`State`]
/// directly. [`Research`] and [`Report`] below use `#[derive(State)]`, which
/// generates the same kind of code.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Document {
    /// The document's title.
    title: String,
    /// How many times it was revised.
    revisions: u32,
}

/// An update to [`Document`]; `None` leaves a channel unwritten.
#[derive(Debug, Default)]
struct DocumentUpdate {
    /// A new title.
    title: Option<String>,
    /// A new revision count.
    revisions: Option<u32>,
}

impl State for Document {
    type Update = DocumentUpdate;

    fn channels(&self) -> Result<Vec<ChannelSpec>, NameError> {
        Ok(vec![
            ChannelSpec::new("title")?,
            ChannelSpec::new("revisions")?,
        ])
    }

    /// Moves each update's writes into its channel's list, paired with the
    /// path of the task that wrote it, then applies each channel in turn.
    fn apply_step(&mut self, updates: Vec<(TaskPath, DocumentUpdate)>) -> Result<(), ReduceError> {
        let (paths, updates): (Vec<TaskPath>, Vec<DocumentUpdate>) = updates.into_iter().unzip();
        let mut titles = Vec::new();
        let mut revisions = Vec::new();
        for (path, update) in paths.iter().zip(updates) {
            titles.extend(update.title.map(|title| (path, title)));
            revisions.extend(update.revisions.map(|revision| (path, revision)));
        }
        reducer::replace("title", &mut self.title, titles)?;
        reducer::replace("revisions", &mut self.revisions, revisions)
    }
}

#[tokio::test]
async fn a_two_step_graph_over_a_two_field_state() {
    /// Drafts the document: sets its title and first revision.
    async fn draft(
        _s: Arc<Document>,
        _ctx: NodeContext<()>,
    ) -> Result<Option<DocumentUpdate>, BoxError> {
        Ok(Some(DocumentUpdate {
            title: Some("Draft".to_owned()),
            revisions: Some(1),
        }))
    }

    let mut g = GraphBuilder::<Document>::new();
    let draft = g.add_node("draft", node::from_fn(draft)).unwrap();
    let revise = g
        .add_node(
            "revise",
            node::from_fn(|s: Arc<Document>, _ctx| async move {
                Ok(Some(DocumentUpdate {
                    title: None,
                    revisions: Some(s.revisions + 1),
                }))
            }),
        )
        .unwrap();
    g.add_edge(START, draft).unwrap();
    g.add_edge(draft, revise).unwrap();
    g.add_edge(revise, END).unwrap();

    let out = g
        .compile()
        .unwrap()
        .invoke(DocumentUpdate::default(), RunConfig::default())
        .await
        .unwrap();
    assert_eq!(
        out,
        Document {
            title: "Draft".to_owned(),
            revisions: 2
        }
    );
}

/// A run context carrying a dependency nodes read.
#[derive(Debug)]
struct Pricing {
    /// The tax rate, in percent.
    tax_percent: i64,
}

#[tokio::test]
async fn nodes_read_a_typed_run_context() {
    let mut g = GraphBuilder::<Counter, Pricing>::new();
    let tax = g
        .add_node(
            "tax",
            node::from_fn(|s: Arc<Counter>, ctx: NodeContext<Pricing>| async move {
                let total = s.count + s.count * ctx.context().tax_percent / 100;
                Ok(Some(CounterUpdate { count: Some(total) }))
            }),
        )
        .unwrap();
    g.add_edge(START, tax).unwrap();
    g.add_edge(tax, END).unwrap();

    let config = RunConfig::new(Pricing { tax_percent: 20 });
    let out = g
        .compile()
        .unwrap()
        .invoke(CounterUpdate { count: Some(100) }, config)
        .await
        .unwrap();
    assert_eq!(out.count, 120);
}

#[tokio::test]
async fn a_cycle_runs_until_the_recursion_limit() {
    let mut g = GraphBuilder::<Counter>::new();
    let ping = g
        .add_node(
            "ping",
            node::from_fn(|s: Arc<Counter>, _ctx| async move {
                Ok(Some(CounterUpdate {
                    count: Some(s.count + 1),
                }))
            }),
        )
        .unwrap();
    let reply = g
        .add_node("reply", node::from_fn(|_s, _ctx| async move { Ok(()) }))
        .unwrap();
    g.add_edge(START, ping).unwrap();
    g.add_edge(ping, reply).unwrap();
    g.add_edge(reply, ping).unwrap();

    let config = RunConfig::default().with_recursion_limit(std::num::NonZeroU32::new(10).unwrap());
    let error = g
        .compile()
        .unwrap()
        .invoke(CounterUpdate::default(), config)
        .await
        .unwrap_err();
    assert!(matches!(error, RunError::RecursionLimit { .. }));
}

#[tokio::test]
async fn nodes_capture_values_by_cloning_into_an_async_block() {
    // A capturing `async` closure does not implement `Fn`, so the closure
    // clones its non-`Copy` capture into each call's `async move` block.
    let prefix = Arc::new(String::from("count: "));
    let mut g = GraphBuilder::<Document>::new();
    let label = g
        .add_node(
            "label",
            node::from_fn(move |s: Arc<Document>, _ctx| {
                let prefix = Arc::clone(&prefix);
                async move {
                    Ok(Some(DocumentUpdate {
                        title: Some(format!("{prefix}{}", s.revisions)),
                        revisions: None,
                    }))
                }
            }),
        )
        .unwrap();
    g.add_edge(START, label).unwrap();
    g.add_edge(label, END).unwrap();

    let input = DocumentUpdate {
        title: None,
        revisions: Some(3),
    };
    let out = g
        .compile()
        .unwrap()
        .invoke(input, RunConfig::default())
        .await
        .unwrap();
    assert_eq!(out.title, "count: 3");
}

/// A fan-out: two branches run in the same superstep, each writing its own
/// channel, and both updates are applied together.
#[tokio::test]
async fn two_branches_write_different_channels_in_one_step() {
    let mut g = GraphBuilder::<Document>::new();
    let title = g
        .add_node(
            "title",
            node::from_fn(|_s, _ctx| async move {
                Ok(Some(DocumentUpdate {
                    title: Some("Report".to_owned()),
                    revisions: None,
                }))
            }),
        )
        .unwrap();
    let revise = g
        .add_node(
            "revise",
            node::from_fn(|s: Arc<Document>, _ctx| async move {
                Ok(Some(DocumentUpdate {
                    title: None,
                    revisions: Some(s.revisions + 1),
                }))
            }),
        )
        .unwrap();
    g.add_edge(START, title).unwrap();
    g.add_edge(START, revise).unwrap();
    g.add_edge(title, END).unwrap();
    g.add_edge(revise, END).unwrap();
    let graph = g.compile().unwrap();

    let document = graph
        .invoke(DocumentUpdate::default(), RunConfig::default())
        .await
        .unwrap();
    assert_eq!(
        document,
        Document {
            title: "Report".to_owned(),
            revisions: 1,
        }
    );
}

/// A research state that parallel branches write, through the three merging
/// reducers.
#[derive(Debug, Clone, Default, PartialEq, Eq, State)]
struct Research {
    /// What the branches found, appended in task-path order.
    #[reducer(append)]
    findings: Vec<String>,
    /// What the branches cost, summed.
    #[reducer(combine = |total, cost| *total += cost)]
    cost: u64,
    /// The research's tags, changed by tag operations.
    #[reducer(fold = apply_tag, update = Tag)]
    tags: BTreeSet<String>,
}

/// An operation on [`Research::tags`].
#[derive(Debug, Clone, Copy)]
enum Tag {
    /// Adds a tag.
    Add(&'static str),
    /// Removes a tag, which must be present.
    Remove(&'static str),
}

/// Applies one tag operation; removing a missing tag is an error.
fn apply_tag(tags: &mut BTreeSet<String>, op: Tag) -> Result<(), BoxError> {
    match op {
        Tag::Add(tag) => {
            tags.insert(tag.to_owned());
            Ok(())
        }
        Tag::Remove(tag) if tags.remove(tag) => Ok(()),
        Tag::Remove(tag) => Err(format!("no tag `{tag}` to remove").into()),
    }
}

/// Two branches write the same three channels in one step, and the reducers
/// merge their writes in task-path order instead of conflicting: `alpha`'s
/// before `beta`'s, so `beta` can remove the tag `alpha` added.
#[tokio::test]
async fn a_fan_out_merges_its_branches_with_reducers() {
    let mut g = GraphBuilder::<Research>::new();
    let beta = g
        .add_node(
            "beta",
            node::from_fn(|_s, _ctx| async move {
                Ok(Some(ResearchUpdate {
                    findings: vec!["beta found B".to_owned()],
                    cost: Some(5),
                    tags: vec![Tag::Remove("unreviewed"), Tag::Add("reviewed")],
                }))
            }),
        )
        .unwrap();
    let alpha = g
        .add_node(
            "alpha",
            node::from_fn(|_s, _ctx| async move {
                Ok(Some(ResearchUpdate {
                    findings: vec!["alpha found A".to_owned()],
                    cost: Some(3),
                    tags: vec![Tag::Add("unreviewed")],
                }))
            }),
        )
        .unwrap();
    for branch in [beta, alpha] {
        g.add_edge(START, branch).unwrap();
        g.add_edge(branch, END).unwrap();
    }
    let graph = g.compile().unwrap();

    let research = graph
        .invoke(ResearchUpdate::default(), RunConfig::default())
        .await
        .unwrap();
    assert_eq!(
        research,
        Research {
            findings: vec!["alpha found A".to_owned(), "beta found B".to_owned()],
            cost: 8,
            tags: BTreeSet::from(["reviewed".to_owned()]),
        }
    );
}

/// A report that two researchers' findings feed.
#[derive(Debug, Clone, Default, PartialEq, Eq, State)]
struct Report {
    /// The researchers' findings, appended in task-path order.
    #[reducer(append)]
    findings: Vec<String>,
    /// The drafts the writer writes from them, one per run, appended.
    #[reducer(append)]
    drafts: Vec<String>,
}

/// Two researchers run in parallel, and the writer, joined to both, runs
/// once, after the slower of them, seeing both findings: one draft is
/// written, not one per researcher.
#[tokio::test]
async fn two_researchers_joined_by_a_writer() {
    let mut g = GraphBuilder::<Report>::new();
    let alpha = g
        .add_node(
            "alpha",
            node::from_fn(|_s, _ctx| async move {
                Ok(ReportUpdate::default().findings(["alpha found A".to_owned()]))
            }),
        )
        .unwrap();
    let gather = g
        .add_node("gather", node::from_fn(|_s, _ctx| async move { Ok(()) }))
        .unwrap();
    let beta = g
        .add_node(
            "beta",
            node::from_fn(|_s, _ctx| async move {
                Ok(ReportUpdate::default().findings(["beta found B".to_owned()]))
            }),
        )
        .unwrap();
    let writer = g
        .add_node(
            "writer",
            node::from_fn(|s: Arc<Report>, _ctx| async move {
                Ok(ReportUpdate::default().drafts(Some(s.findings.join("; "))))
            }),
        )
        .unwrap();
    // `beta` is one step slower: it gathers first.
    g.add_edge(START, alpha).unwrap();
    g.add_edge(START, gather).unwrap();
    g.add_edge(gather, beta).unwrap();
    g.add_edge([alpha, beta], writer).unwrap();
    g.add_edge(writer, END).unwrap();
    let graph = g.compile().unwrap();

    let report = graph
        .invoke(ReportUpdate::default(), RunConfig::default())
        .await
        .unwrap();
    assert_eq!(report.drafts, ["alpha found A; beta found B"]);
}

/// An agent's conversation: the messages so far, and the tool calls the
/// last model reply asked for.
#[derive(Debug, Clone, Default, State)]
struct Chat {
    /// Every message, in order.
    #[reducer(append)]
    messages: Vec<String>,
    /// The tool calls still to make.
    pending: u32,
}

/// Where the agent goes after a model reply.
#[derive(Route)]
enum Next {
    /// Run the tools the reply asked for.
    Tools,
    /// Answer.
    Done,
}

/// The agent loop: the model asks for tools until it has what it needs,
/// then answers. A typed branch out of the model routes by the reply it
/// just wrote, which is its own update.
#[tokio::test]
async fn an_agent_calls_tools_until_it_can_answer() {
    let mut g = GraphBuilder::<Chat>::new();
    let model = g
        .add_node(
            "model",
            node::from_fn(|s: Arc<Chat>, _ctx| async move {
                let calls = 2_u32.saturating_sub(u32::try_from(s.messages.len() / 2)?);
                let reply = if calls > 0 {
                    "call a tool"
                } else {
                    "the answer"
                };
                Ok(ChatUpdate::default()
                    .messages([reply.to_owned()])
                    .pending(calls))
            }),
        )
        .unwrap();
    let tools = g
        .add_node(
            "tools",
            node::from_fn(|_s, _ctx| async move {
                Ok(ChatUpdate::default().messages(["a tool result".to_owned()]))
            }),
        )
        .unwrap();
    g.add_edge(START, model).unwrap();
    g.add_edge(
        model,
        Branch::new(
            |r: &Routing<Chat>| match r.update().and_then(|u| u.pending) {
                Some(calls) if calls > 0 => Next::Tools,
                _ => Next::Done,
            },
        )
        .to(Next::Tools, tools)
        .to(Next::Done, END),
    )
    .unwrap();
    g.add_edge(tools, model).unwrap();

    let chat = g
        .compile()
        .unwrap()
        .invoke(ChatUpdate::default(), RunConfig::default())
        .await
        .unwrap();
    assert_eq!(
        chat.messages,
        [
            "call a tool",
            "a tool result",
            "call a tool",
            "a tool result",
            "the answer"
        ]
    );
}

/// A draft revised until it is good enough: a branch from the node back to
/// itself, and to `END` once done.
#[tokio::test]
async fn a_draft_is_revised_until_done() {
    let mut g = GraphBuilder::<Counter>::new();
    let revise = g
        .add_node(
            "revise",
            node::from_fn(|s: Arc<Counter>, _ctx| async move {
                Ok(Some(CounterUpdate {
                    count: Some(s.count + 1),
                }))
            }),
        )
        .unwrap();
    g.add_edge(START, revise).unwrap();
    g.add_edge(
        revise,
        Branch::new(|r: &Routing<Counter>| {
            let count = r.update().and_then(|u| u.count).unwrap_or_default();
            if count < 4 { "revise" } else { "done" }
        })
        .to("revise", revise)
        .to("done", END),
    )
    .unwrap();
    let counter = g
        .compile()
        .unwrap()
        .invoke(CounterUpdate::default(), RunConfig::default())
        .await
        .unwrap();
    assert_eq!(counter.count, 4);
}

/// A loop that would never finish on its own ends in the last step its
/// recursion limit allows, by routing to `END` when no steps remain,
/// instead of failing.
#[tokio::test]
async fn a_loop_ends_gracefully_at_the_recursion_limit() {
    let mut g = GraphBuilder::<Counter>::new();
    let spin = g
        .add_node(
            "spin",
            node::from_fn(|s: Arc<Counter>, _ctx| async move {
                Ok(Some(CounterUpdate {
                    count: Some(s.count + 1),
                }))
            }),
        )
        .unwrap();
    g.add_edge(START, spin).unwrap();
    g.add_edge(
        spin,
        Branch::new(|r: &Routing<Counter>| {
            if r.remaining_steps() == 0 {
                "stop"
            } else {
                "spin"
            }
        })
        .to("spin", spin)
        .to("stop", END),
    )
    .unwrap();
    let limit = std::num::NonZeroU32::new(5).unwrap();
    let counter = g
        .compile()
        .unwrap()
        .invoke(
            CounterUpdate::default(),
            RunConfig::default().with_recursion_limit(limit),
        )
        .await
        .unwrap();
    assert_eq!(counter.count, 5);
}

/// A conditional entry: a branch from `START` picks the first node from the
/// input, before the input is applied.
#[tokio::test]
async fn a_branch_from_start_picks_where_the_run_begins() {
    let mut g = GraphBuilder::<Document>::new();
    let draft = g
        .add_node(
            "draft",
            node::from_fn(|_s, _ctx| async move {
                Ok(Some(DocumentUpdate {
                    title: Some("Draft".to_owned()),
                    revisions: None,
                }))
            }),
        )
        .unwrap();
    let review = g
        .add_node(
            "review",
            node::from_fn(|s: Arc<Document>, _ctx| async move {
                Ok(Some(DocumentUpdate {
                    title: None,
                    revisions: Some(s.revisions + 1),
                }))
            }),
        )
        .unwrap();
    g.add_edge(
        START,
        Branch::new(|r: &Routing<Document>| {
            if r.update().is_some_and(|u| u.title.is_some()) {
                "review"
            } else {
                "draft"
            }
        })
        .to("draft", draft)
        .to("review", review),
    )
    .unwrap();
    g.add_edge(draft, review).unwrap();
    g.add_edge(review, END).unwrap();
    let graph = g.compile().unwrap();

    let new = graph
        .invoke(DocumentUpdate::default(), RunConfig::default())
        .await
        .unwrap();
    assert_eq!((new.title.as_str(), new.revisions), ("Draft", 1));
    let titled = DocumentUpdate {
        title: Some("Mine".to_owned()),
        revisions: None,
    };
    let given = graph.invoke(titled, RunConfig::default()).await.unwrap();
    assert_eq!((given.title.as_str(), given.revisions), ("Mine", 1));
}
