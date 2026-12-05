//! The model of a `#[derive(State)]` input: the state and its channels,
//! parsed from the struct and its `#[state]` and `#[reducer]` attributes.
//!
//! Parsing gathers every error it finds, each spanned on the input it is
//! about, so one compile reports them all. A parse that found an error goes
//! on with a placeholder, such as the default reducer, so that later checks
//! still run.

use proc_macro2::{Span, TokenStream, TokenTree};
use quote::{ToTokens as _, format_ident};
use syn::ext::IdentExt as _;
use syn::{Attribute, Data, DataStruct, DeriveInput, Error, Expr, Field, Fields, Generics, Ident};
use syn::{Path, Token, Type, Visibility};

/// A state struct, as the derive sees it.
pub(super) struct StateDef {
    /// The state's name.
    pub(super) ident: Ident,
    /// The state's visibility, which its update type shares.
    pub(super) vis: Visibility,
    /// The state's generics, which its update type shares.
    pub(super) generics: Generics,
    /// The update type's name: `<State>Update`, or the `#[state(update)]`
    /// name.
    pub(super) update: Ident,
    /// The channels, one per field, in declaration order.
    pub(super) channels: Vec<Channel>,
}

impl StateDef {
    /// Parses a derive input into a state.
    ///
    /// # Errors
    ///
    /// Returns every problem found in the input, combined into one error.
    pub(super) fn parse(input: DeriveInput) -> syn::Result<Self> {
        let mut errors = Errors::default();
        reject(
            &input.attrs,
            "reducer",
            "`#[reducer]` goes on a field, not on the struct",
            &mut errors,
        );
        let update = update_name(&input, &mut errors);
        input.generics.lifetimes().for_each(|lifetime| {
            errors.push(Error::new_spanned(
                lifetime,
                "a state cannot have lifetime parameters, because a `State` is `'static`",
            ));
        });
        let channels = named_fields(input.data, &mut errors)
            .into_iter()
            .filter_map(|field| {
                let ident = field.ident.clone();
                ident.map(|ident| Channel::parse(ident, field, &mut errors))
            })
            .collect();
        errors.finish().map(|()| Self {
            ident: input.ident,
            vis: input.vis,
            generics: input.generics,
            update,
            channels,
        })
    }
}

/// The update type's name: the one `#[state(update = Name)]` gives, or
/// `<State>Update`.
fn update_name(input: &DeriveInput, errors: &mut Errors) -> Ident {
    let mut name = None;
    for attr in input
        .attrs
        .iter()
        .filter(|attr| attr.path().is_ident("state"))
    {
        let mut keyed = false;
        let parsed = attr.parse_nested_meta(|meta| {
            keyed = true;
            if !meta.path.is_ident("update") {
                return Err(meta.error("unknown `#[state]` key: expected `update = <name>`"));
            }
            let path: Path = meta
                .value()
                .map_err(|_| meta.error("`update` needs a name: `update = <name>`"))?
                .parse()?;
            let ident = path.get_ident().cloned().ok_or_else(|| {
                Error::new_spanned(&path, "the update type's name is one identifier")
            })?;
            if name.replace(ident).is_some() {
                return Err(meta.error("duplicate `update`: the update type has one name"));
            }
            Ok(())
        });
        errors.record(parsed.and_then(|()| {
            if keyed {
                Ok(())
            } else {
                Err(Error::new_spanned(
                    attr,
                    "`#[state]` names no key: expected `update = <name>`",
                ))
            }
        }));
    }
    name.unwrap_or_else(|| format_ident!("{}Update", input.ident))
}

/// The fields of a struct with named fields; anything else is an error, and
/// gives no fields.
fn named_fields(data: Data, errors: &mut Errors) -> Vec<Field> {
    let span = match data {
        Data::Struct(DataStruct {
            fields: Fields::Named(fields),
            ..
        }) => return fields.named.into_iter().collect(),
        Data::Struct(data) => data.struct_token.span,
        Data::Enum(data) => data.enum_token.span,
        Data::Union(data) => data.union_token.span,
    };
    errors.push(Error::new(
        span,
        "`State` can only be derived for a struct with named fields",
    ));
    Vec::new()
}

/// One field of the state, which is one channel.
pub(super) struct Channel {
    /// The field's name, which is also its update slot's and its setter's.
    pub(super) ident: Ident,
    /// The channel's name: the field's name without any `r#`.
    pub(super) name: String,
    /// The field's visibility, which its slot and setter share.
    pub(super) vis: Visibility,
    /// The field's type.
    pub(super) ty: Type,
    /// The field's `#[doc]` attributes, which its slot repeats.
    pub(super) docs: Vec<Attribute>,
    /// How the channel's writes are applied.
    pub(super) reducer: Reducer,
}

impl Channel {
    /// Parses the field named `ident` into a channel.
    fn parse(ident: Ident, field: Field, errors: &mut Errors) -> Self {
        reject(
            &field.attrs,
            "state",
            "`#[state]` goes on the struct, not on a field",
            errors,
        );
        let name = ident.unraw().to_string();
        if name == "default" {
            errors.push(Error::new(
                ident.span(),
                "a state cannot have a field named `default`: its setter would shadow \
                 `Default::default` on the update type",
            ));
        }
        let reducer = reducer(&field.attrs, errors);
        let write = match &reducer {
            Reducer::Fold { update, .. } => Some(update.to_token_stream()),
            _ => None,
        };
        [Some(field.ty.to_token_stream()), write]
            .into_iter()
            .flatten()
            .filter_map(self_type)
            .for_each(|span| {
                errors.push(Error::new(
                    span,
                    "name the state instead of `Self` in a field's type: in the generated \
                     update, `Self` is the update",
                ));
            });
        let docs = field
            .attrs
            .into_iter()
            .filter(|attr| attr.path().is_ident("doc"))
            .collect();
        Self {
            ident,
            name,
            vis: field.vis,
            ty: field.ty,
            docs,
            reducer,
        }
    }
}

/// Where `tokens` name `Self`, if they do: in a field's type, it would mean
/// the update type once the type is copied into the update.
fn self_type(tokens: TokenStream) -> Option<Span> {
    tokens.into_iter().find_map(|tree| match tree {
        TokenTree::Ident(ident) if ident == "Self" => Some(ident.span()),
        TokenTree::Group(group) => self_type(group.stream()),
        _ => None,
    })
}

/// How a channel's writes are applied: which `statenode::reducer` helper the
/// generated `apply_step` calls.
pub(super) enum Reducer {
    /// `reducer::replace`, the default: at most one write per step.
    Replace,
    /// `reducer::append`: every write extends the list.
    Append,
    /// `reducer::combine` with this operator.
    Combine(Box<Expr>),
    /// `reducer::fold` with this operator, over writes of type `update`.
    Fold {
        /// The operator applying one write to the field.
        op: Box<Expr>,
        /// The type of one write.
        update: Box<Type>,
    },
}

/// A reducer named in a `#[reducer]` attribute, before the `update` type a
/// `fold` needs is known.
enum Kind {
    /// `replace`.
    Replace,
    /// `append`.
    Append,
    /// `combine = <expr>`.
    Combine(Box<Expr>),
    /// `fold = <expr>`.
    Fold(Box<Expr>),
}

/// The reducers a `#[reducer]` attribute may name, for its error messages.
const EXPECTED_REDUCER: &str =
    "expected `replace`, `append`, `combine = <expr>`, or `fold = <expr>, update = <type>`";

/// A field's reducer: the one its `#[reducer]` attribute names, or
/// [`Reducer::Replace`].
fn reducer(attrs: &[Attribute], errors: &mut Errors) -> Reducer {
    let mut found = None;
    for attr in attrs.iter().filter(|attr| attr.path().is_ident("reducer")) {
        let parsed = parse_reducer(attr).unwrap_or_else(|error| {
            errors.push(error);
            Reducer::Replace
        });
        if found.replace(parsed).is_some() {
            errors.push(Error::new_spanned(
                attr,
                "duplicate `#[reducer]`: a field has one reducer",
            ));
        }
    }
    found.unwrap_or(Reducer::Replace)
}

/// Parses one `#[reducer(...)]` attribute.
///
/// # Errors
///
/// Returns the first problem in the attribute.
fn parse_reducer(attr: &Attribute) -> syn::Result<Reducer> {
    let mut kind = None;
    let mut update: Option<Box<Type>> = None;
    attr.parse_nested_meta(|meta| {
        let key = meta
            .path
            .get_ident()
            .map(Ident::to_string)
            .unwrap_or_default();
        let parsed = match key.as_str() {
            "replace" | "append" if meta.input.peek(Token![=]) => {
                return Err(meta.error(format!("`{key}` takes no value")));
            }
            "update" => {
                let ty = meta
                    .value()
                    .map_err(|_| meta.error("`update` needs a type: `update = <type>`"))?
                    .parse()?;
                if update.replace(ty).is_some() {
                    return Err(meta.error("duplicate `update`: a `fold` has one write type"));
                }
                return Ok(());
            }
            "replace" => Kind::Replace,
            "append" => Kind::Append,
            "combine" => Kind::Combine(
                meta.value()
                    .map_err(|_| meta.error("`combine` needs an operator: `combine = <expr>`"))?
                    .parse()?,
            ),
            "fold" => Kind::Fold(
                meta.value()
                    .map_err(|_| meta.error("`fold` needs an operator: `fold = <expr>`"))?
                    .parse()?,
            ),
            _ => return Err(meta.error(format!("unknown reducer: {EXPECTED_REDUCER}"))),
        };
        if kind.replace(parsed).is_some() {
            return Err(meta.error("a field has one reducer"));
        }
        Ok(())
    })?;
    match (kind, update) {
        (Some(Kind::Fold(op)), Some(update)) => Ok(Reducer::Fold { op, update }),
        (Some(Kind::Fold(_)), None) => Err(Error::new_spanned(
            attr,
            "`fold` needs `update = <type>`, the type of its writes",
        )),
        (_, Some(update)) => Err(Error::new_spanned(update, "`update` goes only with `fold`")),
        (None, None) => Err(Error::new_spanned(
            attr,
            format!("`#[reducer]` names no reducer: {EXPECTED_REDUCER}"),
        )),
        (Some(Kind::Replace), None) => Ok(Reducer::Replace),
        (Some(Kind::Append), None) => Ok(Reducer::Append),
        (Some(Kind::Combine(op)), None) => Ok(Reducer::Combine(op)),
    }
}

/// Reports every attribute named `path` in `attrs` as misplaced, with
/// `message`.
fn reject(attrs: &[Attribute], path: &str, message: &str, errors: &mut Errors) {
    attrs
        .iter()
        .filter(|attr| attr.path().is_ident(path))
        .for_each(|attr| errors.push(Error::new_spanned(attr, message)));
}

/// The errors found so far, combined into one.
#[derive(Default)]
struct Errors(Option<Error>);

impl Errors {
    /// Adds `error` to the others.
    fn push(&mut self, error: Error) {
        match &mut self.0 {
            Some(errors) => errors.combine(error),
            None => self.0 = Some(error),
        }
    }

    /// Adds the error of `result`, if it is one.
    fn record(&mut self, result: syn::Result<()>) {
        result.err().into_iter().for_each(|error| self.push(error));
    }

    /// `Ok` if no error was found, or every error found, combined.
    fn finish(self) -> syn::Result<()> {
        self.0.map_or(Ok(()), Err)
    }
}

#[cfg(test)]
mod tests {
    //! Properties of parsing a derive input into a state: valid structs give
    //! the state they declare, and each malformed input gives its own error
    //! at the token it is about, wherever it appears and whatever surrounds
    //! it, all reported at once.

    use proptest::prelude::*;
    use test_strategy::{Arbitrary, proptest};

    use super::*;

    /// A reducer, with the operator and write type it holds, as text.
    fn describe(reducer: &Reducer) -> String {
        match reducer {
            Reducer::Replace => "replace".to_owned(),
            Reducer::Append => "append".to_owned(),
            Reducer::Combine(op) => format!("combine {}", op.to_token_stream()),
            Reducer::Fold { op, update } => format!(
                "fold {} over {}",
                op.to_token_stream(),
                update.to_token_stream()
            ),
        }
    }

    /// Every error parsing `source` gives, in order, as its message and the
    /// column its span starts at; `source` is one line, so the line is 1.
    fn errors(source: &str) -> Vec<(String, usize)> {
        syn::parse_str(source)
            .and_then(StateDef::parse)
            .err()
            .into_iter()
            .flatten()
            .map(|error| {
                let start = error.span().start();
                assert_eq!(start.line, 1, "{source}");
                (error.to_string(), start.column)
            })
            .collect()
    }

    /// The column at which `needle` first appears in `text`, plus `offset`.
    fn at(text: &str, needle: &str, offset: usize) -> usize {
        offset + text.find(needle).expect("the needle is in the text")
    }

    /// `head`, then `fields` separated by commas, then `}`: the source, and
    /// the column at which each field starts.
    fn layout(head: &str, fields: &[String]) -> (String, Vec<usize>) {
        let mut source = format!("{head} {{ ");
        let starts = fields
            .iter()
            .map(|field| {
                let start = source.len();
                source.push_str(field);
                source.push_str(", ");
                start
            })
            .collect();
        source.push('}');
        (source, starts)
    }

    /// Raw identifiers a field may be named, each a keyword.
    const KEYWORDS: [&str; 4] = ["type", "match", "loop", "struct"];

    /// The visibilities a field or state may have.
    const VISIBILITIES: [&str; 3] = ["", "pub ", "pub(crate) "];

    /// The generics a state may have: none, types, consts, defaults and a
    /// `where` clause.
    const GENERICS: [&str; 4] = [
        "",
        "<T>",
        "<const N: usize>",
        "<T: Clone = u8, U> where U: Send",
    ];

    /// A field's reducer, as an attribute writes it.
    #[derive(Debug, Clone, Copy, Arbitrary)]
    enum Written {
        /// No attribute: `replace`.
        Implicit,
        /// `#[reducer(replace)]`.
        Replace,
        /// `#[reducer(append)]`.
        Append,
        /// `#[reducer(combine = …)]`.
        Combine,
        /// `#[reducer(fold = …, update = …)]`.
        Fold,
    }

    impl Written {
        /// Every reducer, so each generated state holds them all.
        const ALL: [Self; 5] = [
            Self::Implicit,
            Self::Replace,
            Self::Append,
            Self::Combine,
            Self::Fold,
        ];

        /// The attribute, with a trailing space if there is one.
        fn attribute(self) -> &'static str {
            match self {
                Self::Implicit => "",
                Self::Replace => "#[reducer(replace)] ",
                Self::Append => "#[reducer(append)] ",
                Self::Combine => "#[reducer(combine = |t, v| *t += v)] ",
                Self::Fold => "#[reducer(fold = apply, update = Op)] ",
            }
        }

        /// The field's type.
        fn ty(self) -> &'static str {
            match self {
                Self::Append => "Vec<u8>",
                Self::Fold => "Set",
                Self::Implicit | Self::Replace | Self::Combine => "u8",
            }
        }

        /// The reducer the attribute parses into, as [`describe`] writes it.
        fn described(self) -> &'static str {
            match self {
                Self::Implicit | Self::Replace => "replace",
                Self::Append => "append",
                Self::Combine => "combine | t , v | * t += v",
                Self::Fold => "fold apply over Op",
            }
        }
    }

    /// A valid field: its reducer, name, visibility and attributes.
    #[derive(Debug, Clone, Arbitrary)]
    struct FieldSpec {
        /// Its reducer.
        written: Written,
        /// Whether it is named with a raw identifier.
        raw: bool,
        /// Its name's stem, when it is not raw.
        #[strategy("[a-z0-9_]{0,6}")]
        stem: String,
        /// Its visibility, from [`VISIBILITIES`].
        #[strategy(0..VISIBILITIES.len())]
        vis: usize,
        /// How many doc attributes it has.
        #[strategy(0_usize..3)]
        docs: usize,
        /// Whether it has an attribute that is neither a doc nor the derive's.
        other: bool,
    }

    impl FieldSpec {
        /// The field as written, as the `i`th field: a raw identifier from
        /// [`KEYWORDS`], or `f_<stem><i>`, so no two fields share a name.
        fn render(&self, i: usize) -> String {
            format!(
                "{}{}{}{}{}: {}",
                "#[doc = \"d\"] ".repeat(self.docs),
                if self.other { "#[serde(skip)] " } else { "" },
                self.written.attribute(),
                VISIBILITIES.get(self.vis).copied().unwrap_or_default(),
                self.ident(i),
                self.written.ty()
            )
        }

        /// The field's name, as the `i`th field.
        fn ident(&self, i: usize) -> String {
            if self.raw {
                format!("r#{}", self.channel(i))
            } else {
                self.channel(i)
            }
        }

        /// The field's channel name, as the `i`th field: its name without
        /// `r#`.
        fn channel(&self, i: usize) -> String {
            if self.raw {
                KEYWORDS
                    .get(i % KEYWORDS.len())
                    .copied()
                    .unwrap_or_default()
                    .to_owned()
            } else {
                format!("f_{}{i}", self.stem)
            }
        }
    }

    /// Valid fields: one per reducer, then up to four more, shuffled.
    fn fields() -> impl Strategy<Value = Vec<FieldSpec>> {
        (
            Written::ALL
                .map(|written| any::<FieldSpec>().prop_map(move |f| FieldSpec { written, ..f }))
                .to_vec(),
            prop::collection::vec(any::<FieldSpec>(), 0..=4),
        )
            .prop_map(|(all, extra)| all.into_iter().chain(extra).collect::<Vec<_>>())
            .prop_shuffle()
    }

    // --- StateDef::parse -----------------------------------------------------

    /// A valid state, with any generics, visibility, name for its update, and
    /// fields, parses into the state it declares: each field a channel, in
    /// order, named without `r#`, with its reducer, visibility, type and doc
    /// attributes, and nothing else.
    #[proptest]
    fn a_valid_state_parses_into_what_it_declares(
        #[strategy(fields())] fields: Vec<FieldSpec>,
        #[strategy(0..VISIBILITIES.len())] vis: usize,
        #[strategy("[A-Z][a-z]{0,6}")] rename: String,
    ) {
        // Render each field as source text once; the index makes every name
        // unique.
        let rendered: Vec<String> = fields
            .iter()
            .enumerate()
            .map(|(i, f)| f.render(i))
            .collect();
        let vis = VISIBILITIES.get(vis).copied().unwrap_or_default();
        // Walk every generics shape, with and without a rename, so each one
        // is checked on every run rather than by luck.
        for (generics, rename) in GENERICS
            .into_iter()
            .flat_map(|generics| [None, Some(rename.as_str())].map(|rename| (generics, rename)))
        {
            let attribute = rename.map(|name| format!("#[state(update = {name})] "));
            let head = format!(
                "{}{vis}struct S{generics}",
                attribute.as_deref().unwrap_or_default()
            );
            let (source, _) = layout(&head, &rendered);
            // The input is valid by construction, so any error is a bug.
            let def = syn::parse_str(&source)
                .and_then(StateDef::parse)
                .expect("the state parses");

            // The struct itself: name, visibility, update name and generics.
            // syn prints `pub(crate)` as `pub (crate)`, hence the `replace`.
            prop_assert_eq!(def.ident.to_string(), "S");
            prop_assert_eq!(
                def.vis.to_token_stream().to_string(),
                vis.trim().replace('(', " (")
            );
            prop_assert_eq!(def.update.to_string(), rename.unwrap_or("SUpdate"));
            // The expected parameters come from parsing the generics on their
            // own; the `where` clause is not part of `params`, so it is cut
            // off here and checked separately.
            let declared: Generics =
                syn::parse_str(generics.split(" where").next().unwrap_or_default())
                    .expect("the generics parse");
            prop_assert_eq!(
                def.generics.params.to_token_stream().to_string(),
                declared.params.to_token_stream().to_string()
            );
            prop_assert_eq!(
                def.generics.where_clause.is_some(),
                generics.contains("where")
            );

            // Each channel as (name, reducer, visibility, type, doc count),
            // first as parsed, then as the specs declare it. Comparing the
            // two lists checks every field became a channel, in order, with
            // `r#` dropped from its name and its reducer, visibility, type
            // and docs kept. Types go through syn on both sides, so they
            // print alike (`Vec < u8 >`).
            let got: Vec<(String, String, String, String, usize)> = def
                .channels
                .iter()
                .map(|c| {
                    (
                        c.name.clone(),
                        describe(&c.reducer),
                        c.vis.to_token_stream().to_string(),
                        c.ty.to_token_stream().to_string(),
                        c.docs.len(),
                    )
                })
                .collect();
            let expected: Vec<(String, String, String, String, usize)> = fields
                .iter()
                .enumerate()
                .map(|(i, f)| {
                    let vis = VISIBILITIES.get(f.vis).copied().unwrap_or_default();
                    let ty: Type = syn::parse_str(f.written.ty()).expect("a type");
                    (
                        f.channel(i),
                        f.written.described().to_owned(),
                        vis.trim().replace('(', " ("),
                        ty.to_token_stream().to_string(),
                        f.docs,
                    )
                })
                .collect();
            prop_assert_eq!(got, expected);
            // The doc count alone would miss a `#[serde]` or `#[reducer]`
            // kept in place of a doc; the generator copies `docs` onto the
            // update's slots, so only `#[doc]` may be there.
            prop_assert!(
                def.channels
                    .iter()
                    .flat_map(|c| &c.docs)
                    .all(|a| a.path().is_ident("doc"))
            );
        }
    }

    /// A struct with no fields parses, with no channels.
    #[test]
    fn a_struct_with_no_fields_has_no_channels() {
        let def = syn::parse_str("struct S {}")
            .and_then(StateDef::parse)
            .expect("parses");
        assert!(def.channels.is_empty());
    }

    // --- errors --------------------------------------------------------------

    /// A malformed input: the text, the token in it the error points at, and
    /// the start of the message, if the `derive` writes it rather than `syn`.
    type Broken = (&'static str, &'static str, Option<&'static str>);

    /// A field's malformed attributes and names, one entry per error class.
    /// Each is written before a field's name, except where the name is the
    /// error.
    const BROKEN_FIELDS: [Broken; 24] = [
        (
            "#[reducer(sum)] x",
            "sum",
            Some("unknown reducer: expected"),
        ),
        (
            "#[reducer(a::b)] x",
            "a::b",
            Some("unknown reducer: expected"),
        ),
        (
            "#[reducer(append)] #[reducer(replace)] x",
            "#[reducer(replace",
            Some("duplicate `#[reducer]`"),
        ),
        (
            "#[reducer(append, replace)] x",
            "replace",
            Some("a field has one reducer"),
        ),
        ("#[reducer()] x", "#", Some("`#[reducer]` names no reducer")),
        ("#[reducer] x", "reducer", None),
        (
            "#[reducer(append = x)] x",
            "append",
            Some("`append` takes no value"),
        ),
        (
            "#[reducer(replace = x)] x",
            "replace",
            Some("`replace` takes no value"),
        ),
        (
            "#[reducer(combine)] x",
            "combine",
            Some("`combine` needs an operator"),
        ),
        ("#[reducer(combine = )] x", ")", None),
        (
            "#[reducer(fold, update = Op)] x",
            "fold",
            Some("`fold` needs an operator"),
        ),
        ("#[reducer(fold = , update = Op)] x", ",", None),
        (
            "#[reducer(fold = f, update)] x",
            "update",
            Some("`update` needs a type"),
        ),
        ("#[reducer(fold = f, update = 1)] x", "1", None),
        ("#[reducer(fold = f)] x", "#", Some("`fold` needs `update")),
        (
            "#[reducer(update = Op)] x",
            "Op",
            Some("`update` goes only with `fold`"),
        ),
        (
            "#[reducer(append, update = Op)] x",
            "Op",
            Some("`update` goes only with `fold`"),
        ),
        (
            "#[reducer(combine = f, update = Op)] x",
            "Op",
            Some("`update` goes only with `fold`"),
        ),
        (
            "#[reducer(fold = f, update = A, update = B)] x",
            "update = B",
            Some("duplicate `update`"),
        ),
        (
            "#[state(update = U)] x",
            "#",
            Some("`#[state]` goes on the struct"),
        ),
        (
            "default",
            "default",
            Some("a state cannot have a field named `default`"),
        ),
        (
            "x: Vec<Self>",
            "Self",
            Some("name the state instead of `Self`"),
        ),
        (
            "x: Option<(u8, [Box<Self>; 1])>",
            "Self",
            Some("name the state instead of `Self`"),
        ),
        (
            "#[reducer(fold = f, update = Box<Self>)] x",
            "Self",
            Some("name the state instead of `Self`"),
        ),
    ];

    /// The struct's malformed attributes, one entry per error class, each
    /// written before `struct`.
    const BROKEN_STATES: [Broken; 8] = [
        ("#[state(name = N)]", "name", Some("unknown `#[state]` key")),
        (
            "#[state(update = A, update = B)]",
            "update = B",
            Some("duplicate `update`"),
        ),
        (
            "#[state(update = A)] #[state(update = B)]",
            "update = B",
            Some("duplicate `update`"),
        ),
        (
            "#[state(update = a::B)]",
            "a::B",
            Some("the update type's name is one identifier"),
        ),
        ("#[state()]", "#", Some("`#[state]` names no key")),
        ("#[state(update)]", "update", Some("`update` needs a name")),
        ("#[state(update = 1)]", "1", None),
        (
            "#[reducer(append)]",
            "#",
            Some("`#[reducer]` goes on a field"),
        ),
    ];

    /// A broken field's declaration: its text, with a type unless the text
    /// gives one.
    fn broken_field(text: &str) -> String {
        if text.contains(": ") {
            text.to_owned()
        } else {
            format!("{text}: u8")
        }
    }

    /// The columns of `errors`, and whether each message starts with
    /// `message`, when the derive writes one.
    fn columns_and_wording(
        errors: &[(String, usize)],
        message: Option<&str>,
    ) -> (Vec<usize>, bool) {
        let columns = errors.iter().map(|(_, column)| *column).collect();
        let worded = errors
            .iter()
            .all(|(got, _)| message.is_none_or(|m| got.starts_with(m)));
        (columns, worded)
    }

    /// Each malformed field gives exactly its own error, at its token,
    /// wherever it is among valid fields.
    #[proptest]
    fn each_malformed_field_gives_its_own_error(
        #[strategy(fields())] fields: Vec<FieldSpec>,
        #[strategy(0..=#fields.len())] position: usize,
    ) {
        for broken in BROKEN_FIELDS {
            let mut rendered: Vec<String> = fields
                .iter()
                .enumerate()
                .map(|(i, f)| f.render(i))
                .collect();
            rendered.insert(position, broken_field(broken.0));
            let (source, starts) = layout("struct S", &rendered);
            let errors = errors(&source);
            let start = starts.get(position).copied().unwrap_or_default();
            let (text, needle, message) = broken;
            let expected = (vec![at(text, needle, start)], true);
            prop_assert_eq!(
                columns_and_wording(&errors, message),
                expected,
                "{}: {:?}",
                source,
                errors
            );
        }
    }

    /// Each malformed struct attribute gives exactly its own error, at its
    /// token, whatever the fields.
    #[proptest]
    fn each_malformed_state_attribute_gives_its_own_error(
        #[strategy(fields())] fields: Vec<FieldSpec>,
    ) {
        let rendered: Vec<String> = fields
            .iter()
            .enumerate()
            .map(|(i, f)| f.render(i))
            .collect();
        for broken in BROKEN_STATES {
            let (source, _) = layout(&format!("{} struct S", broken.0), &rendered);
            let errors = errors(&source);
            let (text, needle, message) = broken;
            let expected = (vec![at(text, needle, 0)], true);
            prop_assert_eq!(
                columns_and_wording(&errors, message),
                expected,
                "{}: {:?}",
                source,
                errors
            );
        }
    }

    /// Every malformed field, in any order among valid ones, is reported at
    /// once, in source order, after a malformed struct attribute and every
    /// lifetime parameter.
    #[proptest]
    fn every_error_is_reported_at_once(
        #[strategy(fields())] fields: Vec<FieldSpec>,
        #[strategy(Just((0..BROKEN_FIELDS.len()).collect::<Vec<usize>>()).prop_shuffle())]
        order: Vec<usize>,
        #[strategy(1_usize..=3)] lifetimes: usize,
    ) {
        let lifetimes: Vec<String> = (0..lifetimes).map(|i| format!("'a{i}")).collect();
        let head = format!("#[state(name = N)] struct S<{}>", lifetimes.join(", "));
        let mut declared: Vec<(String, Option<Broken>)> = fields
            .iter()
            .enumerate()
            .map(|(i, f)| (f.render(i), None))
            .collect();
        for (j, broken) in order
            .iter()
            .filter_map(|&i| BROKEN_FIELDS.get(i))
            .enumerate()
        {
            let position = (j * 2).min(declared.len());
            declared.insert(position, (broken_field(broken.0), Some(*broken)));
        }
        let texts: Vec<String> = declared.iter().map(|(text, _)| text.clone()).collect();
        let (source, starts) = layout(&head, &texts);
        let mut expected = vec![at(&head, "name", 0)];
        expected.extend(lifetimes.iter().map(|lifetime| at(&head, lifetime, 0)));
        expected.extend(
            declared
                .iter()
                .zip(starts)
                .filter_map(|((text, broken), start)| {
                    broken.map(|(_, needle, _)| at(text, needle, start))
                }),
        );
        let columns: Vec<usize> = errors(&source)
            .into_iter()
            .map(|(_, column)| column)
            .collect();
        prop_assert_eq!(columns, expected, "{}", source);
    }

    /// Only a struct with named fields is accepted: an enum, a union, a
    /// tuple struct or a unit struct is an error at its keyword.
    #[proptest]
    fn only_a_struct_with_named_fields_is_accepted(
        #[strategy(0..VISIBILITIES.len())] vis: usize,
        #[strategy("[A-Z][a-z]{0,6}")] name: String,
    ) {
        let vis = VISIBILITIES.get(vis).copied().unwrap_or_default();
        for (shape, keyword) in [
            ("enum {} { A }", "enum"),
            ("union {} { a: u8 }", "union"),
            ("struct {}(u8);", "struct"),
            ("struct {};", "struct"),
        ] {
            let source = format!("{vis}{}", shape.replace("{}", &name));
            let errors = errors(&source);
            prop_assert_eq!(errors.len(), 1, "{}", source);
            let message = "`State` can only be derived for a struct with named fields";
            prop_assert_eq!(errors, [(message.to_owned(), at(&source, keyword, 0))]);
        }
    }
}
