//! The model of a `#[derive(Route)]` input: the enum and each variant's key,
//! parsed from the variants and their `#[route]` attributes.
//!
//! Parsing gathers every error it finds, each spanned on the input it is
//! about, so one compile reports them all.

use std::collections::HashMap;

use proc_macro2::Span;
use syn::ext::IdentExt as _;
use syn::{Attribute, Data, DeriveInput, Error, Fields, Generics, Ident, LitStr};

use crate::errors::{Errors, reject};

/// A route enum, as the derive sees it.
pub(super) struct RouteDef {
    /// The enum's name.
    pub(super) ident: Ident,
    /// The enum's generics.
    pub(super) generics: Generics,
    /// The variants, in declaration order.
    pub(super) variants: Vec<Variant>,
}

impl RouteDef {
    /// Parses a derive input into a route enum.
    ///
    /// # Errors
    ///
    /// Returns every problem found in the input, combined into one error.
    pub(super) fn parse(input: DeriveInput) -> syn::Result<Self> {
        let mut errors = Errors::default();
        reject(
            &input.attrs,
            "route",
            "`#[route]` goes on a variant, not on the enum",
            &mut errors,
        );
        let variants: Vec<Variant> = enum_variants(input.data, &mut errors)
            .into_iter()
            .map(|variant| Variant::parse(variant, &mut errors))
            .collect();
        shared_keys(&variants, &mut errors);
        errors.finish().map(|()| Self {
            ident: input.ident,
            generics: input.generics,
            variants,
        })
    }
}

/// The variants of an enum; anything else is an error, and gives none.
fn enum_variants(data: Data, errors: &mut Errors) -> Vec<syn::Variant> {
    let span = match data {
        Data::Enum(data) => return data.variants.into_iter().collect(),
        Data::Struct(data) => data.struct_token.span,
        Data::Union(data) => data.union_token.span,
    };
    errors.push(Error::new(
        span,
        "`Route` can only be derived for an enum whose variants have no fields",
    ));
    Vec::new()
}

/// Reports every key two variants share, at the later variant's key.
fn shared_keys(variants: &[Variant], errors: &mut Errors) {
    let mut first: HashMap<&str, &Ident> = HashMap::new();
    for variant in variants {
        if let Some(owner) = first.insert(&variant.key, &variant.ident) {
            first.insert(&variant.key, owner);
            errors.push(Error::new(
                variant.key_span,
                format!(
                    "the key {:?} is already `{owner}`'s: two variants cannot share a key",
                    variant.key
                ),
            ));
        }
    }
}

/// One variant of the enum, which is one key.
pub(super) struct Variant {
    /// The variant's name.
    pub(super) ident: Ident,
    /// The variant's key: its name in snake case, or its `#[route(key)]`.
    pub(super) key: String,
    /// Where the key comes from: the `#[route(key)]` string, or the name.
    key_span: Span,
}

impl Variant {
    /// Parses one variant: its key, and that it has no fields.
    fn parse(variant: syn::Variant, errors: &mut Errors) -> Self {
        if !matches!(variant.fields, Fields::Unit) {
            errors.push(Error::new_spanned(
                &variant.fields,
                "a route variant cannot have fields: it stands for one key",
            ));
        }
        let (key, key_span) = key(&variant.attrs, errors).unwrap_or_else(|| {
            (
                snake_case(&variant.ident.unraw().to_string()),
                variant.ident.span(),
            )
        });
        Self {
            ident: variant.ident,
            key,
            key_span,
        }
    }
}

/// The message for a `key` without a string.
const EXPECTED_KEY: &str = "`key` needs a string: `key = \"..\"`";

/// The key a variant's `#[route(key = "..")]` gives, with its span, if it
/// gives one.
fn key(attrs: &[Attribute], errors: &mut Errors) -> Option<(String, Span)> {
    let mut key = None;
    for attr in attrs.iter().filter(|attr| attr.path().is_ident("route")) {
        let mut keyed = false;
        let parsed = attr.parse_nested_meta(|meta| {
            keyed = true;
            if !meta.path.is_ident("key") {
                return Err(meta.error("unknown `#[route]` key: expected `key = \"..\"`"));
            }
            let value = meta.value().map_err(|_| meta.error(EXPECTED_KEY))?;
            let lit: LitStr = value
                .parse()
                .map_err(|error| Error::new(error.span(), EXPECTED_KEY))?;
            if key.replace((lit.value(), lit.span())).is_some() {
                return Err(meta.error("duplicate `key`: a variant has one key"));
            }
            Ok(())
        });
        errors.record(parsed.and_then(|()| {
            if keyed {
                Ok(())
            } else {
                Err(Error::new_spanned(
                    attr,
                    "`#[route]` names no key: expected `key = \"..\"`",
                ))
            }
        }));
    }
    key
}

/// `name` in snake case: an `_` goes before an uppercase character that
/// follows a lowercase letter or a digit, or that follows an uppercase one
/// and precedes a lowercase one, then everything is lowercased. Existing
/// `_` are kept, so `Tools` gives `tools`, `HTTPRequest` `http_request`,
/// `V2Beta` `v2_beta`, and `Über` `über`.
pub(super) fn snake_case(name: &str) -> String {
    let chars: Vec<char> = name.chars().collect();
    let mut snake = String::with_capacity(name.len() + 4);
    for (index, &c) in chars.iter().enumerate() {
        if c.is_uppercase() {
            let before = index.checked_sub(1).and_then(|before| chars.get(before));
            let after = chars.get(index + 1);
            let after_word = before.is_some_and(|b| b.is_lowercase() || b.is_ascii_digit());
            let ends_acronym =
                before.is_some_and(|b| b.is_uppercase()) && after.is_some_and(|a| a.is_lowercase());
            if after_word || ends_acronym {
                snake.push('_');
            }
            snake.extend(c.to_lowercase());
        } else {
            snake.push(c);
        }
    }
    snake
}

#[cfg(test)]
mod tests {
    //! Properties of parsing a derive input into a route enum: valid enums
    //! give their keys, and each malformed input gives its own error at the
    //! token it is about, all reported at once.

    use proptest::prelude::*;
    use test_strategy::{Arbitrary, proptest};

    use super::*;

    /// Every error parsing `source` gives, in order, as its message and the
    /// column its span starts at; `source` is one line.
    fn errors(source: &str) -> Vec<(String, usize)> {
        syn::parse_str(source)
            .and_then(RouteDef::parse)
            .err()
            .into_iter()
            .flatten()
            .map(|error| (error.to_string(), error.span().start().column))
            .collect()
    }

    /// The column at which `needle` first appears in `text`, after `from`.
    fn at(text: &str, needle: &str, from: usize) -> usize {
        from + text
            .get(from..)
            .and_then(|rest| rest.find(needle))
            .expect("the needle is in the text")
    }

    // --- snake_case ----------------------------------------------------------

    /// The kinds of word a variant's name is built from.
    #[derive(Debug, Clone, Copy, Arbitrary)]
    enum Word {
        /// A capital, then lowercase letters: `Tools`.
        Capital(#[strategy(0..4_usize)] usize),
        /// Capitals only: `HTTP`.
        Acronym(#[strategy(0..3_usize)] usize),
        /// Letters ending in a digit: `V2`.
        Numbered(#[strategy(0..3_usize)] usize),
    }

    impl Word {
        /// The word, as written in the name.
        fn text(self) -> &'static str {
            match self {
                Self::Capital(i) => ["Tools", "Done", "Über", "Request"][i],
                Self::Acronym(i) => ["HTTP", "IO", "URL"][i],
                Self::Numbered(i) => ["V2", "Gpt4", "X9"][i],
            }
        }
    }

    /// Words a name is built from, with no acronym followed by anything but
    /// a capitalised word: an acronym run into another word has no boundary
    /// to find. Every kind of word, and an acronym that needs fixing, come
    /// first on every case, then random ones.
    fn words() -> impl Strategy<Value = Vec<Word>> {
        let every_kind = [
            Word::Capital(0),
            Word::Acronym(1),
            Word::Acronym(0),
            Word::Capital(1),
            Word::Numbered(2),
        ];
        prop::collection::vec(any::<Word>(), 0..4).prop_map(move |extra| {
            let words: Vec<Word> = every_kind.into_iter().chain(extra).collect();
            let mut fixed = words.clone();
            for (index, pair) in words.windows(2).enumerate() {
                if let [Word::Acronym(_), Word::Acronym(_) | Word::Numbered(_)] = pair {
                    fixed[index + 1] = Word::Capital(index % 4);
                }
            }
            fixed
        })
    }

    /// A name made of words, run together or separated by `_`, is keyed by
    /// the words in lowercase, joined by `_`.
    #[proptest]
    fn names_are_keyed_by_their_words(#[strategy(words())] words: Vec<Word>) {
        let name: Vec<&str> = words.iter().map(|word| word.text()).collect();
        let key: Vec<String> = name.iter().map(|word| word.to_lowercase()).collect();
        for separator in ["", "_"] {
            prop_assert_eq!(snake_case(&name.join(separator)), key.join("_"));
        }
    }

    /// Snake case only ever adds `_`: without them, the key is the name with
    /// every uppercase character lowercased and nothing else changed, in
    /// order, whatever the name. An uppercase and a lowercase letter lead
    /// every case.
    #[proptest]
    fn snake_case_only_adds_underscores(text: String) {
        let name = format!("Ab{text}");
        let without = |text: &str| -> String { text.chars().filter(|&c| c != '_').collect() };
        let lowered: String = name
            .chars()
            .flat_map(|c| {
                if c.is_uppercase() {
                    c.to_lowercase().collect::<Vec<char>>()
                } else {
                    vec![c]
                }
            })
            .collect();
        prop_assert_eq!(without(&snake_case(&name)), without(&lowered));
    }

    /// A name with no uppercase character is its own key, whatever else it
    /// holds.
    #[proptest]
    fn a_name_without_capitals_is_its_own_key(text: String) {
        let name: String = format!("a_1{text}")
            .chars()
            .filter(|c| !c.is_uppercase())
            .collect();
        prop_assert_eq!(snake_case(&name), name);
    }

    /// The documented examples.
    #[test]
    fn the_documented_examples_hold() {
        for (name, key) in [
            ("Tools", "tools"),
            ("HTTPRequest", "http_request"),
            ("V2Beta", "v2_beta"),
            ("Über", "über"),
            ("already_snake", "already_snake"),
        ] {
            assert_eq!(snake_case(name), key);
        }
    }

    // --- RouteDef::parse -----------------------------------------------------

    /// A valid variant: its name's words, whether it is raw or has a
    /// discriminant, and whether it overrides its key.
    #[derive(Debug, Clone, Arbitrary)]
    struct VariantSpec {
        /// The words of its name.
        #[strategy(words())]
        words: Vec<Word>,
        /// Whether it is written as a raw identifier.
        raw: bool,
        /// Whether it has a discriminant.
        discriminant: bool,
        /// Its `#[route(key)]`, if any.
        #[strategy(prop::option::of("[a-z ]{0,6}"))]
        key: Option<String>,
    }

    /// Variants: one raw, with a discriminant and its own key, and one with
    /// none of these, on every case, then up to three random ones, shuffled.
    fn variants() -> impl Strategy<Value = Vec<VariantSpec>> {
        (
            any::<VariantSpec>(),
            any::<VariantSpec>(),
            prop::collection::vec(any::<VariantSpec>(), 0..3),
        )
            .prop_map(|(full, bare, extra)| {
                let full = VariantSpec {
                    raw: true,
                    discriminant: true,
                    key: Some(full.key.unwrap_or_default()),
                    ..full
                };
                let bare = VariantSpec {
                    raw: false,
                    discriminant: false,
                    key: None,
                    ..bare
                };
                [full, bare].into_iter().chain(extra).collect::<Vec<_>>()
            })
            .prop_shuffle()
    }

    /// A valid enum, with any variants, generics and discriminants, parses
    /// into its variants in order, each keyed by its override or its name in
    /// snake case.
    #[proptest]
    fn a_valid_enum_parses_into_its_keys(#[strategy(variants())] specs: Vec<VariantSpec>) {
        for generics in ["", "<const N: usize>"] {
            let names: Vec<String> = specs
                .iter()
                .enumerate()
                .map(|(i, spec)| {
                    format!(
                        "{}{i}",
                        spec.words.iter().map(|w| w.text()).collect::<String>()
                    )
                })
                .collect();
            let variants: Vec<String> = specs
                .iter()
                .zip(&names)
                .enumerate()
                .map(|(i, (spec, name))| {
                    format!(
                        "{}{}{name}{}",
                        spec.key
                            .as_ref()
                            .map(|key| format!("#[route(key = \"{key}{i}\")] "))
                            .unwrap_or_default(),
                        if spec.raw { "r#" } else { "" },
                        if spec.discriminant { " = 1" } else { "" },
                    )
                })
                .collect();
            let source = format!("enum E{generics} {{ {} }}", variants.join(", "));
            let def = syn::parse_str(&source)
                .and_then(RouteDef::parse)
                .expect("the enum parses");
            let parsed: Vec<(String, String)> = def
                .variants
                .iter()
                .map(|v| (v.ident.unraw().to_string(), v.key.clone()))
                .collect();
            let expected: Vec<(String, String)> = specs
                .iter()
                .zip(&names)
                .enumerate()
                .map(|(i, (spec, name))| {
                    let key = spec
                        .key
                        .as_ref()
                        .map_or_else(|| snake_case(name), |key| format!("{key}{i}"));
                    (name.clone(), key)
                })
                .collect();
            prop_assert_eq!(parsed, expected);
            prop_assert_eq!(def.generics.params.len(), usize::from(!generics.is_empty()));
        }
    }

    /// The message for a variant with fields.
    const FIELDS: &str = "a route variant cannot have fields: it stands for one key";

    /// Malformed variants, each with its message and the text its error
    /// points at. `{i}` stands for the variant's position, which keeps its
    /// name and keys its own.
    const BROKEN: [(&str, &str, &str); 7] = [
        ("B{i}(u8)", FIELDS, "(u8)"),
        ("B{i} { x: u8 }", FIELDS, "{ x"),
        (
            "#[route(name = \"b\")] B{i}",
            "unknown `#[route]` key: expected `key = \"..\"`",
            "name",
        ),
        ("#[route(key)] B{i}", EXPECTED_KEY, "key"),
        ("#[route(key = 1)] B{i}", EXPECTED_KEY, "1"),
        (
            "#[route(key = \"b{i}\", key = \"c{i}\")] B{i}",
            "duplicate `key`: a variant has one key",
            "key = \"c",
        ),
        (
            "#[route()] B{i}",
            "`#[route]` names no key: expected `key = \"..\"`",
            "#[route()]",
        ),
    ];

    /// Variants, each malformed as the `BROKEN` row it names or valid if it
    /// names none: every row and a valid variant on every case, then up to
    /// five random ones, shuffled.
    fn broken_mix() -> impl Strategy<Value = Vec<Option<usize>>> {
        prop::collection::vec(prop::option::of(0..BROKEN.len()), 0..6)
            .prop_map(|extra| {
                (0..BROKEN.len())
                    .map(Some)
                    .chain([None])
                    .chain(extra)
                    .collect::<Vec<_>>()
            })
            .prop_shuffle()
    }

    /// Any mix of valid and malformed variants, any of them repeated, with
    /// or without `#[route]` on the enum, gives exactly the errors of what is
    /// malformed, all at once, in source order, each at its own token.
    #[proptest]
    fn every_malformed_part_gives_its_own_error_in_order(
        #[strategy(broken_mix())] parts: Vec<Option<usize>>,
    ) {
        for attr in ["", "#[route(key = \"a\")] "] {
            let mut source = format!("{attr}enum E {{ ");
            let mut expected = Vec::new();
            if !attr.is_empty() {
                expected.push((
                    "`#[route]` goes on a variant, not on the enum".to_owned(),
                    0,
                ));
            }
            for (i, part) in parts.iter().enumerate() {
                // A valid variant, or the row's template and its error.
                let (template, error) = part.map_or(("V{i}", None), |row| {
                    let (template, message, needle) = BROKEN[row];
                    (template, Some((message, needle)))
                });
                let start = source.len();
                source.push_str(&template.replace("{i}", &i.to_string()));
                source.push_str(", ");
                expected.extend(
                    error.map(|(message, needle)| (message.to_owned(), at(&source, needle, start))),
                );
            }
            source.push('}');
            prop_assert_eq!(errors(&source), expected, "{}", source);
        }
    }

    /// Ways to write a variant, each with the key it gets, its name, and the
    /// text a shared-key error points at: its `#[route(key)]` string, or its
    /// name when the key comes from the name. `{i}` stands for the variant's
    /// position.
    const SPELLINGS: [(&str, &str, &str, &str); 6] = [
        ("HttpRequest", "http_request", "HttpRequest", "HttpRequest"),
        ("HTTPRequest", "http_request", "HTTPRequest", "HTTPRequest"),
        (
            "#[route(key = \"http_request\")] K{i}",
            "http_request",
            "K{i}",
            "\"http_request\"",
        ),
        ("Tools", "tools", "Tools", "Tools"),
        (
            "#[route(key = \"tools\")] K{i}",
            "tools",
            "K{i}",
            "\"tools\"",
        ),
        ("#[route(key = \"done\")] K{i}", "done", "K{i}", "\"done\""),
    ];

    /// Variants as `SPELLINGS` rows: three that share a key on every case,
    /// then up to five random ones, shuffled.
    fn sharing() -> impl Strategy<Value = Vec<usize>> {
        prop::collection::vec(0..SPELLINGS.len(), 0..6)
            .prop_map(|extra| [0, 1, 2].into_iter().chain(extra).collect::<Vec<_>>())
            .prop_shuffle()
    }

    /// Every variant whose key an earlier one already has, written or
    /// derived from its name, is an error at its key, naming the first
    /// variant to have it, however many share it.
    #[proptest]
    fn a_shared_key_is_an_error_naming_its_first_owner(#[strategy(sharing())] rows: Vec<usize>) {
        let mut source = "enum E { ".to_owned();
        let mut expected = Vec::new();
        for (i, &row) in rows.iter().enumerate() {
            let (template, key, _, needle) = SPELLINGS[row];
            let start = source.len();
            source.push_str(&template.replace("{i}", &i.to_string()));
            source.push_str(", ");
            // The first variant with the same key, if it is not this one.
            let owner = rows
                .iter()
                .position(|&other| SPELLINGS[other].1 == key)
                .filter(|&first| first < i);
            expected.extend(owner.map(|first| {
                let name = SPELLINGS[rows[first]].2.replace("{i}", &first.to_string());
                (
                    format!(
                        "the key {key:?} is already `{name}`'s: two variants cannot share a key"
                    ),
                    at(&source, needle, start),
                )
            }));
        }
        source.push('}');
        prop_assert_eq!(errors(&source), expected, "{}", source);
    }

    /// A struct of any shape or a union, with any number of fields, with or
    /// without generics and other attributes, is one error at its keyword.
    /// No fields are tried on every case, beside some.
    #[proptest]
    fn only_an_enum_takes_the_derive(#[strategy(1..4_usize)] count: usize) {
        let message = "`Route` can only be derived for an enum whose variants have no fields";
        for count in [0, count] {
            let named: Vec<String> = (0..count).map(|i| format!("a{i}: u8")).collect();
            let named = named.join(", ");
            let unnamed = vec!["u8"; count].join(", ");
            for attrs in ["", "#[allow(dead_code)] #[doc = \"x\"] "] {
                for generics in ["", "<T>"] {
                    for item in [
                        format!("struct S{generics};"),
                        format!("struct S{generics}({unnamed});"),
                        format!("struct S{generics} {{ {named} }}"),
                        format!("union U{generics} {{ {named} }}"),
                    ] {
                        let source = format!("{attrs}{item}");
                        prop_assert_eq!(
                            errors(&source),
                            vec![(message.to_owned(), attrs.len())],
                            "{}",
                            source
                        );
                    }
                }
            }
        }
    }

    /// Every `#[route]` on the enum is an error at its own attribute,
    /// whatever it holds, and other attributes on the enum are not; a bare
    /// `#[route]` and another attribute lead every case.
    #[proptest]
    fn route_on_the_enum_is_an_error_at_each_attribute(
        /// Each attribute: a `#[route]` holding the given items, or another
        /// attribute.
        #[strategy(prop::collection::vec(
            prop::option::of(prop::collection::vec(
                prop::sample::select(vec!["key = \"a\"", "x", "key = 1", "b(c)"]),
                0..3,
            )),
            0..4,
        ))]
        attrs: Vec<Option<Vec<&'static str>>>,
    ) {
        let mut source = String::new();
        let mut expected = Vec::new();
        for attr in [Some(Vec::new()), None].into_iter().chain(attrs) {
            let start = source.len();
            let route = attr.map(|items| format!("#[route({})] ", items.join(", ")));
            expected.extend(route.as_ref().map(|_| {
                (
                    "`#[route]` goes on a variant, not on the enum".to_owned(),
                    start,
                )
            }));
            source.push_str(&route.unwrap_or_else(|| "#[allow(dead_code)] ".to_owned()));
        }
        source.push_str("enum E { A, B }");
        prop_assert_eq!(errors(&source), expected, "{}", source);
    }
}
