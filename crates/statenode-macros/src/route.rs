//! `#[derive(Route)]`: parses the enum into a [`RouteDef`], then generates
//! its `Route` implementation.

mod generate;
mod model;

use proc_macro2::TokenStream;
use syn::DeriveInput;

use self::model::RouteDef;

/// Expands `#[derive(Route)]` on `input`: the generated impl, or the
/// compilation errors that explain why there is none.
pub(crate) fn derive(input: TokenStream) -> TokenStream {
    syn::parse2::<DeriveInput>(input)
        .and_then(RouteDef::parse)
        .map_or_else(
            |error| error.to_compile_error(),
            |def| generate::route(&def),
        )
}

#[cfg(test)]
mod tests {
    //! Tests for the derive's entry point: valid input expands, and any
    //! input, however malformed, gives code or compile errors, never a panic.

    use proptest::prelude::*;
    use quote::quote;
    use test_strategy::proptest;

    use super::*;

    /// Whether `output` reports compile errors instead of generated code.
    fn is_error(output: &TokenStream) -> bool {
        output.to_string().contains("compile_error")
    }

    // --- derive --------------------------------------------------------------

    /// A valid enum expands to an impl, which parses.
    #[test]
    fn a_valid_enum_expands() {
        let output = derive(quote!(
            enum Next {
                Tools,
                Done,
            }
        ));
        assert!(!is_error(&output));
        assert!(syn::parse2::<syn::File>(output).is_ok());
    }

    /// Input that is not an item, and an item the derive rejects; both
    /// expand to compile errors.
    #[test]
    fn invalid_input_expands_to_compile_errors() {
        assert!(is_error(&derive(quote!(
            fn f() {}
        ))));
        assert!(is_error(&derive(quote!(
            struct S;
        ))));
    }

    /// Fragments that malformed attribute arguments are built from: the
    /// keyword, punctuation, and values of each kind, each balanced, so any
    /// sequence of them lexes.
    const FRAGMENTS: [&str; 9] = ["key", "name", "=", ",", "x", "1", "a::b", "()", "\"s\""];

    /// Attribute arguments every run tries, covering each malformed shape:
    /// nothing, a lone key, a dangling `=`, a value of the wrong kind, an
    /// unknown key, and a repeated key.
    const SHAPES: [&str; 8] = [
        "",
        "key",
        "key =",
        "key = 1",
        "key = x",
        "= \"s\"",
        "name = \"a\"",
        "key = \"a\", key = \"b\"",
    ];

    /// Any arguments to `#[route]`, on a variant or on the enum, give either
    /// code that parses or compile errors, never a panic.
    #[proptest]
    fn malformed_attributes_never_panic(
        #[strategy(prop::collection::vec(prop::sample::select(FRAGMENTS.to_vec()), 0..8))]
        tokens: Vec<&'static str>,
    ) {
        let random = tokens.join(" ");
        for arguments in SHAPES.into_iter().chain([random.as_str()]) {
            for source in [
                format!("enum E {{ #[route({arguments})] A, B }}"),
                format!("#[route({arguments})] enum E {{ A }}"),
            ] {
                let input: TokenStream = source.parse().expect("the fragments lex");
                let output = derive(input);
                prop_assert!(is_error(&output) || syn::parse2::<syn::File>(output).is_ok());
            }
        }
    }
}
