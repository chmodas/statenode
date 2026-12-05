//! `#[derive(State)]`: parses the struct into a [`StateDef`], then generates
//! its update type and its `State` implementation.

mod generate;
mod model;

use proc_macro2::TokenStream;
use syn::DeriveInput;

use self::model::StateDef;

/// Expands `#[derive(State)]` on `input`: the generated items, or the
/// compilation errors that explain why there are none.
pub(crate) fn derive(input: TokenStream) -> TokenStream {
    syn::parse2::<DeriveInput>(input)
        .and_then(StateDef::parse)
        .map_or_else(
            |error| error.to_compile_error(),
            |def| generate::state(&def),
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

    /// A valid state expands to its items, which parse.
    #[test]
    fn a_valid_state_expands() {
        let output = derive(quote!(
            struct S {
                a: u8,
            }
        ));
        assert!(!is_error(&output));
        assert!(syn::parse2::<syn::File>(output).is_ok());
    }

    /// Input that is not a struct, enum or union, and a struct the derive
    /// rejects; both expand to compile errors.
    #[test]
    fn invalid_input_expands_to_compile_errors() {
        assert!(is_error(&derive(quote!(
            fn f() {}
        ))));
        assert!(is_error(&derive(quote!(
            enum S {
                A,
            }
        ))));
    }

    /// Fragments that malformed attribute arguments are built from: every
    /// keyword, punctuation, and values of each kind, each balanced, so any
    /// sequence of them lexes.
    const FRAGMENTS: [&str; 14] = [
        "replace", "append", "combine", "fold", "update", "=", ",", "x", "|a, b| a", "Vec<u8>",
        "1", "a::b", "()", "\"s\"",
    ];

    /// Attribute arguments every run tries, covering each malformed shape:
    /// nothing, a lone key, a key without a value, a value where none belongs,
    /// a dangling `=`, values of the wrong kind, and repeated keys.
    const SHAPES: [&str; 11] = [
        "",
        "append",
        "append = x",
        "update = a::b",
        "combine",
        "combine =",
        "= x",
        "fold = 1, update = 1",
        "update = Vec<u8>, update = x",
        "append append",
        "a::b = ()",
    ];

    /// Any arguments to `#[reducer]` or `#[state]` give either code that
    /// parses or compile errors, never a panic.
    #[proptest]
    fn malformed_attributes_never_panic(
        #[strategy(prop::collection::vec(prop::sample::select(FRAGMENTS.to_vec()), 0..8))]
        tokens: Vec<&'static str>,
    ) {
        let random = tokens.join(" ");
        for arguments in SHAPES.into_iter().chain([random.as_str()]) {
            for source in [
                format!("struct S {{ #[reducer({arguments})] a: u8 }}"),
                format!("#[state({arguments})] struct S {{ a: u8 }}"),
            ] {
                let input: TokenStream = source.parse().expect("the fragments lex");
                let output = derive(input);
                prop_assert!(is_error(&output) || syn::parse2::<syn::File>(output).is_ok());
            }
        }
    }
}
