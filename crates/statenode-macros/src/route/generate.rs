//! The code `#[derive(Route)]` generates for a [`RouteDef`]: one
//! `impl Route`, whose `key` matches each variant to its key and whose
//! `KEYS` lists every key in declaration order.
//!
//! Paths are absolute, so the code does not depend on the user's imports.

use proc_macro2::TokenStream;
use quote::quote;

use super::model::RouteDef;

/// The `Route` implementation for `def`.
pub(super) fn route(def: &RouteDef) -> TokenStream {
    let RouteDef {
        ident,
        generics,
        variants,
    } = def;
    let (impl_generics, ty_generics, where_clause) = generics.split_for_impl();
    let keys: Vec<&str> = variants
        .iter()
        .map(|variant| variant.key.as_str())
        .collect();
    let idents = variants.iter().map(|variant| &variant.ident);
    quote! {
        #[automatically_derived]
        impl #impl_generics ::statenode::Route for #ident #ty_generics #where_clause {
            const KEYS: &'static [&'static str] = &[#(#keys),*];

            fn key(&self) -> &'static str {
                match *self {
                    #(Self::#idents => #keys,)*
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    //! One property: every enum expands, token for token, to what a
    //! reference written by hand says it should. Whether the expansion
    //! compiles and routes is checked by the `statenode` tests that use it.

    use proptest::prelude::*;
    use test_strategy::proptest;

    use super::*;

    // --- route ---------------------------------------------------------------

    /// The generics an enum is tried with, each walked on every case: none,
    /// a const, and a const with a default and a `where` clause. Each row is
    /// the declared generics, the impl's parameters, the arguments after the
    /// enum's name, and the `where` clause.
    const GENERICS: [[&str; 4]; 3] = [
        ["", "", "", ""],
        ["<const N: usize>", "<const N: usize>", "<N>", ""],
        [
            "<const N: usize = 3> where [u8; N]: Sized",
            "<const N: usize>",
            "<N>",
            "where [u8; N]: Sized",
        ],
    ];

    /// `text` as tokens.
    fn tokens(text: &str) -> TokenStream {
        text.parse().expect("the text is tokens")
    }

    /// Every enum expands to exactly its reference: an `impl Route` with the
    /// enum's generics, its keys in declaration order in `KEYS`, and a match
    /// from each variant to its key, whatever the variants, including none,
    /// which is tried on every case.
    #[proptest]
    fn every_enum_expands_as_its_reference(
        #[strategy(prop::collection::btree_set("[A-Z][a-z0-9]{0,5}", 1..6))]
        names: std::collections::BTreeSet<String>,
    ) {
        for names in [Vec::new(), names.into_iter().collect::<Vec<String>>()] {
            let keys: Vec<String> = names.iter().map(|name| format!("k_{name}")).collect();
            for [declared, params, args, where_clause] in GENERICS {
                let variants: Vec<String> = names
                    .iter()
                    .zip(&keys)
                    .map(|(name, key)| format!("#[route(key = {key:?})] {name}"))
                    .collect();
                let source = format!("enum E{declared} {{ {} }}", variants.join(", "));
                let def = syn::parse_str(&source)
                    .and_then(RouteDef::parse)
                    .expect("the enum parses");
                let (params, args, where_clause) =
                    (tokens(params), tokens(args), tokens(where_clause));
                let idents = names.iter().map(|name| tokens(name));
                let expected = quote! {
                    #[automatically_derived]
                    impl #params ::statenode::Route for E #args #where_clause {
                        const KEYS: &'static [&'static str] = &[#(#keys),*];

                        fn key(&self) -> &'static str {
                            match *self {
                                #(Self::#idents => #keys,)*
                            }
                        }
                    }
                };
                prop_assert_eq!(route(&def).to_string(), expected.to_string(), "{}", source);
            }
        }
    }
}
