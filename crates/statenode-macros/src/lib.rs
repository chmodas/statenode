//! The derive macros of statenode.
//!
//! Depend on the `statenode` crate rather than on this one: it re-exports
//! each derive under its `derive` feature, and documents it there, and the
//! code a derive generates names `::statenode` paths. `#[derive(State)]` is
//! documented as `statenode::State`, and `#[derive(Route)]` as
//! `statenode::Route`.
//!
//! This file holds only the entry points. Each is one call into an ordinary
//! function over `proc_macro2` tokens, which unit tests call directly.

mod errors;
mod route;
mod state;

/// Expands `#[derive(State)]`.
#[proc_macro_derive(State, attributes(state, reducer))]
pub fn derive_state(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    state::derive(input.into()).into()
}

/// Expands `#[derive(Route)]`.
#[proc_macro_derive(Route, attributes(route))]
pub fn derive_route(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    route::derive(input.into()).into()
}
