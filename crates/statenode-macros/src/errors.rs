//! [`Errors`], which gathers a derive's errors so one compile reports them
//! all, and [`reject`], which reports misplaced attributes.

use syn::{Attribute, Error};

/// Reports every attribute named `path` in `attrs` as misplaced, with
/// `message`.
pub(crate) fn reject(attrs: &[Attribute], path: &str, message: &str, errors: &mut Errors) {
    attrs
        .iter()
        .filter(|attr| attr.path().is_ident(path))
        .for_each(|attr| errors.push(Error::new_spanned(attr, message)));
}

/// The errors found so far, combined into one.
#[derive(Default)]
pub(crate) struct Errors(Option<Error>);

impl Errors {
    /// Adds `error` to the others.
    pub(crate) fn push(&mut self, error: Error) {
        match &mut self.0 {
            Some(errors) => errors.combine(error),
            None => self.0 = Some(error),
        }
    }

    /// Adds the error of `result`, if it is one.
    pub(crate) fn record(&mut self, result: syn::Result<()>) {
        result.err().into_iter().for_each(|error| self.push(error));
    }

    /// `Ok` if no error was found, or every error found, combined.
    pub(crate) fn finish(self) -> syn::Result<()> {
        self.0.map_or(Ok(()), Err)
    }
}
