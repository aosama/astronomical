//! Why a pack cannot be served.

use std::fmt;

/// One reason a pack cannot be served.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PackRefusal {
    /// The configuration does not state a value the engine needs.
    Missing { field: &'static str },
    /// The configuration states a value of the wrong kind or size.
    Unusable { field: &'static str },
    /// The pack uses a variant of the architecture this engine has no code
    /// for.
    Unsupported { what: &'static str },
}

impl fmt::Display for PackRefusal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing { field } => write!(formatter, "config.json does not state {field}"),
            Self::Unusable { field } => {
                write!(formatter, "config.json states an unusable {field}")
            }
            Self::Unsupported { what } => write!(formatter, "{what}, which is not served"),
        }
    }
}

/// Every reason one pack cannot be served, in the order they were found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnservablePack {
    pub refusals: Vec<PackRefusal>,
}

impl fmt::Display for UnservablePack {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("the pack cannot be served: ")?;
        for (refusal_index, refusal) in self.refusals.iter().enumerate() {
            if refusal_index > 0 {
                formatter.write_str("; ")?;
            }
            write!(formatter, "{refusal}")?;
        }
        Ok(())
    }
}

impl std::error::Error for UnservablePack {}
