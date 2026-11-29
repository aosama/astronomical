//! Reads typed values out of one JSON object and remembers every value it
//! could not read.
//!
//! A reader never fails on the spot: a missing or unusable value is noted
//! and a harmless stand-in is returned, so the caller reads the whole
//! configuration and then reports everything that was wrong with it.

use serde_json::Value;

use super::refusal::PackRefusal;

pub(super) struct ConfigReader<'config> {
    object: Option<&'config Value>,
    refusals: Vec<PackRefusal>,
}

impl<'config> ConfigReader<'config> {
    /// A reader over `object`. `None` reads as an object with no fields.
    pub(super) fn over(object: Option<&'config Value>) -> Self {
        Self {
            object,
            refusals: Vec::new(),
        }
    }

    pub(super) fn refuse(&mut self, refusal: PackRefusal) {
        self.refusals.push(refusal);
    }

    pub(super) fn into_refusals(self) -> Vec<PackRefusal> {
        self.refusals
    }

    /// The raw value of a field, absent when the field is missing or null.
    pub(super) fn stated(&self, field: &str) -> Option<&'config Value> {
        self.object
            .and_then(|object| object.get(field))
            .filter(|stated| !stated.is_null())
    }

    fn required(&mut self, field: &'static str) -> Option<&'config Value> {
        let stated = self.stated(field);
        if stated.is_none() {
            self.refuse(PackRefusal::Missing { field });
        }
        stated
    }

    /// A positive whole number that fits MLX's signed axis sizes.
    pub(super) fn width(&mut self, field: &'static str) -> i32 {
        let Some(stated) = self.required(field) else {
            return 0;
        };
        match stated.as_i64().map(i32::try_from) {
            Some(Ok(width)) if width > 0 => width,
            _ => {
                self.refuse(PackRefusal::Unusable { field });
                0
            }
        }
    }

    /// A whole number of things, zero allowed.
    pub(super) fn count(&mut self, field: &'static str) -> usize {
        let Some(stated) = self.required(field) else {
            return 0;
        };
        match stated.as_u64().map(usize::try_from) {
            Some(Ok(count)) => count,
            _ => {
                self.refuse(PackRefusal::Unusable { field });
                0
            }
        }
    }

    pub(super) fn real(&mut self, field: &'static str) -> f32 {
        let Some(stated) = self.required(field) else {
            return 0.0;
        };
        match stated.as_f64() {
            Some(real) if real.is_finite() => real as f32,
            _ => {
                self.refuse(PackRefusal::Unusable { field });
                0.0
            }
        }
    }

    /// A list of whole numbers.
    pub(super) fn counts(&mut self, field: &'static str) -> Vec<usize> {
        let Some(stated) = self.required(field) else {
            return Vec::new();
        };
        let mut counts = Vec::new();
        for listed in stated.as_array().map(Vec::as_slice).unwrap_or_default() {
            match listed.as_u64().map(usize::try_from) {
                Some(Ok(count)) => counts.push(count),
                _ => {
                    self.refuse(PackRefusal::Unusable { field });
                    return Vec::new();
                }
            }
        }
        if !stated.is_array() {
            self.refuse(PackRefusal::Unusable { field });
        }
        counts
    }

    /// Refuses when the pack states `field` with a value other than
    /// `served`. A pack that does not state it is taken to mean `served`,
    /// which is what every published pack means by leaving a switch out.
    pub(super) fn only_serves(&mut self, field: &str, served: &Value, what: &'static str) {
        if self.stated(field).is_some_and(|stated| stated != served) {
            self.refuse(PackRefusal::Unsupported { what });
        }
    }
}
