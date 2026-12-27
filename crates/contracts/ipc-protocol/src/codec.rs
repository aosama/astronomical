//! Framed IPC message codec, reader/writer streams, and wire protocol types.

pub(crate) mod exhaustive_table;
pub(crate) mod message_codec;
pub(crate) mod protocol_error;
pub(crate) mod protocol_message;
#[cfg(test)]
mod protocol_message_tests;
pub(crate) mod protocol_reader;
#[cfg(test)]
pub(crate) mod protocol_round_trip_test_support;
pub(crate) mod protocol_writer;
pub(crate) mod worker_event;
