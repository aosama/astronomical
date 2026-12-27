//! Recursive-descent SQL lexer and parser for Qwen4 Layer-1 N-gram database statements.

pub mod lexer;
pub mod parser;

pub use lexer::{SqlToken, tokenize_sql};
pub use parser::parse_sql_statement;
