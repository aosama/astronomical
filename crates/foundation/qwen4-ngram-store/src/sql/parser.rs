//! Recursive-descent parser for Qwen4 N-gram SQL commands.

use ngram_database_contract::{FactInputShape, SqlCommand, WhereClause};

use crate::error::Qwen4NgramStoreError;
use crate::sql::lexer::{SqlToken, tokenize_sql};

struct TokenCursor {
    tokens: Vec<SqlToken>,
    position: usize,
}

impl TokenCursor {
    const fn new(tokens: Vec<SqlToken>) -> Self {
        Self {
            tokens,
            position: 0,
        }
    }

    fn peek(&self) -> Option<&SqlToken> {
        self.tokens.get(self.position)
    }

    fn next_token(&mut self) -> Option<SqlToken> {
        let token = self.tokens.get(self.position).cloned();
        if token.is_some() {
            self.position += 1;
        }
        token
    }

    fn eat_keyword(&mut self, expected: &str) -> bool {
        if let Some(SqlToken::Word(word)) = self.peek()
            && word.eq_ignore_ascii_case(expected)
        {
            self.position += 1;
            return true;
        }
        false
    }

    fn expect_keyword(&mut self, expected: &str) -> Result<(), Qwen4NgramStoreError> {
        if self.eat_keyword(expected) {
            Ok(())
        } else {
            Err(Qwen4NgramStoreError::SqlSyntax {
                reason: format!("expected keyword `{expected}`, found {:?}", self.peek()),
            })
        }
    }

    fn expect_token(&mut self, expected: &SqlToken) -> Result<(), Qwen4NgramStoreError> {
        match self.next_token() {
            Some(ref actual) if actual == expected => Ok(()),
            other => Err(Qwen4NgramStoreError::SqlSyntax {
                reason: format!("expected {expected:?}, found {other:?}"),
            }),
        }
    }

    fn expect_word(&mut self) -> Result<String, Qwen4NgramStoreError> {
        match self.next_token() {
            Some(SqlToken::Word(word)) => Ok(word),
            other => Err(Qwen4NgramStoreError::SqlSyntax {
                reason: format!("expected identifier, found {other:?}"),
            }),
        }
    }

    fn expect_string(&mut self) -> Result<String, Qwen4NgramStoreError> {
        match self.next_token() {
            Some(SqlToken::StringLiteral(literal)) => Ok(literal),
            other => Err(Qwen4NgramStoreError::SqlSyntax {
                reason: format!("expected single-quoted string `'...'`, found {other:?}"),
            }),
        }
    }

    fn consume_optional_semicolon_and_eof(&mut self) -> Result<(), Qwen4NgramStoreError> {
        if self.peek() == Some(&SqlToken::Semicolon) {
            self.position += 1;
        }
        if let Some(extra) = self.peek() {
            return Err(Qwen4NgramStoreError::SqlSyntax {
                reason: format!("unexpected trailing token {extra:?}"),
            });
        }
        Ok(())
    }
}

/// Parses one SQL command targeting Qwen4's N-gram table.
pub fn parse_sql_statement(sql: &str) -> Result<SqlCommand, Qwen4NgramStoreError> {
    let tokens = tokenize_sql(sql)?;
    if tokens.is_empty() {
        return Err(Qwen4NgramStoreError::SqlSyntax {
            reason: "empty SQL statement".to_owned(),
        });
    }
    let mut cursor = TokenCursor::new(tokens);
    let lead_verb = cursor.expect_word()?.to_ascii_uppercase();
    let command = dispatch_sql_verb(&lead_verb, &mut cursor)?;
    cursor.consume_optional_semicolon_and_eof()?;
    Ok(command)
}

fn dispatch_sql_verb(
    lead_verb: &str,
    cursor: &mut TokenCursor,
) -> Result<SqlCommand, Qwen4NgramStoreError> {
    match lead_verb {
        "INSERT" => parse_insert(cursor),
        "UPDATE" => parse_update(cursor),
        "SELECT" => parse_select(cursor),
        "DELETE" => parse_delete(cursor),
        "DESCRIBE" => {
            let _ = cursor.eat_keyword("NGRAM")
                || cursor.eat_keyword("SCHEMA")
                || cursor.eat_keyword("TABLE");
            Ok(SqlCommand::DescribeNgram)
        }
        "PROBE" => Ok(SqlCommand::ProbePhrase {
            phrase: cursor.expect_string()?,
        }),
        "ASK" => Ok(SqlCommand::AskModel {
            question: cursor.expect_string()?,
        }),
        other => Err(Qwen4NgramStoreError::SqlSyntax {
            reason: format!("unsupported SQL verb `{other}`"),
        }),
    }
}

fn parse_insert(cursor: &mut TokenCursor) -> Result<SqlCommand, Qwen4NgramStoreError> {
    cursor.expect_keyword("INTO")?;
    validate_ngram_table_name(&cursor.expect_word()?)?;
    cursor.expect_token(&SqlToken::LParen)?;
    let mut columns = vec![cursor.expect_word()?.to_ascii_lowercase()];
    while cursor.peek() == Some(&SqlToken::Comma) {
        cursor.next_token();
        columns.push(cursor.expect_word()?.to_ascii_lowercase());
    }
    cursor.expect_token(&SqlToken::RParen)?;
    cursor.expect_keyword("VALUES")?;
    let mut rows = vec![parse_insert_tuple(cursor, &columns)?];
    while cursor.peek() == Some(&SqlToken::Comma) {
        cursor.next_token();
        rows.push(parse_insert_tuple(cursor, &columns)?);
    }
    Ok(SqlCommand::Insert { rows })
}

fn parse_insert_tuple(
    cursor: &mut TokenCursor,
    columns: &[String],
) -> Result<FactInputShape, Qwen4NgramStoreError> {
    cursor.expect_token(&SqlToken::LParen)?;
    let mut literals = vec![cursor.expect_string()?];
    while cursor.peek() == Some(&SqlToken::Comma) {
        cursor.next_token();
        literals.push(cursor.expect_string()?);
    }
    cursor.expect_token(&SqlToken::RParen)?;
    let column_refs: Vec<&str> = columns.iter().map(String::as_str).collect();
    match (column_refs.as_slice(), literals.as_slice()) {
        (["entity" | "subject", "relation", "value"], [entity, relation, answer_value]) => {
            Ok(FactInputShape::Triple {
                entity: entity.clone(),
                relation: relation.clone(),
                value: answer_value.clone(),
            })
        }
        (["phrase", "fact_text" | "fact" | "value"], [phrase, fact_text]) => {
            Ok(FactInputShape::PhraseFact {
                phrase: phrase.clone(),
                fact_text: fact_text.clone(),
            })
        }
        _ => Err(Qwen4NgramStoreError::SqlSyntax {
            reason: "INSERT columns must be `(entity, relation, value)` or `(phrase, fact_text)`"
                .to_owned(),
        }),
    }
}

fn parse_update(cursor: &mut TokenCursor) -> Result<SqlCommand, Qwen4NgramStoreError> {
    validate_ngram_table_name(&cursor.expect_word()?)?;
    cursor.expect_keyword("SET")?;
    let assigned_column = cursor.expect_word()?.to_ascii_lowercase();
    if !matches!(assigned_column.as_str(), "value" | "fact_text" | "fact") {
        return Err(Qwen4NgramStoreError::SqlSyntax {
            reason: format!(
                "UPDATE SET column must be `value` or `fact_text`, got `{assigned_column}`"
            ),
        });
    }
    cursor.expect_token(&SqlToken::Equals)?;
    let new_value = cursor.expect_string()?;
    cursor.expect_keyword("WHERE")?;
    let filter = parse_where_conditions(cursor)?;
    Ok(SqlCommand::Update { new_value, filter })
}

fn parse_select(cursor: &mut TokenCursor) -> Result<SqlCommand, Qwen4NgramStoreError> {
    if cursor.peek() == Some(&SqlToken::Asterisk) {
        cursor.next_token();
    } else {
        let _ = cursor.expect_word()?;
        while cursor.peek() == Some(&SqlToken::Comma) {
            cursor.next_token();
            let _ = cursor.expect_word()?;
        }
    }
    cursor.expect_keyword("FROM")?;
    validate_ngram_table_name(&cursor.expect_word()?)?;
    let filter = if cursor.eat_keyword("WHERE") {
        parse_where_conditions(cursor)?
    } else {
        WhereClause::default()
    };
    Ok(SqlCommand::Select { filter })
}

fn parse_delete(cursor: &mut TokenCursor) -> Result<SqlCommand, Qwen4NgramStoreError> {
    cursor.expect_keyword("FROM")?;
    validate_ngram_table_name(&cursor.expect_word()?)?;
    cursor.expect_keyword("WHERE")?;
    let filter = parse_where_conditions(cursor)?;
    Ok(SqlCommand::Delete { filter })
}

fn parse_where_conditions(cursor: &mut TokenCursor) -> Result<WhereClause, Qwen4NgramStoreError> {
    let mut clause = WhereClause::default();
    loop {
        let column = cursor.expect_word()?.to_ascii_lowercase();
        cursor.expect_token(&SqlToken::Equals)?;
        match column.as_str() {
            "id" => match cursor.next_token() {
                Some(SqlToken::Integer(fact_id)) => clause.id = Some(fact_id),
                other => {
                    return Err(Qwen4NgramStoreError::SqlSyntax {
                        reason: format!("expected integer id, got {other:?}"),
                    });
                }
            },
            "entity" | "subject" | "phrase" => {
                clause.entity_or_phrase = Some(cursor.expect_string()?);
            }
            "relation" => {
                clause.relation = Some(cursor.expect_string()?);
            }
            other => {
                return Err(Qwen4NgramStoreError::SqlSyntax {
                    reason: format!("unknown WHERE column `{other}`"),
                });
            }
        }
        if !cursor.eat_keyword("AND") {
            break;
        }
    }
    Ok(clause)
}

fn validate_ngram_table_name(raw_name: &str) -> Result<(), Qwen4NgramStoreError> {
    let lower = raw_name.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "ngram" | "qwen4.ngram" | "ngram_facts" | "qwen4.ngram_facts" | "facts"
    ) {
        Ok(())
    } else {
        Err(Qwen4NgramStoreError::SqlSyntax {
            reason: format!("unknown table `{raw_name}`; expected `ngram` or `qwen4.ngram`"),
        })
    }
}
