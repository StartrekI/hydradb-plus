//! Cypher 5 syntax the openCypher 9 parser (libcypher-parser) cannot read,
//! rewritten before parsing into openCypher 9 that means the same thing:
//!
//! - `EXISTS { [MATCH] pattern [WHERE condition] }` becomes
//!   `__hydradb_exists([pattern WHERE condition | 1])`, a pattern comprehension
//!   the lowering recognises as an existential subquery
//!   (`EXISTS_SUBQUERY_FUNCTION`);
//! - a label expression on a node of a `MATCH` / `OPTIONAL MATCH` pattern
//!   (`:A|B`, `:A&B`, `:!A`, `:(A|B)&C`, `:%`) is taken out of the pattern and
//!   checked in the clause's `WHERE` (`n:A OR n:B`); an anonymous node gets a
//!   variable no query can name (`__hydradb_label_0`, which `RETURN *` skips).
//!
//! - `[OPTIONAL] CALL [(x, y) | (*)] { inner }` becomes
//!   `CALL __hydradb_subquery('inner', mode, x, y) YIELD a, b` (see
//!   `SUBQUERY_PROCEDURE`), its imports those listed or, in the older form,
//!   those of the inner query's leading `WITH`.
//!
//! - `COUNT { … }` and `COLLECT { … }` take the general `EXISTS` carrier's
//!   form under their own names (`COUNT_QUERY_FUNCTION`,
//!   `COLLECT_QUERY_FUNCTION`).
//!
//! It works on tokens, so text inside strings, backtick names and comments is
//! never rewritten. Forms it does not cover (several patterns or a `RETURN` in
//! `EXISTS { }`, label expressions outside `MATCH`) are left as they are, and
//! the parser reports them. The parser replacement (plan
//! `2026-10-11-remaining-gaps-architecture.md`, gap 1) retires this.

use crate::query::opencypher::{
    COLLECT_QUERY_FUNCTION, COUNT_QUERY_FUNCTION, EXISTS_QUERY_FUNCTION, EXISTS_SUBQUERY_FUNCTION,
    OPTIONAL_SUBQUERY_PROCEDURE, SUBQUERY_PROCEDURE,
};

/// The prefix of the variables this gives anonymous nodes.
pub(crate) const GENERATED_VARIABLE_PREFIX: &str = "__hydradb_";

#[derive(Clone, Debug, PartialEq, Eq)]
enum Kind {
    Word,
    Backtick,
    Text,
    Number,
    Space,
    Punct,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Token {
    kind: Kind,
    text: String,
}

impl Token {
    fn punct(text: &str) -> Self {
        Self {
            kind: Kind::Punct,
            text: text.to_string(),
        }
    }

    fn word(text: &str) -> Self {
        Self {
            kind: Kind::Word,
            text: text.to_string(),
        }
    }

    fn space() -> Self {
        Self {
            kind: Kind::Space,
            text: " ".to_string(),
        }
    }

    fn is(&self, punct: &str) -> bool {
        self.kind == Kind::Punct && self.text == punct
    }

    fn keyword(&self, word: &str) -> bool {
        self.kind == Kind::Word && self.text.eq_ignore_ascii_case(word)
    }

    fn blank(&self) -> bool {
        self.kind == Kind::Space
    }
}

fn lex(query: &str) -> Vec<Token> {
    let bytes = query.as_bytes();
    let mut tokens = Vec::new();
    let mut at = 0;
    let push = |tokens: &mut Vec<Token>, kind: Kind, from: usize, to: usize| {
        tokens.push(Token {
            kind,
            text: query[from..to].to_string(),
        });
    };
    while at < bytes.len() {
        let start = at;
        let byte = bytes[at];
        if byte.is_ascii_whitespace() {
            while at < bytes.len() && bytes[at].is_ascii_whitespace() {
                at += 1;
            }
            push(&mut tokens, Kind::Space, start, at);
        } else if byte == b'/' && bytes.get(at + 1) == Some(&b'/') {
            at = query[at..].find('\n').map_or(bytes.len(), |end| at + end);
            push(&mut tokens, Kind::Space, start, at);
        } else if byte == b'/' && bytes.get(at + 1) == Some(&b'*') {
            at = query[at + 2..]
                .find("*/")
                .map_or(bytes.len(), |end| at + 2 + end + 2);
            push(&mut tokens, Kind::Space, start, at);
        } else if byte == b'\'' || byte == b'"' || byte == b'`' {
            at += 1;
            while at < bytes.len() && bytes[at] != byte {
                at += if bytes[at] == b'\\' && byte != b'`' {
                    2
                } else {
                    1
                };
            }
            at = (at + 1).min(bytes.len());
            let kind = if byte == b'`' {
                Kind::Backtick
            } else {
                Kind::Text
            };
            push(&mut tokens, kind, start, at);
        } else if byte.is_ascii_digit() {
            while at < bytes.len() && (bytes[at].is_ascii_alphanumeric() || bytes[at] == b'_') {
                at += 1;
            }
            // `1.5`, but not the `..` of a range.
            if bytes.get(at) == Some(&b'.') && bytes.get(at + 1).is_some_and(u8::is_ascii_digit) {
                at += 1;
                while at < bytes.len() && bytes[at].is_ascii_alphanumeric() {
                    at += 1;
                }
            }
            push(&mut tokens, Kind::Number, start, at);
        } else if byte.is_ascii_alphabetic() || byte == b'_' || byte == b'$' || byte >= 0x80 {
            at += 1;
            while at < bytes.len()
                && (bytes[at].is_ascii_alphanumeric() || bytes[at] == b'_' || bytes[at] >= 0x80)
            {
                at += 1;
            }
            push(&mut tokens, Kind::Word, start, at);
        } else {
            at += 1;
            push(&mut tokens, Kind::Punct, start, at);
        }
    }
    tokens
}

fn text(tokens: &[Token]) -> String {
    tokens.iter().map(|token| token.text.as_str()).collect()
}

/// The index of the token closing the bracket opened at `open`.
fn closing(tokens: &[Token], open: usize) -> Option<usize> {
    let mut depth = 0usize;
    for (index, token) in tokens.iter().enumerate().skip(open) {
        if token.is("(") || token.is("[") || token.is("{") {
            depth += 1;
        } else if token.is(")") || token.is("]") || token.is("}") {
            depth = depth.checked_sub(1)?;
            if depth == 0 {
                return Some(index);
            }
        }
    }
    None
}

/// The next non-blank token at or after `from`.
fn next_solid(tokens: &[Token], from: usize) -> Option<usize> {
    (from..tokens.len()).find(|&index| !tokens[index].blank())
}

/// What an index or constraint statement is about.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct SchemaTarget {
    /// `FOR ()-[r:T]-()` rather than `FOR (n:L)`.
    pub(crate) relationship: bool,
    /// The label or type; none for a lookup index.
    pub(crate) label: Option<String>,
    pub(crate) properties: Vec<String>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SchemaIndexType {
    Range,
    Text,
    Point,
    Lookup,
}

/// An index or constraint statement (`parse_schema_ddl`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum SchemaDdl {
    CreateIndex {
        name: Option<String>,
        if_not_exists: bool,
        index_type: SchemaIndexType,
        target: SchemaTarget,
    },
    /// By name, or (the legacy `DROP INDEX ON :L(p)`) by what it indexes.
    DropIndex {
        name: Option<String>,
        target: Option<SchemaTarget>,
        if_exists: bool,
    },
    CreateUnique {
        name: Option<String>,
        if_not_exists: bool,
        target: SchemaTarget,
    },
    /// A constraint kind that is not enforced: why.
    UnsupportedConstraint(String),
    DropConstraint {
        name: Option<String>,
        target: Option<SchemaTarget>,
        if_exists: bool,
    },
}

/// `CREATE … INDEX`, `DROP INDEX`, `CREATE CONSTRAINT`, `DROP CONSTRAINT`,
/// Cypher 5 or legacy, written correctly. Full-text and vector indexes, which
/// add query procedures, are not such statements (the parser refuses them).
pub(crate) fn parse_schema_ddl(query: &str) -> Option<SchemaDdl> {
    let head = query.trim_start();
    let starts = |word: &str| {
        head.get(..word.len())
            .is_some_and(|prefix| prefix.eq_ignore_ascii_case(word))
    };
    if !starts("CREATE") && !starts("DROP") {
        return None;
    }
    let tokens = lex(query);
    let solid = tokens
        .iter()
        .filter(|token| !token.blank())
        .collect::<Vec<_>>();
    let mut parser = SchemaParser {
        tokens: &solid,
        at: 0,
    };
    let ddl = parser.statement()?;
    parser.punct(";");
    (parser.at == solid.len()).then_some(ddl)
}

struct SchemaParser<'a> {
    tokens: &'a [&'a Token],
    at: usize,
}

impl SchemaParser<'_> {
    fn next_is(&self, word: &str) -> bool {
        self.tokens
            .get(self.at)
            .is_some_and(|token| token.keyword(word))
    }

    fn keyword(&mut self, word: &str) -> Option<()> {
        self.next_is(word).then(|| self.at += 1)
    }

    fn punct(&mut self, punct: &str) -> Option<()> {
        let found = self
            .tokens
            .get(self.at)
            .is_some_and(|token| token.is(punct));
        found.then(|| self.at += 1)
    }

    fn name(&mut self) -> Option<String> {
        let token = self.tokens.get(self.at)?;
        let name = match token.kind {
            Kind::Backtick if token.text.len() >= 2 => {
                token.text[1..token.text.len() - 1].replace("``", "`")
            }
            Kind::Word if !token.text.starts_with('$') => token.text.clone(),
            _ => return None,
        };
        self.at += 1;
        Some(name)
    }

    /// `IF NOT EXISTS` (`not`) or `IF EXISTS`, if there.
    fn if_exists(&mut self, not: bool) -> Option<bool> {
        if self.keyword("IF").is_none() {
            return Some(false);
        }
        if not {
            self.keyword("NOT")?;
        }
        self.keyword("EXISTS")?;
        Some(true)
    }

    /// A name, unless the next word is one of `stops`.
    fn optional_name(&mut self, stops: &[&str]) -> Option<Option<String>> {
        if stops.iter().any(|stop| self.next_is(stop)) {
            return Some(None);
        }
        self.name().map(Some)
    }

    fn statement(&mut self) -> Option<SchemaDdl> {
        if self.keyword("DROP").is_some() {
            let index = self.keyword("INDEX").is_some();
            if !index {
                self.keyword("CONSTRAINT")?;
            }
            let (name, target, if_exists) = if self.keyword("ON").is_some() {
                let target = if index {
                    self.legacy_index_target()?
                } else {
                    self.legacy_constraint_target()?.0
                };
                (None, Some(target), false)
            } else {
                let name = self.name()?;
                (Some(name), None, self.if_exists(false)?)
            };
            return Some(if index {
                SchemaDdl::DropIndex {
                    name,
                    target,
                    if_exists,
                }
            } else {
                SchemaDdl::DropConstraint {
                    name,
                    target,
                    if_exists,
                }
            });
        }
        self.keyword("CREATE")?;
        if self.keyword("CONSTRAINT").is_some() {
            return self.constraint();
        }
        let index_type = if self.keyword("LOOKUP").is_some() {
            SchemaIndexType::Lookup
        } else if self.keyword("TEXT").is_some() {
            SchemaIndexType::Text
        } else if self.keyword("POINT").is_some() {
            SchemaIndexType::Point
        } else {
            if self.keyword("RANGE").is_none() {
                self.keyword("BTREE");
            }
            SchemaIndexType::Range
        };
        let lookup = index_type == SchemaIndexType::Lookup;
        self.keyword("INDEX")?;
        if !lookup && self.keyword("ON").is_some() {
            return Some(SchemaDdl::CreateIndex {
                name: None,
                if_not_exists: false,
                index_type,
                target: self.legacy_index_target()?,
            });
        }
        let name = self.optional_name(&["FOR", "IF"])?;
        let if_not_exists = self.if_exists(true)?;
        self.keyword("FOR")?;
        let (relationship, variable, label) = self.pattern(lookup)?;
        self.keyword("ON")?;
        let properties = if lookup {
            self.keyword("EACH")?;
            self.keyword(if relationship { "type" } else { "labels" })?;
            self.punct("(")?;
            (self.name()? == variable).then_some(())?;
            self.punct(")")?;
            Vec::new()
        } else {
            self.punct("(")?;
            let properties = self.properties(&variable)?;
            self.punct(")")?;
            properties
        };
        self.options()?;
        Some(SchemaDdl::CreateIndex {
            name,
            if_not_exists,
            index_type,
            target: SchemaTarget {
                relationship,
                label,
                properties,
            },
        })
    }

    fn constraint(&mut self) -> Option<SchemaDdl> {
        let name = self.optional_name(&["FOR", "IF", "ON"])?;
        let if_not_exists = self.if_exists(true)?;
        let (target, variable) = if self.keyword("ON").is_some() {
            let (target, variable) = self.legacy_constraint_head()?;
            self.keyword("ASSERT")?;
            (target, variable)
        } else {
            self.keyword("FOR")?;
            let (relationship, variable, label) = self.pattern(false)?;
            self.keyword("REQUIRE")?;
            (
                SchemaTarget {
                    relationship,
                    label,
                    properties: Vec::new(),
                },
                variable,
            )
        };
        let properties = if self.punct("(").is_some() {
            let properties = self.properties(&variable)?;
            self.punct(")")?;
            properties
        } else {
            self.properties_one(&variable)?
        };
        let target = SchemaTarget {
            properties,
            ..target
        };
        let unsupported = |what: &str| {
            Some(SchemaDdl::UnsupportedConstraint(format!(
                "{what} constraints are not available, as in Neo4j Community Edition \
                 (ConstraintCreationFailed)"
            )))
        };
        if self.punct(":").is_some() {
            self.punct(":")?;
            self.name()?;
            self.options()?;
            return unsupported("Property type");
        }
        if self.keyword("IS").is_none() {
            self.keyword("TYPED")?;
            self.name()?;
            self.options()?;
            return unsupported("Property type");
        }
        if self.keyword("NOT").is_some() {
            self.keyword("NULL")?;
            self.options()?;
            return unsupported("Property existence");
        }
        if self.keyword("TYPED").is_some() || self.punct(":").is_some() {
            self.punct(":");
            self.name()?;
            self.options()?;
            return unsupported("Property type");
        }
        for qualifier in ["NODE", "REL", "RELATIONSHIP"] {
            if self.keyword(qualifier).is_some() {
                break;
            }
        }
        if self.keyword("KEY").is_some() {
            self.options()?;
            return unsupported("Key");
        }
        self.keyword("UNIQUE")?;
        self.options()?;
        Some(SchemaDdl::CreateUnique {
            name,
            if_not_exists,
            target,
        })
    }

    /// `var.p, var.q, …`.
    fn properties(&mut self, variable: &str) -> Option<Vec<String>> {
        let mut properties = self.properties_one(variable)?;
        while self.punct(",").is_some() {
            properties.extend(self.properties_one(variable)?);
        }
        Some(properties)
    }

    fn properties_one(&mut self, variable: &str) -> Option<Vec<String>> {
        (self.name()? == variable).then_some(())?;
        self.punct(".")?;
        Some(vec![self.name()?])
    }

    /// `:Label(p, …)` after a legacy `INDEX ON`.
    fn legacy_index_target(&mut self) -> Option<SchemaTarget> {
        self.punct(":")?;
        let label = self.name()?;
        self.punct("(")?;
        let mut properties = vec![self.name()?];
        while self.punct(",").is_some() {
            properties.push(self.name()?);
        }
        self.punct(")")?;
        Some(SchemaTarget {
            relationship: false,
            label: Some(label),
            properties,
        })
    }

    /// `(n:Label)` after a legacy `CONSTRAINT ON`.
    fn legacy_constraint_head(&mut self) -> Option<(SchemaTarget, String)> {
        self.punct("(")?;
        let variable = self.name()?;
        self.punct(":")?;
        let label = self.name()?;
        self.punct(")")?;
        Some((
            SchemaTarget {
                relationship: false,
                label: Some(label),
                properties: Vec::new(),
            },
            variable,
        ))
    }

    /// `(n:Label) ASSERT n.p IS UNIQUE` after a legacy `DROP CONSTRAINT ON`.
    fn legacy_constraint_target(&mut self) -> Option<(SchemaTarget, String)> {
        let (target, variable) = self.legacy_constraint_head()?;
        self.keyword("ASSERT")?;
        let properties = self.properties_one(&variable)?;
        self.keyword("IS")?;
        self.keyword("UNIQUE")?;
        Some((
            SchemaTarget {
                properties,
                ..target
            },
            variable,
        ))
    }

    /// `(n:Label)` or `()-[r:TYPE]-()` (either direction); a lookup index's
    /// pattern names no label or type. Whether it is a relationship, its
    /// variable and its label.
    fn pattern(&mut self, lookup: bool) -> Option<(bool, String, Option<String>)> {
        let typed = |parser: &mut Self| -> Option<(String, Option<String>)> {
            let variable = parser.name()?;
            if lookup {
                return Some((variable, None));
            }
            parser.punct(":")?;
            Some((variable, Some(parser.name()?)))
        };
        self.punct("(")?;
        if self.punct(")").is_none() {
            let (variable, label) = typed(self)?;
            self.punct(")")?;
            return Some((false, variable, label));
        }
        let incoming = self.punct("<").is_some();
        self.punct("-")?;
        self.punct("[")?;
        let (variable, label) = typed(self)?;
        self.punct("]")?;
        self.punct("-")?;
        if !incoming {
            self.punct(">");
        }
        self.punct("(")?;
        self.punct(")")?;
        Some((true, variable, label))
    }

    /// `OPTIONS { … }`, if there: a balanced map, whatever it holds.
    fn options(&mut self) -> Option<()> {
        if self.keyword("OPTIONS").is_none() {
            return Some(());
        }
        self.punct("{")?;
        let mut depth = 1usize;
        while depth > 0 {
            let token = self.tokens.get(self.at)?;
            if token.is("{") {
                depth += 1;
            } else if token.is("}") {
                depth -= 1;
            }
            self.at += 1;
        }
        Some(())
    }
}

/// The statement with its Cypher 5 forms rewritten, or `None` when it has
/// none (the common case: nothing allocated).
pub(crate) fn rewrite_cypher_5(query: &str) -> Option<String> {
    let lower = query.to_ascii_lowercase();
    let maybe_exists =
        (lower.contains("exists") || lower.contains("count") || lower.contains("collect"))
            && query.contains('{');
    let maybe_call = lower.contains("call") && query.contains('{');
    let maybe_foreach = lower.contains("foreach");
    let maybe_normalize = lower.contains("normalize");
    // A point before a digit, after none of what ends a value (`1.5`, `n.p`
    // and `[..1]` never pay for the pass).
    let maybe_dot_float = query.as_bytes().windows(3).any(|w| {
        w[1] == b'.'
            && w[2].is_ascii_digit()
            && !(w[0].is_ascii_alphanumeric() || b"_.)]}`'\"".contains(&w[0]) || w[0] >= 0x80)
    }) || (query.starts_with('.')
        && query.as_bytes().get(1).is_some_and(u8::is_ascii_digit));
    let maybe_comprehension = query.contains('[') && query.contains('|');
    let maybe_merge_path = lower.contains("merge") && query.contains('=');
    let maybe_relationship_list = lower.contains(" as ") && query.contains('*');
    let maybe_yield_where = lower.contains("yield") && lower.contains("where");
    let maybe_unicode_names = !query.is_ascii();
    let maybe_show = lower.trim_start().starts_with("show");
    let maybe_labels = query.contains('|')
        || query.contains('&')
        || query.contains('!')
        || query.contains('%')
        || query.contains(":(");
    if !maybe_exists
        && !maybe_labels
        && !maybe_call
        && !maybe_comprehension
        && !maybe_foreach
        && !maybe_normalize
        && !maybe_dot_float
        && !maybe_merge_path
        && !maybe_relationship_list
        && !maybe_yield_where
        && !maybe_unicode_names
        && !maybe_show
    {
        return None;
    }
    let tokens = lex(query);
    let tokens = if maybe_show {
        rewrite_show(tokens)
    } else {
        tokens
    };
    let tokens = if maybe_unicode_names {
        quote_unicode_names(tokens)
    } else {
        tokens
    };
    let tokens = if maybe_yield_where {
        rewrite_yield_where(tokens)
    } else {
        tokens
    };
    let tokens = if maybe_dot_float {
        rewrite_leading_dot_floats(tokens)
    } else {
        tokens
    };
    let tokens = if maybe_normalize {
        rewrite_normalize_forms(tokens)
    } else {
        tokens
    };
    let tokens = if maybe_merge_path {
        rewrite_merge_paths(tokens)
    } else {
        tokens
    };
    let tokens = if maybe_relationship_list {
        rewrite_relationship_list_patterns(tokens)
    } else {
        tokens
    };
    // First: it reshapes the clauses the other passes walk.
    let tokens = if maybe_foreach {
        rewrite_foreach(tokens)
    } else {
        tokens
    };
    let mut generated = 0;
    // The subqueries first: their text is lowered (and so rewritten) apart.
    let tokens = rewrite_call_subqueries(tokens);
    let tokens = rewrite_exists(tokens);
    let tokens = rewrite_label_expressions(tokens, &mut generated);
    let tokens = rewrite_label_conjunctions_in_writes(tokens);
    // Each carried at once, so the next pass sees a string, not a pattern.
    let tokens = rewrite_exists(rewrite_pattern_comprehensions(tokens));
    let tokens = rewrite_exists(wrap_label_pattern_predicates(tokens));
    let tokens = rewrite_label_predicates(tokens);
    let rewritten = text(&tokens);
    (rewritten != query).then_some(rewritten)
}

/// `MERGE p = (a)-[:R]->(b)` as `MERGE (a)-[g:R]->(b) WITH * MATCH p =
/// (a)-[g]->(b)` (TCK Merge1 [13], Merge5 [10]): the MERGE binds every part
/// of the path (anonymous ones get generated names, which `RETURN *` leaves
/// out), and the MATCH, every part bound, names the path it merged. It runs
/// after the MERGE's `ON CREATE` / `ON MATCH` items.
fn rewrite_merge_paths(tokens: Vec<Token>) -> Vec<Token> {
    const CLAUSES: [&str; 14] = [
        "merge", "create", "match", "with", "return", "set", "delete", "detach", "remove",
        "optional", "unwind", "foreach", "call", "union",
    ];
    let mut out = Vec::with_capacity(tokens.len());
    let mut generated = 0;
    let mut index = 0;
    while index < tokens.len() {
        let token = &tokens[index];
        let named = token
            .keyword("merge")
            .then(|| next_solid(&tokens, index + 1))
            .flatten()
            .filter(|&name| matches!(tokens[name].kind, Kind::Word | Kind::Backtick))
            .and_then(|name| {
                let equals = next_solid(&tokens, name + 1).filter(|&at| tokens[at].is("="))?;
                let start = next_solid(&tokens, equals + 1).filter(|&at| tokens[at].is("("))?;
                Some((name, start))
            });
        let Some((name, start)) = named else {
            out.push(token.clone());
            index += 1;
            continue;
        };
        // The path: nodes, and between them `-`, `<`, `>` and `[ … ]`.
        let mut merged = vec![Token::word("MERGE"), Token::space()];
        let mut matched = String::new();
        let mut at = start;
        let mut ok = true;
        loop {
            let Some(close) = closing(&tokens, at) else {
                ok = false;
                break;
            };
            let opener = tokens[at].text.clone();
            let first = next_solid(&tokens, at + 1).unwrap_or(close);
            let variable =
                if first != close && matches!(tokens[first].kind, Kind::Word | Kind::Backtick) {
                    merged.extend(tokens[at..=close].iter().cloned());
                    tokens[first].text.clone()
                } else {
                    let part = format!("{GENERATED_VARIABLE_PREFIX}merge_path_{generated}");
                    generated += 1;
                    merged.push(tokens[at].clone());
                    merged.push(Token::word(&part));
                    merged.extend(tokens[at + 1..=close].iter().cloned());
                    part
                };
            let shut = if opener == "(" { ")" } else { "]" };
            matched.push_str(&format!("{opener}{variable}{shut}"));
            at = close + 1;
            // Connector tokens up to the next node or bracket.
            let mut next = at;
            while next < tokens.len()
                && (tokens[next].is("-") || tokens[next].is("<") || tokens[next].is(">"))
            {
                merged.push(tokens[next].clone());
                matched.push_str(&tokens[next].text);
                next += 1;
            }
            if next == at || next >= tokens.len() {
                at = next;
                break;
            }
            if !(tokens[next].is("(") || tokens[next].is("[")) {
                ok = false;
                break;
            }
            at = next;
        }
        if !ok {
            out.push(token.clone());
            index += 1;
            continue;
        }
        // The MERGE's own `ON CREATE SET` / `ON MATCH SET` items come first.
        let mut end = at;
        let mut depth = 0usize;
        let mut after_on = 0u8;
        while end < tokens.len() {
            let token = &tokens[end];
            if token.is("(") || token.is("[") || token.is("{") {
                depth += 1;
            } else if token.is(")") || token.is("]") || token.is("}") {
                depth = depth.saturating_sub(1);
            } else if depth == 0 && token.kind == Kind::Word {
                if token.keyword("on") {
                    after_on = 2;
                } else if after_on > 0
                    && (token.keyword("create") || token.keyword("match") || token.keyword("set"))
                {
                    after_on -= 1;
                } else if CLAUSES.iter().any(|clause| token.keyword(clause)) {
                    break;
                }
            }
            end += 1;
        }
        out.extend(merged);
        out.extend(tokens[at..end].iter().cloned());
        out.extend(lex(&format!(
            " WITH * MATCH {} = {matched} ",
            tokens[name].text
        )));
        index = end;
    }
    out
}

/// `WITH [r1, r2] AS rs MATCH (a)-[rs*]->(b)`: a variable-length pattern
/// named by a list a clause before bound is that list of relationships
/// (TCK Match4 [8], Match9 [6], [7]; deprecated, still run by Neo4j 5). It
/// becomes `MATCH (a)-[g*]->(b) WHERE … AND g = rs`: the walk's relationships
/// must be the list's, in order. Only a name declared as a value (`AS rs`)
/// is taken, so no other pattern changes.
fn rewrite_relationship_list_patterns(tokens: Vec<Token>) -> Vec<Token> {
    const CLAUSES: [&str; 14] = [
        "merge", "create", "match", "with", "return", "set", "delete", "detach", "remove",
        "optional", "unwind", "foreach", "call", "union",
    ];
    let mut values = std::collections::BTreeSet::new();
    let mut out: Vec<Token> = Vec::with_capacity(tokens.len());
    let mut generated = 0;
    let mut index = 0;
    while index < tokens.len() {
        let token = &tokens[index];
        if token.keyword("as") {
            if let Some(name) = next_solid(&tokens, index + 1) {
                values.insert(tokens[name].text.clone());
            }
        }
        if !token.keyword("match") || values.is_empty() {
            out.push(token.clone());
            index += 1;
            continue;
        }
        // The clause: its pattern up to WHERE, then its WHERE, up to the next clause.
        let mut depth = 0usize;
        let mut where_at = None;
        let mut end = index + 1;
        while end < tokens.len() {
            let token = &tokens[end];
            if token.is("(") || token.is("[") || token.is("{") {
                depth += 1;
            } else if token.is(")") || token.is("]") || token.is("}") {
                depth = depth.saturating_sub(1);
            } else if depth == 0 && token.kind == Kind::Word {
                if token.keyword("where") && where_at.is_none() {
                    where_at = Some(end);
                } else if CLAUSES.iter().any(|clause| token.keyword(clause)) {
                    break;
                }
            }
            end += 1;
        }
        let pattern_end = where_at.unwrap_or(end);
        let mut clause: Vec<Token> = tokens[index..pattern_end].to_vec();
        let mut equalities = Vec::new();
        let mut at = 0;
        while at < clause.len() {
            if clause[at].is("[") {
                if let (Some(name), Some(close)) =
                    (next_solid(&clause, at + 1), closing(&clause, at))
                {
                    let star = clause[at..close].iter().any(|token| token.is("*"));
                    if star
                        && matches!(clause[name].kind, Kind::Word | Kind::Backtick)
                        && values.contains(&clause[name].text)
                    {
                        let fresh = format!("{GENERATED_VARIABLE_PREFIX}rel_list_{generated}");
                        generated += 1;
                        equalities.push(format!("{fresh} = {}", clause[name].text));
                        clause[name] = Token::word(&fresh);
                    }
                }
            }
            at += 1;
        }
        if equalities.is_empty() {
            out.push(token.clone());
            index += 1;
            continue;
        }
        out.extend(clause);
        let condition = equalities.join(" AND ");
        match where_at {
            Some(where_at) => {
                out.extend(lex(" WHERE ("));
                out.extend(tokens[where_at + 1..end].iter().cloned());
                out.extend(lex(&format!(") AND {condition} ")));
            }
            None => out.extend(lex(&format!(" WHERE {condition} "))),
        }
        index = end;
    }
    out
}

/// `.1e-5` as `0.1e-5`: libcypher-parser lexes a float with no digit before
/// its point and a signed exponent as `.1e` and `-5` (TCK Literals5). Only a
/// point that starts a value: not one after a name, a number, a closing
/// bracket or another point (`n.p`, `[..1]`).
fn rewrite_leading_dot_floats(tokens: Vec<Token>) -> Vec<Token> {
    let mut out: Vec<Token> = Vec::with_capacity(tokens.len());
    for (index, token) in tokens.iter().enumerate() {
        let starts_value = token.is(".")
            && tokens
                .get(index + 1)
                .is_some_and(|next| next.kind == Kind::Number)
            && out.last().is_none_or(|previous| {
                !(matches!(
                    previous.kind,
                    Kind::Word | Kind::Number | Kind::Backtick | Kind::Text
                ) || previous.is(")")
                    || previous.is("]")
                    || previous.is("}")
                    || previous.is("."))
            });
        if starts_value {
            out.push(Token {
                kind: Kind::Number,
                text: "0".to_string(),
            });
        }
        out.push(token.clone());
    }
    out
}

/// `normalize(s, NFKC)` with its normal form as the string `'NFKC'`: Neo4j
/// takes the form as a keyword, which the parser would read as a variable.
/// Only the four forms, alone as the last argument; anything else is left
/// for the parser to refuse.
/// `SHOW [ALL] INDEXES | CONSTRAINTS [YIELD …] [WHERE …] …` as a call of the
/// catalog procedure that answers it (`CatalogProcedure::ShowIndexes`,
/// `ShowConstraints`): without `YIELD` it yields Neo4j's default columns; a
/// `WHERE`, `ORDER BY`, `SKIP` or `LIMIT` straight after the `YIELD` (which a
/// procedure call has no place for) goes after a `WITH` of the yielded names,
/// returned unless a `RETURN` follows.
fn rewrite_show(tokens: Vec<Token>) -> Vec<Token> {
    use crate::query::opencypher::CatalogProcedure;
    let solid = (0..tokens.len())
        .filter(|&index| !tokens[index].blank())
        .collect::<Vec<_>>();
    let word = |n: usize| solid.get(n).map(|&index| &tokens[index]);
    let is = |n: usize, words: &[&str]| word(n).is_some_and(|t| words.iter().any(|w| t.keyword(w)));
    if !is(0, &["SHOW"]) {
        return tokens;
    }
    let mut n = 1;
    if is(n, &["ALL"]) {
        n += 1;
    }
    let (procedure, name) = if is(n, &["INDEX", "INDEXES"]) {
        (CatalogProcedure::ShowIndexes, "hydradb.showIndexes")
    } else if is(n, &["CONSTRAINT", "CONSTRAINTS"]) {
        (CatalogProcedure::ShowConstraints, "hydradb.showConstraints")
    } else {
        return tokens;
    };
    n += 1;
    let all = procedure.columns().join(", ");
    let defaults = procedure.default_columns().join(", ");
    let rest = |n: usize| text(&tokens[solid.get(n).copied().unwrap_or(tokens.len())..]);
    let mut out = format!("CALL {name}() YIELD ");
    if is(n, &["YIELD"]) {
        n += 1;
        let (items, names, after) = if word(n).is_some_and(|t| t.is("*")) {
            (all.clone(), all.clone(), n + 1)
        } else {
            let start = n;
            let mut names = Vec::new();
            let name = |token: &Token| matches!(token.kind, Kind::Word | Kind::Backtick);
            loop {
                let Some(item) = word(n).filter(|t| name(t)) else {
                    return tokens;
                };
                let mut bound = item.text.clone();
                n += 1;
                if is(n, &["AS"]) {
                    let Some(alias) = word(n + 1).filter(|t| name(t)) else {
                        return tokens;
                    };
                    bound = alias.text.clone();
                    n += 2;
                }
                names.push(bound);
                if !word(n).is_some_and(|t| t.is(",")) {
                    break;
                }
                n += 1;
            }
            let end = solid.get(n).copied().unwrap_or(tokens.len());
            (
                text(&tokens[solid[start]..end]).trim_end().to_string(),
                names.join(", "),
                n,
            )
        };
        out.push_str(&items);
        if is(after, &["ORDER", "SKIP", "LIMIT", "WHERE"]) {
            let mut depth = 0usize;
            let returns = solid[after..].iter().any(|&index| {
                let token = &tokens[index];
                if token.is("(") || token.is("[") || token.is("{") {
                    depth += 1;
                } else if token.is(")") || token.is("]") || token.is("}") {
                    depth = depth.saturating_sub(1);
                }
                depth == 0 && token.keyword("RETURN")
            });
            out.push_str(&format!(" WITH {names} {}", rest(after).trim_end()));
            if !returns {
                out.push_str(&format!(" RETURN {names}"));
            }
        } else {
            out.push(' ');
            out.push_str(&rest(after));
        }
    } else if is(n, &["WHERE"]) {
        out.push_str(&format!(
            "{all} WITH {all} {} RETURN {defaults}",
            rest(n).trim_end().trim_end_matches(';')
        ));
    } else if word(n).is_none_or(|t| t.is(";")) {
        out.push_str(&defaults);
    } else {
        return tokens;
    }
    lex(&out)
}

/// libcypher-parser reads only ASCII letters in an unquoted name, where
/// Cypher takes any Unicode letter (`:Café`, `n.prénom`): such a name is
/// quoted, which means the same.
fn quote_unicode_names(tokens: Vec<Token>) -> Vec<Token> {
    tokens
        .into_iter()
        .map(|token| {
            if token.kind != Kind::Word || token.text.is_ascii() {
                return token;
            }
            let (sigil, name) = match token.text.strip_prefix('$') {
                Some(name) => ("$", name),
                None => ("", token.text.as_str()),
            };
            Token {
                kind: Kind::Word,
                text: format!("{sigil}`{name}`"),
            }
        })
        .collect()
}

/// `CALL p() YIELD a, b AS c WHERE …` becomes `… YIELD a, b AS c WITH a, c
/// WHERE …`: libcypher-parser's `CALL` has no predicate.
fn rewrite_yield_where(mut tokens: Vec<Token>) -> Vec<Token> {
    let name = |token: &Token| matches!(token.kind, Kind::Word | Kind::Backtick);
    let mut at = 0;
    while at < tokens.len() {
        if !tokens[at].keyword("yield") {
            at += 1;
            continue;
        }
        let mut names = Vec::new();
        let mut cursor = next_solid(&tokens, at + 1);
        if let Some(star) = cursor.filter(|&index| tokens[index].is("*")) {
            names.push("*".to_string());
            cursor = next_solid(&tokens, star + 1);
        } else {
            while let Some(item) = cursor.filter(|&index| name(&tokens[index])) {
                let mut last = item;
                let mut bound = tokens[item].text.clone();
                if let Some(keyword) =
                    next_solid(&tokens, item + 1).filter(|&index| tokens[index].keyword("as"))
                {
                    match next_solid(&tokens, keyword + 1).filter(|&index| name(&tokens[index])) {
                        Some(alias) => {
                            bound = tokens[alias].text.clone();
                            last = alias;
                        }
                        None => break,
                    }
                }
                names.push(bound);
                cursor = next_solid(&tokens, last + 1);
                match cursor.filter(|&index| tokens[index].is(",")) {
                    Some(comma) => cursor = next_solid(&tokens, comma + 1),
                    None => break,
                }
            }
        }
        match cursor.filter(|&index| tokens[index].keyword("where")) {
            Some(predicate) if !names.is_empty() => {
                let mut with = vec![Token::word("WITH"), Token::space()];
                for (position, bound) in names.iter().enumerate() {
                    if position > 0 {
                        with.extend([Token::punct(","), Token::space()]);
                    }
                    with.push(Token {
                        kind: Kind::Word,
                        text: bound.clone(),
                    });
                }
                with.push(Token::space());
                let inserted = with.len();
                tokens.splice(predicate..predicate, with);
                at = predicate + inserted;
            }
            _ => at += 1,
        }
    }
    tokens
}

fn rewrite_normalize_forms(mut tokens: Vec<Token>) -> Vec<Token> {
    let mut at = 0;
    while at < tokens.len() {
        let call = tokens[at].keyword("normalize")
            && (0..at)
                .rev()
                .find(|&index| !tokens[index].blank())
                .is_none_or(|index| !tokens[index].is("."));
        let open = next_solid(&tokens, at + 1).filter(|&index| tokens[index].is("("));
        if let (true, Some(open)) = (call, open) {
            if let Some(close) = closing(&tokens, open) {
                let mut depth = 0usize;
                let mut last_comma = None;
                for (index, token) in tokens.iter().enumerate().take(close).skip(open + 1) {
                    if token.is("(") || token.is("[") || token.is("{") {
                        depth += 1;
                    } else if token.is(")") || token.is("]") || token.is("}") {
                        depth = depth.saturating_sub(1);
                    } else if depth == 0 && token.is(",") {
                        last_comma = Some(index);
                    }
                }
                let solid: Vec<usize> = last_comma
                    .map(|comma| (comma + 1..close).filter(|&i| !tokens[i].blank()).collect())
                    .unwrap_or_default();
                if let [form] = solid[..] {
                    let upper = tokens[form].text.to_ascii_uppercase();
                    if tokens[form].kind == Kind::Word
                        && matches!(upper.as_str(), "NFC" | "NFD" | "NFKC" | "NFKD")
                    {
                        tokens[form] = Token {
                            kind: Kind::Text,
                            text: format!("'{upper}'"),
                        };
                    }
                }
            }
        }
        at += 1;
    }
    tokens
}

/// A statement ending in `FOREACH (x IN list | <updates>)` as
/// `UNWIND list AS x <updates>`: the same writes, one row per element after
/// one per incoming row, and no rows out either way. Neo4j iterates a
/// non-list value once and a null not at all, as UNWIND does.
///
/// Only that shape: a FOREACH before another clause keeps its incoming rows,
/// which UNWIND would multiply, so the statement is left as written (and
/// refused). So is a body that is not all updating clauses (Cypher refuses
/// `FOREACH (x IN l | MATCH …)`, which UNWIND would accept).
fn rewrite_foreach(tokens: Vec<Token>) -> Vec<Token> {
    match foreach_tail(&tokens) {
        Some(Some(rewritten)) => rewritten,
        _ => tokens,
    }
}

/// `Some(None)`: no FOREACH at this level; `Some(Some(_))`: the rewrite;
/// `None`: a FOREACH this cannot rewrite exactly.
fn foreach_tail(tokens: &[Token]) -> Option<Option<Vec<Token>>> {
    const UPDATING: [&str; 7] = [
        "create", "merge", "set", "delete", "detach", "remove", "foreach",
    ];
    const NOT_UPDATING: [&str; 11] = [
        "match", "optional", "with", "return", "unwind", "call", "load", "union", "where", "yield",
        "use",
    ];
    let mut depth = 0usize;
    let mut at = None;
    for (index, token) in tokens.iter().enumerate() {
        if token.is("(") || token.is("[") || token.is("{") {
            depth += 1;
        } else if token.is(")") || token.is("]") || token.is("}") {
            depth = depth.checked_sub(1)?;
        } else if depth == 0 && token.keyword("foreach") && at.is_none() {
            at = Some(index);
        }
    }
    let Some(at) = at else {
        return Some(None);
    };
    let open = next_solid(tokens, at + 1)?;
    if !tokens[open].is("(") {
        return None;
    }
    let close = closing(tokens, open)?;
    // Nothing after it but blanks and a closing `;`.
    if tokens[close + 1..]
        .iter()
        .any(|token| !token.blank() && !token.is(";"))
    {
        return None;
    }
    let inside = &tokens[open + 1..close];
    let variable = next_solid(inside, 0)?;
    if !matches!(inside[variable].kind, Kind::Word | Kind::Backtick) {
        return None;
    }
    let keyword_in = next_solid(inside, variable + 1)?;
    if !inside[keyword_in].keyword("in") {
        return None;
    }
    // The list runs to the first `|` outside brackets.
    let mut depth = 0usize;
    let mut bar = None;
    for (index, token) in inside.iter().enumerate().skip(keyword_in + 1) {
        if token.is("(") || token.is("[") || token.is("{") {
            depth += 1;
        } else if token.is(")") || token.is("]") || token.is("}") {
            depth = depth.checked_sub(1)?;
        } else if depth == 0 && token.is("|") {
            bar = Some(index);
            break;
        }
    }
    let bar = bar?;
    let list = &inside[keyword_in + 1..bar];
    let body = &inside[bar + 1..];
    if !list.iter().any(|token| !token.blank()) {
        return None;
    }
    let first = next_solid(body, 0)?;
    if !UPDATING.iter().any(|word| body[first].keyword(word)) {
        return None;
    }
    // No reading or projecting clause at the body's own level (`ON MATCH`
    // of a MERGE is not one; nor is a property or label spelled like one).
    let mut depth = 0usize;
    let mut previous: Option<&Token> = None;
    for token in body {
        if token.is("(") || token.is("[") || token.is("{") {
            depth += 1;
        } else if token.is(")") || token.is("]") || token.is("}") {
            depth = depth.checked_sub(1)?;
        } else if depth == 0
            && NOT_UPDATING.iter().any(|word| token.keyword(word))
            && !(token.keyword("match") && previous.is_some_and(|p| p.keyword("on")))
            && !previous.is_some_and(|p| p.is(".") || p.is(":"))
        {
            return None;
        }
        if !token.blank() {
            previous = Some(token);
        }
    }
    let body = match foreach_tail(body)? {
        Some(rewritten) => rewritten,
        None => body.to_vec(),
    };
    let mut out = tokens[..at].to_vec();
    out.push(Token::word("UNWIND"));
    out.push(Token::space());
    out.extend(list.iter().cloned());
    out.push(Token::space());
    out.push(Token::word("AS"));
    out.push(Token::space());
    out.push(inside[variable].clone());
    out.push(Token::space());
    out.extend(body);
    out.extend(tokens[close + 1..].iter().cloned());
    Some(Some(out))
}

/// `[OPTIONAL] CALL [(…)] { … }` as `CALL __hydradb_subquery(…) YIELD …`.
/// One that writes in batches (`IN TRANSACTIONS`) is left as it is.
fn rewrite_call_subqueries(tokens: Vec<Token>) -> Vec<Token> {
    let mut out: Vec<Token> = Vec::with_capacity(tokens.len());
    let mut index = 0;
    while index < tokens.len() {
        if tokens[index].keyword("call") {
            if let Some((rewritten, end)) = call_subquery(&tokens, index, &mut out) {
                out.extend(rewritten);
                index = end;
                continue;
            }
        }
        out.push(tokens[index].clone());
        index += 1;
    }
    out
}

/// The `CALL` at `at` rewritten and the index after it, if it starts a
/// subquery; takes a preceding `OPTIONAL` off `out`.
fn call_subquery(tokens: &[Token], at: usize, out: &mut Vec<Token>) -> Option<(Vec<Token>, usize)> {
    let mut open = next_solid(tokens, at + 1)?;
    // `None`: every variable (`CALL (*)`); else those listed.
    let mut imports: Option<Vec<String>> = Some(Vec::new());
    let mut scoped = false;
    if tokens[open].is("(") {
        let close = closing(tokens, open)?;
        let inside: Vec<&Token> = tokens[open + 1..close]
            .iter()
            .filter(|t| !t.blank())
            .collect();
        if inside.len() == 1 && inside[0].is("*") {
            imports = None;
        } else {
            let mut names = Vec::new();
            for (position, token) in inside.iter().enumerate() {
                match position % 2 {
                    0 if matches!(token.kind, Kind::Word | Kind::Backtick) => {
                        names.push(token.text.clone())
                    }
                    1 if token.is(",") => {}
                    _ => return None,
                }
            }
            imports = Some(names);
        }
        scoped = true;
        open = next_solid(tokens, close + 1)?;
    }
    if !tokens[open].is("{") {
        return None;
    }
    let close = closing(tokens, open)?;
    let inner = &tokens[open + 1..close];
    // `IN TRANSACTIONS …`: written in place here, so the statement parses
    // and is authorised as what it writes; the executor batches it
    // (`in_transactions`), committing each batch on its own.
    if next_solid(tokens, close + 1).is_some_and(|next| tokens[next].keyword("in")) {
        let after = in_transactions_suffix(tokens, close + 1)?;
        if returned_names(inner)?.is_empty() {
            let inlined = inline_unit_writes(inner, !scoped, out, &tokens[after..])?;
            return Some((inlined, after));
        }
        return None;
    }
    if !scoped {
        imports = Some(importing_with(inner));
    }
    let outputs = returned_names(inner)?;
    // A unit subquery that only writes, one row per input row, is those
    // writes in place (`inline_unit_writes`).
    if outputs.is_empty()
        && !out
            .iter()
            .rev()
            .find(|t| !t.blank())
            .is_some_and(|t| t.keyword("optional"))
    {
        if let Some(inlined) = inline_unit_writes(inner, !scoped, out, &tokens[close + 1..]) {
            return Some((inlined, close + 1));
        }
    }
    let optional = out
        .iter()
        .rposition(|token| !token.blank())
        .filter(|&last| out[last].keyword("optional"));
    if let Some(last) = optional {
        out.truncate(last);
    }
    let procedure = if optional.is_some() {
        OPTIONAL_SUBQUERY_PROCEDURE
    } else {
        SUBQUERY_PROCEDURE
    };
    let mut call = format!("CALL {procedure}({}, ", quoted(&text(inner)));
    match imports {
        None => call.push('2'),
        Some(names) => {
            call.push('1');
            for name in names {
                call.push_str(", ");
                call.push_str(&name);
            }
        }
    }
    call.push(')');
    if !outputs.is_empty() {
        call.push_str(" YIELD ");
        call.push_str(&outputs.join(", "));
    }
    Some((lex(&call), close + 1))
}

/// A unit `CALL { … }` (no `RETURN`) whose clauses each give exactly one row
/// per input row — `CREATE`, `SET`, `REMOVE`, `[DETACH] DELETE`, a `MERGE`
/// of one node (with its `ON CREATE` / `ON MATCH`) — as those clauses
/// written in place: it runs once per outer row and passes the row on, which
/// the clauses then do themselves. An older form's importing `WITH` is
/// dropped (in place it would narrow the outer scope). `None` when a clause
/// may change the row count (`MATCH`, a relationship `MERGE`, …) or a
/// variable the subquery creates is used after it (in place, the outer
/// query would see it).
fn inline_unit_writes(
    inner: &[Token],
    older_form: bool,
    before: &[Token],
    after: &[Token],
) -> Option<Vec<Token>> {
    let mut body = inner;
    if older_form {
        if let Some(with) = next_solid(inner, 0).filter(|&at| inner[at].keyword("with")) {
            // Skip `WITH a, b`: to the next clause word.
            let end = (with + 1..inner.len())
                .find(|&at| {
                    inner[at].kind == Kind::Word
                        && CLAUSE_WORDS.contains(&inner[at].text.to_ascii_lowercase().as_str())
                })
                .unwrap_or(inner.len());
            body = &inner[end..];
        }
    }
    let solid: Vec<&Token> = body.iter().filter(|t| !t.blank()).collect();
    if solid.is_empty() {
        return None;
    }
    // Last in the statement, nothing sees the row count after it: reads
    // (`MATCH`, `OPTIONAL MATCH`, `UNWIND`) and a relationship `MERGE`
    // inside write what they would per outer row. A `WITH`, an aggregate or
    // a `LIMIT` would group or cut across the rows instead of per row.
    let last = after.iter().all(|t| t.blank() || t.is(";"));
    let mut depth = 0usize;
    let mut clause = String::new();
    let mut previous: Option<&Token> = None;
    for (index, token) in solid.iter().enumerate() {
        if token.is("(") || token.is("[") || token.is("{") {
            depth += 1;
        } else if token.is(")") || token.is("]") || token.is("}") {
            depth = depth.saturating_sub(1);
        } else if token.kind == Kind::Word
            && AGGREGATES.contains(&token.text.to_ascii_lowercase().as_str())
            && solid.get(index + 1).is_some_and(|next| next.is("("))
        {
            return None;
        } else if depth == 0 && token.kind == Kind::Word {
            let word = token.text.to_ascii_lowercase();
            let after_on = previous.is_some_and(|p| p.keyword("on"));
            match word.as_str() {
                "create" | "match" if after_on => {}
                "create" | "merge" | "set" | "delete" | "detach" | "remove" => clause = word,
                "match" | "optional" | "unwind" | "where" if last => clause = word,
                _ if CLAUSE_WORDS.contains(&word.as_str()) || word == "where" => return None,
                _ => {}
            }
        } else if depth == 0
            && !last
            && clause == "merge"
            && (token.is("-") || token.is("<") || token.is(">"))
        {
            // A relationship MERGE may match several rows.
            return None;
        }
        previous = Some(token);
    }
    // A name also used before the CALL is the outer variable, whatever the
    // import form; the rest the subquery creates.
    let outer = variable_words(before);
    let created: std::collections::BTreeSet<String> = variable_words(body)
        .into_iter()
        .filter(|word| !outer.contains(word))
        .collect();
    let later = variable_words(after);
    if created.iter().any(|word| later.contains(word)) {
        return None;
    }
    let mut inlined = vec![Token::space()];
    inlined.extend(body.iter().cloned());
    inlined.push(Token::space());
    Some(inlined)
}

/// `IN TRANSACTIONS [OF n ROW[S]] [ON ERROR CONTINUE|BREAK|FAIL]` from
/// `from`: the index after it and its batch size and error mode.
fn in_transactions_clause(tokens: &[Token], from: usize) -> Option<(usize, usize, OnError)> {
    let mut at = next_solid(tokens, from)?;
    if !tokens[at].keyword("in") {
        return None;
    }
    at = next_solid(tokens, at + 1)?;
    if !tokens[at].keyword("transactions") {
        return None;
    }
    let mut end = at + 1;
    let mut rows = 1000;
    let mut on_error = OnError::Fail;
    if let Some(of) = next_solid(tokens, end).filter(|&of| tokens[of].keyword("of")) {
        let count = next_solid(tokens, of + 1)?;
        rows = tokens[count]
            .text
            .parse::<usize>()
            .ok()
            .filter(|rows| *rows > 0)?;
        let unit = next_solid(tokens, count + 1)?;
        if !(tokens[unit].keyword("row") || tokens[unit].keyword("rows")) {
            return None;
        }
        end = unit + 1;
    }
    if let Some(on) = next_solid(tokens, end).filter(|&on| tokens[on].keyword("on")) {
        let error = next_solid(tokens, on + 1).filter(|&e| tokens[e].keyword("error"))?;
        let mode = next_solid(tokens, error + 1)?;
        on_error = match tokens[mode].text.to_ascii_lowercase().as_str() {
            "fail" => OnError::Fail,
            "continue" => OnError::Continue,
            "break" => OnError::Break,
            _ => return None,
        };
        end = mode + 1;
    }
    Some((end, rows, on_error))
}

fn in_transactions_suffix(tokens: &[Token], from: usize) -> Option<usize> {
    in_transactions_clause(tokens, from).map(|(end, _, _)| end)
}

/// What `ON ERROR` does when a batch of `IN TRANSACTIONS` fails: `Fail` (the
/// default) stops and fails the statement, the batches before it staying
/// committed; `Continue` skips the batch; `Break` stops without failing.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum OnError {
    Fail,
    Continue,
    Break,
}

/// Where an `IN TRANSACTIONS` statement's batches come from.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum BatchSource {
    /// `UNWIND $parameter AS x CALL (x) { … }`: the list, `rows` at a time.
    Parameter(String),
    /// `MATCH … CALL (n) { [DETACH] DELETE n }`: `statement` (with its
    /// `LIMIT rows`) again until a batch matches nothing — each batch
    /// deletes what it matched, so the next matches the rest.
    DeleteMatched,
    /// Any other reads before the CALL: `driving` (those reads returning
    /// the imported variables) runs once, and its rows go to `statement`
    /// (`body`, the subquery's writes) a batch at a time, each row's nodes
    /// found again by their ids (`InTransactions::batch_statement`).
    Rows {
        driving: String,
        imports: Vec<String>,
        body: String,
    },
}

/// `CALL { … } IN TRANSACTIONS` as the executor batches it: one batch's
/// statement (the subquery written in place), the batch size and the error
/// mode. `None` for any other statement; one whose shape cannot be batched
/// (see `BatchSource`) is `Some(Err(reason))`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct InTransactions {
    pub source: BatchSource,
    pub statement: String,
    pub rows: usize,
    pub on_error: OnError,
}

pub(crate) fn in_transactions(query: &str) -> Option<std::result::Result<InTransactions, String>> {
    if !query.to_ascii_lowercase().contains("transactions") {
        return None;
    }
    let tokens = lex(query);
    // The top-level CALL followed by `{ … } IN TRANSACTIONS`.
    let mut depth = 0usize;
    let mut found = None;
    for (index, token) in tokens.iter().enumerate() {
        if token.is("(") || token.is("[") || token.is("{") {
            depth += 1;
        } else if token.is(")") || token.is("]") || token.is("}") {
            depth = depth.saturating_sub(1);
        } else if depth == 0 && token.keyword("call") {
            let mut open = next_solid(&tokens, index + 1)?;
            let mut scope = None;
            if tokens[open].is("(") {
                let close = closing(&tokens, open)?;
                scope = Some((open, close));
                open = next_solid(&tokens, close + 1)?;
            }
            if !tokens[open].is("{") {
                continue;
            }
            let close = closing(&tokens, open)?;
            if let Some((end, rows, on_error)) = in_transactions_clause(&tokens, close + 1) {
                found = Some((index, scope, open, close, end, rows, on_error));
                break;
            }
        }
    }
    let (call, scope, open, close, end, rows, on_error) = found?;
    if tokens[end..].iter().any(|t| !t.blank() && !t.is(";")) {
        return Some(Err(
            "clauses after CALL { … } IN TRANSACTIONS are not supported".to_string(),
        ));
    }
    let prefix = &tokens[..call];
    let inner = &tokens[open + 1..close];
    let refuse = |reason: &str| Some(Err(reason.to_string()));
    if returned_names(inner).is_none_or(|names| !names.is_empty()) {
        return refuse("CALL { … } IN TRANSACTIONS runs a subquery without RETURN");
    }
    let Some(body) = inline_unit_writes(inner, scope.is_none(), prefix, &[]) else {
        return refuse(
            "CALL { … } IN TRANSACTIONS runs writes that each give one row per input row \
             (CREATE, SET, REMOVE, DELETE, a one-node MERGE)",
        );
    };
    let body = text(&body);
    let solid: Vec<&Token> = prefix.iter().filter(|t| !t.blank()).collect();
    // `UNWIND $p AS x`
    if let [unwind, parameter, as_word, _alias] = solid.as_slice() {
        if unwind.keyword("unwind")
            && parameter.kind == Kind::Word
            && parameter.text.starts_with('$')
            && as_word.keyword("as")
        {
            return Some(Ok(InTransactions {
                source: BatchSource::Parameter(parameter.text[1..].to_string()),
                statement: format!("{} {}", text(prefix).trim_end(), body.trim()),
                rows,
                on_error,
            }));
        }
    }
    // `MATCH … CALL (n) { [DETACH] DELETE n }`
    let starts_with_match = solid.first().is_some_and(|t| t.keyword("match"));
    let reads_only = !solid.iter().any(|t| {
        t.kind == Kind::Word
            && [
                "create", "merge", "set", "delete", "detach", "remove", "unwind", "with", "call",
                "return",
            ]
            .contains(&t.text.to_ascii_lowercase().as_str())
    });
    let imported: Vec<&Token> = match scope {
        Some((open, close)) => tokens[open + 1..close]
            .iter()
            .filter(|t| !t.blank())
            .collect(),
        None => Vec::new(),
    };
    let body_words: Vec<String> = lex(&body)
        .into_iter()
        .filter(|t| !t.blank())
        .map(|t| t.text.to_ascii_lowercase())
        .collect();
    if let ([variable], true, true) = (imported.as_slice(), starts_with_match, reads_only) {
        let deletes_it = matches!(
            body_words.iter().map(String::as_str).collect::<Vec<_>>().as_slice(),
            ["delete", name] | ["detach", "delete", name] if *name == variable.text.to_ascii_lowercase()
        );
        if deletes_it && variable.kind == Kind::Word {
            return Some(Ok(InTransactions {
                source: BatchSource::DeleteMatched,
                statement: format!(
                    "{} WITH {} LIMIT {rows} {}",
                    text(prefix).trim_end(),
                    variable.text,
                    body.trim()
                ),
                rows,
                on_error,
            }));
        }
    }
    // Any other reads: their rows, then the writes a batch at a time.
    let imports: Option<Vec<String>> = match scope {
        Some(_) if imported.len() == 1 && imported[0].is("*") => None,
        Some(_) => imported
            .iter()
            .filter(|t| !t.is(","))
            .map(|t| matches!(t.kind, Kind::Word | Kind::Backtick).then(|| t.text.clone()))
            .collect(),
        None => Some(importing_with(inner)),
    };
    let reads = !solid.iter().any(|t| {
        t.kind == Kind::Word
            && [
                "create", "merge", "set", "delete", "detach", "remove", "call", "return", "union",
            ]
            .contains(&t.text.to_ascii_lowercase().as_str())
    });
    match imports {
        Some(imports) if reads && !solid.is_empty() => {
            let projection = if imports.is_empty() {
                // Nothing imported: one row per input row still runs it.
                "1 AS __hydradb_unit".to_string()
            } else {
                imports
                    .iter()
                    .map(|name| format!("{name} AS {name}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            Some(Ok(InTransactions {
                source: BatchSource::Rows {
                    driving: format!("{} RETURN {projection}", text(prefix).trim_end()),
                    imports,
                    body: body.trim().to_string(),
                },
                statement: String::new(),
                rows,
                on_error,
            }))
        }
        None => refuse("CALL (*) { … } IN TRANSACTIONS needs the variables it imports listed"),
        _ => refuse(
            "CALL { … } IN TRANSACTIONS is batched from reads (MATCH, UNWIND, WITH) before it",
        ),
    }
}

impl InTransactions {
    /// One batch's statement for `BatchSource::Rows`: the batch's rows from
    /// `$__hydradb_batch`, each value import bound by name and each node
    /// import (`nodes`) found again by its id, then the writes.
    pub(crate) fn batch_statement(imports: &[String], nodes: &[String], body: &str) -> String {
        let mut statement = String::from("UNWIND $__hydradb_batch AS __hydradb_row");
        let values: Vec<&String> = imports
            .iter()
            .filter(|name| !nodes.contains(name))
            .collect();
        if !values.is_empty() {
            statement.push_str(" WITH __hydradb_row");
            for name in values {
                statement.push_str(&format!(", __hydradb_row.{name} AS {name}"));
            }
        }
        for name in nodes {
            statement.push_str(&format!(
                " MATCH ({name}) WHERE id({name}) = __hydradb_row.{name}"
            ));
        }
        statement.push(' ');
        statement.push_str(body);
        statement
    }
}

/// Aggregating functions: inside a unit subquery they group per outer row,
/// which its clauses in place would not.
const AGGREGATES: [&str; 10] = [
    "count",
    "collect",
    "sum",
    "avg",
    "min",
    "max",
    "stdev",
    "stdevp",
    "percentilecont",
    "percentiledisc",
];

/// The variables an older-form subquery imports: those its leading
/// `WITH a, b` names, when that is all it does.
fn importing_with(inner: &[Token]) -> Vec<String> {
    let Some(start) = next_solid(inner, 0).filter(|&start| inner[start].keyword("with")) else {
        return Vec::new();
    };
    let mut names = Vec::new();
    let mut expect_name = true;
    for token in inner[start + 1..].iter().filter(|t| !t.blank()) {
        if expect_name && matches!(token.kind, Kind::Word | Kind::Backtick) {
            if CLAUSE_WORDS.contains(&token.text.to_ascii_lowercase().as_str())
                || token.keyword("where")
            {
                break;
            }
            names.push(token.text.clone());
        } else if !expect_name && token.is(",") {
        } else if !expect_name
            && token.kind == Kind::Word
            && (CLAUSE_WORDS.contains(&token.text.to_ascii_lowercase().as_str())
                || token.keyword("where"))
        {
            break;
        } else {
            // `WITH a AS b`, `WITH a.x`: not an importing WITH.
            return Vec::new();
        }
        expect_name = !expect_name;
    }
    names
}

/// The column names of the last top-level `RETURN` in a subquery: each
/// item's `AS` name or bare variable. `Some(empty)` when it returns nothing;
/// `None` when an item has no name (`RETURN *`, `RETURN a.x`).
fn returned_names(inner: &[Token]) -> Option<Vec<String>> {
    let mut depth = 0usize;
    let mut last_return = None;
    for (index, token) in inner.iter().enumerate() {
        if token.is("(") || token.is("[") || token.is("{") {
            depth += 1;
        } else if token.is(")") || token.is("]") || token.is("}") {
            depth = depth.checked_sub(1)?;
        } else if depth == 0 && token.keyword("return") {
            last_return = Some(index);
        }
    }
    let Some(start) = last_return else {
        return Some(Vec::new());
    };
    let mut items: Vec<Vec<&Token>> = vec![Vec::new()];
    depth = 0;
    for token in inner[start + 1..].iter().filter(|t| !t.blank()) {
        if depth == 0
            && token.kind == Kind::Word
            && ["order", "skip", "limit"].contains(&token.text.to_ascii_lowercase().as_str())
        {
            break;
        }
        if token.is("(") || token.is("[") || token.is("{") {
            depth += 1;
        } else if token.is(")") || token.is("]") || token.is("}") {
            depth = depth.checked_sub(1)?;
        }
        if depth == 0 && token.is(",") {
            items.push(Vec::new());
        } else {
            items.last_mut()?.push(token);
        }
    }
    if items
        .first()?
        .first()
        .is_some_and(|t| t.keyword("distinct"))
    {
        items[0].remove(0);
    }
    items
        .into_iter()
        .map(|item| match item.as_slice() {
            [name] if matches!(name.kind, Kind::Word | Kind::Backtick) => Some(name.text.clone()),
            [.., as_word, name]
                if as_word.keyword("as") && matches!(name.kind, Kind::Word | Kind::Backtick) =>
            {
                Some(name.text.clone())
            }
            _ => None,
        })
        .collect()
}

/// `EXISTS { … }`, `COUNT { … }` and `COLLECT { … }`, innermost first. A
/// brace, not a parenthesis, tells them from the `count()` and `collect()`
/// functions.
fn rewrite_exists(tokens: Vec<Token>) -> Vec<Token> {
    rewrite_exists_within(tokens, &[])
}

/// `rewrite_exists` of a subquery's inside: `enclosing` is the statement
/// text before it at every level out, whose variables it may import too —
/// `n` in `MATCH (n) WHERE EXISTS { MATCH (m) WHERE EXISTS { (n)-->(m) } }`
/// is the outer `n`, not a new one the innermost subquery matches freely.
fn rewrite_exists_within(tokens: Vec<Token>, enclosing: &[Token]) -> Vec<Token> {
    let mut out = Vec::with_capacity(tokens.len());
    let mut index = 0;
    while index < tokens.len() {
        let token = &tokens[index];
        let carrier_function = if token.keyword("exists") {
            Some(EXISTS_QUERY_FUNCTION)
        } else if token.keyword("count") {
            Some(COUNT_QUERY_FUNCTION)
        } else if token.keyword("collect") {
            Some(COLLECT_QUERY_FUNCTION)
        } else {
            None
        };
        if let Some(function) = carrier_function {
            if let Some(open) = next_solid(&tokens, index + 1).filter(|&open| tokens[open].is("{"))
            {
                if let Some(close) = closing(&tokens, open) {
                    let mut scope = enclosing.to_vec();
                    scope.extend(out.iter().cloned());
                    let inner = rewrite_exists_within(tokens[open + 1..close].to_vec(), &scope);
                    let simple = (function == EXISTS_QUERY_FUNCTION)
                        .then(|| exists_carrier(&inner))
                        .flatten()
                        .filter(|_| !has_label_expression(&inner));
                    if let Some(carrier) =
                        simple.or_else(|| exists_query_carrier(function, &inner, &scope))
                    {
                        out.extend(carrier);
                        index = close + 1;
                        continue;
                    }
                }
            }
        }
        out.push(token.clone());
        index += 1;
    }
    out
}

/// `__hydradb_exists([pattern WHERE condition | 1])` for the inside of an
/// `EXISTS { }` with one pattern and an optional `WHERE`; `None` otherwise.
fn exists_carrier(inner: &[Token]) -> Option<Vec<Token>> {
    let mut start = next_solid(inner, 0)?;
    if inner[start].keyword("match") {
        start = next_solid(inner, start + 1)?;
    }
    let body = &inner[start..];
    let mut depth = 0usize;
    let mut where_at = None;
    for (index, token) in body.iter().enumerate() {
        if token.is("(") || token.is("[") || token.is("{") {
            depth += 1;
        } else if token.is(")") || token.is("]") || token.is("}") {
            depth = depth.checked_sub(1)?;
        } else if depth == 0 {
            if token.is(",") {
                return None;
            }
            if token.kind == Kind::Word {
                let word = token.text.to_ascii_lowercase();
                if word == "where" && where_at.is_none() {
                    where_at = Some(index);
                } else if matches!(
                    word.as_str(),
                    "match" | "optional" | "return" | "with" | "unwind" | "call" | "union"
                ) {
                    return None;
                }
            }
        }
    }
    let (pattern, condition) = match where_at {
        Some(at) => (&body[..at], Some(&body[at + 1..])),
        None => (body, None),
    };
    if pattern.iter().all(Token::blank) {
        return None;
    }
    let mut carrier = vec![
        Token::word(EXISTS_SUBQUERY_FUNCTION),
        Token::punct("("),
        Token::punct("["),
    ];
    carrier.extend(pattern.iter().cloned());
    if let Some(condition) = condition {
        carrier.push(Token::space());
        carrier.push(Token::word("WHERE"));
        carrier.extend(condition.iter().cloned());
    }
    carrier.extend([
        Token::space(),
        Token::punct("|"),
        Token::space(),
        Token {
            kind: Kind::Number,
            text: "1".to_string(),
        },
        Token::punct("]"),
        Token::punct(")"),
    ]);
    Some(carrier)
}

/// Whether a one-pattern `EXISTS { }` has a label expression, which only a
/// `MATCH` (the general carrier) can take apart.
fn has_label_expression(inner: &[Token]) -> bool {
    let mut probe = vec![Token::word("MATCH"), Token::space()];
    probe.extend(inner.iter().cloned());
    rewrite_label_expressions(probe.clone(), &mut 0) != probe
}

/// `__hydradb_exists_query('<inner>', x, y)` for any other `EXISTS { }`:
/// several patterns, `WITH`, `RETURN`, `UNION`. A bare pattern list gets its
/// `MATCH`, a query without `RETURN` one. It imports the variables it shares
/// with the statement before it (`before`); a word there that is not a
/// variable in scope is refused by the lowering, not misread.
fn exists_query_carrier(function: &str, inner: &[Token], before: &[Token]) -> Option<Vec<Token>> {
    let named = name_returned_columns(inner);
    let inner = named.as_slice();
    let start = next_solid(inner, 0)?;
    let mut body = text(inner);
    if inner[start].is("(") {
        body = format!("MATCH {body}");
    }
    if returned_names(inner)?.is_empty() {
        // `COLLECT { }` must say what it collects.
        if function == COLLECT_QUERY_FUNCTION {
            return None;
        }
        body.push_str(&format!(" RETURN 1 AS {GENERATED_VARIABLE_PREFIX}one"));
    }
    let outer = variable_words(before);
    let imports: Vec<String> = variable_words(inner)
        .into_iter()
        .filter(|word| outer.contains(word))
        .collect();
    let mut carrier = format!("{function}({}", quoted(&body));
    for name in imports {
        carrier.push_str(", ");
        carrier.push_str(&name);
    }
    carrier.push(')');
    Some(lex(&carrier))
}

/// `inner` with each top-level `RETURN` item that has no name (`RETURN m.x`)
/// given one by position (`AS __hydradb_col0`), the same in every `UNION`
/// arm: an expression subquery may return unnamed columns, but its RETURN is
/// lowered as a `WITH`, which needs them named.
fn name_returned_columns(inner: &[Token]) -> Vec<Token> {
    let mut out = Vec::with_capacity(inner.len());
    let mut depth = 0usize;
    let mut index = 0;
    while index < inner.len() {
        let token = &inner[index];
        if token.is("(") || token.is("[") || token.is("{") {
            depth += 1;
        } else if token.is(")") || token.is("]") || token.is("}") {
            depth = depth.saturating_sub(1);
        } else if depth == 0 && token.keyword("return") {
            out.push(token.clone());
            index += 1;
            // The items: to ORDER/SKIP/LIMIT/UNION or the end, split at
            // top-level commas.
            let mut items: Vec<Vec<Token>> = vec![Vec::new()];
            let mut item_depth = 0usize;
            while index < inner.len() {
                let t = &inner[index];
                if item_depth == 0
                    && ["order", "skip", "limit", "union"]
                        .iter()
                        .any(|word| t.keyword(word))
                {
                    break;
                }
                if t.is("(") || t.is("[") || t.is("{") {
                    item_depth += 1;
                } else if t.is(")") || t.is("]") || t.is("}") {
                    item_depth = item_depth.saturating_sub(1);
                }
                if item_depth == 0 && t.is(",") {
                    items.push(Vec::new());
                } else {
                    items.last_mut().expect("one item").push(t.clone());
                }
                index += 1;
            }
            for (position, item) in items.into_iter().enumerate() {
                if position > 0 {
                    out.push(Token::punct(","));
                }
                let solid: Vec<&Token> = item.iter().filter(|t| !t.blank()).collect();
                let solid: Vec<&Token> = match solid.split_first() {
                    Some((first, rest)) if position == 0 && first.keyword("distinct") => {
                        rest.to_vec()
                    }
                    _ => solid,
                };
                let named = match solid.as_slice() {
                    [] => true,
                    // A lone variable names itself; `true`, `false` and
                    // `null` are values, not variables.
                    [only] => {
                        only.is("*")
                            || only.kind == Kind::Backtick
                            || (only.kind == Kind::Word
                                && !["true", "false", "null"]
                                    .iter()
                                    .any(|literal| only.keyword(literal)))
                    }
                    [.., as_word, name] => {
                        as_word.keyword("as") && matches!(name.kind, Kind::Word | Kind::Backtick)
                    }
                };
                let trailing = item
                    .iter()
                    .rposition(|t| !t.blank())
                    .map_or(0, |last| last + 1);
                out.extend(item[..trailing].iter().cloned());
                if !named {
                    out.extend(lex(&format!(
                        " AS {GENERATED_VARIABLE_PREFIX}col{position}"
                    )));
                }
                out.extend(item[trailing..].iter().cloned());
            }
            continue;
        }
        out.push(token.clone());
        index += 1;
    }
    out
}

/// A Cypher string literal of `text`.
fn quoted(text: &str) -> String {
    format!("'{}'", text.replace('\\', "\\\\").replace('\'', "\\'"))
}

/// Words that may name variables: not keywords, function names, property
/// keys, labels or parameters. Over-inclusive, which `exists_query_carrier`
/// tolerates.
fn variable_words(tokens: &[Token]) -> std::collections::BTreeSet<String> {
    const KEYWORDS: [&str; 34] = [
        "match",
        "optional",
        "where",
        "return",
        "with",
        "unwind",
        "as",
        "and",
        "or",
        "xor",
        "not",
        "distinct",
        "order",
        "by",
        "asc",
        "desc",
        "ascending",
        "descending",
        "skip",
        "limit",
        "union",
        "all",
        "call",
        "exists",
        "null",
        "true",
        "false",
        "in",
        "is",
        "case",
        "when",
        "then",
        "else",
        "end",
    ];
    let solid: Vec<&Token> = tokens.iter().filter(|t| !t.blank()).collect();
    let mut words = std::collections::BTreeSet::new();
    for (index, token) in solid.iter().enumerate() {
        if !matches!(token.kind, Kind::Word | Kind::Backtick) || token.text.starts_with('$') {
            continue;
        }
        let previous = index.checked_sub(1).map(|i| solid[i]);
        let next = solid.get(index + 1);
        if previous.is_some_and(|p| p.is(".") || p.is(":") || p.is("|") || p.is("&") || p.is("!"))
            || next.is_some_and(|n| n.is("("))
            // A map key: `{name: …, age: …}`.
            || (next.is_some_and(|n| n.is(":")) && previous.is_some_and(|p| p.is("{") || p.is(",")))
            || KEYWORDS.contains(&token.text.to_ascii_lowercase().as_str())
            || CLAUSE_WORDS.contains(&token.text.to_ascii_lowercase().as_str())
        {
            continue;
        }
        words.insert(token.text.clone());
    }
    words
}

/// `CREATE (n:A&B)` / `MERGE …` as `:A:B`: the conjunction is the only label
/// expression a write takes, and `&` means nothing else in Cypher.
fn rewrite_label_conjunctions_in_writes(tokens: Vec<Token>) -> Vec<Token> {
    let mut in_write = false;
    let mut depth = 0usize;
    tokens
        .into_iter()
        .map(|token| {
            if token.is("(") || token.is("[") || token.is("{") {
                depth += 1;
            } else if token.is(")") || token.is("]") || token.is("}") {
                depth = depth.saturating_sub(1);
            } else if depth == 0
                && token.kind == Kind::Word
                && CLAUSE_WORDS.contains(&token.text.to_ascii_lowercase().as_str())
            {
                in_write = token.keyword("create") || token.keyword("merge");
            }
            if in_write && depth > 0 && token.is("&") {
                Token::punct(":")
            } else {
                token
            }
        })
        .collect()
}

/// A pattern comprehension, `[(n)-->(m) WHERE c | m.x]` or `[p = (n)-->() | p]`,
/// as the `COLLECT { MATCH (n)-->(m) WHERE c RETURN m.x }` it means, which the
/// subquery carrier runs per row. A list literal (`[(1), 2]`, no relationship
/// before a `|`) and `EXISTS_SUBQUERY_FUNCTION`'s own comprehension stay.
fn rewrite_pattern_comprehensions(tokens: Vec<Token>) -> Vec<Token> {
    let mut out: Vec<Token> = Vec::with_capacity(tokens.len());
    let mut index = 0;
    while index < tokens.len() {
        let token = &tokens[index];
        if token.is("[") {
            if let Some((collect, end)) = pattern_comprehension(&tokens, index, &out) {
                out.extend(collect);
                index = end;
                continue;
            }
        }
        out.push(token.clone());
        index += 1;
    }
    out
}

/// `COLLECT { … }` for the pattern comprehension opening at `open`, and the
/// index after it.
fn pattern_comprehension(
    tokens: &[Token],
    open: usize,
    before: &[Token],
) -> Option<(Vec<Token>, usize)> {
    let mut previous = before.iter().rev().filter(|t| !t.blank());
    if previous.next().is_some_and(|t| t.is("("))
        && previous
            .next()
            .is_some_and(|t| t.text == EXISTS_SUBQUERY_FUNCTION)
    {
        return None;
    }
    let close = closing(tokens, open)?;
    let mut start = next_solid(tokens, open + 1)?;
    // A path variable: `p = (…)`.
    let mut path = Vec::new();
    if matches!(tokens[start].kind, Kind::Word | Kind::Backtick) {
        let equals = next_solid(tokens, start + 1)?;
        if !tokens[equals].is("=") {
            return None;
        }
        let pattern = next_solid(tokens, equals + 1)?;
        path = tokens[start..pattern].to_vec();
        start = pattern;
    }
    if !tokens[start].is("(") {
        return None;
    }
    let (pattern_end, nodes) = pattern_chain(tokens, start)?;
    if nodes < 2 || pattern_end > close {
        return None;
    }
    // Then `[WHERE condition] | projection`.
    let mut depth = 0usize;
    let bar = (pattern_end..close).find(|&at| {
        let t = &tokens[at];
        if t.is("(") || t.is("[") || t.is("{") {
            depth += 1;
        } else if t.is(")") || t.is("]") || t.is("}") {
            depth = depth.saturating_sub(1);
        }
        depth == 0 && t.is("|")
    })?;
    let condition = &tokens[pattern_end..bar];
    let first = condition.iter().find(|t| !t.blank());
    if first.is_some_and(|t| !t.keyword("where")) {
        return None;
    }
    // An aggregate in the condition or the result would aggregate the
    // subquery's rows, where Cypher refuses it: left as a comprehension, the
    // compile-time checks refuse it (`[(c)-->(d) | count(d)]`).
    let aggregate = tokens[pattern_end..close].windows(2).any(|pair| {
        matches!(pair[0].kind, Kind::Word)
            && ["count", "sum", "avg", "min", "max", "collect"]
                .iter()
                .any(|name| pair[0].keyword(name))
            && pair[1].is("(")
    });
    if aggregate {
        return None;
    }
    let mut collect = lex("COLLECT { MATCH ");
    collect.extend(path);
    collect.extend(tokens[start..pattern_end].iter().cloned());
    collect.extend(condition.iter().cloned());
    collect.extend(lex(" RETURN "));
    collect.extend(tokens[bar + 1..close].iter().cloned());
    collect.extend(lex(" }"));
    Some((collect, close + 1))
}

/// The pattern chain starting at the node pattern `(` at `start` — nodes
/// joined by `-[…]->`-style relationships: the index after it and its node
/// count.
fn pattern_chain(tokens: &[Token], start: usize) -> Option<(usize, usize)> {
    let mut end = closing(tokens, start)? + 1;
    let mut nodes = 1;
    // A relationship: `-`, `<-`, then optional `[…]`, then `-` or `->`.
    while let Some(mut at) = next_solid(tokens, end) {
        if !(tokens[at].is("-") || tokens[at].is("<")) {
            break;
        }
        while tokens[at].is("-") || tokens[at].is("<") || tokens[at].is(">") {
            at = next_solid(tokens, at + 1)?;
        }
        if tokens[at].is("[") {
            at = next_solid(tokens, closing(tokens, at)? + 1)?;
            while tokens[at].is("-") || tokens[at].is(">") {
                at = next_solid(tokens, at + 1)?;
            }
        }
        if !tokens[at].is("(") {
            return None;
        }
        nodes += 1;
        end = closing(tokens, at)? + 1;
    }
    Some((end, nodes))
}

/// A pattern predicate with a node label expression, `WHERE (n)-->(:A|B)`,
/// wrapped as `EXISTS { (n)-->(:A|B) }`, which the general carrier takes
/// apart. Not in `CREATE` / `MERGE` (patterns there are written, not
/// tested) or inside brackets (comprehensions, whose variables a subquery
/// cannot import).
fn wrap_label_pattern_predicates(tokens: Vec<Token>) -> Vec<Token> {
    let mut in_write = false;
    let mut brackets = 0usize;
    let mut depth = 0usize;
    let mut out: Vec<Token> = Vec::with_capacity(tokens.len());
    let mut index = 0;
    while index < tokens.len() {
        let token = &tokens[index];
        if depth == 0
            && token.kind == Kind::Word
            && CLAUSE_WORDS.contains(&token.text.to_ascii_lowercase().as_str())
        {
            in_write = token.keyword("create") || token.keyword("merge");
        }
        if token.is("(") && !in_write && brackets == 0 {
            if let Some((end, chain)) = label_pattern_chain(&tokens, index) {
                out.extend(lex("EXISTS { "));
                out.extend(chain);
                out.extend(lex(" }"));
                index = end;
                continue;
            }
        }
        if token.is("[") {
            brackets += 1;
        } else if token.is("]") {
            brackets = brackets.saturating_sub(1);
        }
        if token.is("(") || token.is("[") || token.is("{") {
            depth += 1;
        } else if token.is(")") || token.is("]") || token.is("}") {
            depth = depth.saturating_sub(1);
        }
        out.push(token.clone());
        index += 1;
    }
    out
}

/// The pattern chain starting at the node pattern `(` at `start` — nodes
/// joined by `-[…]->`-style relationships — when it has a relationship and a
/// node with a label expression: the index after it and its tokens.
fn label_pattern_chain(tokens: &[Token], start: usize) -> Option<(usize, Vec<Token>)> {
    let (end, nodes) = pattern_chain(tokens, start)?;
    let mut probe = vec![Token::word("MATCH"), Token::space()];
    probe.extend(tokens[start..end].iter().cloned());
    let labelled = rewrite_label_expressions(probe.clone(), &mut 0) != probe;
    (nodes > 1 && labelled).then(|| (end, tokens[start..end].to_vec()))
}

/// A label expression in an expression (`WHERE n:A|B`, `RETURN n:!A`) as a
/// Cypher 9 condition, parenthesised. Not inside a map or a relationship's
/// brackets; a `|` that a comprehension's projection follows is left to it.
fn rewrite_label_predicates(tokens: Vec<Token>) -> Vec<Token> {
    // Each open bracket: whether a label check inside it is an expression.
    let mut brackets: Vec<bool> = Vec::new();
    let mut out: Vec<Token> = Vec::with_capacity(tokens.len());
    let mut index = 0;
    while index < tokens.len() {
        let token = &tokens[index];
        let previous = out.iter().rev().find(|t| !t.blank());
        if token.is("(") || token.is("{") || token.is("[") {
            let expression = token.is("(")
                || (token.is("[") && !previous.is_some_and(|p| p.is("-") || p.is("<")));
            brackets.push(expression);
        } else if token.is(")") || token.is("}") || token.is("]") {
            brackets.pop();
        } else if matches!(token.kind, Kind::Word | Kind::Backtick)
            && brackets.last().copied().unwrap_or(true)
            && !previous.is_some_and(|p| p.is(".") || p.is(":") || p.is("$"))
        {
            if let Some((check, end)) = label_predicate(&tokens, index) {
                out.push(Token::punct("("));
                out.extend(lex(&check));
                out.push(Token::punct(")"));
                index = end;
                continue;
            }
        }
        out.push(token.clone());
        index += 1;
    }
    out
}

/// `variable:<label expression>` starting at `at`, when the expression is
/// more than `:A:B`: its check and the index after it.
fn label_predicate(tokens: &[Token], at: usize) -> Option<(String, usize)> {
    let colon = next_solid(tokens, at + 1)?;
    if !tokens[colon].is(":") {
        return None;
    }
    // The expression's tokens: labels, `: | & ! %` and parentheses, up to
    // the first other token; a label a `.` or `(` follows is not one.
    let mut end = colon;
    let mut depth = 0usize;
    let mut last_label_end = None;
    while end < tokens.len() {
        let token = &tokens[end];
        let next = next_solid(tokens, end + 1).map(|n| &tokens[n]);
        let ok = if token.blank() {
            true
        } else if token.is("(") {
            depth += 1;
            true
        } else if token.is(")") {
            if depth == 0 {
                false
            } else {
                depth -= 1;
                true
            }
        } else if token.is(":") || token.is("|") || token.is("&") || token.is("!") {
            true
        } else if token.is("%") {
            last_label_end = Some(end + 1);
            true
        } else if matches!(token.kind, Kind::Word | Kind::Backtick) {
            let keyword = token.kind == Kind::Word
                && (CLAUSE_WORDS.contains(&token.text.to_ascii_lowercase().as_str())
                    || [
                        "and", "or", "xor", "not", "as", "where", "then", "else", "end", "when",
                        "is", "in",
                    ]
                    .contains(&token.text.to_ascii_lowercase().as_str()));
            if keyword || next.is_some_and(|n| n.is(".") || n.is("(") || n.is("[")) {
                false
            } else {
                last_label_end = Some(end + 1);
                true
            }
        } else {
            false
        };
        if !ok {
            break;
        }
        end += 1;
    }
    // Back off to the last label (or `%`) and its closing parentheses.
    let mut stop = last_label_end?;
    while next_solid(tokens, stop).is_some_and(|n| n < end && tokens[n].is(")")) {
        stop = next_solid(tokens, stop)? + 1;
    }
    let expression: Vec<&Token> = tokens[colon..stop].iter().filter(|t| !t.blank()).collect();
    let plain = expression
        .iter()
        .all(|token| token.is(":") || matches!(token.kind, Kind::Word | Kind::Backtick));
    if plain {
        return None;
    }
    let variable = tokens[at].text.clone();
    let mut parser = LabelExpression {
        tokens: &expression,
        at: 0,
        variable: &variable,
        relationship: false,
    };
    let check = parser.disjunction()?;
    (parser.at == expression.len()).then_some((check, stop))
}

/// The words that start a clause: a `MATCH` clause runs until the next.
const CLAUSE_WORDS: [&str; 17] = [
    "match", "optional", "with", "return", "unwind", "create", "merge", "set", "delete", "detach",
    "remove", "order", "skip", "limit", "union", "call", "foreach",
];

fn rewrite_label_expressions(tokens: Vec<Token>, generated: &mut usize) -> Vec<Token> {
    let mut out = Vec::with_capacity(tokens.len());
    let mut index = 0;
    let mut depth = 0usize;
    while index < tokens.len() {
        let token = &tokens[index];
        if token.is("(") || token.is("[") || token.is("{") {
            depth += 1;
        } else if token.is(")") || token.is("]") || token.is("}") {
            depth = depth.saturating_sub(1);
        }
        if depth == 0 && token.keyword("match") {
            // The clause: from MATCH to the next clause word at depth 0.
            let mut end = index + 1;
            let mut clause_depth = 0usize;
            while end < tokens.len() {
                let t = &tokens[end];
                if t.is("(") || t.is("[") || t.is("{") {
                    clause_depth += 1;
                } else if t.is(")") || t.is("]") || t.is("}") {
                    if clause_depth == 0 {
                        break;
                    }
                    clause_depth -= 1;
                } else if clause_depth == 0
                    && t.kind == Kind::Word
                    && CLAUSE_WORDS.contains(&t.text.to_ascii_lowercase().as_str())
                {
                    break;
                }
                end += 1;
            }
            out.push(token.clone());
            out.extend(rewrite_match_clause(&tokens[index + 1..end], generated));
            index = end;
            continue;
        }
        out.push(token.clone());
        index += 1;
    }
    out
}

/// One MATCH clause's body (after `MATCH`): its node label expressions moved
/// into its WHERE.
fn rewrite_match_clause(body: &[Token], generated: &mut usize) -> Vec<Token> {
    // Split at the clause's own WHERE (depth 0).
    let mut depth = 0usize;
    let mut where_at = None;
    for (index, token) in body.iter().enumerate() {
        if token.is("(") || token.is("[") || token.is("{") {
            depth += 1;
        } else if token.is(")") || token.is("]") || token.is("}") {
            depth = depth.saturating_sub(1);
        } else if depth == 0 && token.keyword("where") {
            where_at = Some(index);
            break;
        }
    }
    let (pattern, condition) = match where_at {
        Some(at) => (&body[..at], Some(&body[at + 1..])),
        None => (body, None),
    };
    let mut checks = Vec::new();
    let mut rewritten = Vec::with_capacity(pattern.len());
    let mut index = 0;
    while index < pattern.len() {
        let token = &pattern[index];
        // A relationship pattern with a type expression: `[` [variable] `:`
        // expression … `]`.
        if token.is("[") {
            if let Some((variable_tokens, check, after)) =
                relationship_type_expression(pattern, index, generated)
            {
                rewritten.push(token.clone());
                rewritten.extend(variable_tokens);
                checks.push(check);
                index = after;
                continue;
            }
        }
        // A node pattern: `(` [variable] `:` label expression … `)`.
        if token.is("(") {
            if let Some(found) = node_label_expression(pattern, index, generated) {
                let (variable_tokens, check, after) = found;
                rewritten.push(token.clone());
                rewritten.extend(variable_tokens);
                checks.push(check);
                index = after;
                continue;
            }
        }
        rewritten.push(token.clone());
        index += 1;
    }
    if checks.is_empty() {
        return body.to_vec();
    }
    let checks = checks.join(" AND ");
    let mut out = rewritten;
    // Keep a space before WHERE: the pattern may end right at `)`.
    out.push(Token::space());
    out.push(Token::word("WHERE"));
    out.push(Token::space());
    match condition {
        Some(condition) => {
            out.push(Token::punct("("));
            out.extend(lex(&checks));
            out.push(Token::punct(")"));
            out.push(Token::space());
            out.push(Token::word("AND"));
            out.push(Token::space());
            out.push(Token::punct("("));
            let leading = condition
                .iter()
                .position(|token| !token.blank())
                .unwrap_or(condition.len());
            let trailing = condition
                .iter()
                .rposition(|token| !token.blank())
                .map_or(leading, |last| last + 1);
            out.extend(condition[leading..trailing].iter().cloned());
            out.push(Token::punct(")"));
            out.extend(condition[trailing..].iter().cloned());
        }
        None => {
            out.extend(lex(&checks));
            out.push(Token::space());
        }
    }
    out
}

/// For the node pattern opening at `open`: the tokens to keep in its place
/// (its variable, generated if it had none), the label check, and where the
/// rest of the node pattern (properties, `)`) begins. `None` when its labels
/// are a plain `:A:B` (left to the parser) or it is not a node pattern.
fn node_label_expression(
    pattern: &[Token],
    open: usize,
    generated: &mut usize,
) -> Option<(Vec<Token>, String, usize)> {
    let mut at = next_solid(pattern, open + 1)?;
    let mut variable = None;
    if matches!(pattern[at].kind, Kind::Word | Kind::Backtick) {
        variable = Some(pattern[at].text.clone());
        at = next_solid(pattern, at + 1)?;
    }
    if !pattern[at].is(":") {
        return None;
    }
    // The label expression: until `{`, `)` closing the node, or WHERE.
    let mut end = at;
    let mut depth = 0usize;
    while end < pattern.len() {
        let token = &pattern[end];
        if token.is("(") {
            depth += 1;
        } else if token.is(")") {
            if depth == 0 {
                break;
            }
            depth -= 1;
        } else if depth == 0 && (token.is("{") || token.keyword("where")) {
            break;
        }
        end += 1;
    }
    let expression: Vec<&Token> = pattern[at..end].iter().filter(|t| !t.blank()).collect();
    let plain = expression
        .iter()
        .all(|token| token.is(":") || matches!(token.kind, Kind::Word | Kind::Backtick));
    if plain {
        return None;
    }
    let variable = variable.unwrap_or_else(|| {
        let name = format!("{GENERATED_VARIABLE_PREFIX}label_{generated}");
        *generated += 1;
        name
    });
    let mut parser = LabelExpression {
        tokens: &expression,
        at: 0,
        variable: &variable,
        relationship: false,
    };
    let check = parser.disjunction()?;
    if parser.at != expression.len() {
        return None;
    }
    let kept = vec![Token::word(&variable), Token::space()];
    Some((kept, check, end))
}

/// For the relationship pattern opening at `open` (`[`): as
/// `node_label_expression`, its type expression (`[r:!R&!S]`) as a check on
/// `type(r)`. `None` for plain types and alternatives (`:R`, `:R|S`, kept for
/// the parser and its fast paths) and for a variable-length relationship,
/// whose variable is a list.
fn relationship_type_expression(
    pattern: &[Token],
    open: usize,
    generated: &mut usize,
) -> Option<(Vec<Token>, String, usize)> {
    let mut at = next_solid(pattern, open + 1)?;
    let mut variable = None;
    if matches!(pattern[at].kind, Kind::Word | Kind::Backtick) {
        variable = Some(pattern[at].text.clone());
        at = next_solid(pattern, at + 1)?;
    }
    if !pattern[at].is(":") {
        return None;
    }
    // The type expression: until `{`, `*` or the `]` closing the pattern.
    let mut end = at;
    let mut depth = 0usize;
    while end < pattern.len() {
        let token = &pattern[end];
        if token.is("(") {
            depth += 1;
        } else if token.is(")") {
            depth = depth.checked_sub(1)?;
        } else if depth == 0 && (token.is("{") || token.is("]") || token.is("*")) {
            break;
        }
        end += 1;
    }
    let closing = (end..pattern.len()).find(|&index| pattern[index].is("]"))?;
    if pattern[end..closing].iter().any(|token| token.is("*")) {
        return None;
    }
    let expression: Vec<&Token> = pattern[at..end].iter().filter(|t| !t.blank()).collect();
    let plain = expression.iter().all(|token| {
        token.is(":") || token.is("|") || matches!(token.kind, Kind::Word | Kind::Backtick)
    });
    if plain {
        return None;
    }
    let variable = variable.unwrap_or_else(|| {
        let name = format!("{GENERATED_VARIABLE_PREFIX}label_{generated}");
        *generated += 1;
        name
    });
    let mut parser = LabelExpression {
        tokens: &expression,
        at: 0,
        variable: &variable,
        relationship: true,
    };
    let check = parser.disjunction()?;
    if parser.at != expression.len() {
        return None;
    }
    let kept = vec![Token::word(&variable), Token::space()];
    Some((kept, check, end))
}

/// `:A|B&!C` over `variable`, as a Cypher 9 condition. A leading `:` and the
/// legacy `|:` are accepted; `:A:B` inside an expression is a conjunction.
struct LabelExpression<'a> {
    tokens: &'a [&'a Token],
    at: usize,
    variable: &'a str,
    /// Over a relationship's type (`[r:!R]`): a name is `type(r) = 'R'`.
    relationship: bool,
}

impl LabelExpression<'_> {
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.at).copied()
    }

    fn disjunction(&mut self) -> Option<String> {
        let mut parts = vec![self.conjunction()?];
        while self.peek().is_some_and(|token| token.is("|")) {
            self.at += 1;
            parts.push(self.conjunction()?);
        }
        Some(if parts.len() == 1 {
            parts.remove(0)
        } else {
            format!("({})", parts.join(" OR "))
        })
    }

    fn conjunction(&mut self) -> Option<String> {
        let mut parts = vec![self.factor()?];
        while self
            .peek()
            .is_some_and(|token| token.is("&") || token.is(":"))
        {
            self.at += 1;
            parts.push(self.factor()?);
        }
        Some(if parts.len() == 1 {
            parts.remove(0)
        } else {
            format!("({})", parts.join(" AND "))
        })
    }

    fn factor(&mut self) -> Option<String> {
        let token = self.peek()?.clone();
        if token.is(":") {
            self.at += 1;
            return self.factor();
        }
        if token.is("!") {
            self.at += 1;
            return Some(format!("(NOT {})", self.factor()?));
        }
        if token.is("%") {
            self.at += 1;
            // A relationship always has its one type.
            if self.relationship {
                return Some("true".to_string());
            }
            return Some(format!("size(labels({})) > 0", self.variable));
        }
        if token.is("(") {
            self.at += 1;
            let inner = self.disjunction()?;
            if !self.peek()?.is(")") {
                return None;
            }
            self.at += 1;
            return Some(inner);
        }
        if matches!(token.kind, Kind::Word | Kind::Backtick) {
            self.at += 1;
            if self.relationship {
                let name = token.text.trim_matches('`').replace("``", "`");
                return Some(format!(
                    "type({}) = '{}'",
                    self.variable,
                    name.replace('\\', "\\\\").replace('\'', "\\'")
                ));
            }
            return Some(format!("{}:{}", self.variable, token.text));
        }
        None
    }
}

#[cfg(test)]
mod tests {
    /// Neo4j's normal-form keyword becomes a string; nothing else does.
    #[test]
    fn relationship_type_expressions_become_type_checks() {
        for (query, expected) in [
            (
                "MATCH (x)-[:!R]->(y) RETURN x",
                "MATCH (x)-[__hydradb_label_0 ]->(y) WHERE type(__hydradb_label_0) <> 'R' RETURN x",
            ),
            (
                "MATCH (x)-[r:!R&!S {w: 1}]->(y) RETURN r",
                "MATCH (x)-[r {w: 1}]->(y) WHERE ((NOT type(r) = 'R') AND (NOT type(r) = 'S')) RETURN r",
            ),
        ] {
            let got = rewrite_cypher_5(query).unwrap_or_default();
            assert!(
                got.contains("type(") && !got.contains(":!"),
                "{query} -> {got} (expected like {expected})"
            );
        }
        for query in [
            "MATCH (x)-[:R|S]->(y) RETURN x",
            "MATCH (x)-[r:R|:S]->(y) RETURN r",
            "MATCH (x)-[:R*1..2]->(y) RETURN x",
        ] {
            assert_eq!(rewrite_cypher_5(query), None, "{query}");
        }
    }

    #[test]
    fn floats_with_no_leading_digit_gain_one() {
        for (query, expected) in [
            ("RETURN .1e-5 AS literal", Some("RETURN 0.1e-5 AS literal")),
            (
                "RETURN -.1E-5 AS literal",
                Some("RETURN -0.1E-5 AS literal"),
            ),
            ("RETURN [.1e-5, .2] AS l", Some("RETURN [0.1e-5, 0.2] AS l")),
            ("RETURN {a:.1e-5} AS m", Some("RETURN {a:0.1e-5} AS m")),
        ] {
            assert_eq!(rewrite_cypher_5(query).as_deref(), expected, "{query}");
        }
        for query in [
            "RETURN 1.5e-3 AS f",
            "RETURN [1, 2, 3][..1] AS l",
            "RETURN [1, 2, 3][1..2] AS l",
            "MATCH (n) RETURN n.p1 AS p",
            "RETURN 'a .1e-5' AS s",
            "MATCH (n) RETURN `n`.p AS p",
        ] {
            assert_eq!(rewrite_cypher_5(query), None, "{query}");
        }
    }

    #[test]
    fn normalize_forms_become_strings_and_nothing_else_does() {
        for (query, expected) in [
            (
                "RETURN normalize('x', NFKC)",
                Some("RETURN normalize('x', 'NFKC')"),
            ),
            (
                "RETURN normalize('x' , nfd ) AS n",
                Some("RETURN normalize('x' , 'NFD' ) AS n"),
            ),
            (
                "RETURN normalize(split('a,b', ',')[0], NFC)",
                Some("RETURN normalize(split('a,b', ',')[0], 'NFC')"),
            ),
        ] {
            assert_eq!(rewrite_cypher_5(query).as_deref(), expected, "{query}");
        }
        for query in [
            "RETURN normalize('x')",
            "RETURN normalize('x', 'NFC')",
            "RETURN normalize('x', NFX)",
            "RETURN normalize('x', f(NFC))",
            "RETURN n.normalize",
        ] {
            assert_eq!(rewrite_cypher_5(query), None, "{query}");
        }
    }

    /// A final FOREACH becomes UNWIND over its list; nothing else does.
    #[test]
    fn a_final_foreach_becomes_unwind_and_nothing_else_does() {
        let rewritten = |query: &str| {
            rewrite_cypher_5(query)
                .map(|text| text.split_whitespace().collect::<Vec<_>>().join(" "))
        };
        assert_eq!(
            rewritten("FOREACH (x IN [1, 2] | CREATE (:F {v: x}))").as_deref(),
            Some("UNWIND [1, 2] AS x CREATE (:F {v: x})")
        );
        assert_eq!(
            rewritten("MATCH (n) foreach (v IN n.l | SET n.x = v REMOVE n.y);").as_deref(),
            Some("MATCH (n) UNWIND n.l AS v SET n.x = v REMOVE n.y;")
        );
        // A comprehension's `|` is inside brackets; the body's is not.
        assert_eq!(
            rewritten("FOREACH (x IN [y IN range(1, 3) | y * 2] | MERGE (:M {v: x}))").as_deref(),
            Some("UNWIND [y IN range(1, 3) | y * 2] AS x MERGE (:M {v: x})")
        );
        // Nested at the end of a body; ON MATCH of a MERGE is no clause.
        assert_eq!(
            rewritten(
                "MATCH (a) FOREACH (x IN a.l | MERGE (b {k: x}) ON MATCH SET b.n = 1 \
                 FOREACH (y IN b.l | CREATE (:C {v: y})))"
            )
            .as_deref(),
            Some(
                "MATCH (a) UNWIND a.l AS x MERGE (b {k: x}) ON MATCH SET b.n = 1 \
                 UNWIND b.l AS y CREATE (:C {v: y})"
            )
        );
        for unchanged in [
            // Rows flow on after it: UNWIND would multiply them.
            "MATCH (n) FOREACH (x IN [1, 2] | SET n.v = x) RETURN n",
            "FOREACH (x IN [1] | CREATE (:A)) FOREACH (y IN [2] | CREATE (:B))",
            // Not all updating clauses: Cypher refuses these.
            "FOREACH (x IN [1] | MATCH (n) SET n.v = x)",
            "FOREACH (x IN [1] | WITH x CREATE (:A))",
            "FOREACH (x IN [1] | RETURN x)",
            // A nested FOREACH not at the end of its body.
            "FOREACH (x IN [1] | FOREACH (y IN [2] | CREATE (:A)) CREATE (:B))",
            // Inside a subquery, a string or a comment.
            "CALL { FOREACH (x IN [1] | CREATE (:A)) } RETURN 1",
            "RETURN 'FOREACH (x IN [1] | CREATE (:A))'",
            "RETURN 1 // FOREACH (x IN [1] | CREATE (:A))",
        ] {
            assert!(
                !rewritten(unchanged).is_some_and(|text| text.contains("UNWIND")),
                "{unchanged}"
            );
        }
        // Spelled as properties, they are not clauses.
        assert_eq!(
            rewritten("MATCH (n) FOREACH (x IN [1] | SET n.match = x, n.with = x)").as_deref(),
            Some("MATCH (n) UNWIND [1] AS x SET n.match = x, n.with = x")
        );
    }

    #[test]
    fn label_expressions_in_pattern_predicates_and_comprehensions() {
        let rewritten = |query: &str| {
            rewrite_cypher_5(query)
                .map(|text| text.split_whitespace().collect::<Vec<_>>().join(" "))
        };
        let predicate = rewritten("MATCH (n:L) WHERE NOT (n)-[:T]->(:A|B) RETURN n.id").unwrap();
        assert!(
            predicate.starts_with("MATCH (n:L) WHERE NOT __hydradb_exists_query("),
            "{predicate}"
        );
        assert!(predicate.contains("(n)-[:T]->(:A|B)"), "{predicate}");
        assert_eq!(
            rewritten("MATCH (n) RETURN [(n)-->(m:A|B) | m.id] AS ms").as_deref(),
            Some("MATCH (n) RETURN __hydradb_collect_query(' MATCH (n)-->(m:A|B) RETURN m.id AS __hydradb_col0 ', n) AS ms")
        );
        assert_eq!(
            rewritten("MATCH (n) RETURN [p = (n)-->(m) WHERE m.x > 1 | p] AS ps").as_deref(),
            Some("MATCH (n) RETURN __hydradb_collect_query(' MATCH p = (n)-->(m) WHERE m.x > 1 RETURN p ', n) AS ps")
        );
        // List literals and list comprehensions stay.
        assert_eq!(rewritten("RETURN [(1), 2] AS l, [x IN [1] | x] AS m"), None);
        // Written patterns and plain labels are left alone.
        assert_eq!(rewritten("MATCH (n) WHERE (n)-->(:A) RETURN n"), None);
        assert_eq!(
            rewritten("MATCH (n) CREATE (n)-[:T]->(:A&B)").as_deref(),
            Some("MATCH (n) CREATE (n)-[:T]->(:A:B)")
        );
    }

    #[test]
    fn in_transactions_batches_parameters_and_matched_deletes() {
        let plan = |query: &str| {
            in_transactions(query).map(|plan| {
                plan.map(|mut plan| {
                    plan.statement = plan
                        .statement
                        .split_whitespace()
                        .collect::<Vec<_>>()
                        .join(" ");
                    plan
                })
            })
        };
        assert_eq!(
            plan("UNWIND $rows AS row CALL (row) { MERGE (n:I {id: row.id}) SET n.v = row.v } IN TRANSACTIONS OF 500 ROWS ON ERROR CONTINUE"),
            Some(Ok(InTransactions {
                source: BatchSource::Parameter("rows".to_string()),
                statement: "UNWIND $rows AS row MERGE (n:I {id: row.id}) SET n.v = row.v".to_string(),
                rows: 500,
                on_error: OnError::Continue,
            }))
        );
        assert_eq!(
            plan("MATCH (n:Old) WHERE n.x < 3 CALL (n) { DETACH DELETE n } IN TRANSACTIONS"),
            Some(Ok(InTransactions {
                source: BatchSource::DeleteMatched,
                statement: "MATCH (n:Old) WHERE n.x < 3 WITH n LIMIT 1000 DETACH DELETE n"
                    .to_string(),
                rows: 1000,
                on_error: OnError::Fail,
            }))
        );
        // Any other reads: their rows, then the writes in batches.
        assert_eq!(
            plan("MATCH (n:Old) WHERE n.x > 1 CALL (n) { SET n.x = 1 } IN TRANSACTIONS OF 10 ROWS"),
            Some(Ok(InTransactions {
                source: BatchSource::Rows {
                    driving: "MATCH (n:Old) WHERE n.x > 1 RETURN n AS n".to_string(),
                    imports: vec!["n".to_string()],
                    body: "SET n.x = 1".to_string(),
                },
                statement: String::new(),
                rows: 10,
                on_error: OnError::Fail,
            }))
        );
        assert_eq!(
            InTransactions::batch_statement(&["n".to_string(), "v".to_string()], &["n".to_string()], "SET n.x = v"),
            "UNWIND $__hydradb_batch AS __hydradb_row WITH __hydradb_row, __hydradb_row.v AS v MATCH (n) WHERE id(n) = __hydradb_row.n SET n.x = v"
        );
        assert!(matches!(
            plan("MATCH (n:Old) CALL (*) { SET n.x = 1 } IN TRANSACTIONS"),
            Some(Err(_))
        ));
        assert_eq!(plan("MATCH (n) RETURN n"), None);
    }

    #[test]
    fn count_and_collect_subqueries_become_carriers() {
        let rewritten = |query: &str| {
            rewrite_cypher_5(query)
                .map(|text| text.split_whitespace().collect::<Vec<_>>().join(" "))
        };
        assert_eq!(
            rewritten("MATCH (n) RETURN COUNT { (n)-->() } AS c, count(n) AS k").as_deref(),
            Some("MATCH (n) RETURN __hydradb_count_query('MATCH (n)-->() RETURN 1 AS __hydradb_one', n) AS c, count(n) AS k")
        );
        assert_eq!(
            rewritten("MATCH (n) RETURN COLLECT { MATCH (n)-->(m) RETURN m.x } AS xs, collect(n) AS ns").as_deref(),
            Some("MATCH (n) RETURN __hydradb_collect_query(' MATCH (n)-->(m) RETURN m.x AS __hydradb_col0 ', n) AS xs, collect(n) AS ns")
        );
        // COLLECT without a RETURN says nothing to collect: left to refuse.
        assert_eq!(
            rewritten("MATCH (n) RETURN COLLECT { (n)-->() } AS xs"),
            None
        );
    }

    #[test]
    fn general_exists_and_label_expressions_outside_match() {
        let rewritten = |query: &str| {
            rewrite_cypher_5(query)
                .map(|text| text.split_whitespace().collect::<Vec<_>>().join(" "))
        };
        // Several patterns: the general carrier, importing what it shares.
        assert_eq!(
            rewritten("MATCH (n {name: 'a'}) WHERE EXISTS { (n)-->(m {name: 'b'}), (m)-->(k) } RETURN n").as_deref(),
            Some("MATCH (n {name: 'a'}) WHERE __hydradb_exists_query('MATCH (n)-->(m {name: \\'b\\'}), (m)-->(k) RETURN 1 AS __hydradb_one', n) RETURN n")
        );
        assert_eq!(
            rewritten("MATCH (n) WHERE EXISTS { MATCH (n)-->(m) WITH m RETURN m } RETURN n").as_deref(),
            Some("MATCH (n) WHERE __hydradb_exists_query(' MATCH (n)-->(m) WITH m RETURN m ', n) RETURN n")
        );
        // A label expression inside goes through MATCH.
        assert_eq!(
            rewritten("MATCH (n) WHERE EXISTS { (n)-->(:A|B) } RETURN n").as_deref(),
            Some("MATCH (n) WHERE __hydradb_exists_query('MATCH (n)-->(:A|B) RETURN 1 AS __hydradb_one', n) RETURN n")
        );
        assert_eq!(
            rewritten("MATCH (n) WHERE n:A|B AND n.x > 1 RETURN n:!A AS na").as_deref(),
            Some("MATCH (n) WHERE ((n:A OR n:B)) AND n.x > 1 RETURN ((NOT n:A)) AS na")
        );
        assert_eq!(
            rewritten("CREATE (n:A&B)-[:T]->(m:C) MERGE (k:D&E {id: 1})").as_deref(),
            Some("CREATE (n:A:B)-[:T]->(m:C) MERGE (k:D:E {id: 1})")
        );
        // Relationship alternatives, comprehension bars and maps stay.
        assert_eq!(
            rewritten("MATCH (a)-[r:T|U]->(b) RETURN [x IN [a] WHERE x:A | x.name] AS xs"),
            None
        );
        assert_eq!(
            rewritten("MATCH (a) RETURN [x IN [a] WHERE x:A|B | x.name] AS xs").as_deref(),
            Some("MATCH (a) RETURN [x IN [a] WHERE ((x:A OR x:B)) | x.name] AS xs")
        );
    }

    #[test]
    fn call_subqueries_become_procedure_calls() {
        let rewritten = |query: &str| {
            rewrite_cypher_5(query)
                .map(|text| text.split_whitespace().collect::<Vec<_>>().join(" "))
        };
        assert_eq!(
            rewritten("MATCH (a) CALL (a) { MATCH (a)-->(b) RETURN count(b) AS c } RETURN a, c")
                .as_deref(),
            Some(
                "MATCH (a) CALL __hydradb_subquery(' MATCH (a)-->(b) RETURN count(b) AS c ', 1, a) YIELD c RETURN a, c"
            )
        );
        assert_eq!(
            rewritten("MATCH (a) OPTIONAL CALL { WITH a MATCH (a)-->(b) RETURN b } RETURN b")
                .as_deref(),
            Some(
                "MATCH (a) CALL __hydradb_optional_subquery(' WITH a MATCH (a)-->(b) RETURN b ', 1, a) YIELD b RETURN b"
            )
        );
        assert_eq!(
            rewritten("CALL (*) { RETURN 'it''s' AS s, $p AS t ORDER BY s } RETURN s").as_deref(),
            Some("CALL __hydradb_subquery(' RETURN \\'it\\'\\'s\\' AS s, $p AS t ORDER BY s ', 2) YIELD s, t RETURN s")
        );
        // A unit subquery that only writes, one row each: in place.
        assert_eq!(
            rewritten("UNWIND $rows AS row CALL (row) { MERGE (n:U {id: row.id}) ON CREATE SET n.c = 1 SET n.v = row.v } RETURN count(*)").as_deref(),
            Some("UNWIND $rows AS row MERGE (n:U {id: row.id}) ON CREATE SET n.c = 1 SET n.v = row.v RETURN count(*)")
        );
        assert_eq!(
            rewritten("MATCH (a) CALL { WITH a SET a.x = 1 } RETURN a").as_deref(),
            Some("MATCH (a) SET a.x = 1 RETURN a")
        );
        assert_eq!(
            rewritten("MATCH (a) CALL (a) { SET a.x = 1 } RETURN a").as_deref(),
            Some("MATCH (a) SET a.x = 1 RETURN a")
        );
        // Last in the statement, reads and a relationship MERGE inside are
        // in place too.
        assert_eq!(
            rewritten(
                "MATCH (a:P) CALL (a) { MATCH (a)-[:T]->(b) WHERE b.x > 1 SET b.seen = true }"
            )
            .as_deref(),
            Some("MATCH (a:P) MATCH (a)-[:T]->(b) WHERE b.x > 1 SET b.seen = true")
        );
        assert_eq!(
            rewritten("MATCH (a:P) CALL (a) { MERGE (a)-[:T]->(:Q {id: 1}) }").as_deref(),
            Some("MATCH (a:P) MERGE (a)-[:T]->(:Q {id: 1})")
        );
        // Not last, or grouping per row (an aggregate, WITH, LIMIT): not in
        // place (refused at lowering).
        for query in [
            "MATCH (a) CALL (a) { MATCH (a)-->(b) SET b.x = 1 } RETURN a",
            "MATCH (a) CALL (a) { MERGE (a)-[:T]->(b) } RETURN a",
            "MATCH (a) CALL (a) { CREATE (b) } MATCH (b) RETURN b",
            "MATCH (a) CALL (a) { MATCH (a)-->(b) WITH count(b) AS c SET a.deg = c }",
            "MATCH (a) CALL (a) { MATCH (a)-->(b) SET a.deg = size(collect(b)) }",
        ] {
            assert!(
                rewritten(query).is_some_and(|text| text.contains("__hydradb_subquery")),
                "{query}"
            );
        }
        // A procedure call, batched writes and unnamed columns are left alone.
        assert_eq!(rewritten("CALL db.labels() YIELD label RETURN label"), None);
        // IN TRANSACTIONS: written in place (the executor batches it).
        assert_eq!(
            rewritten("UNWIND $rows AS x CALL (x) { CREATE ({v: x}) } IN TRANSACTIONS OF 2 ROWS")
                .as_deref(),
            Some("UNWIND $rows AS x CREATE ({v: x})")
        );
        assert_eq!(rewritten("CALL { MATCH (n) RETURN n.x } RETURN 1"), None);
    }

    use super::{
        in_transactions, parse_schema_ddl, rewrite_cypher_5, BatchSource, InTransactions, OnError,
    };

    /// The rewrite with whitespace collapsed: spacing carries no meaning.
    fn rewritten(query: &str) -> Option<String> {
        rewrite_cypher_5(query).map(|text| text.split_whitespace().collect::<Vec<_>>().join(" "))
    }

    #[test]
    fn statements_without_cypher_5_syntax_are_untouched() {
        for query in [
            "MATCH (n:A:B) WHERE n.x = 'a|b' RETURN n",
            "MATCH (a)-[:T|U]->(b) RETURN a",
            "RETURN {exists: 1} AS m",
            "MATCH (n) WHERE exists((n)-->()) RETURN n",
            "RETURN 'EXISTS { (n) }' AS s",
        ] {
            assert_eq!(rewrite_cypher_5(query), None, "{query}");
        }
    }

    #[test]
    fn merge_paths_and_relationship_lists_become_matches() {
        assert_eq!(
            rewritten("MERGE p = (a {num: 1}) RETURN p").as_deref(),
            Some("MERGE (a {num: 1}) WITH * MATCH p = (a) RETURN p")
        );
        assert_eq!(
            rewritten("MATCH (a), (b) MERGE p = (a)-[:R]->(b) ON CREATE SET a.c = 1 RETURN p")
                .as_deref(),
            Some(
                "MATCH (a), (b) MERGE (a)-[__hydradb_merge_path_0:R]->(b) ON CREATE SET a.c = 1 WITH * MATCH p = (a)-[__hydradb_merge_path_0]->(b) RETURN p"
            )
        );
        assert_eq!(
            rewritten("MERGE p = (:L)<-[r:R]-(b) RETURN p").as_deref(),
            Some("MERGE (__hydradb_merge_path_0:L)<-[r:R]-(b) WITH * MATCH p = (__hydradb_merge_path_0)<-[r]-(b) RETURN p")
        );
        assert_eq!(
            rewritten("WITH [r1, r2] AS rs MATCH (a)-[rs*]->(b) RETURN a").as_deref(),
            Some("WITH [r1, r2] AS rs MATCH (a)-[__hydradb_rel_list_0*]->(b) WHERE __hydradb_rel_list_0 = rs RETURN a")
        );
        assert_eq!(
            rewritten("WITH [r1] AS rs MATCH (a)-[rs*]->(b) WHERE a.x = 1 RETURN a").as_deref(),
            Some("WITH [r1] AS rs MATCH (a)-[__hydradb_rel_list_0*]->(b) WHERE ( a.x = 1 ) AND __hydradb_rel_list_0 = rs RETURN a")
        );
        // A name not declared as a value, or a pattern without `*`, is kept.
        for query in [
            "MATCH (a)-[rs*]->(b) RETURN rs",
            "WITH 1 AS rs MATCH (a)-[rs]->(b) RETURN a",
        ] {
            assert_eq!(rewritten(query), None, "{query}");
        }
    }

    #[test]
    fn exists_subqueries_become_the_carrier() {
        assert_eq!(
            rewritten("MATCH (n) WHERE EXISTS { (n)-->(m) } RETURN n").as_deref(),
            Some("MATCH (n) WHERE __hydradb_exists([(n)-->(m) | 1]) RETURN n")
        );
        assert_eq!(
            rewritten("MATCH (n) WHERE exists { MATCH (n)-->(m) WHERE m.x > 1 } RETURN n")
                .as_deref(),
            Some("MATCH (n) WHERE __hydradb_exists([(n)-->(m) WHERE m.x > 1 | 1]) RETURN n")
        );
        // Several patterns: the general carrier, a subquery run per row.
        assert_eq!(
            rewritten("MATCH (n) WHERE EXISTS { MATCH (n)-->(m), (m)-->(o) } RETURN n").as_deref(),
            Some("MATCH (n) WHERE __hydradb_exists_query(' MATCH (n)-->(m), (m)-->(o) RETURN 1 AS __hydradb_one', n) RETURN n")
        );
        // A variable-length pattern: the pattern carrier, which walks it.
        assert_eq!(
            rewritten("MATCH (n) WHERE EXISTS { (n)-[:T*1..2]->(m) } RETURN n").as_deref(),
            Some("MATCH (n) WHERE __hydradb_exists([(n)-[:T*1..2]->(m) | 1]) RETURN n")
        );
    }

    #[test]
    fn node_label_expressions_move_into_the_where() {
        assert_eq!(
            rewritten("MATCH (n:A|B) RETURN n").as_deref(),
            Some("MATCH (n ) WHERE (n:A OR n:B) RETURN n")
        );
        assert_eq!(
            rewritten("MATCH (n:A&!B {x: 1}) WHERE n.y = 2 RETURN n").as_deref(),
            Some("MATCH (n {x: 1}) WHERE ((n:A AND (NOT n:B))) AND (n.y = 2) RETURN n")
        );
        assert_eq!(
            rewritten("MATCH (:A|B)-->(m) RETURN m").as_deref(),
            Some(
                "MATCH (__hydradb_label_0 )-->(m) WHERE (__hydradb_label_0:A OR __hydradb_label_0:B) RETURN m"
            )
        );
        assert_eq!(
            rewritten("MATCH (n:(A|B)&C) RETURN n").as_deref(),
            Some("MATCH (n ) WHERE ((n:A OR n:B) AND n:C) RETURN n")
        );
    }

    #[test]
    fn yield_where_and_unicode_names_rewrite() {
        for (query, expected) in [
            (
                "CALL db.labels() YIELD label WHERE label <> 'A' RETURN label",
                Some("CALL db.labels() YIELD label WITH label WHERE label <> 'A' RETURN label"),
            ),
            (
                "CALL db.labels() YIELD label AS l, x WHERE l <> 'A' RETURN l",
                Some("CALL db.labels() YIELD label AS l, x WITH l, x WHERE l <> 'A' RETURN l"),
            ),
            (
                "MATCH (n:Café {prénom: 'Zoë'}) RETURN n.prénom",
                Some("MATCH (n:`Café` {`prénom`: 'Zoë'}) RETURN n.`prénom`"),
            ),
            ("RETURN $prénom", Some("RETURN $`prénom`")),
            ("CALL db.labels() YIELD label RETURN label", None),
            ("MATCH (n) WHERE n.s = 'Zoë' RETURN n", None),
        ] {
            assert_eq!(rewrite_cypher_5(query).as_deref(), expected, "{query}");
        }
    }

    #[test]
    fn schema_ddl_is_recognised() {
        use super::{SchemaDdl, SchemaIndexType, SchemaTarget};
        let node = |label: &str, properties: &[&str]| SchemaTarget {
            relationship: false,
            label: Some(label.to_string()),
            properties: properties.iter().map(ToString::to_string).collect(),
        };
        assert_eq!(
            parse_schema_ddl("CREATE INDEX person_name IF NOT EXISTS FOR (n:Person) ON (n.name)"),
            Some(SchemaDdl::CreateIndex {
                name: Some("person_name".to_string()),
                if_not_exists: true,
                index_type: SchemaIndexType::Range,
                target: node("Person", &["name"]),
            })
        );
        assert_eq!(
            parse_schema_ddl(
                "CREATE CONSTRAINT `c` FOR (n:`My Label`) REQUIRE (n.a, n.b) IS NODE UNIQUE"
            ),
            Some(SchemaDdl::CreateUnique {
                name: Some("c".to_string()),
                if_not_exists: false,
                target: node("My Label", &["a", "b"]),
            })
        );
        assert_eq!(
            parse_schema_ddl("DROP CONSTRAINT c IF EXISTS"),
            Some(SchemaDdl::DropConstraint {
                name: Some("c".to_string()),
                target: None,
                if_exists: true,
            })
        );
        for query in [
            "CREATE INDEX ON :Person(name)",
            "CREATE INDEX ON :Person(name, age);",
            "DROP INDEX ON :Person(name)",
            "CREATE INDEX FOR (n:Person) ON (n.name, n.age)",
            "create text index t for (n:`My Label`) on (n.`first name`) options {indexProvider: 'text-2.0'}",
            "CREATE RANGE INDEX r IF NOT EXISTS FOR ()-[r:KNOWS]-() ON (r.since)",
            "CREATE INDEX FOR ()<-[r:KNOWS]-() ON (r.since)",
            "CREATE INDEX FOR ()-[r:KNOWS]->() ON (r.since)",
            "CREATE LOOKUP INDEX l IF NOT EXISTS FOR (n) ON EACH labels(n)",
            "CREATE LOOKUP INDEX FOR ()-[r]-() ON EACH type(r)",
            "DROP INDEX person_name",
            "DROP INDEX sc_k IF EXISTS",
            "CREATE CONSTRAINT ON (n:P) ASSERT n.k IS UNIQUE",
            "DROP CONSTRAINT ON (n:P) ASSERT n.k IS UNIQUE",
            "CREATE CONSTRAINT FOR (n:P) REQUIRE n.k IS NOT NULL",
            "CREATE CONSTRAINT FOR (n:P) REQUIRE n.k IS NODE KEY",
            "CREATE CONSTRAINT FOR (n:P) REQUIRE n.k IS :: INTEGER",
        ] {
            assert!(parse_schema_ddl(query).is_some(), "{query}");
        }
        for query in [
            "CREATE FULLTEXT INDEX f FOR (n:P) ON EACH [n.name]",
            "CREATE VECTOR INDEX v FOR (n:P) ON (n.e)",
            "CREATE INDEX FOR (n:P) ON (n.name) RETURN 1",
            "CREATE INDEX FOR (n) ON (n.name)",
            "CREATE INDEX FOR (n:P) ON (m.name)",
            "CREATE INDEX ON :P",
            "DROP INDEX",
            "CREATE (n:P)",
        ] {
            assert!(parse_schema_ddl(query).is_none(), "{query}");
        }
    }
}
