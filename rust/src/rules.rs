//! Safe rule expression DSL (pure Rust): parser, validator and evaluator.
//! Mirrors `kolibribt/rules.py` / the generated legacy Python expressions.

use crate::indicators as ind;
use std::ffi::CStr;
use std::os::raw::c_char;

#[derive(Clone, Debug)]
enum Tok {
    Num(f64),
    Ident(String),
    Op(String),
    LParen,
    RParen,
    Comma,
}

fn tokenize(src: &str) -> Result<Vec<Tok>, String> {
    let b = src.as_bytes();
    let mut i = 0usize;
    let mut out = Vec::new();
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if c.is_ascii_digit() || (c == b'.' && i + 1 < b.len() && b[i + 1].is_ascii_digit()) {
            let start = i;
            while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'.') {
                i += 1;
            }
            if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
                let save = i;
                i += 1;
                if i < b.len() && (b[i] == b'+' || b[i] == b'-') { i += 1; }
                if i < b.len() && b[i].is_ascii_digit() {
                    while i < b.len() && b[i].is_ascii_digit() { i += 1; }
                } else {
                    i = save;
                }
            }
            let txt = std::str::from_utf8(&b[start..i]).map_err(|_| "invalid number")?;
            let v: f64 = txt.parse().map_err(|_| format!("invalid number: {txt}"))?;
            out.push(Tok::Num(v));
            continue;
        }
        if c.is_ascii_alphabetic() || c == b'_' {
            let start = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            let s = std::str::from_utf8(&b[start..i]).map_err(|_| "invalid identifier")?;
            out.push(Tok::Ident(s.to_string()));
            continue;
        }
        let two = if i + 1 < b.len() { std::str::from_utf8(&b[i..i + 2]).unwrap_or("") } else { "" };
        if matches!(two, "**" | ">=" | "<=" | "==" | "!=") {
            out.push(Tok::Op(two.to_string()));
            i += 2;
            continue;
        }
        let ch = c as char;
        match ch {
            '+' | '-' | '*' | '/' | '%' | '>' | '<' | '&' | '|' | '^' | '~' => {
                out.push(Tok::Op(ch.to_string()));
                i += 1;
            }
            '(' => { out.push(Tok::LParen); i += 1; }
            ')' => { out.push(Tok::RParen); i += 1; }
            ',' => { out.push(Tok::Comma); i += 1; }
            _ => return Err(format!("unsupported syntax in rule expression at position {i}: {ch:?}")),
        }
    }
    Ok(out)
}

#[derive(Clone, Debug)]
enum Expr {
    Num(f64),
    Col(usize),
    Param(usize),
    Unary(String, Box<Expr>),
    Binary(String, Box<Expr>, Box<Expr>),
    Compare(String, Box<Expr>, Box<Expr>),
    IfElse(Box<Expr>, Box<Expr>, Box<Expr>),
    Call(String, Vec<Expr>),
}

struct Parser<'a> {
    toks: Vec<Tok>,
    pos: usize,
    columns: &'a [String],
    params: &'a [String],
    used_cols: Vec<usize>,
    used_params: Vec<usize>,
}

fn allowed_func(s: &str) -> bool {
    matches!(
        s,
        "abs" | "clip" | "shift" | "diff" | "change" | "rolling_mean" | "rolling_std"
            | "rolling_min" | "rolling_max" | "sma" | "ema" | "wma" | "rsi" | "atr"
            | "vwap" | "zscore" | "bb_upper" | "bb_lower" | "cross_above" | "cross_below"
            | "sqrt" | "exp" | "log" | "floor" | "ceil" | "round" | "isnan" | "where"
            | "min" | "max"
    )
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<&Tok> { self.toks.get(self.pos) }
    fn next(&mut self) -> Option<Tok> { let t = self.toks.get(self.pos).cloned(); if t.is_some() { self.pos += 1; } t }
    fn eat_ident(&mut self, name: &str) -> bool {
        if let Some(Tok::Ident(s)) = self.peek() {
            if s == name { self.pos += 1; return true; }
        }
        false
    }
    fn eat_op(&mut self, op: &str) -> bool {
        if let Some(Tok::Op(s)) = self.peek() {
            if s == op { self.pos += 1; return true; }
        }
        false
    }
    fn parse(&mut self) -> Result<Expr, String> {
        let e = self.parse_expr()?;
        if self.pos != self.toks.len() {
            return Err("invalid rule syntax: unexpected trailing tokens".to_string());
        }
        Ok(e)
    }
    fn parse_expr(&mut self) -> Result<Expr, String> {
        let body = self.parse_or()?;
        if self.eat_ident("if") {
            let test = self.parse_or()?;
            if !self.eat_ident("else") {
                return Err("invalid rule syntax: conditional expression missing else".to_string());
            }
            let orelse = self.parse_expr()?;
            return Ok(Expr::IfElse(Box::new(test), Box::new(body), Box::new(orelse)));
        }
        Ok(body)
    }
    fn parse_or(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_and()?;
        while self.eat_ident("or") {
            let right = self.parse_and()?;
            left = Expr::Binary("or".into(), Box::new(left), Box::new(right));
        }
        Ok(left)
    }
    fn parse_and(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_not()?;
        while self.eat_ident("and") {
            let right = self.parse_not()?;
            left = Expr::Binary("and".into(), Box::new(left), Box::new(right));
        }
        Ok(left)
    }
    fn parse_not(&mut self) -> Result<Expr, String> {
        if self.eat_ident("not") {
            return Ok(Expr::Unary("not".into(), Box::new(self.parse_not()?)));
        }
        self.parse_compare()
    }
    fn parse_compare(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_bitor()?;
        let mut parts: Vec<Expr> = Vec::new();
        loop {
            let op = match self.peek() {
                Some(Tok::Op(s)) if matches!(s.as_str(), ">" | ">=" | "<" | "<=" | "==" | "!=") => s.clone(),
                _ => break,
            };
            self.pos += 1;
            let right = self.parse_bitor()?;
            parts.push(Expr::Compare(op, Box::new(left.clone()), Box::new(right.clone())));
            left = right;
        }
        if parts.is_empty() { return Ok(left); }
        let mut out = parts[0].clone();
        for p in parts.into_iter().skip(1) {
            out = Expr::Binary("and".into(), Box::new(out), Box::new(p));
        }
        Ok(out)
    }
    fn parse_bitor(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_bitxor()?;
        while self.eat_op("|") {
            let right = self.parse_bitxor()?;
            left = Expr::Binary("|".into(), Box::new(left), Box::new(right));
        }
        Ok(left)
    }
    fn parse_bitxor(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_bitand()?;
        while self.eat_op("^") {
            let right = self.parse_bitand()?;
            left = Expr::Binary("^".into(), Box::new(left), Box::new(right));
        }
        Ok(left)
    }
    fn parse_bitand(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_add()?;
        while self.eat_op("&") {
            let right = self.parse_add()?;
            left = Expr::Binary("&".into(), Box::new(left), Box::new(right));
        }
        Ok(left)
    }
    fn parse_add(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_mul()?;
        loop {
            let op = if self.eat_op("+") { "+" } else if self.eat_op("-") { "-" } else { break };
            let right = self.parse_mul()?;
            left = Expr::Binary(op.into(), Box::new(left), Box::new(right));
        }
        Ok(left)
    }
    fn parse_mul(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_unary()?;
        loop {
            let op = if self.eat_op("*") { "*" } else if self.eat_op("/") { "/" } else if self.eat_op("%") { "%" } else { break };
            let right = self.parse_unary()?;
            left = Expr::Binary(op.into(), Box::new(left), Box::new(right));
        }
        Ok(left)
    }
    fn parse_unary(&mut self) -> Result<Expr, String> {
        if self.eat_op("+") { return self.parse_unary(); }
        if self.eat_op("-") { return Ok(Expr::Unary("-".into(), Box::new(self.parse_unary()?))); }
        if self.eat_op("~") { return Ok(Expr::Unary("~".into(), Box::new(self.parse_unary()?))); }
        self.parse_power()
    }
    fn parse_power(&mut self) -> Result<Expr, String> {
        let base = self.parse_primary()?;
        if self.eat_op("**") {
            let exp = self.parse_unary()?;
            return Ok(Expr::Binary("**".into(), Box::new(base), Box::new(exp)));
        }
        Ok(base)
    }
    fn add_used(v: &mut Vec<usize>, idx: usize) -> bool {
        if v.contains(&idx) { false } else { v.push(idx); true }
    }
    fn parse_primary(&mut self) -> Result<Expr, String> {
        let tok = self.next().ok_or_else(|| "invalid rule syntax: unexpected end of expression".to_string())?;
        match tok {
            Tok::Num(v) => Ok(Expr::Num(v)),
            Tok::LParen => {
                let e = self.parse_expr()?;
                match self.next() {
                    Some(Tok::RParen) => Ok(e),
                    _ => Err("invalid rule syntax: expected ')'".to_string()),
                }
            }
            Tok::Ident(name) => {
                if name == "True" { return Ok(Expr::Num(1.0)); }
                if name == "False" { return Ok(Expr::Num(0.0)); }
                if matches!(self.peek(), Some(Tok::LParen)) {
                    if !allowed_func(&name) {
                        return Err(format!("unknown function in rule expression: {name:?}"));
                    }
                    self.pos += 1;
                    let mut args = Vec::new();
                    if !matches!(self.peek(), Some(Tok::RParen)) {
                        loop {
                            args.push(self.parse_expr()?);
                            if matches!(self.peek(), Some(Tok::Comma)) { self.pos += 1; continue; }
                            break;
                        }
                    }
                    match self.next() {
                        Some(Tok::RParen) => {}
                        _ => return Err("invalid rule syntax: expected ')' after call".to_string()),
                    }
                    return Ok(Expr::Call(name, args));
                }
                if let Some(idx) = self.columns.iter().position(|c| c == &name) {
                    Self::add_used(&mut self.used_cols, idx);
                    return Ok(Expr::Col(idx));
                }
                if let Some(idx) = self.params.iter().position(|c| c == &name) {
                    Self::add_used(&mut self.used_params, idx);
                    return Ok(Expr::Param(idx));
                }
                Err(format!("unknown name in rule expression: {name:?}"))
            }
            _ => Err("unsupported syntax in rule expression".to_string()),
        }
    }
}

fn traverse_meta(e: &Expr, has_call: &mut bool, has_col: &mut bool) {
    match e {
        Expr::Call(_, args) => {
            *has_call = true;
            for a in args { traverse_meta(a, has_call, has_col); }
        }
        Expr::Col(_) => *has_col = true,
        Expr::Unary(_, a) => traverse_meta(a, has_call, has_col),
        Expr::Binary(_, a, b) | Expr::Compare(_, a, b) => {
            traverse_meta(a, has_call, has_col);
            traverse_meta(b, has_call, has_col);
        }
        Expr::IfElse(a, b, c) => {
            traverse_meta(a, has_call, has_col);
            traverse_meta(b, has_call, has_col);
            traverse_meta(c, has_call, has_col);
        }
        _ => {}
    }
}

fn is_bool_root(e: &Expr) -> bool {
    match e {
        Expr::Compare(_, _, _) => true,
        Expr::Binary(op, _, _) if matches!(op.as_str(), "&" | "|" | "^" | "and" | "or") => true,
        Expr::Unary(op, _) if matches!(op.as_str(), "not" | "~") => true,
        _ => false,
    }
}

#[derive(Clone)]
enum Val {
    Arr(Vec<f64>),
    Scalar(f64),
}

impl Val {
    fn scalar_or_arr(&self, n: usize) -> Vec<f64> {
        match self {
            Val::Arr(v) => v.clone(),
            Val::Scalar(x) => vec![*x; n],
        }
    }
    fn map1<F: Fn(f64) -> f64>(&self, n: usize, f: F) -> Val {
        match self {
            Val::Scalar(x) => Val::Scalar(f(*x)),
            Val::Arr(v) => Val::Arr(v.iter().map(|x| f(*x)).collect()),
        }
    }
    fn truthy_arr(&self, n: usize) -> Vec<u8> {
        match self {
            Val::Scalar(x) => vec![(x.is_nan() || *x != 0.0) as u8; n],
            Val::Arr(v) => v.iter().map(|x| (x.is_nan() || *x != 0.0) as u8).collect(),
        }
    }
}

fn map2<F: Fn(f64, f64) -> f64>(a: &Val, b: &Val, n: usize, f: F) -> Val {
    match (a, b) {
        (Val::Scalar(x), Val::Scalar(y)) => Val::Scalar(f(*x, *y)),
        (Val::Arr(x), Val::Scalar(y)) => Val::Arr(x.iter().map(|v| f(*v, *y)).collect()),
        (Val::Scalar(x), Val::Arr(y)) => Val::Arr(y.iter().map(|v| f(*x, *v)).collect()),
        (Val::Arr(x), Val::Arr(y)) => {
            let m = x.len().min(y.len()).min(n);
            Val::Arr((0..m).map(|i| f(x[i], y[i])).collect())
        }
    }
}

fn map2_bool<F: Fn(f64, f64) -> bool>(a: &Val, b: &Val, n: usize, f: F) -> Val {
    let arr = match (a, b) {
        (Val::Scalar(x), Val::Scalar(y)) => return Val::Scalar(if f(*x, *y) { 1.0 } else { 0.0 }),
        (Val::Arr(x), Val::Scalar(y)) => x.iter().map(|v| if f(*v, *y) { 1.0 } else { 0.0 }).collect(),
        (Val::Scalar(x), Val::Arr(y)) => y.iter().map(|v| if f(*x, *v) { 1.0 } else { 0.0 }).collect(),
        (Val::Arr(x), Val::Arr(y)) => {
            let m = x.len().min(y.len()).min(n);
            (0..m).map(|i| if f(x[i], y[i]) { 1.0 } else { 0.0 }).collect()
        }
    };
    Val::Arr(arr)
}

fn logical_op(a: &Val, b: &Val, n: usize, op: &str) -> Val {
    match (a, b) {
        (Val::Scalar(x), Val::Scalar(y)) => {
            let tx = x.is_nan() || *x != 0.0;
            let ty = y.is_nan() || *y != 0.0;
            let r = match op {
                "&" | "and" => tx && ty,
                "|" | "or" => tx || ty,
                "^" => tx ^ ty,
                _ => false,
            };
            Val::Scalar(if r { 1.0 } else { 0.0 })
        }
        _ => {
            let aa = a.truthy_arr(n);
            let bb = b.truthy_arr(n);
            let mut out = vec![0.0f64; n];
            for i in 0..n {
                let tx = aa[i] != 0;
                let ty = bb[i] != 0;
                let r = match op {
                    "&" | "and" => tx && ty,
                    "|" | "or" => tx || ty,
                    "^" => tx ^ ty,
                    _ => false,
                };
                out[i] = if r { 1.0 } else { 0.0 };
            }
            Val::Arr(out)
        }
    }
}

struct Eval<'a> {
    n: usize,
    cols: Vec<&'a [f64]>,
    params: &'a [f64],
}

fn scalar_arg(v: &Val, name: &str) -> Result<f64, String> {
    match v {
        Val::Scalar(x) => Ok(*x),
        Val::Arr(a) => if a.len() == 1 { Ok(a[0]) } else { Err(format!("{name} must be a scalar")) },
    }
}

fn array_arg(v: &Val, n: usize, name: &str) -> Result<Vec<f64>, String> {
    match v {
        Val::Arr(a) => {
            if a.len() != n { return Err(format!("{name} length mismatch")); }
            Ok(a.clone())
        }
        Val::Scalar(_) => Err(format!("{name} must be an array expression")),
    }
}

fn eval_call(name: &str, args: &[Val], n: usize) -> Result<Val, String> {
    let need = |k: usize| -> Result<(), String> {
        if args.len() != k { Err(format!("function {name} expects {k} arguments, got {}", args.len())) } else { Ok(()) }
    };
    match name {
        "abs" => { need(1)?; Ok(args[0].map1(n, f64::abs)) }
        "sqrt" => { need(1)?; Ok(args[0].map1(n, |x| x.sqrt())) }
        "exp" => { need(1)?; Ok(args[0].map1(n, |x| x.exp())) }
        "log" => { need(1)?; Ok(args[0].map1(n, |x| x.ln())) }
        "floor" => { need(1)?; Ok(args[0].map1(n, f64::floor)) }
        "ceil" => { need(1)?; Ok(args[0].map1(n, f64::ceil)) }
        "round" => { need(1)?; Ok(args[0].map1(n, f64::round_ties_even)) }
        "isnan" => { need(1)?; Ok(args[0].map1(n, |x| if x.is_nan() { 1.0 } else { 0.0 })) }
        "min" => { need(2)?; Ok(map2(&args[0], &args[1], n, |a, b| if a.is_nan() || b.is_nan() { f64::NAN } else if a < b { a } else { b })) }
        "max" => { need(2)?; Ok(map2(&args[0], &args[1], n, |a, b| if a.is_nan() || b.is_nan() { f64::NAN } else if a > b { a } else { b })) }
        "clip" => {
            need(3)?;
            let x = &args[0]; let lo = &args[1]; let hi = &args[2];
            let tmp = map2(x, lo, n, |a, b| if a.is_nan() || b.is_nan() { f64::NAN } else if a > b { a } else { b });
            Ok(map2(&tmp, hi, n, |a, b| if a.is_nan() || b.is_nan() { f64::NAN } else if a < b { a } else { b }))
        }
        "where" => {
            need(3)?;
            let cond = args[0].truthy_arr(n);
            let a = args[1].scalar_or_arr(n);
            let b = args[2].scalar_or_arr(n);
            let mut out = vec![0.0f64; n];
            for i in 0..n { out[i] = if cond[i] != 0 { a[i] } else { b[i] }; }
            Ok(Val::Arr(out))
        }
        "shift" | "diff" | "change" | "rolling_mean" | "rolling_std" | "rolling_min"
        | "rolling_max" | "sma" | "ema" | "wma" | "rsi" | "zscore" => {
            need(2)?;
            let x = array_arg(&args[0], n, name)?;
            let p = scalar_arg(&args[1], "period")? as i64;
            let mut out = vec![f64::NAN; n];
            match name {
                "shift" => ind::shift_core(&x, p, &mut out),
                "diff" => ind::diff_core(&x, p, &mut out),
                "change" => ind::change_core(&x, p, &mut out),
                "rolling_mean" | "sma" => ind::rolling_mean_core(&x, p, &mut out),
                "rolling_std" => ind::rolling_std_core(&x, p, 0, &mut out),
                "rolling_min" => ind::rolling_minmax_core(&x, p, false, &mut out),
                "rolling_max" => ind::rolling_minmax_core(&x, p, true, &mut out),
                "ema" => ind::ema_core(&x, p, &mut out),
                "wma" => ind::wma_core(&x, p, &mut out),
                "rsi" => ind::rsi_core(&x, p, &mut out),
                "zscore" => ind::zscore_core(&x, p, &mut out),
                _ => {}
            }
            Ok(Val::Arr(out))
        }
        "atr" => {
            need(4)?;
            let h = array_arg(&args[0], n, "high")?;
            let l = array_arg(&args[1], n, "low")?;
            let c = array_arg(&args[2], n, "close")?;
            let p = scalar_arg(&args[3], "period")? as i64;
            let mut out = vec![f64::NAN; n];
            ind::atr_core(&h, &l, &c, p, &mut out);
            Ok(Val::Arr(out))
        }
        "vwap" => {
            need(2)?;
            let p = array_arg(&args[0], n, "price")?;
            let v = array_arg(&args[1], n, "volume")?;
            let mut out = vec![f64::NAN; n];
            ind::vwap_core(&p, &v, &mut out);
            Ok(Val::Arr(out))
        }
        "bb_upper" | "bb_lower" => {
            if !(args.len() == 2 || args.len() == 3) { return Err(format!("function {name} expects 2 or 3 arguments")); }
            let x = array_arg(&args[0], n, "x")?;
            let w = scalar_arg(&args[1], "window")? as i64;
            let ns = if args.len() == 3 { scalar_arg(&args[2], "num_std")? } else { 2.0 };
            let mut out = vec![f64::NAN; n];
            ind::bb_core(&x, w, ns, name == "bb_upper", &mut out);
            Ok(Val::Arr(out))
        }
        "cross_above" | "cross_below" => {
            need(2)?;
            let a = array_arg(&args[0], n, "a")?;
            let b = array_arg(&args[1], n, "b")?;
            let mut u = vec![0u8; n];
            ind::cross_core(&a, &b, name == "cross_above", &mut u);
            Ok(Val::Arr(u.into_iter().map(|v| v as f64).collect()))
        }
        _ => Err(format!("unknown function in rule expression: {name:?}")),
    }
}

fn eval_expr(e: &Expr, env: &Eval) -> Result<Val, String> {
    match e {
        Expr::Num(v) => Ok(Val::Scalar(*v)),
        Expr::Col(i) => Ok(Val::Arr(env.cols[*i].to_vec())),
        Expr::Param(i) => Ok(Val::Scalar(env.params[*i])),
        Expr::Unary(op, a) => {
            let v = eval_expr(a, env)?;
            match op.as_str() {
                "-" => Ok(v.map1(env.n, |x| -x)),
                "~" | "not" => {
                    let t = v.truthy_arr(env.n);
                    match v {
                        Val::Scalar(_) => Ok(Val::Scalar(if t[0] == 0 { 1.0 } else { 0.0 })),
                        Val::Arr(_) => Ok(Val::Arr(t.into_iter().map(|x| if x == 0 { 1.0 } else { 0.0 }).collect())),
                    }
                }
                _ => Err(format!("unsupported unary operator: {op}")),
            }
        }
        Expr::Binary(op, a, b) => {
            let va = eval_expr(a, env)?;
            let vb = eval_expr(b, env)?;
            match op.as_str() {
                "&" | "|" | "^" | "and" | "or" => Ok(logical_op(&va, &vb, env.n, op)),
                "+" => Ok(map2(&va, &vb, env.n, |x, y| x + y)),
                "-" => Ok(map2(&va, &vb, env.n, |x, y| x - y)),
                "*" => Ok(map2(&va, &vb, env.n, |x, y| x * y)),
                "/" => Ok(map2(&va, &vb, env.n, |x, y| x / y)),
                "%" => Ok(map2(&va, &vb, env.n, |x, y| if y == 0.0 || x.is_nan() || y.is_nan() { f64::NAN } else { x - y * (x / y).floor() })),
                "**" => Ok(map2(&va, &vb, env.n, |x, y| x.powf(y))),
                _ => Err(format!("unsupported operator: {op}")),
            }
        }
        Expr::Compare(op, a, b) => {
            let va = eval_expr(a, env)?;
            let vb = eval_expr(b, env)?;
            let f = |x: f64, y: f64| -> bool {
                match op.as_str() {
                    ">" => x > y,
                    ">=" => x >= y,
                    "<" => x < y,
                    "<=" => x <= y,
                    "==" => x == y,
                    "!=" => x != y,
                    _ => false,
                }
            };
            Ok(map2_bool(&va, &vb, env.n, f))
        }
        Expr::IfElse(test, body, orelse) => {
            let vt = eval_expr(test, env)?;
            let vb = eval_expr(body, env)?;
            let ve = eval_expr(orelse, env)?;
            let cond = vt.truthy_arr(env.n);
            let a = vb.scalar_or_arr(env.n);
            let b = ve.scalar_or_arr(env.n);
            if matches!(vb, Val::Scalar(_)) && matches!(ve, Val::Scalar(_)) && matches!(vt, Val::Scalar(_)) {
                return Ok(Val::Scalar(if cond[0] != 0 { a[0] } else { b[0] }));
            }
            let mut out = vec![0.0f64; env.n];
            for i in 0..env.n {
                out[i] = if cond[i] != 0 { a[i] } else { b[i] };
            }
            Ok(Val::Arr(out))
        }
        Expr::Call(name, arg_exprs) => {
            let mut args = Vec::with_capacity(arg_exprs.len());
            for ae in arg_exprs { args.push(eval_expr(ae, env)?); }
            eval_call(name, &args, env.n)
        }
    }
}

fn parse_with(expr: &str, columns: &[String], params: &[String]) -> Result<(Expr, Vec<usize>, Vec<usize>, i32), String> {
    let toks = tokenize(expr)?;
    if toks.is_empty() { return Err("rule expression must be a non-empty string".into()); }
    let mut p = Parser { toks, pos: 0, columns, params, used_cols: Vec::new(), used_params: Vec::new() };
    let ast = p.parse()?;
    let mut has_call = false;
    let mut has_col = false;
    traverse_meta(&ast, &mut has_call, &mut has_col);
    let mut flags = 0i32;
    if is_bool_root(&ast) { flags |= 1; }
    if has_call { flags |= 2; }
    if has_col { flags |= 4; }
    Ok((ast, p.used_cols, p.used_params, flags))
}

pub fn eval_rule_mask(
    expr: &str,
    columns: &[String],
    col_data: &[&[f64]],
    params: &[String],
    param_vals: &[f64],
    n: usize,
) -> Result<Vec<u8>, String> {
    let (ast, _, _, _) = parse_with(expr, columns, params)?;
    let env = Eval { n, cols: col_data.to_vec(), params: param_vals };
    let val = eval_expr(&ast, &env)?;
    match val {
        Val::Scalar(_) => Err("rule expression must produce a bar-aligned array".into()),
        Val::Arr(a) => {
            if a.len() != n { return Err("rule output length mismatch".into()); }
            Ok(a.into_iter().map(|v| if v.is_nan() { 0 } else { (v != 0.0) as u8 }).collect())
        }
    }
}

unsafe fn cstr(p: *const c_char) -> Result<String, String> {
    if p.is_null() { return Err("null string".into()); }
    CStr::from_ptr(p).to_str().map(|s| s.to_string()).map_err(|_| "invalid UTF-8".to_string())
}
unsafe fn set_err(buf: *mut u8, cap: usize, msg: &str) {
    if buf.is_null() || cap == 0 { return; }
    let bytes = msg.as_bytes();
    let m = bytes.len().min(cap - 1);
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf, m);
    *buf.add(m) = 0;
}

#[no_mangle]
pub unsafe extern "C" fn kbt_rule_info(
    expr: *const u8, expr_len: usize,
    n_cols: usize, col_names: *const *const c_char,
    n_params: usize, param_names: *const *const c_char,
    out_col_idx: *mut i32, out_ncols: *mut i32,
    out_param_idx: *mut i32, out_nparams: *mut i32,
    out_flags: *mut i32, err: *mut u8, err_cap: usize,
) -> i32 {
    let expr_s = match std::str::from_utf8(std::slice::from_raw_parts(expr, expr_len)) {
        Ok(s) => s,
        Err(_) => { set_err(err, err_cap, "invalid UTF-8 expression"); return 1; }
    };
    let mut cols = Vec::with_capacity(n_cols);
    let names_c = if n_cols > 0 { std::slice::from_raw_parts(col_names, n_cols) } else { &[] };
    for p in names_c {
        match cstr(*p) { Ok(s) => cols.push(s), Err(e) => { set_err(err, err_cap, &e); return 1; } }
    }
    let mut params = Vec::with_capacity(n_params);
    let names_p = if n_params > 0 { std::slice::from_raw_parts(param_names, n_params) } else { &[] };
    for p in names_p {
        match cstr(*p) { Ok(s) => params.push(s), Err(e) => { set_err(err, err_cap, &e); return 1; } }
    }
    match parse_with(expr_s, &cols, &params) {
        Ok((_, uc, up, flags)) => {
            for (i, v) in uc.iter().enumerate() { *out_col_idx.add(i) = *v as i32; }
            for (i, v) in up.iter().enumerate() { *out_param_idx.add(i) = *v as i32; }
            *out_ncols = uc.len() as i32;
            *out_nparams = up.len() as i32;
            *out_flags = flags;
            0
        }
        Err(e) => { set_err(err, err_cap, &e); 1 }
    }
}

#[no_mangle]
pub unsafe extern "C" fn kbt_rule_eval(
    expr: *const u8, expr_len: usize,
    n: usize, n_cols: usize, col_names: *const *const c_char, col_ptrs: *const *const f64,
    n_params: usize, param_names: *const *const c_char, param_vals: *const f64,
    out_mask: *mut u8, out_bits: *mut u64, n_words: usize,
    err: *mut u8, err_cap: usize,
) -> i32 {
    let expr_s = match std::str::from_utf8(std::slice::from_raw_parts(expr, expr_len)) {
        Ok(s) => s,
        Err(_) => { set_err(err, err_cap, "invalid UTF-8 expression"); return 1; }
    };
    let mut cols_names = Vec::with_capacity(n_cols);
    let ptrs = if n_cols > 0 { std::slice::from_raw_parts(col_ptrs, n_cols) } else { &[] };
    let mut col_arrays: Vec<&[f64]> = Vec::with_capacity(n_cols);
    let names_c = if n_cols > 0 { std::slice::from_raw_parts(col_names, n_cols) } else { &[] };
    for i in 0..n_cols {
        match cstr(names_c[i]) { Ok(s) => cols_names.push(s), Err(e) => { set_err(err, err_cap, &e); return 1; } }
        if ptrs[i].is_null() { set_err(err, err_cap, "null column pointer"); return 1; }
        col_arrays.push(std::slice::from_raw_parts(ptrs[i], n));
    }
    let mut params_names = Vec::with_capacity(n_params);
    let names_p = if n_params > 0 { std::slice::from_raw_parts(param_names, n_params) } else { &[] };
    for p in names_p {
        match cstr(*p) { Ok(s) => params_names.push(s), Err(e) => { set_err(err, err_cap, &e); return 1; } }
    }
    let params = if n_params > 0 { std::slice::from_raw_parts(param_vals, n_params).to_vec() } else { Vec::new() };
    let ast = match parse_with(expr_s, &cols_names, &params_names) {
        Ok((a, _, _, _)) => a,
        Err(e) => { set_err(err, err_cap, &e); return 1; }
    };
    let env = Eval { n, cols: col_arrays, params: &params };
    let val = match eval_expr(&ast, &env) {
        Ok(v) => v,
        Err(e) => { set_err(err, err_cap, &e); return 1; }
    };
    let arr = match val {
        Val::Scalar(_) => { set_err(err, err_cap, "rule expression must produce a bar-aligned array"); return 1; }
        Val::Arr(a) => a,
    };
    if arr.len() != n {
        set_err(err, err_cap, "rule output length mismatch");
        return 1;
    }
    if !out_mask.is_null() {
        let m = std::slice::from_raw_parts_mut(out_mask, n);
        for i in 0..n {
            let v = arr[i];
            m[i] = if v.is_nan() { 0 } else { (v != 0.0) as u8 };
        }
    }
    if !out_bits.is_null() {
        let words = std::slice::from_raw_parts_mut(out_bits, n_words);
        for w in words.iter_mut() { *w = 0; }
        for i in 0..n {
            let v = arr[i];
            let b = if v.is_nan() { false } else { v != 0.0 };
            if b { words[i >> 6] |= 1u64 << (i & 63); }
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn expr_basic() {
        let cols = vec!["dev".to_string(), "d".to_string()];
        let params = vec!["thr".to_string()];
        let (ast, uc, up, _) = parse_with("(dev > thr) & (d > 0.0)", &cols, &params).unwrap();
        assert_eq!(uc, vec![0, 1]);
        assert_eq!(up, vec![0]);
        let dev = [0.5, -0.1, 0.3];
        let d = [1.0, -2.0, 2.0];
        let env = Eval { n: 3, cols: vec![&dev, &d], params: &[0.2] };
        let v = eval_expr(&ast, &env).unwrap();
        match v {
            Val::Arr(a) => { assert_eq!(a, vec![1.0, 0.0, 1.0]); }
            _ => panic!("expected array"),
        }
    }
}
