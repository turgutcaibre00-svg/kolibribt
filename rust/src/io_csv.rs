//! Minimal pure-Rust CSV reader -> compact binary table (io_bin).
use crate::io_bin::BinTable;
use std::ffi::CStr;
use std::os::raw::c_char;

fn split_csv_line(line: &str) -> Vec<String> {
    let mut out = Vec::new(); let mut cur = String::new(); let mut in_q = false;
    for ch in line.trim_end_matches(['\r', '\n']).chars() {
        match ch { '"' => in_q = !in_q, ',' if !in_q => { out.push(std::mem::take(&mut cur)); }, _ => cur.push(ch) }
    }
    out.push(cur); out
}
fn is_ts_name(s: &str) -> bool {
    matches!(s.to_ascii_lowercase().as_str(), "ts_event" | "timestamp" | "ts" | "time" | "datetime" | "date")
}
fn parse_csv(path: &str) -> Result<Vec<u8>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read CSV: {e}"))?;
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let headers = split_csv_line(lines.next().ok_or_else(|| "empty CSV file".to_string())?);
    let ncols = headers.len();
    let mut cols: Vec<Vec<String>> = vec![Vec::new(); ncols];
    for line in lines {
        let parts = split_csv_line(line);
        if parts.len() < ncols { continue; }
        for c in 0..ncols { cols[c].push(parts[c].trim().to_string()); }
    }
    let mut tbl = BinTable::new();
    for (c, name) in headers.iter().enumerate() {
        let vals = &cols[c];
        if vals.is_empty() { continue; }
        let ts = is_ts_name(name);
        if ts {
            let mut out = Vec::with_capacity(vals.len());
            let mut ok = true;
            for v in vals { match v.parse::<i64>() { Ok(x) => out.push(x), Err(_) => { ok = false; break; } } }
            if ok { tbl.add_i64(name, &out); }
        } else {
            let mut out = Vec::with_capacity(vals.len());
            let mut ok = true;
            for v in vals {
                if v.is_empty() || v.eq_ignore_ascii_case("nan") { out.push(f64::NAN); continue; }
                match v.parse::<f64>() { Ok(x) => out.push(x), Err(_) => { ok = false; break; } }
            }
            if ok { tbl.add_f64(name, &out); }
        }
    }
    Ok(tbl.finish())
}
unsafe fn write_bin(bin: &[u8], out_ptr: *mut *mut u8, out_len: *mut usize) -> i32 {
    let mut v = ManuallyDropVec(bin.to_vec());
    *out_ptr = v.0.as_mut_ptr();
    *out_len = v.0.len();
    std::mem::forget(std::mem::replace(&mut v.0, Vec::new()));
    0
}
struct ManuallyDropVec(Vec<u8>);
#[no_mangle]
pub unsafe extern "C" fn kbt_io_csv_to_bin(path: *const c_char, out_ptr: *mut *mut u8, out_len: *mut usize) -> i32 {
    let Ok(p) = CStr::from_ptr(path).to_str() else { return 3; };
    match parse_csv(p) { Ok(b) => write_bin(&b, out_ptr, out_len), Err(_) => 3 }
}
#[no_mangle]
pub unsafe extern "C" fn kbt_io_free_bin(p: *mut u8, len: usize) {
    if !p.is_null() && len > 0 { let _ = Vec::<u8>::from_raw_parts(p, len, len); }
}
