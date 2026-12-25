//! Minimal pure-Rust CSV reader returning column arrays as JSON.
use std::ffi::CStr;
use std::os::raw::c_char;

fn split_csv_line(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_q = false;
    for ch in line.trim_end_matches(['\r', '\n']).chars() {
        match ch {
            '"' => in_q = !in_q,
            ',' if !in_q => { out.push(std::mem::take(&mut cur)); }
            _ => cur.push(ch),
        }
    }
    out.push(cur);
    out
}

fn is_ts_name(s: &str) -> bool {
    matches!(s.to_ascii_lowercase().as_str(), "ts_event" | "timestamp" | "ts" | "time" | "datetime" | "date")
}

fn parse_csv_to_json(path: &str) -> Result<String, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read CSV: {e}"))?;
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    let header_line = lines.next().ok_or_else(|| "empty CSV file".to_string())?;
    let headers = split_csv_line(header_line);
    let ncols = headers.len();
    let mut cols: Vec<Vec<String>> = vec![Vec::new(); ncols];
    for line in lines {
        let parts = split_csv_line(line);
        if parts.len() < ncols { continue; }
        for c in 0..ncols { cols[c].push(parts[c].trim().to_string()); }
    }
    let mut out = String::from("{");
    let mut first = true;
    for (c, name) in headers.iter().enumerate() {
        let vals = &cols[c];
        let ts = is_ts_name(name);
        let mut nums_i: Vec<i64> = Vec::with_capacity(vals.len());
        let mut nums_f: Vec<f64> = Vec::with_capacity(vals.len());
        let mut ok = !vals.is_empty();
        for v in vals {
            if v.is_empty() || v.eq_ignore_ascii_case("nan") {
                nums_i.push(0);
                nums_f.push(f64::NAN);
                continue;
            }
            if ts {
                match v.parse::<i64>() { Ok(x) => nums_i.push(x), Err(_) => { ok = false; break; } }
            } else {
                match v.parse::<f64>() { Ok(x) => nums_f.push(x), Err(_) => { ok = false; break; } }
            }
        }
        if !ok { continue; }
        if !first { out.push(','); }
        first = false;
        out.push('"');
        for ch in name.chars() {
            if ch == '"' { out.push('\\'); }
            out.push(ch);
        }
        out.push_str("\":[");
        if ts {
            for (i, x) in nums_i.iter().enumerate() {
                if i > 0 { out.push(','); }
                out.push_str(&x.to_string());
            }
        } else {
            for (i, x) in nums_f.iter().enumerate() {
                if i > 0 { out.push(','); }
                if x.is_nan() { out.push_str("null"); } else { out.push_str(&x.to_string()); }
            }
        }
        out.push(']');
    }
    out.push('}');
    Ok(out)
}

#[no_mangle]
pub unsafe extern "C" fn kbt_io_csv_to_json(
    path: *const c_char,
    out_buf: *mut u8,
    cap: usize,
    out_len: *mut usize,
) -> i32 {
    let Ok(path_s) = CStr::from_ptr(path).to_str() else { return 3; };
    let json = match parse_csv_to_json(path_s) {
        Ok(s) => s,
        Err(_) => return 3,
    };
    let bytes = json.as_bytes();
    if !out_len.is_null() { *out_len = bytes.len(); }
    if out_buf.is_null() || cap < bytes.len() {
        return 2; // need larger buffer
    }
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf, bytes.len());
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn csv_json_basic() {
        let p = std::env::temp_dir().join("kbt_test_io.csv");
        std::fs::write(&p, "ts_event,open,close\n1000,1.5,2.5\n2000,2.0,3.0\n").unwrap();
        let j = parse_csv_to_json(p.to_str().unwrap()).unwrap();
        assert!(j.contains("\"ts_event\":[1000,2000]"));
        assert!(j.contains("\"open\":[1.5,2]"));
        let _ = std::fs::remove_file(p);
    }
}
