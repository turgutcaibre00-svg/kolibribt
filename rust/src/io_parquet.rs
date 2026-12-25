//! Pure-Rust Parquet / Arrow-IPC (Feather v2) reader -> column JSON arrays.
use std::ffi::CStr;
use std::fs::File;
use std::os::raw::c_char;
use arrow_array::{
    Array, BooleanArray, Float32Array, Float64Array, Int32Array, Int64Array,
    TimestampMicrosecondArray, TimestampMillisecondArray, TimestampNanosecondArray,
    TimestampSecondArray, UInt32Array, UInt64Array,
};
use arrow_schema::Field;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use arrow_ipc::reader::FileReader;

fn is_ts_name(s: &str) -> bool {
    matches!(s.to_ascii_lowercase().as_str(), "ts_event" | "timestamp" | "ts" | "time" | "datetime" | "date")
}
fn q(s: &str) -> String {
    let mut out = String::from("\"");
    for ch in s.chars() { if ch == '"' { out.push('\\'); } out.push(ch); }
    out.push('"');
    out
}

fn col_to_json(col: &dyn Array, ts_like: bool) -> Option<String> {
    let n = col.len();
    let mut out = String::from("[");
    // integer-like timestamp arrays -> JSON integers
    macro_rules! int_arr {
        ($ty:ty) => {
            if let Some(a) = col.as_any().downcast_ref::<$ty>() {
                for i in 0..n {
                    if i > 0 { out.push(','); }
                    if a.is_null(i) { out.push_str("null"); } else { out.push_str(&a.value(i).to_string()); }
                }
                out.push(']');
                return Some(out);
            }
        };
    }
    int_arr!(Int64Array); int_arr!(Int32Array); int_arr!(UInt64Array); int_arr!(UInt32Array);
    int_arr!(TimestampNanosecondArray); int_arr!(TimestampMicrosecondArray);
    int_arr!(TimestampMillisecondArray); int_arr!(TimestampSecondArray);
    let _ = ts_like;
    macro_rules! float_arr {
        ($ty:ty) => {
            if let Some(a) = col.as_any().downcast_ref::<$ty>() {
                for i in 0..n {
                    if i > 0 { out.push(','); }
                    if a.is_null(i) { out.push_str("null"); } else {
                        let v = a.value(i) as f64;
                        if v.is_nan() { out.push_str("null"); } else { out.push_str(&v.to_string()); }
                    }
                }
                out.push(']');
                return Some(out);
            }
        };
    }
    float_arr!(Float64Array); float_arr!(Float32Array);
    if let Some(a) = col.as_any().downcast_ref::<BooleanArray>() {
        for i in 0..n {
            if i > 0 { out.push(','); }
            if a.is_null(i) { out.push_str("null"); } else { out.push_str(if a.value(i) { "1" } else { "0" }); }
        }
        out.push(']');
        return Some(out);
    }
    None
}

fn batches_to_json(mut fields: Vec<Field>, batches: Vec<arrow_array::RecordBatch>) -> Result<String, String> {
    let ncols = fields.len();
    let mut col_json: Vec<Option<String>> = vec![None; ncols];
    let mut parts: Vec<Vec<String>> = vec![Vec::new(); ncols];
    for batch in &batches {
        for c in 0..ncols {
            let js = col_to_json(batch.column(c).as_ref(), is_ts_name(fields[c].name()));
            if let Some(s) = js {
                // strip brackets
                parts[c].push(s[1..s.len() - 1].to_string());
            } else {
                col_json[c] = Some(String::new()); // mark unsupported
            }
        }
    }
    let mut out = String::from("{");
    let mut first = true;
    for (c, f) in fields.iter_mut().enumerate() {
        if col_json[c].is_some() { continue; } // unsupported or empty marker
        if !first { out.push(','); }
        first = false;
        out.push_str(&q(f.name()));
        out.push_str(":[");
        for (ci, chunk) in parts[c].iter().enumerate() {
            if ci > 0 && !chunk.is_empty() { out.push(','); }
            out.push_str(chunk);
        }
        out.push(']');
    }
    out.push('}');
    Ok(out)
}

fn read_parquet(path: &str) -> Result<String, String> {
    let file = File::open(path).map_err(|e| format!("cannot open parquet: {e}"))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).map_err(|e| format!("parquet error: {e}"))?;
    let schema = builder.schema().clone();
    let fields = schema.fields().iter().map(|f| f.as_ref().clone()).collect();
    let reader = builder.build().map_err(|e| format!("parquet reader error: {e}"))?;
    let mut batches = Vec::new();
    for b in reader { batches.push(b.map_err(|e| format!("parquet batch error: {e}"))?); }
    batches_to_json(fields, batches)
}

fn read_feather(path: &str) -> Result<String, String> {
    let file = File::open(path).map_err(|e| format!("cannot open feather: {e}"))?;
    let reader = FileReader::try_new(file, None).map_err(|e| format!("arrow ipc error: {e}"))?;
    let schema = reader.schema();
    let fields = schema.fields().iter().map(|f| f.as_ref().clone()).collect();
    let mut batches = Vec::new();
    for b in reader { batches.push(b.map_err(|e| format!("arrow ipc batch error: {e}"))?); }
    batches_to_json(fields, batches)
}

unsafe fn write_json(json: &str, out_buf: *mut u8, cap: usize, out_len: *mut usize) -> i32 {
    let bytes = json.as_bytes();
    if !out_len.is_null() { *out_len = bytes.len(); }
    if out_buf.is_null() || cap < bytes.len() { return 2; }
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf, bytes.len());
    0
}

#[no_mangle]
pub unsafe extern "C" fn kbt_io_parquet_to_json(path: *const c_char, out_buf: *mut u8, cap: usize, out_len: *mut usize) -> i32 {
    let Ok(p) = CStr::from_ptr(path).to_str() else { return 3; };
    match read_parquet(p) { Ok(j) => write_json(&j, out_buf, cap, out_len), Err(_) => 3 }
}

#[no_mangle]
pub unsafe extern "C" fn kbt_io_feather_to_json(path: *const c_char, out_buf: *mut u8, cap: usize, out_len: *mut usize) -> i32 {
    let Ok(p) = CStr::from_ptr(path).to_str() else { return 3; };
    match read_feather(p) { Ok(j) => write_json(&j, out_buf, cap, out_len), Err(_) => 3 }
}
