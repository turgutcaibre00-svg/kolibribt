//! Pure-Rust Parquet / Arrow-IPC reader -> compact binary table (io_bin).
use crate::io_bin::BinTable;
use std::ffi::CStr;
use std::fs::File;
use std::os::raw::c_char;
use arrow_array::{Array, BooleanArray, Float32Array, Float64Array, Int32Array, Int64Array,
    TimestampMicrosecondArray, TimestampMillisecondArray, TimestampNanosecondArray,
    TimestampSecondArray, UInt32Array, UInt64Array};
use arrow_schema::Field;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use arrow_ipc::reader::FileReader;

fn is_ts_name(s: &str) -> bool {
    matches!(s.to_ascii_lowercase().as_str(), "ts_event" | "timestamp" | "ts" | "time" | "datetime" | "date")
}
fn push_col(tbl: &mut BinTable, name: &str, col: &dyn Array) {
    let n = col.len();
    if is_ts_name(name) {
        let mut v: Vec<i64> = Vec::with_capacity(n);
        macro_rules! ints { ($t:ty) => { if let Some(a) = col.as_any().downcast_ref::<$t>() {
            for i in 0..n { v.push(if a.is_null(i) { 0 } else { a.value(i) as i64 }); }
            tbl.add_i64(name, &v); return;
        } }; }
        ints!(Int64Array); ints!(Int32Array); ints!(UInt64Array); ints!(UInt32Array);
        ints!(TimestampNanosecondArray); ints!(TimestampMicrosecondArray); ints!(TimestampMillisecondArray); ints!(TimestampSecondArray);
    }
    let mut v: Vec<f64> = Vec::with_capacity(n);
    macro_rules! floats { ($t:ty) => { if let Some(a) = col.as_any().downcast_ref::<$t>() {
        for i in 0..n { v.push(if a.is_null(i) { f64::NAN } else { a.value(i) as f64 }); }
        tbl.add_f64(name, &v); return;
    } }; }
    floats!(Float64Array); floats!(Float32Array); floats!(Int64Array); floats!(Int32Array); floats!(UInt64Array); floats!(UInt32Array);
    if let Some(a) = col.as_any().downcast_ref::<BooleanArray>() {
        for i in 0..n { v.push(if a.is_null(i) { f64::NAN } else if a.value(i) { 1.0 } else { 0.0 }); }
        tbl.add_f64(name, &v);
    }
}
fn batches_to_bin(fields: Vec<Field>, batches: Vec<arrow_array::RecordBatch>) -> Vec<u8> {
    let ncols = fields.len();
    let n = batches.iter().map(|b| b.num_rows()).sum::<usize>();
    // collect full column arrays by concatenating batches manually: easiest per-batch values appended via helper requiring single array; instead build full temp by collect per field
    let mut tbl = BinTable::new();
    for c in 0..ncols {
        let name = fields[c].name().as_str();
        let mut vals_f: Vec<f64> = Vec::new();
        let mut vals_i: Vec<i64> = Vec::new();
        let mut is_int = is_ts_name(name);
        let mut ok = true;
        for b in &batches {
            let col = b.column(c).as_ref();
            if is_int {
                macro_rules! pi { ($t:ty) => { if let Some(a) = col.as_any().downcast_ref::<$t>() {
                    for i in 0..a.len() { vals_i.push(if a.is_null(i) { 0 } else { a.value(i) as i64 }); }
                } else { ok = false; } }; }
                // choose type once; try each in order
                if col.as_any().downcast_ref::<Int64Array>().is_some() { pi!(Int64Array); }
                else if col.as_any().downcast_ref::<Int32Array>().is_some() { pi!(Int32Array); }
                else if col.as_any().downcast_ref::<UInt64Array>().is_some() { pi!(UInt64Array); }
                else if col.as_any().downcast_ref::<UInt32Array>().is_some() { pi!(UInt32Array); }
                else if col.as_any().downcast_ref::<TimestampNanosecondArray>().is_some() { pi!(TimestampNanosecondArray); }
                else if col.as_any().downcast_ref::<TimestampMicrosecondArray>().is_some() { pi!(TimestampMicrosecondArray); }
                else if col.as_any().downcast_ref::<TimestampMillisecondArray>().is_some() { pi!(TimestampMillisecondArray); }
                else if col.as_any().downcast_ref::<TimestampSecondArray>().is_some() { pi!(TimestampSecondArray); }
                else { ok = false; }
            } else {
                macro_rules! pf { ($t:ty) => { if let Some(a) = col.as_any().downcast_ref::<$t>() {
                    for i in 0..a.len() { vals_f.push(if a.is_null(i) { f64::NAN } else { a.value(i) as f64 }); }
                } else { ok = false; } }; }
                if col.as_any().downcast_ref::<Float64Array>().is_some() { pf!(Float64Array); }
                else if col.as_any().downcast_ref::<Float32Array>().is_some() { pf!(Float32Array); }
                else if col.as_any().downcast_ref::<Int64Array>().is_some() { pf!(Int64Array); }
                else if col.as_any().downcast_ref::<Int32Array>().is_some() { pf!(Int32Array); }
                else if col.as_any().downcast_ref::<UInt64Array>().is_some() { pf!(UInt64Array); }
                else if col.as_any().downcast_ref::<UInt32Array>().is_some() { pf!(UInt32Array); }
                else if col.as_any().downcast_ref::<BooleanArray>().is_some() {
                    let a = col.as_any().downcast_ref::<BooleanArray>().unwrap();
                    for i in 0..a.len() { vals_f.push(if a.is_null(i) { f64::NAN } else if a.value(i) { 1.0 } else { 0.0 }); }
                } else { ok = false; }
            }
        }
        if !ok { continue; }
        if is_int { tbl.add_i64(name, &vals_i); } else { tbl.add_f64(name, &vals_f); }
        let _ = n;
        is_int = true; let _ = is_int;
    }
    tbl.finish()
}
// silence unused helpers from macro uses
#[allow(dead_code)] fn _unused_push(t: &mut BinTable, n: &str, c: &dyn Array) { push_col(t, n, c); }

fn read_parquet(path: &str) -> Result<Vec<u8>, String> {
    let file = File::open(path).map_err(|e| format!("open: {e}"))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).map_err(|e| format!("parquet: {e}"))?;
    let fields = builder.schema().fields().iter().map(|f| f.as_ref().clone()).collect();
    let reader = builder.build().map_err(|e| format!("reader: {e}"))?;
    let mut batches = Vec::new();
    for b in reader { batches.push(b.map_err(|e| format!("batch: {e}"))?); }
    Ok(batches_to_bin(fields, batches))
}
fn read_feather(path: &str) -> Result<Vec<u8>, String> {
    let file = File::open(path).map_err(|e| format!("open: {e}"))?;
    let reader = FileReader::try_new(file, None).map_err(|e| format!("ipc: {e}"))?;
    let fields = reader.schema().fields().iter().map(|f| f.as_ref().clone()).collect();
    let mut batches = Vec::new();
    for b in reader { batches.push(b.map_err(|e| format!("batch: {e}"))?); }
    Ok(batches_to_bin(fields, batches))
}
unsafe fn write_bin(bin: &[u8], out_ptr: *mut *mut u8, out_len: *mut usize) -> i32 {
    let mut v = bin.to_vec(); *out_ptr = v.as_mut_ptr(); *out_len = v.len(); std::mem::forget(v); 0
}
#[no_mangle]
pub unsafe extern "C" fn kbt_io_parquet_to_bin(path: *const c_char, out_ptr: *mut *mut u8, out_len: *mut usize) -> i32 {
    let Ok(p) = CStr::from_ptr(path).to_str() else { return 3; };
    match read_parquet(p) { Ok(b) => write_bin(&b, out_ptr, out_len), Err(_) => 3 }
}
#[no_mangle]
pub unsafe extern "C" fn kbt_io_feather_to_bin(path: *const c_char, out_ptr: *mut *mut u8, out_len: *mut usize) -> i32 {
    let Ok(p) = CStr::from_ptr(path).to_str() else { return 3; };
    match read_feather(p) { Ok(b) => write_bin(&b, out_ptr, out_len), Err(_) => 3 }
}
