//! `.npy` / `.npz` reading and writing (numpy format version 1.0, C order).
//!
//! Writing matches `np.savez` (ZIP_STORED members named `<key>.npy`), so
//! `np.load(path)[key]` works for keys containing `/` such as `state/q`.

use std::io::{Read, Seek, Write};
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};

use crate::ndarray::{DType, FlatArrays, NdArray};

const MAGIC: &[u8] = b"\x93NUMPY";

/// Serialize one array as `.npy` bytes.
pub fn npy_bytes(a: &NdArray) -> Vec<u8> {
    let shape = match a.shape.len() {
        0 => "()".to_string(),
        1 => format!("({},)", a.shape[0]),
        _ => format!(
            "({})",
            a.shape
                .iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ),
    };
    let mut header = format!(
        "{{'descr': '{}', 'fortran_order': False, 'shape': {}, }}",
        a.dtype.numpy_str(),
        shape
    );
    // magic(6) + version(2) + len(2) + header + '\n' aligned to 64 bytes
    let total = 10 + header.len() + 1;
    let pad = (64 - total % 64) % 64;
    header.push_str(&" ".repeat(pad));
    header.push('\n');
    let mut out = Vec::with_capacity(10 + header.len() + a.data.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&[1, 0]);
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(&a.data);
    out
}

fn dict_value<'a>(header: &'a str, key: &str) -> Result<&'a str> {
    let pat = format!("'{key}':");
    let i = header
        .find(&pat)
        .ok_or_else(|| anyhow!("npy header lacks '{key}'"))?
        + pat.len();
    Ok(header[i..].trim_start())
}

/// Parse `.npy` bytes.
pub fn parse_npy(buf: &[u8]) -> Result<NdArray> {
    if buf.len() < 10 || &buf[..6] != MAGIC {
        bail!("not a .npy file");
    }
    let (hlen, off) = match buf[6] {
        1 => (u16::from_le_bytes([buf[8], buf[9]]) as usize, 10),
        2 | 3 => (
            u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]) as usize,
            12,
        ),
        v => bail!("unsupported npy version {v}"),
    };
    let header = std::str::from_utf8(&buf[off..off + hlen])?;
    let descr = dict_value(header, "descr")?;
    let q = descr.chars().next().ok_or_else(|| anyhow!("bad descr"))?;
    let descr = &descr[1..descr[1..].find(q).ok_or_else(|| anyhow!("bad descr"))? + 1];
    let dtype = DType::from_numpy_str(descr)?;
    if dict_value(header, "fortran_order")?.starts_with("True") {
        bail!("fortran-order arrays are not supported");
    }
    let sh = dict_value(header, "shape")?;
    let sh = &sh[1..sh.find(')').ok_or_else(|| anyhow!("bad shape"))?];
    let shape: Vec<usize> = sh
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.trim_end_matches('L').parse::<usize>())
        .collect::<std::result::Result<_, _>>()?;
    let n: usize = shape.iter().product::<usize>() * dtype.itemsize();
    let data = buf
        .get(off + hlen..off + hlen + n)
        .ok_or_else(|| anyhow!("truncated npy data"))?;
    NdArray::from_raw(dtype, shape, data.to_vec())
}

/// Write `arrays` as an uncompressed `.npz` (like `np.savez`).
pub fn write_npz(path: &Path, arrays: &FlatArrays) -> Result<()> {
    let tmp = path.with_extension("npz.tmp");
    {
        let f =
            std::fs::File::create(&tmp).with_context(|| format!("creating {}", tmp.display()))?;
        write_npz_to(std::io::BufWriter::new(f), arrays)?;
    }
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Write an `.npz` archive to any seekable writer.
pub fn write_npz_to<W: Write + Seek>(w: W, arrays: &FlatArrays) -> Result<()> {
    let mut z = zip::ZipWriter::new(w);
    for (k, a) in arrays {
        let bytes = npy_bytes(a);
        let opts = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored)
            .large_file(bytes.len() as u64 >= u32::MAX as u64);
        z.start_file(format!("{k}.npy"), opts)?;
        z.write_all(&bytes)?;
    }
    z.finish()?.flush()?;
    Ok(())
}

/// Read every member of an `.npz` (stored or deflated). Keys drop the `.npy` suffix.
pub fn read_npz(path: &Path) -> Result<FlatArrays> {
    let f = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    read_npz_from(std::io::BufReader::new(f))
}

pub fn read_npz_from<R: Read + Seek>(r: R) -> Result<FlatArrays> {
    let mut z = zip::ZipArchive::new(r)?;
    let mut out = FlatArrays::new();
    for i in 0..z.len() {
        let mut m = z.by_index(i)?;
        let name = m.name().to_string();
        let mut buf = Vec::with_capacity(m.size() as usize);
        m.read_to_end(&mut buf)?;
        let key = name.strip_suffix(".npy").unwrap_or(&name).to_string();
        out.insert(
            key,
            parse_npy(&buf).with_context(|| format!("member {name}"))?,
        );
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn npy_roundtrip() {
        for a in [
            NdArray::from_f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]),
            NdArray::from_i64(&[], &[7]),
            NdArray::from_bool(&[1], &[true]),
            NdArray::from_strings(&[2], &["a".into(), "bcd".into()]),
        ] {
            let b = npy_bytes(&a);
            assert_eq!((b.len() - a.data.len()) % 64, 0);
            assert_eq!(parse_npy(&b).unwrap(), a);
        }
    }

    #[test]
    fn npz_roundtrip() {
        let mut m = FlatArrays::new();
        m.insert("state/q".into(), NdArray::from_f32(&[2], &[1., 2.]));
        m.insert("t_ns".into(), NdArray::from_i64(&[1], &[3]));
        let mut cur = std::io::Cursor::new(Vec::new());
        write_npz_to(&mut cur, &m).unwrap();
        cur.set_position(0);
        assert_eq!(read_npz_from(cur).unwrap(), m);
    }
}
