//! A minimal, dtype-tagged n-dimensional array used on every wire / file boundary
//! (msgpack `__nd__` payloads, SONIC packed messages, `.npy`/`.npz` recordings).
//!
//! Data is stored as raw little-endian bytes so that round trips with numpy are
//! bit-exact regardless of dtype.

use std::collections::BTreeMap;

use anyhow::{bail, Result};

/// Element type, mirroring the numpy dtypes used by the Python implementation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DType {
    Bool,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    F16,
    F32,
    F64,
    /// numpy `<U{n}` fixed-width UTF-32 string with `n` code points per element.
    Unicode(usize),
}

impl DType {
    /// Bytes per element.
    pub fn itemsize(self) -> usize {
        match self {
            DType::Bool | DType::I8 | DType::U8 => 1,
            DType::I16 | DType::U16 | DType::F16 => 2,
            DType::I32 | DType::U32 | DType::F32 => 4,
            DType::I64 | DType::U64 | DType::F64 => 8,
            DType::Unicode(n) => 4 * n,
        }
    }

    /// numpy `dtype.kind`: `b`, `i`, `u`, `f`, `U`.
    pub fn kind(self) -> char {
        match self {
            DType::Bool => 'b',
            DType::I8 | DType::I16 | DType::I32 | DType::I64 => 'i',
            DType::U8 | DType::U16 | DType::U32 | DType::U64 => 'u',
            DType::F16 | DType::F32 | DType::F64 => 'f',
            DType::Unicode(_) => 'U',
        }
    }

    /// numpy `dtype.str` (e.g. `<f4`, `|b1`), as produced by `core/codec.py` `packb`.
    pub fn numpy_str(self) -> String {
        match self {
            DType::Bool => "|b1".into(),
            DType::I8 => "|i1".into(),
            DType::U8 => "|u1".into(),
            DType::I16 => "<i2".into(),
            DType::I32 => "<i4".into(),
            DType::I64 => "<i8".into(),
            DType::U16 => "<u2".into(),
            DType::U32 => "<u4".into(),
            DType::U64 => "<u8".into(),
            DType::F16 => "<f2".into(),
            DType::F32 => "<f4".into(),
            DType::F64 => "<f8".into(),
            DType::Unicode(n) => format!("<U{n}"),
        }
    }

    /// Parse a numpy dtype string (`<f4`, `|b1`, `f4`, `bool`, `<U7`, ...). Big-endian
    /// types are rejected.
    pub fn from_numpy_str(s: &str) -> Result<Self> {
        let body = match s.as_bytes().first() {
            Some(b'<') | Some(b'|') | Some(b'=') => &s[1..],
            Some(b'>') => bail!("big-endian dtype '{s}' not supported"),
            _ => s,
        };
        Ok(match body {
            "b1" | "?" | "bool" => DType::Bool,
            "i1" | "int8" => DType::I8,
            "i2" | "int16" => DType::I16,
            "i4" | "int32" => DType::I32,
            "i8" | "int64" => DType::I64,
            "u1" | "uint8" => DType::U8,
            "u2" | "uint16" => DType::U16,
            "u4" | "uint32" => DType::U32,
            "u8" | "uint64" => DType::U64,
            "f2" | "float16" => DType::F16,
            "f4" | "float32" => DType::F32,
            "f8" | "float64" => DType::F64,
            _ if body.starts_with('U') => DType::Unicode(body[1..].parse()?),
            _ => bail!("unsupported dtype '{s}'"),
        })
    }

    /// SONIC packed-message dtype names (`teleop/packed.py` `_DT`).
    pub fn sonic_name(self) -> Option<&'static str> {
        Some(match self {
            DType::F32 => "f32",
            DType::F64 => "f64",
            DType::I32 => "i32",
            DType::I64 => "i64",
            DType::U8 => "u8",
            DType::Bool => "bool",
            DType::I8 => "i8",
            DType::U32 => "u32",
            _ => return None,
        })
    }

    pub fn from_sonic_name(s: &str) -> Result<Self> {
        Ok(match s {
            "f32" => DType::F32,
            "f64" => DType::F64,
            "i32" => DType::I32,
            "i64" => DType::I64,
            "u8" => DType::U8,
            "bool" => DType::Bool,
            "i8" => DType::I8,
            "u32" => DType::U32,
            _ => bail!("unknown SONIC dtype '{s}'"),
        })
    }
}

/// Dense row-major array with little-endian raw storage.
#[derive(Clone, Debug, PartialEq)]
pub struct NdArray {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

/// Flat `name -> array` mapping (the `core/codec.py` "arrays" form).
pub type FlatArrays = BTreeMap<String, NdArray>;

macro_rules! from_slice {
    ($fn:ident, $t:ty, $dt:expr) => {
        #[doc = concat!("Array of `", stringify!($t), "` with the given shape.")]
        pub fn $fn(shape: &[usize], v: &[$t]) -> Self {
            assert_eq!(
                shape.iter().product::<usize>(),
                v.len(),
                "NdArray shape mismatch"
            );
            let mut data = Vec::with_capacity(v.len() * std::mem::size_of::<$t>());
            for x in v {
                data.extend_from_slice(&x.to_le_bytes());
            }
            Self {
                dtype: $dt,
                shape: shape.to_vec(),
                data,
            }
        }
    };
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            // subnormal
            let mut e = 127 - 15 + 1;
            let mut f = frac;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            (sign << 31) | ((e as u32) << 23) | ((f & 0x3ff) << 13)
        }
    } else if exp == 0x1f {
        (sign << 31) | (0xff << 23) | (frac << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

impl NdArray {
    /// Build from raw little-endian bytes; validates the size.
    pub fn from_raw(dtype: DType, shape: Vec<usize>, data: Vec<u8>) -> Result<Self> {
        let n = shape
            .iter()
            .try_fold(1usize, |n, d| n.checked_mul(*d))
            .ok_or_else(|| anyhow::anyhow!("array shape overflow"))?;
        if n.checked_mul(dtype.itemsize()) != Some(data.len()) {
            bail!(
                "array data size {} does not match shape {:?} x {}",
                data.len(),
                shape,
                dtype.numpy_str()
            );
        }
        Ok(Self { dtype, shape, data })
    }

    from_slice!(from_f32, f32, DType::F32);
    from_slice!(from_f64, f64, DType::F64);
    from_slice!(from_i8, i8, DType::I8);
    from_slice!(from_i16, i16, DType::I16);
    from_slice!(from_i32, i32, DType::I32);
    from_slice!(from_i64, i64, DType::I64);
    from_slice!(from_u8, u8, DType::U8);
    from_slice!(from_u32, u32, DType::U32);

    /// Boolean array.
    pub fn from_bool(shape: &[usize], v: &[bool]) -> Self {
        assert_eq!(
            shape.iter().product::<usize>(),
            v.len(),
            "NdArray shape mismatch"
        );
        Self {
            dtype: DType::Bool,
            shape: shape.to_vec(),
            data: v.iter().map(|&b| b as u8).collect(),
        }
    }

    /// `f64` values stored as `float32` (the recording / protocol precision).
    pub fn f32_from_f64(shape: &[usize], v: &[f64]) -> Self {
        let f: Vec<f32> = v.iter().map(|&x| x as f32).collect();
        Self::from_f32(shape, &f)
    }

    /// 1-D float32 vector.
    pub fn vec_f32(v: &[f64]) -> Self {
        Self::f32_from_f64(&[v.len()], v)
    }

    /// Fixed-width unicode array (`<U{n}`), `n` = longest string (min 1).
    pub fn from_strings(shape: &[usize], v: &[String]) -> Self {
        assert_eq!(
            shape.iter().product::<usize>(),
            v.len(),
            "NdArray shape mismatch"
        );
        let n = v
            .iter()
            .map(|s| s.chars().count())
            .max()
            .unwrap_or(0)
            .max(1);
        let mut data = Vec::with_capacity(v.len() * 4 * n);
        for s in v {
            let mut k = 0;
            for c in s.chars() {
                data.extend_from_slice(&(c as u32).to_le_bytes());
                k += 1;
            }
            data.resize(data.len() + 4 * (n - k), 0);
        }
        Self {
            dtype: DType::Unicode(n),
            shape: shape.to_vec(),
            data,
        }
    }

    /// Number of elements.
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// Same data, new shape (element count must match).
    pub fn reshape(mut self, shape: &[usize]) -> Result<Self> {
        if shape.iter().product::<usize>() != self.len() {
            bail!("cannot reshape {:?} into {:?}", self.shape, shape);
        }
        self.shape = shape.to_vec();
        Ok(self)
    }

    /// Element `i` (flat index) as f64. Unicode elements yield NaN.
    pub fn get_f64(&self, i: usize) -> f64 {
        let s = self.dtype.itemsize();
        let b = &self.data[i * s..(i + 1) * s];
        match self.dtype {
            DType::Bool => (b[0] != 0) as u8 as f64,
            DType::I8 => b[0] as i8 as f64,
            DType::U8 => b[0] as f64,
            DType::I16 => i16::from_le_bytes([b[0], b[1]]) as f64,
            DType::U16 => u16::from_le_bytes([b[0], b[1]]) as f64,
            DType::F16 => f16_to_f32(u16::from_le_bytes([b[0], b[1]])) as f64,
            DType::I32 => i32::from_le_bytes(b.try_into().unwrap()) as f64,
            DType::U32 => u32::from_le_bytes(b.try_into().unwrap()) as f64,
            DType::F32 => f32::from_le_bytes(b.try_into().unwrap()) as f64,
            DType::I64 => i64::from_le_bytes(b.try_into().unwrap()) as f64,
            DType::U64 => u64::from_le_bytes(b.try_into().unwrap()) as f64,
            DType::F64 => f64::from_le_bytes(b.try_into().unwrap()),
            DType::Unicode(_) => f64::NAN,
        }
    }

    /// Element `i` as i64 (exact for integer dtypes, truncating for floats).
    pub fn get_i64(&self, i: usize) -> i64 {
        let s = self.dtype.itemsize();
        let b = &self.data[i * s..(i + 1) * s];
        match self.dtype {
            DType::I64 => i64::from_le_bytes(b.try_into().unwrap()),
            DType::U64 => u64::from_le_bytes(b.try_into().unwrap()) as i64,
            _ => self.get_f64(i) as i64,
        }
    }

    /// All elements converted to f64.
    pub fn to_f64_vec(&self) -> Vec<f64> {
        (0..self.len()).map(|i| self.get_f64(i)).collect()
    }

    /// All elements as strings (unicode arrays only).
    pub fn to_strings(&self) -> Vec<String> {
        let DType::Unicode(n) = self.dtype else {
            return vec![];
        };
        self.data
            .chunks(4 * n.max(1))
            .map(|c| {
                c.chunks(4)
                    .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                    .take_while(|&u| u != 0)
                    .filter_map(char::from_u32)
                    .collect()
            })
            .collect()
    }

    /// First element as f64 (numpy `.reshape(-1)[0]`), `None` when empty.
    pub fn first_f64(&self) -> Option<f64> {
        (!self.is_empty()).then(|| self.get_f64(0))
    }

    pub fn first_i64(&self) -> Option<i64> {
        (!self.is_empty()).then(|| self.get_i64(0))
    }

    pub fn first_bool(&self) -> Option<bool> {
        self.first_f64().map(|x| x != 0.0)
    }

    /// Sub-array `a[i]` along the first axis.
    pub fn index0(&self, i: usize) -> Result<NdArray> {
        let Some((&n0, rest)) = self.shape.split_first() else {
            bail!("cannot index a 0-d array")
        };
        if i >= n0 {
            bail!("index {i} out of bounds for axis 0 with size {n0}");
        }
        let per: usize = rest.iter().product::<usize>() * self.dtype.itemsize();
        Ok(NdArray {
            dtype: self.dtype,
            shape: rest.to_vec(),
            data: self.data[i * per..(i + 1) * per].to_vec(),
        })
    }

    /// Convert to another dtype via f64 (numeric dtypes only).
    pub fn astype(&self, dtype: DType) -> NdArray {
        if dtype == self.dtype {
            return self.clone();
        }
        let v = self.to_f64_vec();
        let shape = &self.shape;
        match dtype {
            DType::F32 => Self::f32_from_f64(shape, &v),
            DType::F64 => Self::from_f64(shape, &v),
            DType::Bool => Self::from_bool(shape, &v.iter().map(|&x| x != 0.0).collect::<Vec<_>>()),
            DType::I8 => Self::from_i8(shape, &v.iter().map(|&x| x as i8).collect::<Vec<_>>()),
            DType::I16 => Self::from_i16(shape, &v.iter().map(|&x| x as i16).collect::<Vec<_>>()),
            DType::I32 => Self::from_i32(shape, &v.iter().map(|&x| x as i32).collect::<Vec<_>>()),
            DType::U8 => Self::from_u8(shape, &v.iter().map(|&x| x as u8).collect::<Vec<_>>()),
            DType::U32 => Self::from_u32(shape, &v.iter().map(|&x| x as u32).collect::<Vec<_>>()),
            _ => Self::from_i64(shape, &v.iter().map(|&x| x as i64).collect::<Vec<_>>()),
        }
    }

    /// numpy `zeros_like` for int/bool kinds, `full_like(nan)` for floats (same dtype),
    /// `"nan"` for strings -- the recorder's missing-value fill.
    pub fn missing_like(&self) -> NdArray {
        let n = self.len();
        match self.dtype.kind() {
            'b' | 'i' | 'u' => NdArray {
                dtype: self.dtype,
                shape: self.shape.clone(),
                data: vec![0; self.data.len()],
            },
            'f' => match self.dtype {
                DType::F64 => Self::from_f64(&self.shape, &vec![f64::NAN; n]),
                DType::F16 => NdArray {
                    dtype: DType::F16,
                    shape: self.shape.clone(),
                    data: [0x00u8, 0x7e].repeat(n),
                },
                _ => Self::from_f32(&self.shape, &vec![f32::NAN; n]),
            },
            _ => {
                // numpy keeps the width: full_like(<U1, nan) == "n"
                let DType::Unicode(w) = self.dtype else {
                    unreachable!()
                };
                Self::from_strings_width(&self.shape, &vec!["nan".to_string(); n], w)
            }
        }
    }

    fn from_strings_width(shape: &[usize], v: &[String], w: usize) -> Self {
        let mut data = Vec::with_capacity(v.len() * 4 * w);
        for s in v {
            let cs: Vec<char> = s.chars().take(w).collect();
            for c in &cs {
                data.extend_from_slice(&(*c as u32).to_le_bytes());
            }
            data.resize(data.len() + 4 * (w - cs.len()), 0);
        }
        Self {
            dtype: DType::Unicode(w),
            shape: shape.to_vec(),
            data,
        }
    }

    /// `np.stack(arrays)`: requires identical shapes. Mixed numeric dtypes are promoted
    /// (bool < ints < f32 < f64), mixed-width strings are widened.
    pub fn stack(arrays: &[NdArray]) -> Result<NdArray> {
        let Some(first) = arrays.first() else {
            bail!("need at least one array to stack")
        };
        if arrays.iter().any(|a| a.shape != first.shape) {
            bail!("all input arrays must have the same shape");
        }
        let mut shape = vec![arrays.len()];
        shape.extend_from_slice(&first.shape);
        if arrays.iter().all(|a| a.dtype == first.dtype) {
            let mut data = Vec::with_capacity(first.data.len() * arrays.len());
            for a in arrays {
                data.extend_from_slice(&a.data);
            }
            return Ok(NdArray {
                dtype: first.dtype,
                shape,
                data,
            });
        }
        if let Some(w) = arrays
            .iter()
            .map(|a| {
                if let DType::Unicode(w) = a.dtype {
                    Some(w)
                } else {
                    None
                }
            })
            .collect::<Option<Vec<_>>>()
            .and_then(|ws| ws.into_iter().max())
        {
            let strings: Vec<String> = arrays.iter().flat_map(|a| a.to_strings()).collect();
            return Ok(Self::from_strings_width(&shape, &strings, w));
        }
        if arrays.iter().any(|a| a.dtype.kind() == 'U') {
            bail!("cannot stack strings with numbers");
        }
        let rank = |d: DType| match d {
            DType::Bool => 0,
            DType::I8 | DType::U8 => 1,
            DType::I16 | DType::U16 => 2,
            DType::I32 | DType::U32 => 3,
            DType::I64 | DType::U64 => 4,
            DType::F16 => 5,
            DType::F32 => 6,
            _ => 7,
        };
        let top = arrays
            .iter()
            .map(|a| a.dtype)
            .max_by_key(|&d| rank(d))
            .unwrap();
        // numpy promotes int64 + float32 to float64
        let has_wide_int = arrays
            .iter()
            .any(|a| matches!(a.dtype, DType::I32 | DType::U32 | DType::I64 | DType::U64));
        let target = if top == DType::F32 && has_wide_int {
            DType::F64
        } else {
            top
        };
        let conv: Vec<NdArray> = arrays.iter().map(|a| a.astype(target)).collect();
        Self::stack(&conv)
    }

    /// `np.concatenate` along axis 0 (same trailing shape and dtype after promotion).
    pub fn concatenate(arrays: &[NdArray]) -> Result<NdArray> {
        let Some(first) = arrays.first() else {
            bail!("need at least one array")
        };
        if first.shape.is_empty()
            || arrays
                .iter()
                .any(|a| a.shape.len() != first.shape.len() || a.shape[1..] != first.shape[1..])
        {
            bail!("concatenate: incompatible shapes");
        }
        let dtype = first.dtype;
        let mut data = Vec::new();
        let mut n0 = 0;
        for a in arrays {
            let a = a.astype(dtype);
            n0 += a.shape[0];
            data.extend_from_slice(&a.data);
        }
        let mut shape = first.shape.clone();
        shape[0] = n0;
        Ok(NdArray { dtype, shape, data })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dtype_strings() {
        for d in [
            DType::Bool,
            DType::I8,
            DType::I16,
            DType::I64,
            DType::U8,
            DType::F32,
            DType::F64,
            DType::Unicode(5),
        ] {
            assert_eq!(DType::from_numpy_str(&d.numpy_str()).unwrap(), d);
        }
        assert!(DType::from_numpy_str(">f4").is_err());
    }

    #[test]
    fn stack_and_index() {
        let a = NdArray::from_f32(&[2], &[1.0, 2.0]);
        let b = NdArray::from_f32(&[2], &[3.0, 4.0]);
        let s = NdArray::stack(&[a.clone(), b]).unwrap();
        assert_eq!(s.shape, vec![2, 2]);
        assert_eq!(s.index0(1).unwrap().to_f64_vec(), vec![3.0, 4.0]);
        assert!(a.missing_like().get_f64(0).is_nan());
        let st = NdArray::from_strings(&[2], &["ab".into(), "c".into()]);
        assert_eq!(st.to_strings(), vec!["ab", "c"]);
        assert_eq!(f16_to_f32(0x3c00), 1.0);
    }
}
