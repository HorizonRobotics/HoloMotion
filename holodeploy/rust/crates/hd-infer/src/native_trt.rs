//! Fixed-shape native TRT 8.5.2 backend. ONNX metadata is read directly from the
//! SHA-verified source; no untrusted sidecar can change the controller's joint map.
use crate::trt_bridge::ffi;
use crate::{trt_cache_dir, InferOptions, TensorIn, TensorOut, TensorSpec};
use anyhow::{bail, Context, Result};
use prost::Message;
use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

#[derive(Clone, PartialEq, Message)]
struct Entry {
    #[prost(string, tag = "1")]
    key: String,
    #[prost(string, tag = "2")]
    value: String,
}
#[derive(Clone, PartialEq, Message)]
struct ValueInfo {
    #[prost(string, tag = "1")]
    name: String,
    #[prost(message, optional, tag = "2")]
    ty: Option<TypeInfo>,
}
#[derive(Clone, PartialEq, Message)]
struct TypeInfo {
    #[prost(message, optional, tag = "1")]
    tensor: Option<TensorType>,
}
#[derive(Clone, PartialEq, Message)]
struct TensorType {
    #[prost(int32, tag = "1")]
    elem: i32,
    #[prost(message, optional, tag = "2")]
    shape: Option<Shape>,
}
#[derive(Clone, PartialEq, Message)]
struct Shape {
    #[prost(message, repeated, tag = "1")]
    dims: Vec<Dim>,
}
#[derive(Clone, PartialEq, Message)]
struct Dim {
    #[prost(int64, tag = "1")]
    value: i64,
    #[prost(string, tag = "2")]
    param: String,
}
fn varint(r: &mut impl Read) -> Result<u64> {
    let mut n = 0;
    for shift in (0..70).step_by(7) {
        let mut b = [0];
        r.read_exact(&mut b)?;
        if shift == 63 && b[0] > 1 {
            bail!("protobuf varint overflow");
        }
        n |= u64::from(b[0] & 127) << shift;
        if b[0] & 128 == 0 {
            return Ok(n);
        }
    }
    bail!("protobuf varint overflow")
}
type Description = (Vec<TensorSpec>, Vec<TensorSpec>, BTreeMap<String, String>);
fn description(path: &Path) -> Result<Description> {
    fn section(
        r: &mut BufReader<File>,
        end: u64,
        graph: bool,
        result: &mut Description,
    ) -> Result<()> {
        while r.stream_position()? < end {
            let key = varint(r)?;
            let field = key >> 3;
            let wire = key & 7;
            match wire {
                0 => {
                    varint(r)?;
                }
                1 => {
                    r.seek(SeekFrom::Current(8))?;
                }
                5 => {
                    r.seek(SeekFrom::Current(4))?;
                }
                2 => {
                    let len = varint(r)?;
                    let start = r.stream_position()?;
                    let stop = start.checked_add(len).context("protobuf size overflow")?;
                    if stop > end {
                        bail!("protobuf field exceeds section");
                    }
                    if !graph && field == 7 {
                        section(r, stop, true, result)?;
                    } else if (!graph && field == 14) || (graph && (field == 11 || field == 12)) {
                        if len > 1024 * 1024 {
                            bail!("oversized ONNX metadata/type");
                        }
                        let mut bytes = vec![0; len as usize];
                        r.read_exact(&mut bytes)?;
                        if !graph {
                            let e = Entry::decode(bytes.as_slice())?;
                            if result.2.insert(e.key, e.value).is_some() {
                                bail!("duplicate model metadata");
                            }
                        } else {
                            let v = ValueInfo::decode(bytes.as_slice())?;
                            let t =
                                v.ty.and_then(|t| t.tensor)
                                    .context("ONNX tensor type missing")?;
                            let dtype = match t.elem {
                                1 => "float32",
                                6 => "int32",
                                7 => "int64",
                                _ => bail!("unsupported ONNX dtype {}", t.elem),
                            };
                            let shape = t
                                .shape
                                .context("ONNX shape missing")?
                                .dims
                                .into_iter()
                                .map(|d| if d.param.is_empty() { d.value } else { -1 })
                                .collect();
                            let spec = TensorSpec {
                                name: v.name,
                                shape,
                                dtype: dtype.into(),
                            };
                            if field == 11 {
                                result.0.push(spec);
                            } else {
                                result.1.push(spec);
                            }
                        }
                    } else {
                        r.seek(SeekFrom::Start(stop))?;
                    }
                }
                _ => bail!("unsupported protobuf wire {wire}"),
            }
            if r.stream_position()? > end {
                bail!("ONNX section overrun");
            }
        }
        Ok(())
    }
    let f = File::open(path)?;
    let end = f.metadata()?.len();
    let mut out = (Vec::new(), Vec::new(), BTreeMap::new());
    section(&mut BufReader::new(f), end, false, &mut out)?;
    Ok(out)
}
pub struct Native {
    engine: cxx::UniquePtr<ffi::Engine>,
    pub inputs: Vec<TensorSpec>,
    pub outputs: Vec<TensorSpec>,
    pub metadata: BTreeMap<String, String>,
    input_map: Vec<usize>,
    output_map: Vec<usize>,
}
fn bytes<T>(data: &[T]) -> &[u8] {
    // Only called for initialized f32/i32 slices.
    unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), std::mem::size_of_val(data)) }
}
fn bytes_mut<T>(data: &mut [T]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(data.as_mut_ptr().cast(), std::mem::size_of_val(data)) }
}
fn verify_cache(plan: &Path, manifest: &Path, identity: &serde_json::Value) -> Result<()> {
    let saved: serde_json::Value = serde_json::from_slice(&std::fs::read(manifest)?)?;
    if &saved["identity"] != identity {
        bail!("TRT cache identity mismatch");
    }
    if saved["engine_sha256"].as_str() != Some(&hd_core::sha256_file(plan)?) {
        bail!("TRT engine sha256 mismatch: {}", plan.display());
    }
    Ok(())
}

fn narrow_i64(data: &[i64]) -> Result<Vec<i32>> {
    data.iter()
        .map(|&x| i32::try_from(x))
        .collect::<std::result::Result<_, _>>()
        .context("TRT 8.5 int64 input exceeds int32 range")
}
impl Native {
    pub fn load(path: &Path, opts: &InferOptions) -> Result<Self> {
        let (inputs, outputs, metadata) = description(path).context("reading ONNX description")?;
        let fingerprint = ffi::fingerprint()?;
        let model_sha = hd_core::sha256_file(path)?;
        if let Some(expected) = opts.expected_sha256.as_deref().filter(|s| !s.is_empty()) {
            if expected != model_sha {
                bail!("native TRT model sha256 mismatch");
            }
        }
        let identity = serde_json::json!({"schema":"holodeploy.native-trt/1","bridge":1,
            "model_sha256":model_sha,"device":fingerprint,"fp16":opts.fp16,
            "tf32":false,"workspace_bytes":512_u64<<20});
        let cache = trt_cache_dir();
        std::fs::create_dir_all(&cache)?;
        // Hash identity without adding another hashing dependency.
        use std::hash::{Hash, Hasher};
        // Full model sha + device/options file hash checked in manifest; filename hash is only an index.
        let mut h = std::collections::hash_map::DefaultHasher::new();
        identity.to_string().hash(&mut h);
        let stem = format!("native-{}-{:016x}", model_sha, h.finish());
        let plan = cache.join(format!("{stem}.engine"));
        let manifest = cache.join(format!("{stem}.json"));
        let lock = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(cache.join(format!("{stem}.lock")))?;
        fs2::FileExt::lock_exclusive(&lock)?;
        let valid = plan.is_file() && manifest.is_file();
        let engine = if valid {
            verify_cache(&plan, &manifest, &identity)?;
            eprintln!(
                "[native-trt] verified cache {} {}",
                plan.display(),
                fingerprint
            );
            ffi::open_engine(
                path.to_str().context("model path is not UTF-8")?,
                plan.to_str().unwrap(),
                false,
                opts.fp16,
            )?
        } else {
            let tmp = plan.with_extension(format!("engine.tmp.{}", std::process::id()));
            let started = std::time::Instant::now();
            let built = ffi::open_engine(
                path.to_str().context("model path is not UTF-8")?,
                tmp.to_str().unwrap(),
                true,
                opts.fp16,
            );
            let engine = match built {
                Ok(e) => e,
                Err(e) => {
                    let _ = std::fs::remove_file(&tmp);
                    return Err(e.into());
                }
            };
            let sha = hd_core::sha256_file(&tmp)?;
            std::fs::rename(&tmp, &plan)?;
            let m = serde_json::json!({"identity":identity,"engine_sha256":sha,"build_seconds":started.elapsed().as_secs_f64()});
            let tmp_manifest = manifest.with_extension(format!("json.tmp.{}", std::process::id()));
            std::fs::write(&tmp_manifest, serde_json::to_vec_pretty(&m)?)?;
            std::fs::rename(tmp_manifest, &manifest)?;
            eprintln!("[native-trt] saved {} {}", plan.display(), fingerprint);
            engine
        };
        let bindings = engine.bindings()?;
        let map = |specs: &[TensorSpec], input: bool| -> Result<Vec<usize>> {
            specs
                .iter()
                .map(|s| {
                    let i = bindings
                        .iter()
                        .position(|b| b.name == s.name && b.input == input)
                        .with_context(|| format!("missing TRT binding {}", s.name))?;
                    let b = &bindings[i];
                    if b.shape != s.shape
                        || (b.dtype != s.dtype && !(b.dtype == "int32" && s.dtype == "int64"))
                    {
                        bail!(
                            "TRT binding {} disagrees with verified ONNX shape/dtype",
                            s.name
                        );
                    }
                    Ok(i)
                })
                .collect()
        };
        let input_map = map(&inputs, true)?;
        let output_map = map(&outputs, false)?;
        if bindings.len() != inputs.len() + outputs.len() {
            bail!("unexpected TRT bindings");
        }
        Ok(Self {
            engine,
            inputs,
            outputs,
            metadata,
            input_map,
            output_map,
        })
    }
    pub fn feed(&mut self, inputs: &[TensorIn<'_>]) -> Result<()> {
        if inputs.len() != self.inputs.len() {
            bail!("native-trt input count mismatch");
        }
        for (i, t) in inputs.iter().enumerate() {
            let s = &self.inputs[i];
            if t.shape().iter().map(|&n| n as i64).collect::<Vec<_>>() != s.shape
                || t.len() != s.shape.iter().product::<i64>() as usize
            {
                bail!("input {} shape/length mismatch", s.name);
            }
            let index = self.input_map[i];
            match t {
                TensorIn::F32 { data, .. } if s.dtype == "float32" => {
                    self.engine.pin_mut().upload(index, bytes(data))?
                }
                TensorIn::I32 { data, .. } if s.dtype == "int32" => {
                    self.engine.pin_mut().upload(index, bytes(data))?
                }
                TensorIn::I64 { data, .. } if s.dtype == "int64" => {
                    let converted = narrow_i64(data)?;
                    self.engine.pin_mut().upload(index, bytes(&converted))?;
                }
                _ => bail!("input {} dtype mismatch", s.name),
            }
        }
        self.engine.pin_mut().execute()?;
        Ok(())
    }
    pub fn output_f32(&mut self, i: usize, out: &mut [f32]) -> Result<()> {
        let s = self.outputs.get(i).context("output index out of range")?;
        if s.dtype != "float32" || out.len() != s.shape.iter().product::<i64>() as usize {
            bail!("output {} dtype/length mismatch", s.name);
        }
        self.engine
            .pin_mut()
            .download(self.output_map[i], bytes_mut(out))?;
        Ok(())
    }
    pub fn run_into(
        &mut self,
        inputs: &[TensorIn<'_>],
        outputs: &mut [(usize, &mut [f32])],
    ) -> Result<()> {
        self.feed(inputs)?;
        for (i, dst) in outputs {
            self.output_f32(*i, dst)?;
        }
        Ok(())
    }
    pub fn run(&mut self, inputs: &[(&str, TensorIn<'_>)]) -> Result<Vec<TensorOut>> {
        if inputs.len() != self.inputs.len() {
            bail!("native-trt input count mismatch");
        }
        let ordered: Vec<_> = self
            .inputs
            .iter()
            .map(|s| {
                let found: Vec<_> = inputs.iter().filter(|(n, _)| *n == s.name).collect();
                if found.len() != 1 {
                    bail!("missing or duplicate input {}", s.name);
                }
                Ok(found[0].1)
            })
            .collect::<Result<_>>()?;
        self.feed(&ordered)?;
        let mut result = Vec::new();
        for i in 0..self.outputs.len() {
            let s = &self.outputs[i];
            let shape = s.shape.iter().map(|&n| n as usize).collect();
            let n = s.shape.iter().product::<i64>() as usize;
            if s.dtype == "float32" {
                let mut data = vec![0f32; n];
                self.output_f32(i, &mut data)?;
                result.push(TensorOut::F32 { shape, data });
            } else {
                let mut data = vec![0i32; n];
                self.engine
                    .pin_mut()
                    .download(self.output_map[i], bytes_mut(&mut data))?;
                result.push(if s.dtype == "int64" {
                    TensorOut::I64 {
                        shape,
                        data: data.into_iter().map(i64::from).collect(),
                    }
                } else {
                    TensorOut::I32 { shape, data }
                });
            }
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cache_rejects_tampered_engine_and_device() {
        let dir = tempfile::tempdir().unwrap();
        let plan = dir.path().join("engine");
        let manifest = dir.path().join("manifest.json");
        std::fs::write(&plan, b"engine bytes").unwrap();
        let identity = serde_json::json!({"model_sha256": "pinned", "device": "Orin/TRT8502"});
        let saved = serde_json::json!({"identity": identity, "engine_sha256": hd_core::sha256_file(&plan).unwrap()});
        std::fs::write(&manifest, saved.to_string()).unwrap();
        verify_cache(&plan, &manifest, &identity).unwrap();
        std::fs::write(&plan, b"corrupted bytes").unwrap();
        assert!(verify_cache(&plan, &manifest, &identity)
            .unwrap_err()
            .to_string()
            .contains("sha256 mismatch"));
        std::fs::write(&plan, b"engine bytes").unwrap();
        assert!(verify_cache(
            &plan,
            &manifest,
            &serde_json::json!({"device":"another GPU"})
        )
        .is_err());
    }

    #[test]
    fn integer_conversion_is_checked() {
        assert_eq!(
            narrow_i64(&[0, 8127, i64::from(i32::MAX)]).unwrap(),
            [0, 8127, i32::MAX]
        );
        assert!(narrow_i64(&[i64::from(i32::MAX) + 1]).is_err());
        assert!(narrow_i64(&[i64::from(i32::MIN) - 1]).is_err());
    }
    #[test]
    fn rejects_oversized_varint() {
        assert!(varint(&mut &[255u8; 10][..]).is_err());
    }
    #[test]
    fn reads_metadata_without_loading_weights() {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        use std::io::Write;
        let entry = Entry {
            key: "joint_names".into(),
            value: "a,b".into(),
        }
        .encode_to_vec();
        f.write_all(&[0x72, entry.len() as u8]).unwrap();
        f.write_all(&entry).unwrap();
        let (_, _, meta) = description(f.path()).unwrap();
        assert_eq!(meta["joint_names"], "a,b");
    }
}
