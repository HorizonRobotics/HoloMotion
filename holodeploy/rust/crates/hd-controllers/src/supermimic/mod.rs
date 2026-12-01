use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{anyhow, ensure, Result};
use hd_core::config::{resolve_path, ValueExt};
use hd_core::math::{quat_normalize, yaw_from_quat};
use hd_core::{
    Array2, CommandFrame, Controller, ControllerInfo, JointCommand, RobotSpec, RobotState,
    Telemetry,
};
use hd_infer::{InferOptions, OnnxModel, Providers, TensorIn};
use serde_yaml::Value;
use crate::rope_rollover::RopeRollover;

pub const REFERENCE_KEY: &str = "supermimic_reference_v1";
pub const REFERENCE_DIM: usize = 1334;
pub const SCHEMA: &str = "holodeploy.supermimic/1";

mod stand;
mod walk;

fn require_fresh_reference(frame: &CommandFrame) -> Result<()> {
    ensure!(
        frame
            .extras
            .get("reference_stale")
            .is_none_or(|values| values.as_slice() == [0.0]),
        "stale/invalid SuperMimic reference; tracking must be reactivated"
    );
    Ok(())
}

fn align_reference_heading(
    reference: &mut [f32],
    yaw_alignment: &mut Option<f64>,
    robot_quat: [f64; 4],
) -> Result<()> {
    let template = &mut reference[730..];
    let heading_sin = template[39] as f64;
    let heading_cos = template[40] as f64;
    ensure!(
        (heading_sin * heading_sin + heading_cos * heading_cos - 1.).abs() < 0.01,
        "invalid SuperMimic reference heading"
    );
    let reference_yaw = heading_sin.atan2(heading_cos);
    let offset = *yaw_alignment
        .get_or_insert_with(|| yaw_from_quat(quat_normalize(robot_quat)) - reference_yaw);
    let aligned_yaw = reference_yaw + offset;
    template[39] = aligned_yaw.sin() as f32;
    template[40] = aligned_yaw.cos() as f32;
    let (offset_sin, offset_cos) = offset.sin_cos();
    for rotation in template[544..].chunks_exact_mut(6) {
        for column in 0..2 {
            let first = rotation[column] as f64;
            let second = rotation[2 + column] as f64;
            rotation[column] = (offset_cos * first - offset_sin * second) as f32;
            rotation[2 + column] = (offset_sin * first + offset_cos * second) as f32;
        }
    }
    Ok(())
}

/// Apply one world-frame yaw offset to all HEFT reference orientations.
fn align_heft_heading(
    reference: &mut [f32],
    yaw_alignment: &mut Option<f64>,
    robot_quat: [f64; 4],
) {
    let (rotation, future) = reference.split_at_mut(9);
    let reference_yaw = (rotation[3] as f64).atan2(rotation[0] as f64);
    let offset = *yaw_alignment
        .get_or_insert_with(|| yaw_from_quat(quat_normalize(robot_quat)) - reference_yaw);
    let (sin, cos) = offset.sin_cos();
    for rotation in std::iter::once(rotation)
        .chain(future.chunks_exact_mut(42).map(|row| &mut row[3..12]))
    {
        for column in 0..3 {
            let x = rotation[column] as f64;
            let y = rotation[3 + column] as f64;
            rotation[column] = (cos * x - sin * y) as f32;
            rotation[3 + column] = (sin * x + cos * y) as f32;
        }
    }
}

pub struct SuperMimicController {
    cfg: Value,
    manifest: Value,
    info: ControllerInfo,
    model_path: PathBuf,
    order: Vec<usize>,
    scale: Vec<f64>,
    memory_shape: Vec<usize>,
    heft: bool,
    reference_key: &'static str,
    goal_stride: usize,
    memory: Vec<f32>,
    present: Vec<f32>,
    previous: Vec<f32>,
    action: Vec<f32>,
    observation: Vec<f32>,
    reference: Vec<f32>,
    inference_reference: Vec<f32>,
    yaw_alignment: Option<f64>,
    reference_pose: Vec<f32>,
    reference_stamp: Option<i64>,
    step_index: i64,
    rollover: Option<RopeRollover>,
    inference_s: f64,
    step_s: f64,
    model: Option<OnnxModel>,
    stand: Option<stand::StandRamp>,
    pending_stand: Option<stand::StandRamp>,
    last_reference: Option<(Vec<f32>, Vec<f32>)>,
    stand_blend_s: f64,
    stand_height: f64,
    stand_walk: Option<Arc<crate::gait::StandWalk>>,
}

fn numbers(value: &Value, key: &str, count: usize) -> Result<Vec<f64>> {
    let values = value
        .at(key)
        .and_then(Value::as_sequence)
        .ok_or_else(|| anyhow!("missing {key}"))?;
    let result = values
        .iter()
        .map(|entry| entry.as_f64().ok_or_else(|| anyhow!("invalid {key}")))
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        result.len() == count && result.iter().all(|number| number.is_finite()),
        "invalid {key} shape or value"
    );
    Ok(result)
}

impl SuperMimicController {
    pub fn new(robot: &RobotSpec, cfg: &Value) -> Result<Self> {
        let kind = cfg.str_or("kind", "");
        ensure!(
            matches!(
                kind,
                "supermimic_mlp" | "supermimic_transformer" | "supermimic_heft" | "holomotion_1_5"
            ),
            "unknown SuperMimic kind"
        );
        crate::common_init(robot, cfg, kind)?;
        ensure!(
            matches!(cfg.at("providers"), None | Some(Value::String(_))),
            "SuperMimic providers must be cpu | cuda | tensorrt"
        );
        ensure!(
            !cfg.bool_or("allow_cpu_fallback", false),
            "SuperMimic does not allow provider fallback"
        );
        ensure!(
            robot.num_joints() == 29 && cfg.f64_or("control_hz", 50.) == 50.,
            "SuperMimic requires G1 29 joints and 50 Hz"
        );
        let stand_blend_s = cfg.f64_or("stand_blend_s", 1.);
        let stand_height = cfg.f64_or("stand_height", 0.793);
        ensure!(
            stand_blend_s.is_finite() && stand_blend_s > 0.,
            "stand_blend_s must be finite and positive"
        );
        ensure!(
            stand_height.is_finite() && stand_height > 0.,
            "stand_height must be finite and positive"
        );
        let manifest_path = resolve_path(cfg.str_or("manifest", ""));
        let manifest: Value = serde_yaml::from_str(&std::fs::read_to_string(&manifest_path)?)?;
        let holomotion_1_5 = kind == "holomotion_1_5";
        let heft = holomotion_1_5 || kind == "supermimic_heft";
        let artifact_kind = if heft { "supermimic_heft" } else { kind };
        let reference_dim = if heft {
            hd_core::heft_reference::DIM
        } else {
            REFERENCE_DIM
        };
        let schema = if heft {
            "holodeploy.supermimic_heft/1"
        } else {
            SCHEMA
        };
        ensure!(
            manifest.str_or("schema", "") == schema
                && manifest.str_or("kind", "") == artifact_kind,
            "SuperMimic manifest schema/kind mismatch"
        );
        ensure!(
            manifest.i64_or("reference_dim", 0) == reference_dim as i64
                && manifest.f64_or("control_hz", 0.) == 50.,
            "SuperMimic reference/rate mismatch"
        );
        ensure!(
            !holomotion_1_5
                || (manifest.i64_or("goal_stride", 0) == 5
                    && manifest.i64_or("history_length", 0) == 8
                    && manifest.i64_or("fine_experts", 0) == 1024
                    && manifest.i64_or("top_k", 0) == 2),
            "HoloMotion-1.5 requires a released H8 Top-2 policy"
        );
        let (goal_stride, reference_key) = if heft {
            ensure!(
                manifest.i64_or("goal_frames", 0) == 4,
                "HEFT reference frame count mismatch"
            );
            hd_core::heft_reference::LAYOUTS
                .into_iter()
                .find(|(stride, key)| {
                    manifest.i64_or("goal_stride", 0) == *stride as i64
                        && manifest.str_or("reference_key", "") == *key
                })
                .ok_or_else(|| anyhow!("HEFT reference layout mismatch"))?
        } else {
            (0, REFERENCE_KEY)
        };
        ensure!(
            matches!(manifest.at("action_clip"), Some(Value::Null))
                && manifest.i64_or("max_steps", 0) == 65536,
            "unsupported action/position limits"
        );
        ensure!(numbers(&manifest, "joint_calibration_offsets", 29)?.iter().all(|offset| *offset == 0.),
            "This adapter implements zero-calibration evaluation; calibrate separately before robot use");
        ensure!(
            cfg.at("joint_calibration_offsets").is_none(),
            "Runtime calibration overrides are not supported by this evaluated artifact"
        );
        let names = manifest
            .at("joint_names")
            .and_then(Value::as_sequence)
            .ok_or_else(|| anyhow!("missing joint_names"))?;
        let order = names
            .iter()
            .map(|name| {
                robot
                    .joint_names
                    .iter()
                    .position(|candidate| Some(candidate.as_str()) == name.as_str())
                    .ok_or_else(|| anyhow!("model joint missing from robot"))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut unique = order.clone();
        unique.sort_unstable();
        unique.dedup();
        ensure!(
            unique.len() == 29 && order.len() == 29,
            "model joint order must be a 29-joint permutation"
        );
        let reorder = |values: Vec<f64>| {
            let mut output = vec![0.; 29];
            for (model_index, robot_index) in order.iter().enumerate() {
                output[*robot_index] = values[model_index];
            }
            output
        };
        let model_path = resolve_path(cfg.str_or("model", ""));
        let sha = manifest.str_or("model_sha256", "").to_string();
        ensure!(
            sha.len() == 64 && sha.bytes().all(|character| character.is_ascii_hexdigit()),
            "model SHA-256 must be pinned in the manifest"
        );
        if let Some(pin) = cfg.at("sha256").and_then(Value::as_str) {
            ensure!(pin == sha, "config/manifest SHA-256 mismatch");
        }
        let memory_shape = if heft {
            let history = manifest.i64_or("history_length", 0);
            ensure!(
                (1..=64).contains(&history),
                "unsupported HEFT history length"
            );
            vec![1, 2, 1, history as usize, 4, 64]
        } else if kind == "supermimic_mlp" {
            vec![1, 32, 93]
        } else {
            vec![1, 2, 1, 32, 4, 64]
        };
        ensure!(
            numbers(&manifest, "memory_shape", memory_shape.len())?
                == memory_shape
                    .iter()
                    .map(|dim| *dim as f64)
                    .collect::<Vec<_>>(),
            "memory shape mismatch"
        );
        let observation_dim = if heft {
            383
        } else if kind == "supermimic_mlp" {
            93
        } else {
            604
        };
        ensure!(
            manifest.i64_or("observation_dim", 0) == observation_dim,
            "observation dimension mismatch"
        );
        let kp = reorder(numbers(&manifest, "kp", 29)?);
        let kd = reorder(numbers(&manifest, "kd", 29)?);
        let scale = numbers(&manifest, "action_scale", 29)?;
        ensure!(
            kp.iter().chain(&kd).chain(&scale).all(|gain| *gain > 0.),
            "gains/scales must be positive"
        );
        let info = ControllerInfo {
            name: cfg.str_or("name", kind).into(),
            kind: kind.into(),
            control_hz: 50.,
            default_q: reorder(numbers(&manifest, "default_q", 29)?),
            kp,
            kd,
            model_files: BTreeMap::from([("policy".into(), model_path.display().to_string())]),
            model_sha256: BTreeMap::from([("policy".into(), sha)]),
            compatible_robots: crate::compatible_robots(cfg),
            capabilities: crate::builtin_capabilities(robot, cfg)?,
        };
        let memory_len = memory_shape.iter().product();
        // All Transformer variants use the same bounded-coordinate stream.
        // The graph's 65536-row table is capacity, not a session lifetime.
        let rollover = if kind == "supermimic_mlp" {
            None
        } else {
            Some(RopeRollover::new(
                memory_shape.as_slice().try_into().expect("validated six-dimensional KV"),
                8128,
                10000.0,
            )?)
        };
        let stand_walk =
            crate::gait::from_config(cfg.at("stand_walk"), &robot.joint_names)?.map(Arc::new);
        Ok(Self {
            cfg: cfg.clone(),
            manifest,
            info,
            model_path,
            order,
            scale,
            memory_shape,
            heft,
            reference_key,
            goal_stride,
            memory: vec![0.; memory_len],
            present: vec![0.; memory_len],
            previous: vec![0.; 29],
            action: vec![0.; 29],
            observation: vec![0.; observation_dim as usize],
            reference: vec![0.; reference_dim],
            inference_reference: vec![0.; reference_dim],
            yaw_alignment: None,
            reference_pose: vec![0.; 36],
            reference_stamp: None,
            step_index: 0,
            rollover,
            inference_s: 0.0,
            step_s: 0.0,
            model: None,
            stand: None,
            pending_stand: None,
            last_reference: None,
            stand_blend_s,
            stand_height,
            stand_walk,
        })
    }

    fn accept_reference(&mut self, frame: &CommandFrame) -> Result<()> {
        require_fresh_reference(frame)?;
        let values = frame
            .extras
            .get(self.reference_key)
            .ok_or_else(|| anyhow!(
                "missing {}; use supermimic_clip or supermimic_live",
                self.reference_key
            ))?;
        ensure!(
            values.len() == self.reference.len()
                && values
                    .iter()
                    .all(|value| value.is_finite() && (*value as f32).is_finite()),
            "invalid SuperMimic reference features"
        );
        let joints = frame
            .joint_reference
            .as_ref()
            .ok_or_else(|| anyhow!("missing reference joints"))?;
        let root = frame
            .root_reference
            .as_ref()
            .ok_or_else(|| anyhow!("missing reference root"))?;
        ensure!(
            joints.rows == 1
                && joints.cols == 29
                && joints.data.len() == 29
                && root.rows == 1
                && root.cols == 7
                && root.data.len() == 7
                && (frame.reference_dt - 0.02).abs() < 1e-9,
            "SuperMimic current reference shape/rate mismatch"
        );
        ensure!(
            joints
                .data
                .iter()
                .chain(&root.data)
                .all(|value| value.is_finite()),
            "nonfinite reference pose"
        );
        if self.heft {
            ensure!(
                hd_core::heft_reference::valid(values, &root.data),
                "invalid or inconsistent HEFT reference"
            );
        }
        for (target, value) in self.reference.iter_mut().zip(values) {
            *target = *value as f32;
        }
        for (target, value) in self
            .reference_pose
            .iter_mut()
            .zip(root.data.iter().chain(&joints.data))
        {
            *target = *value as f32;
        }
        self.reference_stamp = Some(frame.stamp_ns);
        Ok(())
    }
}

impl Controller for SuperMimicController {
    fn info(&self) -> ControllerInfo {
        self.info.clone()
    }
    fn load(&mut self) -> Result<()> {
        let options = InferOptions {
            providers: Providers::parse(self.cfg.str_or("providers", "cpu"))?,
            intra_threads: self.cfg.i64_or("intra_op_threads", 2).max(1) as usize,
            expected_sha256: self.info.model_sha256.get("policy").cloned(),
            allow_cpu_fallback: false,
            ..Default::default()
        };
        let model = OnnxModel::load(&self.model_path, &options)?;
        let embedded: Value = serde_yaml::from_str(
            model
                .metadata()
                .get("supermimic_manifest")
                .ok_or_else(|| anyhow!("ONNX lacks SuperMimic manifest"))?,
        )?;
        let mut expected = self.manifest.clone();
        expected
            .as_mapping_mut()
            .ok_or_else(|| anyhow!("invalid manifest"))?
            .remove(Value::String("model_sha256".into()));
        ensure!(embedded == expected, "ONNX/config manifests differ");
        let input_shapes = [
            vec![1, 65],
            vec![1, self.reference.len()],
            vec![1, 29],
            self.memory_shape.clone(),
            vec![1],
        ];
        ensure!(
            model.inputs().len() == 5 && model.outputs().len() == 3,
            "unexpected SuperMimic I/O count"
        );
        for (index, input) in model.inputs().iter().enumerate() {
            ensure!(
                input.name == ["proprio", "reference", "previous_action", "memory", "step"][index]
                    && input.shape
                        == input_shapes[index]
                            .iter()
                            .map(|dim| *dim as i64)
                            .collect::<Vec<_>>()
                    && input.dtype == if index == 4 { "int64" } else { "float32" },
                "invalid SuperMimic input {}",
                input.name
            );
        }
        let output_shapes = [
            vec![1, 29],
            self.memory_shape.clone(),
            vec![1, self.observation.len()],
        ];
        for (index, output) in model.outputs().iter().enumerate() {
            ensure!(
                output.name == ["actions", "present_memory", "observation"][index]
                    && output.dtype == "float32"
                    && output.shape
                        == output_shapes[index]
                            .iter()
                            .map(|dim| *dim as i64)
                            .collect::<Vec<_>>(),
                "invalid SuperMimic output {}",
                output.name
            );
        }
        self.model = Some(model);
        Ok(())
    }
    fn observe_command(&mut self, frame: &CommandFrame) {
        if let Some(ramp) = &mut self.stand {
            ramp.observe_velocity(frame.velocity);
        }
        if self.stand.is_none() && self.accept_reference(frame).is_err() {
            self.reference_stamp = None;
        }
    }
    fn activation_ready(&mut self, state: &RobotState) -> std::result::Result<(), String> {
        if self.model.is_none() {
            return Err("SuperMimic model not loaded".into());
        }
        if let Some(ramp) = &self.stand {
            if !ramp.tracking_ready() {
                return Err(
                    "center the sticks and wait for stand/walk to settle before tracking".into(),
                );
            }
            return Ok(());
        }
        match self.reference_stamp {
            Some(stamp) if (state.stamp_ns - stamp).abs() <= 100_000_000 => Ok(()),
            _ => Err("missing/invalid/stale SuperMimic reference".into()),
        }
    }
    fn reset(&mut self, _state: &RobotState) -> Result<()> {
        self.memory.fill(0.);
        self.present.fill(0.);
        self.previous.fill(0.);
        self.step_index = 0;
        self.stand = None;
        self.yaw_alignment = None;
        self.last_reference = None;
        Ok(())
    }
    fn stand_ready(&mut self, state: &RobotState) -> std::result::Result<(), String> {
        if self.model.is_none() {
            return Err("SuperMimic model not loaded".into());
        }
        if self.stand.is_some() {
            return Ok(());
        }
        let default = self
            .order
            .iter()
            .map(|index| self.info.default_q[*index])
            .collect::<Vec<_>>();
        let (features, pose) = if let Some(last) = &self.last_reference {
            last.clone()
        } else {
            let frame = if self.heft {
                static_heft_frame(&default, state.stamp_ns)
            } else {
                static_frame(&default, state.stamp_ns)
            };
            let key = if self.heft {
                hd_core::heft_reference::KEY
            } else {
                REFERENCE_KEY
            };
            let features = frame.extras[key]
                .iter()
                .map(|value| *value as f32)
                .collect();
            let mut pose = vec![0., 0., self.stand_height as f32, 1., 0., 0., 0.];
            pose.extend(default.iter().map(|value| *value as f32));
            if self.heft {
                pose[3..7].copy_from_slice(&hd_core::math::heading_quat(state.base_quat).map(|value| value as f32));
                let current: [f64; 36] = std::array::from_fn(|i| pose[i] as f64);
                (
                    hd_core::heft_reference::pack(&current, &[current; 4])
                        .into_iter()
                        .map(|v| v as f32)
                        .collect(),
                    pose,
                )
            } else {
                (features, pose)
            }
        };
        let mut ramp = if self.heft {
            stand::StandRamp::new_heft(
                &pose, &features, &default, self.stand_height, self.stand_blend_s,
                self.goal_stride,
            )
        } else {
            stand::StandRamp::new(
                &pose, &features, &default, self.stand_height, self.stand_blend_s,
            )
        }
        .map_err(|error| error.to_string())?;
        if let Some(gait) = &self.stand_walk {
            let reference_yaw = yaw_from_quat(std::array::from_fn(|index| pose[3 + index] as f64));
            let offset = self
                .yaw_alignment
                .unwrap_or_else(|| yaw_from_quat(state.base_quat) - reference_yaw);
            ramp.enable_walk(gait.clone(), &self.order, offset);
        }
        self.pending_stand = Some(ramp);
        Ok(())
    }
    fn set_stand(&mut self, on: bool) {
        if on && self.stand.is_none() {
            self.stand = self.pending_stand.take();
        } else if !on {
            if self.stand.take().is_some() {
                self.yaw_alignment = None;
            }
            self.pending_stand = None;
        }
    }
    fn step(&mut self, state: &RobotState, frame: &CommandFrame) -> Result<JointCommand> {
        let started = Instant::now();
        if let Some(ramp) = &mut self.stand {
            ramp.fill(
                &mut self.reference,
                &mut self.reference_pose,
                frame.velocity,
                yaw_from_quat(state.base_quat),
            );
            self.reference_stamp = Some(state.stamp_ns);
        } else {
            self.accept_reference(frame)?;
            self.activation_ready(state)
                .map_err(|error| anyhow!(error))?;
        }
        ensure!(self.model.is_some(), "SuperMimic model not loaded");
        ensure!(
            state.q.len() == 29 && state.dq.len() == 29,
            "invalid robot joint count"
        );
        if let Some(rollover) = self.rollover.as_mut() {
            rollover.before_cache_step(&mut self.memory, &mut self.step_index)?;
        } else {
            ensure!(
                self.step_index < 65536,
                "SuperMimic position table exhausted; start a new episode"
            );
        }
        let mut proprio = [0f32; 65];
        for (model_index, robot_index) in self.order.iter().enumerate() {
            proprio[model_index] = state.q[*robot_index] as f32;
            proprio[29 + model_index] = state.dq[*robot_index] as f32;
        }
        for (target, value) in proprio[58..61].iter_mut().zip(state.base_gyro) {
            *target = value as f32;
        }
        for (target, value) in proprio[61..65].iter_mut().zip(state.base_quat) {
            *target = value as f32;
        }
        ensure!(
            proprio.iter().all(|value| value.is_finite())
                && (proprio[61..65]
                    .iter()
                    .map(|value| value * value)
                    .sum::<f32>()
                    - 1.)
                    .abs()
                    < 0.01,
            "invalid proprioception/quaternion"
        );
        self.inference_reference.copy_from_slice(&self.reference);
        if self.info.kind == "supermimic_transformer" {
            align_reference_heading(
                &mut self.inference_reference,
                &mut self.yaw_alignment,
                state.base_quat,
            )?;
        } else if self.info.kind == "holomotion_1_5" && self.stand.is_none() {
            align_heft_heading(
                &mut self.inference_reference,
                &mut self.yaw_alignment,
                state.base_quat,
            );
        }
        let index = [self.step_index];
        let infer_started = Instant::now();
        self.model
            .as_mut()
            .ok_or_else(|| anyhow!("model not loaded"))?
            .run_into(
                [
                    TensorIn::f32(&[1, 65], &proprio),
                    TensorIn::f32(&[1, self.reference.len()], &self.inference_reference),
                    TensorIn::f32(&[1, 29], &self.previous),
                    TensorIn::f32(&self.memory_shape, &self.memory),
                    TensorIn::i64(&[1], &index),
                ],
                &mut [
                    (0, &mut self.action),
                    (1, &mut self.present),
                    (2, &mut self.observation),
                ],
            )?;
        self.inference_s = infer_started.elapsed().as_secs_f64();
        ensure!(
            self.action
                .iter()
                .chain(&self.present)
                .chain(&self.observation)
                .all(|value| value.is_finite()),
            "nonfinite SuperMimic output"
        );
        std::mem::swap(&mut self.memory, &mut self.present);
        let mut targets = self.info.default_q.clone();
        for (model_index, robot_index) in self.order.iter().enumerate() {
            self.previous[model_index] = self.action[model_index];
            targets[*robot_index] += self.previous[model_index] as f64 * self.scale[model_index];
        }
        self.step_index += 1;
        self.last_reference = Some((self.reference.clone(), self.reference_pose.clone()));
        let mut command = JointCommand::new(targets, self.info.kp.clone(), self.info.kd.clone());
        command.stamp_ns = state.stamp_ns;
        self.step_s = started.elapsed().as_secs_f64();
        Ok(command)
    }
    fn telemetry(&self) -> BTreeMap<String, Telemetry> {
        let mut telemetry = BTreeMap::from([
            (
                "obs".into(),
                Telemetry::Vec(self.observation.iter().map(|value| *value as f64).collect()),
            ),
            (
                "action".into(),
                Telemetry::Vec(self.action.iter().map(|value| *value as f64).collect()),
            ),
            (
                "previous_action".into(),
                Telemetry::Vec(self.previous.iter().map(|value| *value as f64).collect()),
            ),
            ("step_idx".into(), Telemetry::I64(self.step_index)),
            ("inference_s".into(), Telemetry::F64(self.inference_s)),
            ("step_total_s".into(), Telemetry::F64(self.step_s)),
            ("gpu_provider_active".into(), Telemetry::I64(self.model.as_ref().is_some_and(|m| m.providers().iter().any(|p| p != "CPUExecutionProvider")) as i64)),
            ("rope_resets".into(), Telemetry::I64(0)),
            ("rope_rollovers".into(), Telemetry::I64(self.rollover.as_ref().map_or(0, |r| r.count as i64))),
            ("rope_position_shift".into(), Telemetry::I64(self.rollover.as_ref().map_or(0, |r| r.last_shift))),
            ("rope_rollover_s".into(), Telemetry::F64(self.rollover.as_ref().map_or(0.0, |r| r.last_seconds))),
            ("stand".into(), Telemetry::I64(self.stand.is_some() as i64)),
        ]);
        if let Some(offset) = self.yaw_alignment {
            telemetry.insert("yaw_alignment_rad".into(), Telemetry::F64(offset));
        }
        if let Some(ramp) = &self.stand {
            if let Some(velocity) = ramp.walk_velocity() {
                telemetry.insert("stand_walk".into(), Telemetry::Vec(velocity.to_vec()));
            }
            telemetry.insert(
                "stand_tick".into(),
                Telemetry::I64(ramp.tick.saturating_sub(1) as i64),
            );
            if self.cfg.bool_or("telemetry_stand_reference", false) {
                if let Some(window) = ramp.walk_window() {
                    telemetry.insert(
                        "walk_window".into(),
                        Telemetry::Vec(window.iter().flatten().copied().collect()),
                    );
                }
                telemetry.insert(
                    "stand_reference".into(),
                    Telemetry::Vec(self.reference.iter().map(|value| *value as f64).collect()),
                );
                telemetry.insert(
                    "stand_pose".into(),
                    Telemetry::Vec(
                        self.reference_pose
                            .iter()
                            .map(|value| *value as f64)
                            .collect(),
                    ),
                );
            }
        }
        telemetry
    }
    fn reference_qpos(&self) -> Option<&[f32]> {
        self.reference_stamp.map(|_| self.reference_pose.as_slice())
    }
    fn close(&mut self) {
        self.model = None;
    }
}

pub fn static_frame(default_q: &[f64], stamp_ns: i64) -> CommandFrame {
    let mut features = vec![0.; REFERENCE_DIM];
    for future in 0..10 {
        features[future * 73 + 3] = 1.;
        features[future * 73 + 6] = 1.;
        features[future * 73 + 15..future * 73 + 44].copy_from_slice(default_q);
    }
    let template = &mut features[730..];
    template[2] = -1.;
    template[9..38].copy_from_slice(default_q);
    template[38] = 0.793;
    template[40] = 1.;
    template[43] = -1.;
    for future in 0..10 {
        template[134 + future * 29..134 + (future + 1) * 29].copy_from_slice(default_q);
        template[424 + future] = 0.793;
        template[434 + future * 3 + 2] = -1.;
        template[524 + future * 2 + 1] = 1.;
        template[544 + future * 6] = 1.;
        template[544 + future * 6 + 3] = 1.;
    }
    CommandFrame {
        stamp_ns,
        joint_reference: Some(Array2::new(1, 29, default_q.to_vec())),
        root_reference: Some(Array2::new(1, 7, vec![0., 0., 0.793, 1., 0., 0., 0.])),
        extras: BTreeMap::from([(REFERENCE_KEY.into(), features)]),
        ..Default::default()
    }
}

pub fn static_heft_frame(default_q: &[f64], stamp_ns: i64) -> CommandFrame {
    let mut frame = static_frame(default_q, stamp_ns);
    let mut pose = [0.; 36];
    pose[2] = 0.793;
    pose[3] = 1.;
    pose[7..].copy_from_slice(default_q);
    for (_, key) in hd_core::heft_reference::LAYOUTS {
        frame.extras.insert(key.into(), hd_core::heft_reference::pack(&pose, &[pose; 4]));
    }
    frame
}

#[cfg(test)]
mod tests {
    use super::*;
    use hd_core::math::{quat_from_yaw, quat_mul, quat_to_tan_norm};

    #[test]
    fn heading_alignment_rotates_only_world_frame_features() {
        let frame = static_frame(&[0.1; 29], 0);
        let mut reference = frame.extras[REFERENCE_KEY]
            .iter()
            .map(|value| *value as f32)
            .collect::<Vec<_>>();
        let future_quat = quat_normalize([0.8, 0.2, -0.3, 0.4]);
        for rotation in reference[1274..].chunks_exact_mut(6) {
            rotation.copy_from_slice(&quat_to_tan_norm(future_quat).map(|value| value as f32));
        }
        let original = reference;
        for degrees in [-180_f64, -90., -45., 0., 45., 90., 180.] {
            let robot_yaw = degrees.to_radians();
            let mut reference = original.clone();
            let mut alignment = None;
            align_reference_heading(&mut reference, &mut alignment, quat_from_yaw(robot_yaw))
                .unwrap();
            assert!((alignment.unwrap() - robot_yaw).abs() < 1e-6);
            assert!((reference[769] as f64 - robot_yaw.sin()).abs() < 1e-6);
            assert!((reference[770] as f64 - robot_yaw.cos()).abs() < 1e-6);
            assert_eq!(&reference[..769], &original[..769]);
            assert_eq!(&reference[771..1274], &original[771..1274]);
            let expected = quat_to_tan_norm(quat_mul(quat_from_yaw(robot_yaw), future_quat));
            for rotation in reference[1274..].chunks_exact(6) {
                for (actual, expected) in rotation.iter().zip(expected) {
                    assert!((*actual as f64 - expected).abs() < 1e-6);
                }
            }
        }
    }

    #[test]
    fn heft_heading_alignment_captures_entry_yaw_and_preserves_turns() {
        use hd_core::heft_reference::{pack, Pose};
        use hd_core::math::quat_to_matrix;

        let pose = |yaw: f64, height: f64| -> Pose {
            let tilt = quat_normalize([1., 0.1, -0.2, 0.]);
            let mut pose = [0.; 36];
            pose[0] = 1.2;
            pose[1] = -0.8;
            pose[2] = height;
            pose[3..7].copy_from_slice(&quat_mul(quat_from_yaw(yaw), tilt));
            pose[7] = 0.25;
            pose
        };
        let current = pose(2.8, 0.78);
        let future = std::array::from_fn(|i| pose(2.8 + 0.2 * (i + 1) as f64, 0.8));
        let original = pack(&current, &future);
        let mut aligned = original.iter().map(|v| *v as f32).collect::<Vec<_>>();
        let mut offset = None;
        let robot_yaw = -1.1;
        align_heft_heading(&mut aligned, &mut offset, quat_from_yaw(robot_yaw));
        let delta = quat_from_yaw(offset.unwrap());
        assert!(((aligned[3] as f64).atan2(aligned[0] as f64) - robot_yaw).abs() < 1e-6);

        for (i, p) in std::iter::once(&current).chain(future.iter()).enumerate() {
            let start = if i == 0 { 0 } else { 12 + 42 * (i - 1) };
            let expected = quat_to_matrix(quat_mul(delta, p[3..7].try_into().unwrap()));
            for (a, b) in aligned[start..start + 9].iter().zip(expected.into_iter().flatten()) {
                assert!((*a as f64 - b).abs() < 1e-6);
            }
        }
        for (actual, raw) in aligned[9..].chunks_exact(42).zip(original[9..].chunks_exact(42)) {
            for i in (0..3).chain(12..42) {
                assert_eq!(actual[i], raw[i] as f32);
            }
        }

        let next = pose(3.0, 0.8);
        let mut next = pack(&next, &future).into_iter().map(|v| v as f32).collect::<Vec<_>>();
        align_heft_heading(&mut next, &mut offset, quat_from_yaw(0.4));
        assert!(((next[3] as f64).atan2(next[0] as f64) - (robot_yaw + 0.2)).abs() < 1e-6);
    }

    #[test]
    fn invalid_reference_heading_does_not_capture_alignment() {
        for heading in [[0., 0.], [1., 1.], [f32::NAN, 1.]] {
            let mut reference = vec![0.; REFERENCE_DIM];
            reference[769..771].copy_from_slice(&heading);
            let mut alignment = None;
            assert!(
                align_reference_heading(&mut reference, &mut alignment, [1., 0., 0., 0.]).is_err()
            );
            assert!(alignment.is_none());
        }
    }

    #[test]
    fn stale_reference_is_rejected_even_with_a_current_timestamp() {
        let mut frame = static_frame(&[0.0; 29], 1_000_000_000);
        assert!(require_fresh_reference(&frame).is_ok());
        frame.extras.insert("reference_stale".into(), vec![0.0]);
        assert!(require_fresh_reference(&frame).is_ok());
        for values in [vec![1.0], vec![], vec![f64::NAN], vec![0.0, 1.0]] {
            frame.extras.insert("reference_stale".into(), values);
            assert!(require_fresh_reference(&frame).is_err());
        }
    }

    #[test]
    fn static_reference_uses_separate_versioned_features() {
        let default_q = (0..29).map(|index| index as f64 * 0.01).collect::<Vec<_>>();
        let frame = static_frame(&default_q, 123);
        assert_eq!(frame.stamp_ns, 123);
        assert_eq!(frame.joint_reference.as_ref().unwrap().rows, 1);
        assert_eq!(frame.root_reference.as_ref().unwrap().cols, 7);
        let features = &frame.extras[REFERENCE_KEY];
        assert_eq!(features.len(), REFERENCE_DIM);
        for future in 0..10 {
            assert_eq!(&features[future * 73 + 15..future * 73 + 44], &default_q);
            assert_eq!(
                &features[730 + 134 + future * 29..730 + 134 + (future + 1) * 29],
                &default_q
            );
            assert_eq!(features[730 + 544 + future * 6], 1.);
            assert_eq!(features[730 + 544 + future * 6 + 3], 1.);
        }
    }

    #[test]
    fn metadata_vectors_are_strict() {
        let value: Value =
            serde_yaml::from_str("valid: [1, 2]\ninvalid: [1, .nan]\nstrings: ['1', 2]").unwrap();
        assert_eq!(numbers(&value, "valid", 2).unwrap(), vec![1., 2.]);
        assert!(numbers(&value, "valid", 3).is_err());
        assert!(numbers(&value, "invalid", 2).is_err());
        assert!(numbers(&value, "strings", 2).is_err());
        assert!(numbers(&value, "missing", 2).is_err());
    }

    #[test]
    fn capability_is_not_the_v2_window() {
        let robot = RobotSpec::load("robots/unitree_g1.yaml").unwrap();
        for kind in ["supermimic_mlp", "supermimic_transformer"] {
            let config: Value =
                serde_yaml::from_str(&format!("kind: {kind}\ncontrol_hz: 50")).unwrap();
            let capabilities = crate::builtin_capabilities(&robot, &config).unwrap();
            assert!(capabilities.inputs[0]
                .accepts(&hd_core::ActionSpec::joint_reference(
                    &robot, 13, 20_000_000
                ))
                .is_err());
            let invalid: Value =
                serde_yaml::from_str(&format!("kind: {kind}\ncontrol_hz: 100")).unwrap();
            assert!(crate::builtin_capabilities(&robot, &invalid).is_err());
        }
    }
}
