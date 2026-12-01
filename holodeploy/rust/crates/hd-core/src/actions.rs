//! Versioned contracts between a brain and a controller.
use crate::{Array2, CommandFrame, RobotSpec, TrajectorySpec, RIGID_BODY_TRAJECTORY_SCHEMA};
use anyhow::{bail, ensure, Result};
use serde::{Deserialize, Serialize};

pub const ACTION_VERSION: u32 = 1;
pub const VELOCITY_SCHEMA: &str = "humanoid.velocity";
pub const JOINT_TARGETS_SCHEMA: &str = "humanoid.joint_targets";
pub const JOINT_REFERENCE_SCHEMA: &str = "humanoid.joint_reference";
pub const SONIC_LATENT_SCHEMA: &str = "sonic.latent64";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActionSpec {
    pub schema: String,
    pub version: u32,
    pub robot: String,
    pub joint_names: Vec<String>,
    pub coordinate_frame: String,
    pub units: Vec<String>,
    /// Producer supplied components; consumer required components.
    pub channels: Vec<String>,
    /// Row-major shape; zero is allowed only in a consumer's variable time axis.
    pub shape: Vec<usize>,
    /// Interval between command samples (brain chunk cadence).
    pub sample_dt_ns: i64,
    /// Interval between rows inside a reference window, independent of cadence.
    pub reference_dt_ns: Option<i64>,
    pub max_age_ns: i64,
    /// SONIC latent identity is the exact decoder SHA-256.
    pub model_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trajectory: Option<TrajectorySpec>,
}
impl ActionSpec {
    fn base(
        robot: &RobotSpec,
        schema: &str,
        shape: Vec<usize>,
        dt: i64,
        frame: &str,
        units: &[&str],
    ) -> Self {
        Self {
            schema: schema.into(),
            version: ACTION_VERSION,
            robot: robot.name.clone(),
            joint_names: robot.joint_names.clone(),
            coordinate_frame: frame.into(),
            units: units.iter().map(|s| (*s).into()).collect(),
            shape,
            channels: vec![match schema {
                VELOCITY_SCHEMA => "velocity",
                SONIC_LATENT_SCHEMA => "token",
                _ => "positions",
            }
            .into()],
            sample_dt_ns: dt,
            reference_dt_ns: if schema == JOINT_REFERENCE_SCHEMA {
                Some(dt)
            } else {
                None
            },
            max_age_ns: 200_000_000,
            model_sha256: None,
            trajectory: None,
        }
    }
    pub fn velocity(robot: &RobotSpec, dt: i64) -> Self {
        Self::base(
            robot,
            VELOCITY_SCHEMA,
            vec![3],
            dt,
            "heading",
            &["m/s", "m/s", "rad/s"],
        )
    }
    pub fn joint_targets(robot: &RobotSpec, dt: i64) -> Self {
        Self::base(
            robot,
            JOINT_TARGETS_SCHEMA,
            vec![robot.num_joints()],
            dt,
            "robot_joint",
            &["rad"],
        )
    }
    pub fn joint_reference(robot: &RobotSpec, rows: usize, dt: i64) -> Self {
        Self::base(
            robot,
            JOINT_REFERENCE_SCHEMA,
            vec![rows, robot.num_joints()],
            dt,
            "world_xyz_wxyz_robot_joint",
            &["rad", "rad/s", "m", "quaternion_wxyz"],
        )
    }
    pub fn sonic_latent(robot: &RobotSpec, dt: i64, decoder_sha: &str) -> Self {
        let mut s = Self::base(
            robot,
            SONIC_LATENT_SCHEMA,
            vec![64],
            dt,
            "sonic_decoder",
            &["dimensionless"],
        );
        s.model_sha256 = Some(decoder_sha.into());
        s
    }
    pub fn rigid_body_trajectory(robot: &RobotSpec, dt: i64, trajectory: TrajectorySpec) -> Self {
        let mut spec = Self::base(
            robot,
            RIGID_BODY_TRAJECTORY_SCHEMA,
            vec![
                trajectory.sample_offsets_ns.len(),
                trajectory.link_names.len(),
                7,
            ],
            dt,
            trajectory.coordinate_frame(),
            &["m", "quaternion_wxyz"],
        );
        spec.channels = vec!["poses".into()];
        spec.trajectory = Some(trajectory);
        spec
    }
    pub fn validate(&self, consumer: bool) -> Result<()> {
        ensure!(self.version > 0, "action version must be positive");
        if matches!(
            self.schema.as_str(),
            VELOCITY_SCHEMA
                | JOINT_TARGETS_SCHEMA
                | JOINT_REFERENCE_SCHEMA
                | SONIC_LATENT_SCHEMA
                | RIGID_BODY_TRAJECTORY_SCHEMA
        ) {
            ensure!(
                self.version == ACTION_VERSION,
                "unsupported action version {}",
                self.version
            );
        }
        ensure!(!self.schema.is_empty(), "action schema must be named");
        ensure!(
            self.joint_names
                .iter()
                .enumerate()
                .all(|(i, n)| !n.is_empty() && !self.joint_names[..i].contains(n)),
            "action joint names must be unique and nonempty"
        );
        ensure!(
            !self.robot.is_empty()
                && !self.coordinate_frame.is_empty()
                && !self.units.is_empty()
                && self.units.iter().all(|s| !s.is_empty()),
            "action contract lacks robot/frame/units"
        );
        ensure!(
            self.sample_dt_ns > 0 && self.max_age_ns > 0,
            "action interval and max_age_ns must be positive"
        );
        ensure!(
            !self.shape.is_empty()
                && self
                    .shape
                    .iter()
                    .enumerate()
                    .all(|(i, d)| *d > 0 || (consumer && i == 0 && self.shape.len() == 2)),
            "invalid action shape"
        );
        ensure!(
            self.shape
                .iter()
                .try_fold(1usize, |n, d| n.checked_mul(*d))
                .is_some(),
            "action shape overflow"
        );
        if self.schema == RIGID_BODY_TRAJECTORY_SCHEMA {
            let t = self
                .trajectory
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("trajectory schema requires metadata"))?;
            t.validate()?;
            ensure!(
                self.coordinate_frame == t.coordinate_frame()
                    && self.units == ["m", "quaternion_wxyz"],
                "trajectory frame/anchor/units mismatch"
            );
            ensure!(
                self.shape == [t.sample_offsets_ns.len(), t.link_names.len(), 7],
                "trajectory shape mismatch"
            );
        } else {
            ensure!(
                self.trajectory.is_none(),
                "trajectory metadata on a different schema"
            );
        }
        let expected = match self.schema.as_str() {
            VELOCITY_SCHEMA => vec![3],
            JOINT_TARGETS_SCHEMA => vec![self.joint_names.len()],
            JOINT_REFERENCE_SCHEMA => vec![self.shape[0], self.joint_names.len()],
            SONIC_LATENT_SCHEMA => vec![64],
            _ => self.shape.clone(),
        };
        ensure!(
            self.shape == expected && !self.joint_names.is_empty(),
            "action schema/shape/joints mismatch"
        );
        ensure!(
            !self.channels.is_empty()
                && self
                    .channels
                    .iter()
                    .enumerate()
                    .all(|(i, c)| !self.channels[..i].contains(c)),
            "action channels must be nonempty and unique"
        );
        if self.schema == JOINT_REFERENCE_SCHEMA {
            ensure!(
                self.reference_dt_ns.is_some_and(|dt| dt > 0),
                "joint reference requires positive reference_dt_ns"
            );
        } else {
            ensure!(
                self.reference_dt_ns.is_none(),
                "reference_dt_ns only applies to joint references"
            );
        }
        let valid_channels = match self.schema.as_str() {
            VELOCITY_SCHEMA => self.channels == ["velocity"],
            JOINT_TARGETS_SCHEMA => self.channels == ["positions"],
            SONIC_LATENT_SCHEMA => self.channels == ["token"],
            RIGID_BODY_TRAJECTORY_SCHEMA => self.channels == ["poses"],
            JOINT_REFERENCE_SCHEMA => {
                self.channels.iter().any(|c| c == "positions")
                    && self
                        .channels
                        .iter()
                        .all(|c| matches!(c.as_str(), "positions" | "velocities" | "root"))
            }
            _ => self.channels == ["values"],
        };
        ensure!(
            valid_channels,
            "invalid action components for schema {}",
            self.schema
        );
        if self.schema == SONIC_LATENT_SCHEMA {
            let sha = self.model_sha256.as_deref().unwrap_or("");
            ensure!(
                sha.len() == 64 && sha.bytes().all(|b| b.is_ascii_hexdigit()),
                "SONIC latent requires a decoder SHA-256 identity"
            );
        }
        Ok(())
    }
    /// Check a producer against this consumer. No implicit unit/frame/model conversions.
    pub fn accepts(&self, producer: &Self) -> Result<()> {
        self.validate(true)?;
        producer.validate(false)?;
        ensure!(
            self.schema == producer.schema && self.version == producer.version,
            "action schema/version mismatch"
        );
        ensure!(self.robot == producer.robot, "action robot mismatch");
        ensure!(
            self.joint_names == producer.joint_names,
            "action joint order mismatch"
        );
        ensure!(
            self.coordinate_frame == producer.coordinate_frame,
            "action coordinate frame mismatch"
        );
        ensure!(self.units == producer.units, "action units mismatch");
        ensure!(
            self.trajectory == producer.trajectory,
            "trajectory links/offsets/anchor/modes mismatch"
        );
        ensure!(
            self.channels.iter().all(|c| producer.channels.contains(c)),
            "producer lacks required action components"
        );
        ensure!(
            self.shape.len() == producer.shape.len()
                && self
                    .shape
                    .iter()
                    .zip(&producer.shape)
                    .all(|(a, b)| *a == 0 || a == b),
            "action shape mismatch"
        );
        ensure!(
            self.sample_dt_ns == producer.sample_dt_ns,
            "action sample interval mismatch; select a resampling adapter"
        );
        ensure!(
            self.reference_dt_ns == producer.reference_dt_ns,
            "reference window interval mismatch; select a resampling adapter"
        );
        ensure!(
            producer.max_age_ns <= self.max_age_ns,
            "producer validity exceeds controller max age"
        );
        ensure!(
            self.model_sha256 == producer.model_sha256,
            "action model identity mismatch"
        );
        Ok(())
    }
    /// Read an explicit contract from config; missing semantics never get guessed.
    pub fn from_value(v: &serde_yaml::Value) -> Result<Self> {
        Self::parse_value(v, false)
    }
    /// Consumer contracts may use zero only for a variable reference time axis.
    pub fn from_consumer_value(v: &serde_yaml::Value) -> Result<Self> {
        Self::parse_value(v, true)
    }
    fn parse_value(v: &serde_yaml::Value, consumer: bool) -> Result<Self> {
        use crate::config::ValueExt;
        let string = |k: &str| -> Result<String> {
            Ok(v.at(k)
                .and_then(|x| x.as_str())
                .ok_or_else(|| anyhow::anyhow!("action_spec missing {k}"))?
                .into())
        };
        let strings = |k: &str| -> Result<Vec<String>> {
            v.at(k)
                .and_then(|x| x.as_sequence())
                .ok_or_else(|| anyhow::anyhow!("action_spec missing {k}"))?
                .iter()
                .map(|x| {
                    x.as_str()
                        .map(str::to_owned)
                        .ok_or_else(|| anyhow::anyhow!("action_spec {k} needs strings"))
                })
                .collect()
        };
        let integer = |k: &str| -> Result<i64> {
            v.at(k)
                .and_then(|x| x.as_i64())
                .ok_or_else(|| anyhow::anyhow!("action_spec missing integer {k}"))
        };
        let optional_integer = |k: &str| -> Result<Option<i64>> {
            match v.at(k) {
                None | Some(serde_yaml::Value::Null) => Ok(None),
                Some(value) => value
                    .as_i64()
                    .map(Some)
                    .ok_or_else(|| anyhow::anyhow!("action_spec {k} must be int64 or null")),
            }
        };
        let optional_string = |k: &str| -> Result<Option<String>> {
            match v.at(k) {
                None | Some(serde_yaml::Value::Null) => Ok(None),
                Some(value) => value
                    .as_str()
                    .map(|s| Some(s.to_owned()))
                    .ok_or_else(|| anyhow::anyhow!("action_spec {k} must be string or null")),
            }
        };
        let s = Self {
            schema: string("schema")?,
            version: u32::try_from(integer("version")?)?,
            robot: string("robot")?,
            joint_names: strings("joint_names")?,
            coordinate_frame: string("coordinate_frame")?,
            units: strings("units")?,
            channels: strings("channels")?,
            shape: v
                .at("shape")
                .and_then(|x| x.as_sequence())
                .ok_or_else(|| anyhow::anyhow!("action_spec missing shape"))?
                .iter()
                .map(|x| {
                    x.as_u64()
                        .and_then(|n| usize::try_from(n).ok())
                        .ok_or_else(|| anyhow::anyhow!("action shape needs positive integers"))
                })
                .collect::<Result<_>>()?,
            sample_dt_ns: integer("sample_dt_ns")?,
            reference_dt_ns: optional_integer("reference_dt_ns")?,
            max_age_ns: integer("max_age_ns")?,
            model_sha256: optional_string("model_sha256")?,
            trajectory: v
                .at("trajectory")
                .filter(|v| !v.is_null())
                .map(|v| serde_yaml::from_value(v.clone()))
                .transpose()?,
        };
        s.validate(consumer)?;
        Ok(s)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ControllerCapabilities {
    pub inputs: Vec<ActionSpec>,
    pub accepts_legacy: bool,
}
impl ControllerCapabilities {
    pub fn validate(&self, producer: &ActionSpec) -> Result<()> {
        self.accepts(producer)
    }
    pub fn accepts(&self, producer: &ActionSpec) -> Result<()> {
        for input in &self.inputs {
            if input.accepts(producer).is_ok() {
                return Ok(());
            }
        }
        let reasons: Vec<String> = self
            .inputs
            .iter()
            .map(|s| format!("{}: {}", s.schema, s.accepts(producer).unwrap_err()))
            .collect();
        bail!(
            "no compatible controller input for {} ({}); select an explicit ActionAdapter",
            producer.schema,
            reasons.join("; ")
        )
    }
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "data", rename_all = "snake_case")]
pub enum ActionPayload {
    Velocity([f64; 3]),
    JointTargets(Vec<f64>),
    JointReference {
        positions: Array2,
        velocities: Option<Array2>,
        root: Option<Array2>,
    },
    SonicLatent(Vec<f64>),
    RigidBodyTrajectory(Vec<f64>),
    /// Extension representation, interpreted only by an explicitly registered adapter.
    Custom(Vec<f64>),
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActionEnvelope {
    pub spec: ActionSpec,
    /// Runtime clock nanoseconds, same clock as CommandFrame.stamp_ns.
    pub stamp_ns: i64,
    pub valid_until_ns: i64,
    pub payload: ActionPayload,
}
impl ActionEnvelope {
    pub fn validate(&self, now_ns: i64) -> Result<()> {
        self.spec.validate(false)?;
        ensure!(
            self.valid_until_ns > self.stamp_ns
                && self
                    .valid_until_ns
                    .checked_sub(self.stamp_ns)
                    .is_some_and(|age| age <= self.spec.max_age_ns),
            "invalid action validity interval"
        );
        ensure!(
            self.stamp_ns <= now_ns && now_ns < self.valid_until_ns,
            "action is future-dated or expired"
        );
        if let Some(t) = &self.spec.trajectory {
            ensure!(
                self.stamp_ns
                    .checked_add(*t.sample_offsets_ns.last().unwrap())
                    .is_some(),
                "trajectory sample clock overflow"
            );
        }
        let finite = |xs: &[f64]| xs.iter().all(|x| x.is_finite() && (*x as f32).is_finite());
        let array = |a: &Array2, rows: usize, cols: usize| {
            a.rows == rows
                && a.cols == cols
                && rows.checked_mul(cols) == Some(a.data.len())
                && finite(&a.data)
        };
        let ok = match &self.payload {
            ActionPayload::Velocity(v) => self.spec.schema == VELOCITY_SCHEMA && finite(v),
            ActionPayload::JointTargets(v) => {
                self.spec.schema == JOINT_TARGETS_SCHEMA
                    && v.len() == self.spec.shape[0]
                    && finite(v)
            }
            ActionPayload::SonicLatent(v) => {
                self.spec.schema == SONIC_LATENT_SCHEMA && v.len() == 64 && finite(v)
            }
            ActionPayload::RigidBodyTrajectory(v) => {
                self.spec.schema == RIGID_BODY_TRAJECTORY_SCHEMA
                    && self.spec.shape.iter().product::<usize>() == v.len()
                    && finite(v)
                    && v.chunks_exact(7)
                        .all(|p| (p[3..].iter().map(|q| q * q).sum::<f64>() - 1.).abs() < 0.01)
            }
            ActionPayload::Custom(v) => {
                !matches!(
                    self.spec.schema.as_str(),
                    VELOCITY_SCHEMA
                        | JOINT_TARGETS_SCHEMA
                        | JOINT_REFERENCE_SCHEMA
                        | SONIC_LATENT_SCHEMA
                        | RIGID_BODY_TRAJECTORY_SCHEMA
                ) && self
                    .spec
                    .shape
                    .iter()
                    .try_fold(1usize, |n, d| n.checked_mul(*d))
                    == Some(v.len())
                    && finite(v)
            }
            ActionPayload::JointReference {
                positions,
                velocities,
                root,
            } => {
                self.spec.schema == JOINT_REFERENCE_SCHEMA
                    && array(positions, self.spec.shape[0], self.spec.shape[1])
                    && self.spec.channels.iter().any(|c| c == "velocities") == velocities.is_some()
                    && self.spec.channels.iter().any(|c| c == "root") == root.is_some()
                    && velocities
                        .as_ref()
                        .is_none_or(|v| array(v, positions.rows, positions.cols))
                    && root.as_ref().is_none_or(|r| {
                        array(r, positions.rows, 7)
                            && r.data.chunks_exact(7).all(|row| {
                                (row[3..].iter().map(|x| x * x).sum::<f64>() - 1.0).abs() < 0.01
                            })
                    })
            }
        };
        ensure!(
            ok,
            "action payload mismatches schema/shape or contains invalid values"
        );
        Ok(())
    }
    /// Standard schema adapter; caller validates capabilities first and retains frame.action.
    /// SONIC latent and custom values stay typed. The caller must first validate
    /// that a controller explicitly accepts them or select a registered adapter.
    pub fn apply_to_legacy(&self, frame: &mut CommandFrame, now_ns: i64) -> Result<()> {
        self.validate(now_ns)?;
        frame.velocity = None;
        frame.joint_reference = None;
        frame.joint_velocity_reference = None;
        frame.root_reference = None;
        frame.locomotion = None;
        frame.vr_3point = None;
        frame.smpl_joints = None;
        frame.smpl_root_quat = None;
        frame.points5 = None;
        frame.upper_body_position = None;
        frame.upper_body_velocity = None;
        frame.wrist_joints = None;
        frame.base_height = None;
        frame.extras.clear();
        match &self.payload {
            ActionPayload::Velocity(v) => frame.velocity = Some(*v),
            ActionPayload::JointTargets(q) => {
                frame.joint_reference = Some(Array2::new(1, q.len(), q.clone()))
            }
            ActionPayload::JointReference {
                positions,
                velocities,
                root,
            } => {
                frame.joint_reference = Some(positions.clone());
                frame.joint_velocity_reference = velocities.clone();
                frame.root_reference = root.clone();
                frame.reference_dt =
                    self.spec
                        .reference_dt_ns
                        .expect("validated reference interval") as f64
                        / 1e9;
            }
            ActionPayload::SonicLatent(_) => {}
            ActionPayload::Custom(_) | ActionPayload::RigidBodyTrajectory(_) => {}
        }
        Ok(())
    }
}

/// Explicit representation conversion. Runtime validates both contracts and output validity.
pub trait ActionAdapter: Send {
    fn input_spec(&self) -> &ActionSpec;
    fn output_spec(&self) -> &ActionSpec;
    fn adapt(&mut self, action: &ActionEnvelope, now_ns: i64) -> Result<ActionEnvelope>;
}

/// Borrowed execution provenance; telemetry remains diagnostic only.
#[derive(Clone, Copy, Debug, Default)]
pub struct ControllerTrace<'a> {
    pub version: u32,
    pub motion_latent: Option<&'a [f64]>,
    /// -2 means external SONIC latent: no encoder invocation.
    pub encoder_mode: Option<i64>,
    pub token_generated_t_ns: Option<i64>,
    pub token_used_t_ns: Option<i64>,
    pub raw_action: Option<&'a [f64]>,
    pub reference_stale: bool,
    pub heading: Option<HeadingTrace>,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeadingTrace {
    pub init_base_quat: [f64; 4],
    pub init_ref_quat: [f64; 4],
    pub delta_heading: f64,
    pub revision: u64,
}

#[cfg(test)]
mod tests {
    use super::*;
    fn robot() -> RobotSpec {
        RobotSpec::load("robots/unitree_g1.yaml").unwrap()
    }
    #[test]
    fn compatibility_checks_semantics() {
        let r = robot();
        let c = ActionSpec::joint_reference(&r, 0, 20_000_000);
        let p = ActionSpec::joint_reference(&r, 13, 20_000_000);
        c.accepts(&p).unwrap();
        for field in 0..8 {
            let mut p = p.clone();
            match field {
                0 => p.version += 1,
                1 => p.robot.push('x'),
                2 => p.joint_names.swap(0, 1),
                3 => p.coordinate_frame = "body".into(),
                4 => p.units = vec!["degree".into()],
                5 => p.shape[1] += 1,
                6 => p.sample_dt_ns += 1,
                _ => p.max_age_ns += 1,
            }
            assert!(c.accepts(&p).is_err(), "{field}");
        }
    }
    #[test]
    fn latent_checks_pin_shape_finiteness_and_expiry() {
        let r = robot();
        let s = ActionSpec::sonic_latent(&r, 20_000_000, &"a".repeat(64));
        let a = ActionEnvelope {
            spec: s.clone(),
            stamp_ns: 100,
            valid_until_ns: 200,
            payload: ActionPayload::SonicLatent(vec![1.; 64]),
        };
        a.validate(150).unwrap();
        for now in [99, 200, 201] {
            assert!(a.validate(now).is_err());
        }
        let mut b = a.clone();
        b.spec.model_sha256 = Some("b".repeat(64));
        assert!(s.accepts(&b.spec).is_err());
        b = a.clone();
        b.payload = ActionPayload::SonicLatent(vec![0.; 63]);
        assert!(b.validate(150).is_err());
        b = a.clone();
        b.payload = ActionPayload::SonicLatent(vec![f64::NAN; 64]);
        assert!(b.validate(150).is_err());
    }
    #[test]
    fn adapter_clears_conflicting_legacy_body_channels() {
        let r = robot();
        let a = ActionEnvelope {
            spec: ActionSpec::velocity(&r, 20_000_000),
            stamp_ns: 0,
            valid_until_ns: 100,
            payload: ActionPayload::Velocity([1., 0., 0.]),
        };
        let mut f = CommandFrame::idle("test");
        f.joint_reference = Some(Array2::zeros(1, r.num_joints()));
        a.apply_to_legacy(&mut f, 10).unwrap();
        assert!(f.locomotion.is_none());
        assert!(f.joint_reference.is_none());
        assert_eq!(f.velocity, Some([1., 0., 0.]));
    }
}

#[cfg(test)]
mod component_tests {
    use super::*;
    #[test]
    fn root_and_velocity_requirements_are_checked_before_execution() {
        let r = RobotSpec::load("robots/unitree_g1.yaml").unwrap();
        let mut consumer = ActionSpec::joint_reference(&r, 13, 20_000_000);
        consumer.channels.push("root".into());
        let mut producer = ActionSpec::joint_reference(&r, 13, 20_000_000);
        assert!(consumer.accepts(&producer).is_err());
        producer.channels.push("root".into());
        consumer.accepts(&producer).unwrap();
        let a = ActionEnvelope {
            spec: producer,
            stamp_ns: 0,
            valid_until_ns: 100,
            payload: ActionPayload::JointReference {
                positions: Array2::zeros(13, r.num_joints()),
                velocities: None,
                root: None,
            },
        };
        assert!(
            a.validate(0).is_err(),
            "declared root cannot be omitted from the payload"
        );
    }
    #[test]
    fn custom_representations_require_matching_adapter_contract_and_finite_shape() {
        let r = RobotSpec::load("robots/unitree_g1.yaml").unwrap();
        let mut spec = ActionSpec::joint_targets(&r, 20_000_000);
        spec.schema = "research.end_effector".into();
        spec.version = 7;
        spec.channels = vec!["values".into()];
        spec.shape = vec![2, 7];
        let a = ActionEnvelope {
            spec: spec.clone(),
            stamp_ns: 0,
            valid_until_ns: 100,
            payload: ActionPayload::Custom(vec![0.; 14]),
        };
        a.validate(0).unwrap();
        spec.accepts(&a.spec).unwrap();
        let mut f = CommandFrame::idle("previous");
        a.apply_to_legacy(&mut f, 0).unwrap();
        assert!(f.locomotion.is_none());
        let consumer = ControllerCapabilities {
            inputs: vec![spec],
            accepts_legacy: false,
        };
        consumer.accepts(&a.spec).unwrap();
        let builtin = ControllerCapabilities {
            inputs: vec![ActionSpec::joint_targets(&r, 20_000_000)],
            accepts_legacy: true,
        };
        assert!(builtin.accepts(&a.spec).is_err());
        let mut b = a;
        b.payload = ActionPayload::Custom(vec![0.; 13]);
        assert!(b.validate(0).is_err());
    }
}

#[cfg(test)]
mod timing_tests {
    use super::*;
    #[test]
    fn reference_spacing_and_brain_cadence_are_independent() {
        let r = RobotSpec::load("robots/unitree_g1.yaml").unwrap();
        let mut consumer = ActionSpec::joint_reference(&r, 13, 20_000_000);
        consumer.reference_dt_ns = Some(10_000_000);
        let mut producer = consumer.clone();
        consumer.accepts(&producer).unwrap();
        producer.reference_dt_ns = Some(20_000_000);
        assert!(consumer
            .accepts(&producer)
            .unwrap_err()
            .to_string()
            .contains("window interval"));
        producer = consumer.clone();
        producer.sample_dt_ns = 10_000_000;
        assert!(consumer.accepts(&producer).is_err());
        let a = ActionEnvelope {
            spec: consumer,
            stamp_ns: 0,
            valid_until_ns: 100,
            payload: ActionPayload::JointReference {
                positions: Array2::zeros(13, r.num_joints()),
                velocities: None,
                root: None,
            },
        };
        let mut f = CommandFrame::default();
        a.apply_to_legacy(&mut f, 0).unwrap();
        assert_eq!(f.reference_dt, 0.01);
    }
}

#[cfg(test)]
mod config_parsing_tests {
    use super::*;
    #[test]
    fn custom_controller_consumer_accepts_variable_rows_but_source_cannot_produce_them() {
        let r = RobotSpec::load("robots/unitree_g1.yaml").unwrap();
        let input = ActionSpec::joint_reference(&r, 0, 20_000_000);
        let yaml = serde_yaml::to_value(&input).unwrap();
        let consumer = ActionSpec::from_consumer_value(&yaml).unwrap();
        consumer
            .accepts(&ActionSpec::joint_reference(&r, 13, 20_000_000))
            .unwrap();
        assert!(ActionSpec::from_value(&yaml).is_err());
        let mut invalid = input;
        invalid.shape[1] = 0;
        assert!(ActionSpec::from_consumer_value(&serde_yaml::to_value(invalid).unwrap()).is_err());
    }
}

#[cfg(test)]
mod malformed_spec_tests {
    use super::*;
    #[test]
    fn malformed_optional_metadata_is_not_silently_discarded() {
        let r = RobotSpec::load("robots/unitree_g1.yaml").unwrap();
        let valid = serde_yaml::to_value(ActionSpec::joint_targets(&r, 20_000_000)).unwrap();
        for key in ["reference_dt_ns", "model_sha256"] {
            let mut v = valid.clone();
            v[key] = serde_yaml::Value::Bool(true);
            assert!(ActionSpec::from_value(&v).is_err(), "{key}");
        }
        let mut v = valid.clone();
        v["reference_dt_ns"] = serde_yaml::to_value(0.5).unwrap();
        assert!(ActionSpec::from_value(&v).is_err());
        let mut spec = ActionSpec::joint_targets(&r, 20_000_000);
        spec.units = vec![String::new()];
        assert!(spec.validate(false).is_err());
    }
}
