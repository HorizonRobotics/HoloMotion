//! Minimal MJCF reader for the kinematic tree, producing what
//! `newton.ModelBuilder.add_mjcf` produces for the HoloRetarget G1 MJCF.
//!
//! Supported (everything else that affects kinematics is rejected, never ignored):
//! `<compiler angle>`; one top-level `<default>` whose `<joint>` may set `type="hinge"`,
//! `axis`, `range`; `<body name pos quat>`; per body at most one `<joint>` (hinge, or
//! `type="free"`) or `<freejoint>`; joint `axis`, `range`, `pos="0 0 0"`. A body without
//! a joint is attached by a fixed joint. Geoms, sites, inertials, assets, actuators and
//! sensors are ignored (the retargeter is purely kinematic).

use anyhow::{anyhow, bail, ensure, Context, Result};
use quick_xml::events::{BytesStart, Event};
use quick_xml::Reader;

use crate::kinematics::{Joint, JointKind, KinematicModel, UNLIMITED};
use crate::math::{Quat, Transform, Vec3};

#[derive(Clone, Debug)]
struct JointSpec {
    name: String,
    kind: JointKind,
    axis: Vec3,
    range: Option<(f64, f64)>,
}

#[derive(Clone, Debug)]
struct BodySpec {
    name: String,
    parent: Option<usize>,
    pos: Vec3,
    quat: Quat,
    joint: Option<JointSpec>,
}

#[derive(Clone, Debug, Default)]
struct JointDefaults {
    axis: Option<Vec3>,
    range: Option<(f64, f64)>,
}

fn attrs(e: &BytesStart) -> Result<Vec<(String, String)>> {
    e.attributes()
        .map(|a| {
            let a = a.map_err(|err| anyhow!("bad XML attribute: {err}"))?;
            let key = String::from_utf8_lossy(a.key.as_ref()).into_owned();
            let val = a
                .unescape_value()
                .map_err(|err| anyhow!("bad XML attribute value: {err}"))?
                .into_owned();
            Ok((key, val))
        })
        .collect()
}

fn get<'a>(a: &'a [(String, String)], key: &str) -> Option<&'a str> {
    a.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
}

fn floats(s: &str, n: usize, what: &str) -> Result<Vec<f64>> {
    let v: Vec<f64> = s
        .split_whitespace()
        .map(|t| {
            t.parse::<f64>()
                .with_context(|| format!("{what}: bad number {t:?}"))
        })
        .collect::<Result<_>>()?;
    ensure!(v.len() == n, "{what}: expected {n} numbers, got {s:?}");
    Ok(v)
}

fn vec3(s: &str, what: &str) -> Result<Vec3> {
    let v = floats(s, 3, what)?;
    Ok(Vec3::new(v[0], v[1], v[2]))
}

fn local(e: &BytesStart) -> String {
    String::from_utf8_lossy(e.local_name().as_ref()).into_owned()
}

struct Parser {
    angle_scale: f64,
    defaults: JointDefaults,
    bodies: Vec<BodySpec>,
    body_stack: Vec<usize>,
    /// Element names from the root to the current element.
    path: Vec<String>,
}

impl Parser {
    fn range(&self, s: &str, what: &str) -> Result<(f64, f64)> {
        let v = floats(s, 2, what)?;
        Ok((v[0] * self.angle_scale, v[1] * self.angle_scale))
    }

    fn element(&mut self, e: &BytesStart, is_empty: bool) -> Result<()> {
        let name = local(e);
        let parent = self.path.last().map(String::as_str).unwrap_or("");
        let a = attrs(e)?;
        match (parent, name.as_str()) {
            ("mujoco", "compiler") => {
                self.angle_scale = match get(&a, "angle").unwrap_or("degree") {
                    "radian" => 1.0,
                    "degree" => std::f64::consts::PI / 180.0,
                    other => bail!("unsupported <compiler angle={other:?}>"),
                };
            }
            ("default", "default") => bail!("nested <default> classes are not supported"),
            ("mujoco", "default") => {
                ensure!(
                    !matches!(get(&a, "class"), Some(c) if c != "main"),
                    "<default class> is not supported"
                );
            }
            ("default", "joint") => {
                if let Some(t) = get(&a, "type") {
                    ensure!(t == "hinge", "default joint type {t:?} is not supported");
                }
                if let Some(s) = get(&a, "axis") {
                    self.defaults.axis = Some(vec3(s, "default joint axis")?);
                }
                if let Some(s) = get(&a, "range") {
                    self.defaults.range = Some(self.range(s, "default joint range")?);
                }
            }
            ("worldbody" | "body", "body") => {
                for bad in ["euler", "axisangle", "xyaxes", "zaxis", "childclass"] {
                    ensure!(get(&a, bad).is_none(), "<body {bad}=..> is not supported");
                }
                let body_name = get(&a, "name")
                    .ok_or_else(|| anyhow!("<body> without name"))?
                    .to_string();
                let pos = get(&a, "pos")
                    .map(|s| vec3(s, "body pos"))
                    .transpose()?
                    .unwrap_or(Vec3::ZERO);
                let quat = match get(&a, "quat") {
                    Some(s) => {
                        let v = floats(s, 4, "body quat")?;
                        Quat::new(v[0], v[1], v[2], v[3]).normalized()
                    }
                    None => Quat::IDENTITY,
                };
                let parent = if parent == "worldbody" {
                    None
                } else {
                    self.body_stack.last().copied()
                };
                self.bodies.push(BodySpec {
                    name: body_name,
                    parent,
                    pos,
                    quat,
                    joint: None,
                });
                if !is_empty {
                    self.body_stack.push(self.bodies.len() - 1);
                }
            }
            ("body", "joint") | ("body", "freejoint") => {
                let b = *self
                    .body_stack
                    .last()
                    .ok_or_else(|| anyhow!("<{name}> outside a body"))?;
                ensure!(
                    self.bodies[b].joint.is_none(),
                    "body {:?} has more than one joint",
                    self.bodies[b].name
                );
                ensure!(get(&a, "class").is_none(), "<joint class> is not supported");
                ensure!(get(&a, "ref").is_none(), "<joint ref> is not supported");
                let kind = if name == "freejoint" {
                    JointKind::Free
                } else {
                    match get(&a, "type").unwrap_or("hinge") {
                        "hinge" => JointKind::Revolute,
                        "free" => JointKind::Free,
                        t => bail!("joint type {t:?} is not supported"),
                    }
                };
                if let Some(p) = get(&a, "pos") {
                    ensure!(
                        vec3(p, "joint pos")?.norm() == 0.0,
                        "non-zero <joint pos> is not supported"
                    );
                }
                let axis = match get(&a, "axis") {
                    Some(s) => vec3(s, "joint axis")?,
                    None => self.defaults.axis.unwrap_or(Vec3::new(0.0, 0.0, 1.0)),
                };
                let n = axis.norm();
                ensure!(n > 0.0, "zero joint axis");
                let range = match get(&a, "range") {
                    Some(s) => Some(self.range(s, "joint range")?),
                    None => self.defaults.range,
                };
                let joint_name = get(&a, "name").unwrap_or(&self.bodies[b].name).to_string();
                ensure!(
                    kind != JointKind::Revolute || range.is_some(),
                    "hinge {joint_name:?} has no range (unlimited hinges are not supported)"
                );
                self.bodies[b].joint = Some(JointSpec {
                    name: joint_name,
                    kind,
                    axis: axis * (1.0 / n),
                    range,
                });
            }
            _ => {}
        }
        if !is_empty {
            self.path.push(name);
        }
        Ok(())
    }

    fn end(&mut self, name: &str) {
        if name == "body" {
            self.body_stack.pop();
        }
        self.path.pop();
    }
}

/// newton stores the model in float32; round limits the same way so that "exactly at the
/// limit" comparisons in the joint-limit objective behave identically.
fn f32_round(x: f64) -> f64 {
    x as f32 as f64
}

/// Parse an MJCF document into a [`KinematicModel`].
pub fn parse(xml: &str) -> Result<KinematicModel> {
    let mut reader = Reader::from_str(xml);
    reader.config_mut().trim_text(true);
    let mut p = Parser {
        angle_scale: std::f64::consts::PI / 180.0,
        defaults: JointDefaults::default(),
        bodies: Vec::new(),
        body_stack: Vec::new(),
        path: Vec::new(),
    };
    loop {
        match reader
            .read_event()
            .map_err(|e| anyhow!("MJCF XML error at {}: {e}", reader.buffer_position()))?
        {
            Event::Start(e) => p.element(&e, false)?,
            Event::Empty(e) => p.element(&e, true)?,
            Event::End(e) => p.end(&String::from_utf8_lossy(e.local_name().as_ref())),
            Event::Eof => break,
            _ => {}
        }
    }
    build(p.bodies)
}

fn build(bodies: Vec<BodySpec>) -> Result<KinematicModel> {
    ensure!(!bodies.is_empty(), "MJCF has no bodies");
    let roots = bodies.iter().filter(|b| b.parent.is_none()).count();
    ensure!(
        roots == 1,
        "expected exactly one root body under <worldbody>, got {roots}"
    );
    ensure!(
        matches!(
            bodies[0].joint,
            Some(JointSpec {
                kind: JointKind::Free,
                ..
            })
        ),
        "the root body {:?} must have a free joint",
        bodies[0].name
    );
    let mut joints = Vec::with_capacity(bodies.len());
    let (mut q_start, mut qd_start) = (0, 0);
    let mut q0 = Vec::new();
    let (mut lo, mut hi) = (Vec::new(), Vec::new());
    let mut dof_to_coord = Vec::new();
    for b in &bodies {
        let kind = b.joint.as_ref().map(|j| j.kind).unwrap_or(JointKind::Fixed);
        ensure!(
            kind != JointKind::Free || b.parent.is_none(),
            "free joint on non-root body {:?} is not supported",
            b.name
        );
        let body_tf = Transform::new(b.pos, b.quat);
        // newton: a floating base keeps its body pose in joint_q, X_p = identity
        let x_p = if kind == JointKind::Free {
            Transform::IDENTITY
        } else {
            body_tf
        };
        let (name, axis) = match &b.joint {
            Some(j) => (j.name.clone(), j.axis),
            None => (b.name.clone(), Vec3::ZERO),
        };
        match kind {
            JointKind::Free => {
                q0.extend_from_slice(&b.pos.to_array());
                q0.extend_from_slice(&b.quat.to_xyzw());
                for k in 0..6 {
                    lo.push(-UNLIMITED);
                    hi.push(UNLIMITED);
                    dof_to_coord.push(q_start + k);
                }
            }
            JointKind::Revolute => {
                let (l, h) = b
                    .joint
                    .as_ref()
                    .and_then(|j| j.range)
                    .expect("checked in parser");
                q0.push(0.0);
                lo.push(f32_round(l));
                hi.push(f32_round(h));
                dof_to_coord.push(q_start);
            }
            JointKind::Fixed => {}
        }
        joints.push(Joint {
            name,
            body: b.name.clone(),
            kind,
            parent: b.parent,
            x_p,
            x_c: Transform::IDENTITY,
            axis,
            q_start,
            qd_start,
        });
        q_start += kind.coord_count();
        qd_start += kind.dof_count();
    }
    Ok(KinematicModel {
        joints,
        coord_count: q_start,
        dof_count: qd_start,
        q0,
        limit_lower: lo,
        limit_upper: hi,
        dof_to_coord,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_g1_layout() {
        let m = parse(crate::BUILTIN_MJCF).unwrap();
        assert_eq!(m.body_count(), 38);
        assert_eq!(m.coord_count, 36);
        assert_eq!(m.dof_count, 35);
        assert_eq!(
            m.joints
                .iter()
                .filter(|j| j.kind == JointKind::Fixed)
                .count(),
            8
        );
        assert_eq!(
            m.revolute_names(),
            crate::G1_29DOF_NAMES
                .iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>()
        );
        assert_eq!(&m.q0[..7], &[0.0, 0.0, 0.793, 0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn rejects_unsupported_features() {
        let base = |body: &str| {
            format!("<mujoco><compiler angle=\"radian\"/><worldbody><body name=\"a\"><freejoint/>{body}</body></worldbody></mujoco>")
        };
        assert!(parse(&base(
            "<body name=\"b\" euler=\"0 0 1\"><joint axis=\"0 0 1\" range=\"-1 1\"/></body>"
        ))
        .is_err());
        assert!(parse(&base(
            "<body name=\"b\"><joint type=\"slide\" range=\"-1 1\"/></body>"
        ))
        .is_err());
        assert!(parse(&base("<body name=\"b\"><joint axis=\"0 0 1\"/></body>")).is_err());
        assert!(parse(&base(
            "<body name=\"b\"><joint pos=\"0 0 1\" range=\"-1 1\"/></body>"
        ))
        .is_err());
        assert!(parse(&base(
            "<body name=\"b\"><joint name=\"j1\" range=\"-1 1\"/><joint name=\"j2\" range=\"-1 1\"/></body>"
        ))
        .is_err());
        let ok = parse(&base(
            "<body name=\"b\" pos=\"1 0 0\"><joint range=\"-1 1\"/></body>",
        ))
        .unwrap();
        assert_eq!(ok.dof_count, 7);
    }

    #[test]
    fn degree_ranges_are_converted() {
        let xml = "<mujoco><worldbody><body name=\"a\"><freejoint/><body name=\"b\"><joint range=\"-90 180\"/></body></body></worldbody></mujoco>";
        let m = parse(xml).unwrap();
        assert!((m.limit_lower[6] + std::f64::consts::FRAC_PI_2).abs() < 1e-6);
        assert!((m.limit_upper[6] - std::f64::consts::PI).abs() < 1e-6);
    }
}
