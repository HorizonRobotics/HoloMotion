//! Robot description (`configs/robots/*.yaml`), same schema as the Python `RobotSpec`.

use std::path::PathBuf;

use anyhow::{anyhow, bail, Result};
use serde_yaml::Value;

use crate::config::{as_f64, resolve_path_in, repo_root, ValueExt};

#[derive(Clone, Debug, PartialEq)]
pub struct Payload {
    pub name: String,
    pub body: String,
    pub mass: f64,
    pub pos: [f64; 3],
    pub inertia: [f64; 3],
    pub size: [f64; 3],
    pub mesh: Option<String>,
}

#[derive(Clone, Debug)]
pub struct RobotSpec {
    pub name: String,
    pub family: String,
    pub joint_names: Vec<String>,
    /// robot joint index -> transport motor index
    pub motor_index: Vec<usize>,
    pub q_min: Vec<f64>,
    pub q_max: Vec<f64>,
    pub dq_max: Vec<f64>,
    pub effort_limit: Vec<f64>,
    pub stand_q: Vec<f64>,
    pub stand_kp: Vec<f64>,
    pub stand_kd: Vec<f64>,
    pub damping_kd: Vec<f64>,
    pub payloads: Vec<Payload>,
    /// raw sections for transport-/sim-/safety-specific consumers
    pub transport: Value,
    pub sim: Value,
    pub safety: Value,
    pub hands: Value,
    pub raw: Value,
}

fn vec3(v: Option<&Value>, d: [f64; 3]) -> Result<[f64; 3]> {
    match v {
        None => Ok(d),
        Some(v) => {
            let s = v.as_sequence().ok_or_else(|| anyhow!("expected [x, y, z]"))?;
            if s.len() != 3 {
                bail!("expected 3 values");
            }
            let mut o = [0.0; 3];
            for (i, x) in s.iter().enumerate() {
                o[i] = as_f64(x).ok_or_else(|| anyhow!("non-numeric"))?;
            }
            Ok(o)
        }
    }
}

impl RobotSpec {
    pub fn from_value(cfg: &Value) -> Result<Self> {
        let joints = cfg
            .at("joints")
            .and_then(|j| j.as_sequence())
            .ok_or_else(|| anyhow!("robot config needs a `joints` list"))?;
        let n = joints.len();
        let mut s = RobotSpec {
            name: cfg.str_or("name", "robot").to_string(),
            family: cfg.str_or("family", cfg.str_or("name", "robot")).to_string(),
            joint_names: Vec::with_capacity(n),
            motor_index: Vec::with_capacity(n),
            q_min: vec![],
            q_max: vec![],
            dq_max: vec![],
            effort_limit: vec![],
            stand_q: vec![],
            stand_kp: vec![],
            stand_kd: vec![],
            damping_kd: vec![],
            payloads: vec![],
            transport: cfg.at("transport").cloned().unwrap_or(Value::Null),
            sim: cfg.at("sim").cloned().unwrap_or(Value::Null),
            safety: cfg.at("safety").cloned().unwrap_or(Value::Null),
            hands: cfg.at("hands").cloned().unwrap_or(Value::Null),
            raw: cfg.clone(),
        };
        for (i, j) in joints.iter().enumerate() {
            let name = j.str_or("name", "").to_string();
            if name.is_empty() {
                bail!("joint {i} has no name");
            }
            let req = |k: &str| {
                j.at(k).and_then(as_f64).ok_or_else(|| anyhow!("joint '{name}' missing '{k}'"))
            };
            s.motor_index.push(j.i64_or("motor", i as i64) as usize);
            s.q_min.push(req("q_min")?);
            s.q_max.push(req("q_max")?);
            s.dq_max.push(j.f64_or("dq_max", 30.0));
            s.effort_limit.push(req("effort")?);
            s.stand_q.push(j.f64_or("stand_q", 0.0));
            s.stand_kp.push(req("stand_kp")?);
            s.stand_kd.push(req("stand_kd")?);
            s.damping_kd.push(j.f64_or("damping_kd", 2.0));
            s.joint_names.push(name);
        }
        let mut uniq = s.joint_names.clone();
        uniq.sort();
        uniq.dedup();
        if uniq.len() != n {
            bail!("{}: duplicate joint names", s.name);
        }
        for i in 0..n {
            if s.q_min[i] >= s.q_max[i] {
                bail!("{}: q_min >= q_max for {}", s.name, s.joint_names[i]);
            }
            if s.stand_q[i] < s.q_min[i] || s.stand_q[i] > s.q_max[i] {
                bail!("{}: stand_q outside limits for {}", s.name, s.joint_names[i]);
            }
        }
        if let Some(ps) = cfg.at("payloads").and_then(|p| p.as_sequence()) {
            for p in ps {
                s.payloads.push(Payload {
                    name: p.str_or("name", "payload").to_string(),
                    body: p.str_or("body", "").to_string(),
                    mass: p.f64_or("mass", 0.0),
                    pos: vec3(p.at("pos"), [0.0; 3])?,
                    inertia: vec3(p.at("inertia"), [0.01; 3])?,
                    size: vec3(p.at("size"), [0.08, 0.12, 0.12])?,
                    mesh: p.at("mesh").and_then(|m| m.as_str()).map(String::from),
                });
            }
        }
        Ok(s)
    }

    pub fn load(path: &str) -> Result<Self> {
        Self::from_value(&crate::config::load_yaml(path)?)
    }

    pub fn num_joints(&self) -> usize {
        self.joint_names.len()
    }

    pub fn index_of(&self, name: &str) -> Option<usize> {
        self.joint_names.iter().position(|n| n == name)
    }

    pub fn indices(&self, names: &[String]) -> Result<Vec<usize>> {
        names
            .iter()
            .map(|n| self.index_of(n).ok_or_else(|| anyhow!("{}: unknown joint '{n}'", self.name)))
            .collect()
    }

    pub fn mjcf_path(&self) -> Option<PathBuf> {
        self.sim.at("mjcf").and_then(|m| m.as_str()).map(|m| resolve_path_in(m, &repo_root()))
    }

    pub fn total_payload_mass(&self) -> f64 {
        self.payloads.iter().map(|p| p.mass).sum()
    }

    pub fn safety_f64(&self, key: &str, d: f64) -> f64 {
        self.safety.f64_or(key, d)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_g1_variants() {
        let base = RobotSpec::load("robots/unitree_g1.yaml").unwrap();
        let bp = RobotSpec::load("robots/unitree_g1_backpack.yaml").unwrap();
        assert_eq!(base.num_joints(), 29);
        assert_eq!(bp.joint_names, base.joint_names);
        assert!(base.payloads.is_empty());
        assert_eq!(bp.payloads[0].body, "torso_link");
        assert_eq!(bp.motor_index, (0..29).collect::<Vec<_>>());
        assert_eq!(base.transport.str_or("kind", ""), "unitree_hg");
    }
}
