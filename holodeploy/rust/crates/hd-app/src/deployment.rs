//! Pure deployment graph resolution: no drivers, models, sockets or processes.
use anyhow::{anyhow, bail, Result};
use hd_core::config::ValueExt;
use serde_json::{json, Value as Json};
use serde_yaml::Value;

#[derive(Debug, Clone)]
pub struct DeploymentPlan {
    pub value: Json,
}

impl DeploymentPlan {
    /// Resolve the existing launcher environment into the same profile graph.
    /// Environment reading has no hardware, filesystem, or network side effects.
    pub fn for_launch(cfg: &Value) -> Result<Self> {
        let env = std::env::vars().collect::<std::collections::BTreeMap<_, _>>();
        Self::with_launch_overrides(cfg, &env)
    }

    pub fn with_launch_overrides(
        cfg: &Value,
        env: &std::collections::BTreeMap<String, String>,
    ) -> Result<Self> {
        let mut cfg = cfg.clone();
        let mut overrides = vec![];
        for (var, key) in [
            ("HOLODEPLOY_RETARGET_CONFIG", "retarget.config"),
            ("HOLODEPLOY_COLLECT_CONFIG", "collection.config"),
            ("HOLODEPLOY_HAND_CONFIG", "collection.hand"),
        ] {
            if let Some(value) = env.get(var).filter(|s| !s.is_empty()) {
                overrides.push(format!("{key}={}", serde_json::to_string(value)?));
            }
        }
        for (var, key) in [
            ("HOLODEPLOY_RETARGET", "retarget.enabled"),
            ("HOLODEPLOY_COLLECT", "collection.enabled"),
        ] {
            if let Some(value) = env.get(var) {
                if let Some(enabled) = mode(value, var)? {
                    overrides.push(format!("{key}={enabled}"));
                    if var == "HOLODEPLOY_COLLECT" && enabled {
                        overrides.push("collection.required=true".into());
                    }
                }
            }
        }
        let unified = env
            .get("HOLODEPLOY_UNIFIED_MODE")
            .map(String::as_str)
            .unwrap_or("");
        match unified {
            "record" => {
                overrides.push("collection.enabled=true".into());
                overrides.push("collection.required=true".into());
            }
            "run" => {
                overrides.push("collection.enabled=false".into());
                overrides.push("deployment.hands_only=true".into());
            }
            "" => {}
            _ => bail!("HOLODEPLOY_UNIFIED_MODE must be run|record"),
        }
        let hand_mode = mode(
            env.get("HOLODEPLOY_HAND")
                .map(String::as_str)
                .unwrap_or("auto"),
            "HOLODEPLOY_HAND",
        )?;
        if hand_mode == Some(false) {
            overrides.push("collection.hand=\"\"".into());
        } else if hand_mode == Some(true)
            && cfg
                .at("collection.hand")
                .and_then(Value::as_str)
                .unwrap_or("")
                .is_empty()
            && !env
                .get("HOLODEPLOY_HAND_CONFIG")
                .is_some_and(|s| !s.is_empty())
        {
            overrides.push("collection.hand=\"configs/hand/revo2.yaml\"".into());
        }
        cfg = hd_core::config::apply_overrides(&cfg, &overrides)?;
        let mut plan = Self::from_config(&cfg)?;
        if let Some(reference) = env.get("HD_TELEOP_REFERENCE_STREAM") {
            plan.value["decisions"]["teleop_reference_endpoint"] = json!(reference);
        }
        plan.value["launch_overrides"] = json!(overrides);
        Ok(plan)
    }

    pub fn from_config(cfg: &Value) -> Result<Self> {
        crate::check_actuation_policy(cfg, false)?;
        crate::validate_profile_composition(cfg)?;
        let controller = cfg
            .at("controller")
            .ok_or_else(|| anyhow!("profile has no controller"))?;
        let kind = controller.str_or("kind", "");
        if kind.is_empty() {
            bail!("controller.kind is required");
        }
        let robot = cfg
            .at("robot")
            .ok_or_else(|| anyhow!("profile has no robot"))?;
        let robot_name = robot.str_or("name", "");
        let robot_family = robot.str_or("family", "");
        if let Some(compatible) = controller
            .at("compatible_robots")
            .and_then(Value::as_sequence)
        {
            if !compatible.is_empty()
                && !compatible
                    .iter()
                    .any(|v| v.as_str() == Some(robot_name) || v.as_str() == Some(robot_family))
            {
                bail!("controller '{kind}' is not compatible with robot '{robot_name}'");
            }
        }
        let mut brains = vec![];
        let mut dependencies = vec![];
        let mut endpoints = vec![];
        let mut references = vec![];
        let mut needs_retarget = false;
        if let Some(sources) = cfg.at("sources").and_then(Value::as_mapping) {
            for (name, source) in sources {
                if source.is_null() {
                    continue;
                }
                let name = name
                    .as_str()
                    .ok_or_else(|| anyhow!("source name must be a string"))?;
                let source_kind = source.str_or("kind", "");
                if source_kind.is_empty() {
                    bail!("source '{name}' has no kind");
                }
                let operator = if source_kind == "operator_xr" {
                    Some(source)
                } else if source_kind == "supermimic_live" {
                    source.at("operator").filter(|value| !value.is_null())
                } else {
                    None
                };
                let holo = operator.is_some_and(|value| value.str_or("mode", "sonic") == "holomotion");
                if holo {
                    needs_retarget = true;
                }
                if let Some(operator) = operator {
                    dependencies.push("operator-xr");
                    if holo && operator.str_or("holomotion.reference_mode", "connect") == "connect" {
                        references.push(
                            operator
                                .str_or("holomotion.reference_endpoint", "tcp://127.0.0.1:6002")
                                .to_string(),
                        );
                    }
                }
                let role = source.str_or(
                    "role",
                    if source_kind == "policy_client" {
                        "policy"
                    } else {
                        "human"
                    },
                );
                if let Some(items) = source
                    .at("deployment.dependencies")
                    .and_then(Value::as_sequence)
                {
                    for dep in items {
                        dependencies.push(dep.as_str().ok_or_else(|| {
                            anyhow!("source deployment.dependencies needs strings")
                        })?);
                    }
                }
                brains.push(json!({"id":name,"kind":source_kind,"role":role,"config":source}));
                collect_endpoints(source, &format!("sources.{name}"), &mut endpoints);
            }
        }
        for node in [cfg.at("deployment"), controller.at("deployment")]
            .into_iter()
            .flatten()
        {
            if let Some(items) = node.at("dependencies").and_then(Value::as_sequence) {
                for dep in items {
                    dependencies.push(
                        dep.as_str()
                            .ok_or_else(|| anyhow!("deployment.dependencies needs strings"))?,
                    );
                }
            }
        }
        references.sort();
        references.dedup();
        let retarget = cfg
            .at("retarget.enabled")
            .map(|_| cfg.bool_or("retarget.enabled", false))
            .unwrap_or(needs_retarget);
        let collection = cfg.bool_or("collection.enabled", false);
        let hand = cfg
            .at("collection.hand")
            .map(|v| v.as_str().unwrap_or(""))
            .unwrap_or("configs/hand/revo2.yaml");
        let hand_enabled = !hand.is_empty();
        let has_human_stream = brains
            .iter()
            .any(|b| matches!(b["kind"].as_str(), Some("operator_xr" | "sonic_zmq"))
                || (b["kind"] == "supermimic_live" && b["config"]["operator"].is_object()));
        let external_latent = brains.iter().any(|b| {
            b["kind"] == "policy_client"
                && b["config"]["action_spec"]["schema"] == hd_core::SONIC_LATENT_SCHEMA
        });
        // Only an explicitly selected collection config contributes overrides.
        // The generic Thor template remains a default, not an implicit XR dependency.
        let collection_cfg = if collection && !cfg.bool_or("deployment.hands_only", false) {
            if let Some(path) = cfg.at("collection.config").and_then(Value::as_str) {
                hd_core::config::load_profile(path, &[])?
            } else {
                Value::Null
            }
        } else {
            Value::Null
        };
        let teleop_required = cfg
            .at("collection.teleop_stream.required")
            .map(|_| cfg.bool_or("collection.teleop_stream.required", has_human_stream))
            .unwrap_or_else(|| collection_cfg.bool_or("teleop_stream.required", has_human_stream));
        let default_label = if kind == "sonic" && (has_human_stream || !external_latent) {
            "encoder_demo"
        } else {
            "executed_actions"
        };
        let label_mode = cfg.str_or(
            "collection.label_mode",
            collection_cfg.str_or("provenance.extra.label_mode", default_label),
        );
        if !matches!(label_mode, "encoder_demo" | "executed_actions") {
            bail!("collection.label_mode must be encoder_demo|executed_actions");
        }
        if label_mode == "encoder_demo" && kind != "sonic" {
            bail!("collection.label_mode=encoder_demo requires a SONIC encoder controller");
        }
        let require_encoder = label_mode == "encoder_demo";
        let hand_receiver = cfg
            .at("command_routing.hands")
            .filter(|v| !v.is_null())
            .map(|route| {
                json!({"command_source":"zmq","endpoint":route.str_or("endpoint",""),
                "bind":!route.bool_or("bind",true),"require_deadline":true})
            });
        let guard_mode = crate::guard_mode(cfg)?;
        let mut components = vec![];
        let mut external_ids = vec![];
        for brain in &brains {
            if brain["kind"] == "policy_client" {
                let id = format!("brain:{}", brain["id"].as_str().unwrap_or(""));
                external_ids.push(id.clone());
                components.push(json!({"id":id,"kind":"external_brain","managed":false,
                    "endpoint":brain["config"]["endpoint"].as_str().unwrap_or("tcp://localhost:5600"),"config":brain["config"],
                    "readiness":{"protocol":brain["config"]["protocol"].as_str().unwrap_or(if brain["config"]["action_spec"].is_null() {"holodeploy.policy/1"}else{"holodeploy.policy/2"}),
                        "action_contract":brain["config"]["action_spec"],"check":"handshake, reset acknowledgement and fresh valid chunk",
                        "enforced_by":"policy_client"}}));
            }
        }
        if let Some(observation) = cfg.at("observation").filter(|v| !v.is_null()) {
            let mut requested_cameras: Vec<&str> = brains
                .iter()
                .filter(|b| b["kind"] == "policy_client")
                .filter_map(|b| b["config"]["cameras"].as_array())
                .flatten()
                .filter_map(Json::as_str)
                .collect();
            requested_cameras.sort_unstable();
            requested_cameras.dedup();
            external_ids.push("observation".into());
            components.push(json!({"id":"observation","kind":"external_sensor_stream","managed":false,
                "config":observation,"endpoint":observation.at("endpoint"),
                "readiness":{"protocol":"holodeploy.observation/1","cameras":requested_cameras,
                    "declared_cameras":observation.at("cameras"),
                    "max_age_s":observation.f64_or("max_age_s",0.2),
                    "check":"fresh same-boot stamped images for every requested camera","enforced_by":"policy_client"}}));
        }
        let mut start = vec![];
        if retarget {
            dependencies.push("holoretarget");
            start.push("retarget");
            components.push(json!({"id":"retarget","kind":"retarget","config":cfg.str_or("retarget.config","configs/retarget/holoretarget.yaml"),"depends_on":[],"readiness":"status file ready|streaming|stale"}));
        }
        if guard_mode == "process" {
            start.push("guard");
            components.push(json!({"id":"guard","kind":"independent_guard","config":cfg.at("guard"),"depends_on":[],"readiness":"guard IPC state","owns_hardware_writer":true}));
        }
        let runtime_deps: Vec<String> = start
            .iter()
            .map(|s| (*s).to_string())
            .chain(external_ids)
            .collect();
        start.push("runtime");
        components.push(json!({"id":"runtime","kind":"control_runtime","config":cfg.at("runtime"),"depends_on":runtime_deps,"readiness":"robot FSM available"}));
        let hands_only = cfg.bool_or("deployment.hands_only", false);
        if collection || hands_only {
            if hand_enabled {
                start.push("hand");
                components.push(json!({"id":"hand","kind":"hand","config":hand,"depends_on":["runtime"],"readiness":"hand identity and state checks"}));
            }
            if !hands_only {
                start.push("collector");
                components.push(json!({"id":"collector","kind":"collection","config":cfg.str_or("collection.config","configs/collect/thor_collect.yaml"),"depends_on":if hand_enabled {vec!["runtime","hand"]} else {vec!["runtime"]},"readiness":"collector configuration and device checks"}));
            }
        }
        let stop: Vec<_> = start.iter().rev().copied().collect();
        let mut requirements = vec![];
        if crate::hal_kind(cfg) == "unitree_hg" {
            requirements.push("unitree-sdk2");
        }
        if dependencies.contains(&"operator-xr") {
            requirements.push("operator-xr");
        }
        if retarget {
            requirements.push("retarget implementation (python or rust)");
        }
        let providers = controller.str_or("providers", "cpu");
        if providers.contains("tensorrt") {
            requirements.push("tensorrt");
        }
        if providers.contains("cuda") {
            requirements.push("cuda");
        }
        dependencies.sort();
        dependencies.dedup();
        collect_endpoints(
            cfg.at("robot_stream").unwrap_or(&Value::Null),
            "robot_stream",
            &mut endpoints,
        );
        collect_endpoints(
            cfg.at("observation").unwrap_or(&Value::Null),
            "observation",
            &mut endpoints,
        );
        collect_endpoints(
            cfg.at("command_routing").unwrap_or(&Value::Null),
            "command_routing",
            &mut endpoints,
        );
        if cfg.bool_or("episode_server.enabled", true) {
            endpoints.push(json!({"owner":"runtime","field":"episode_server.port","value":cfg.i64_or("episode_server.port",18080)}));
        }
        let assets: Vec<Json> = crate::composition::asset_manifests(cfg)?.into_iter()
            .map(|(owner, manifest)| json!({"owner":owner,"manifest":manifest,"verified":false,
                "verification_owner":if manifest.location == hd_core::AssetLocation::Local {"application"} else {"external_brain"}})).collect();
        let mut models = vec![];
        // HoldController advertises no weights, even when switching an inherited
        // SONIC profile leaves model_dir/planner keys in the composed config.
        if kind != "hold" {
            collect_models(controller, "controller", &mut models);
        }
        if kind == "supermimic_session" {
            for entry in hd_controllers::session::entries(controller)? {
                collect_models(&entry.controller, &format!("controller.policies.{}", entry.id), &mut models);
            }
        }
        if kind == "sonic" {
            let dir = controller
                .at("model_dir")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow!("SONIC config needs `model_dir`"))?;
            for model in &mut models {
                if model["field"] == "controller.planner.model" {
                    model["sha256"] = json!(controller.at("sha256.planner"));
                }
            }
            let model_dir = hd_core::config::resolve_path(dir);
            for (file, key) in [
                ("model_encoder.onnx", "encoder"),
                ("model_decoder.onnx", "decoder"),
                ("observation_config.yaml", "observation_config"),
            ] {
                // Match SonicConfig::path_or: explicit PathBuf strings win;
                // only default filenames are joined to the resolved model_dir.
                let path = controller
                    .at(key)
                    .and_then(Value::as_str)
                    .map(String::from)
                    .unwrap_or_else(|| model_dir.join(file).display().to_string());
                models.push(json!({"field":format!("controller.{key}"),"path":path,
                    "sha256":controller.at(&format!("sha256.{key}"))}));
            }
        }
        Ok(Self {
            value: json!({
                "schema":"holodeploy.deployment_plan/2",
                "model_assets":assets,
                "profile":cfg.at("_source"),
                "arbitration":cfg.at("arbiter"),
                "robot":{"name":robot_name,"family":robot_family},
                "brain":brains,
                "controller":{"kind":kind,"name":controller.str_or("name",kind),"config":controller,"models":models},
                "hal":{"kind":crate::hal_kind(cfg),"config":cfg.at("hal")},
                "observation":cfg.at("observation"),
            "action_adapters":cfg.at("action_adapters"),
            "command_routing":cfg.at("command_routing"),
                "safety":{"real":crate::is_real_robot(cfg),"shadow":crate::is_shadow(cfg),"actuating":crate::is_actuating(cfg),"guard_mode":guard_mode,"requires_operator_authorization":crate::is_actuating(cfg),"model_pins_verified":false},
                "components":components,"start_order":start,"stop_order":stop,
                "endpoints":endpoints,"dependencies":dependencies,
                "platform":{"requirements":requirements,"overrides":cfg.at("deployment.platform")},
                "decisions":{
                    "retarget":{"enabled":retarget,"config":cfg.str_or("retarget.config","configs/retarget/holoretarget.yaml")},
                    "collection":{"enabled":collection,"required":cfg.bool_or("collection.required",false),"config":cfg.str_or("collection.config","configs/collect/thor_collect.yaml"),"hand":hand,"hand_enabled":hand_enabled,"hands_only":hands_only,"robot_stream":cfg.bool_or("robot_stream.enabled",false),
                        "teleop_stream_required":teleop_required,"label_mode":label_mode,
                        "require_sonic_token":require_encoder,"require_batch_manifest":require_encoder,
                        "external_sonic_latent":external_latent,"hand_receiver":hand_receiver},
                    "teleop_reference_endpoint":if references.len() == 1 {references.first()} else {None},
                    "teleop_reference_endpoints":references
                }
            }),
        })
    }

    /// Only fixed assignment names and POSIX-quoted values reach shell launchers.
    pub fn shell(&self) -> String {
        let d = &self.value["decisions"];
        let fields = [
            ("DP_RETARGET_ENABLED", d["retarget"]["enabled"].to_string()),
            ("DP_RETARGET_CONFIG", text(&d["retarget"]["config"])),
            ("DP_COLLECT_ENABLED", d["collection"]["enabled"].to_string()),
            (
                "DP_COLLECT_REQUIRED",
                d["collection"]["required"].to_string(),
            ),
            ("DP_COLLECT_CONFIG", text(&d["collection"]["config"])),
            ("DP_COLLECT_HAND", text(&d["collection"]["hand"])),
            (
                "DP_TELEOP_REQUIRED",
                d["collection"]["teleop_stream_required"].to_string(),
            ),
            ("DP_LABEL_MODE", text(&d["collection"]["label_mode"])),
            (
                "DP_REQUIRE_SONIC_TOKEN",
                d["collection"]["require_sonic_token"].to_string(),
            ),
            (
                "DP_REQUIRE_BATCH_MANIFEST",
                d["collection"]["require_batch_manifest"].to_string(),
            ),
            (
                "DP_HAND_COMMAND_SOURCE",
                text(&d["collection"]["hand_receiver"]["command_source"]),
            ),
            (
                "DP_HAND_COMMAND_ENDPOINT",
                text(&d["collection"]["hand_receiver"]["endpoint"]),
            ),
            (
                "DP_HAND_COMMAND_BIND",
                d["collection"]["hand_receiver"]["bind"]
                    .as_bool()
                    .unwrap_or(false)
                    .to_string(),
            ),
            (
                "DP_HAND_ENABLED",
                d["collection"]["hand_enabled"].to_string(),
            ),
            (
                "DP_ROBOT_STREAM",
                d["collection"]["robot_stream"].to_string(),
            ),
            (
                "DP_REFERENCE_ENDPOINT",
                text(&d["teleop_reference_endpoint"]),
            ),
            (
                "DP_REFERENCE_COUNT",
                d["teleop_reference_endpoints"]
                    .as_array()
                    .map_or(0, Vec::len)
                    .to_string(),
            ),
        ];
        fields
            .iter()
            .map(|(k, v)| format!("{k}={}\n", shell_quote(v)))
            .collect()
    }
}
fn mode(value: &str, key: &str) -> Result<Option<bool>> {
    match value.to_lowercase().as_str() {
        "auto" => Ok(None),
        "on" | "true" | "1" => Ok(Some(true)),
        "off" | "false" | "0" => Ok(Some(false)),
        _ => bail!("{key} must be auto|on|off, got {value:?}"),
    }
}
fn text(v: &Json) -> String {
    v.as_str().unwrap_or("").to_string()
}
fn shell_quote(v: &str) -> String {
    format!("'{}'", v.replace('\'', "'\"'\"'"))
}
fn collect_endpoints(cfg: &Value, prefix: &str, out: &mut Vec<Json>) {
    if let Some(m) = cfg.as_mapping() {
        for (key, v) in m {
            if let Some(key) = key.as_str() {
                let field = format!("{prefix}.{key}");
                if (key.contains("endpoint") || key == "port")
                    && !v.is_mapping()
                    && !v.is_sequence()
                {
                    out.push(json!({"field":field,"value":v}));
                }
                collect_endpoints(v, &field, out);
            }
        }
    }
}
fn collect_models(cfg: &Value, prefix: &str, out: &mut Vec<Json>) {
    if let Some(m) = cfg.as_mapping() {
        for (key, v) in m {
            if let Some(key) = key.as_str() {
                let field = format!("{prefix}.{key}");
                if matches!(key, "model" | "engine" | "onnx") && v.as_str().is_some() {
                    out.push(json!({"field":field,"path":hd_core::config::resolve_path(v.as_str().unwrap()).display().to_string(),"sha256":cfg.at("sha256")}));
                }
                collect_models(v, &field, out);
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn config(s: &str) -> Value {
        let mut cfg: Value = serde_yaml::from_str(s).unwrap();
        cfg["robot"] =
            hd_core::config::load_profile("robots/unitree_g1_backpack.yaml", &[]).unwrap();
        cfg
    }
    fn plan(s: &str) -> DeploymentPlan {
        DeploymentPlan::from_config(&config(s)).unwrap()
    }
    #[test]
    fn pure_plan_never_opens_devices_or_models() {
        let p = plan("controller: {kind: hold, model: /missing/model.onnx}\nhal: {kind: 'null'}\nsources: {brain: {kind: policy_client, endpoint: 'tcp://invalid:1'}}");
        assert_eq!(p.value["controller"]["kind"], "hold");
        assert_eq!(p.value["brain"][0]["id"], "brain");
        assert!(p.value["dependencies"].as_array().unwrap().is_empty());
        assert_eq!(p.value["safety"]["model_pins_verified"], false);
    }
    #[test]
    fn source_dependencies_follow_source_configuration() {
        let p = plan("controller: {kind: holomotion_motion, name: arbitrary_name}\nhal: {kind: 'null'}\nsources: {xr: {kind: operator_xr, mode: holomotion}}");
        assert_eq!(p.value["decisions"]["retarget"]["enabled"], true);
        assert!(p.value["dependencies"]
            .as_array()
            .unwrap()
            .contains(&json!("operator-xr")));
        for kind in ["hold", "custom"] {
            let p = plan(&format!("controller: {{kind: {kind}, capabilities: {{inputs: [], accepts_legacy: true}}}}\nhal: {{kind: 'null'}}"));
            assert_eq!(p.value["decisions"]["retarget"]["enabled"], false);
            assert!(p.value["dependencies"].as_array().unwrap().is_empty());
        }
        let p = plan("controller: {kind: sonic, model_dir: models/sonic_v1_1}\nhal: {kind: 'null'}\nsources: {xr: {kind: operator_xr, mode: sonic}}");
        assert_eq!(p.value["decisions"]["retarget"]["enabled"], false);
        assert!(p.value["dependencies"]
            .as_array()
            .unwrap()
            .contains(&json!("operator-xr")));
    }
    #[test]
    fn explicit_disable_and_platform_preserve_semantics() {
        let base = "controller: {kind: holomotion_motion}\nhal: {kind: 'null'}\nretarget: {enabled: false}\nsources: {xr: {kind: operator_xr, mode: holomotion}}";
        let a = plan(base);
        let b = plan(&format!(
            "{base}\ndeployment: {{platform: {{container: jp5}}}}"
        ));
        assert_eq!(a.value["decisions"], b.value["decisions"]);
        assert_eq!(a.value["start_order"], b.value["start_order"]);
        assert_eq!(a.value["decisions"]["retarget"]["enabled"], false);
    }
    #[test]
    fn rejects_bad_composition_before_construction() {
        let missing = config("controller: {}\nhal: {kind: 'null'}");
        assert!(DeploymentPlan::from_config(&missing).is_err());
        let incompatible = config("controller: {kind: hold}\nhal: {kind: 'null'}\nsources: {xr: {kind: operator_xr, mode: holomotion}}");
        assert!(DeploymentPlan::from_config(&incompatible).is_err());
    }
    #[test]
    fn shell_values_cannot_execute_profile_text() {
        assert_eq!(
            shell_quote("x'$(touch unexpected-file)"),
            "'x'\"'\"'$(touch unexpected-file)'"
        );
    }
    #[test]
    fn launch_overrides_share_run_record_and_hand_semantics() {
        let cfg = config("controller: {kind: hold}\nhal: {kind: 'null'}\ncollection: {hand: ''}");
        let env = std::collections::BTreeMap::from([
            ("HOLODEPLOY_UNIFIED_MODE".into(), "run".into()),
            ("HOLODEPLOY_RETARGET".into(), "on".into()),
            ("HOLODEPLOY_HAND".into(), "on".into()),
            (
                "HOLODEPLOY_HAND_CONFIG".into(),
                "/site/pinned-hand.json".into(),
            ),
        ]);
        let p = DeploymentPlan::with_launch_overrides(&cfg, &env).unwrap();
        assert_eq!(p.value["decisions"]["collection"]["enabled"], false);
        assert_eq!(
            p.value["decisions"]["collection"]["hand"],
            "/site/pinned-hand.json"
        );
        assert_eq!(
            p.value["start_order"],
            json!(["retarget", "runtime", "hand"])
        );
        assert_eq!(
            p.value["stop_order"],
            json!(["hand", "runtime", "retarget"])
        );
        let mut env = env;
        env.insert("HOLODEPLOY_UNIFIED_MODE".into(), "record".into());
        let p = DeploymentPlan::with_launch_overrides(&cfg, &env).unwrap();
        assert_eq!(p.value["decisions"]["collection"]["required"], true);
        assert_eq!(
            p.value["start_order"],
            json!(["retarget", "runtime", "hand", "collector"])
        );
    }
    #[test]
    fn forced_hand_mode_with_empty_path_uses_existing_default() {
        let cfg = config("controller: {kind: hold}\nhal: {kind: 'null'}\ncollection: {hand: ''}");
        let env = std::collections::BTreeMap::from([
            ("HOLODEPLOY_HAND".into(), "on".into()),
            ("HOLODEPLOY_HAND_CONFIG".into(), String::new()),
        ]);
        let p = DeploymentPlan::with_launch_overrides(&cfg, &env).unwrap();
        assert_eq!(
            p.value["decisions"]["collection"]["hand"],
            "configs/hand/revo2.yaml"
        );
    }
    #[test]
    fn malformed_launch_modes_fail_before_construction() {
        let cfg = config("controller: {kind: hold}\nhal: {kind: 'null'}");
        for key in [
            "HOLODEPLOY_UNIFIED_MODE",
            "HOLODEPLOY_HAND",
            "HOLODEPLOY_COLLECT",
            "HOLODEPLOY_RETARGET",
        ] {
            let env = std::collections::BTreeMap::from([(key.into(), "oops".into())]);
            assert!(DeploymentPlan::with_launch_overrides(&cfg, &env).is_err());
        }
    }
    #[test]
    fn installed_profiles_resolve_without_model_or_hardware_access() {
        for file in [
            "profiles/real_g1_backpack_holomotion_operator.yaml",
            "profiles/orin_jp5_holomotion_operator.yaml",
        ] {
            let cfg = crate::load_profile(file, &[]).unwrap();
            let p = DeploymentPlan::from_config(&cfg).unwrap();
            assert!(
                !p.value["controller"]["models"]
                    .as_array()
                    .unwrap()
                    .is_empty(),
                "{file}"
            );
            assert_eq!(p.value["safety"]["model_pins_verified"], false);
        }
    }
    #[test]
    fn disabled_collector_does_not_require_its_configuration_file() {
        let cfg = config("controller: {kind: hold}\nhal: {kind: 'null'}\ncollection: {enabled: false, config: /not/present/collect.yaml}");
        let env = std::collections::BTreeMap::from([("HOLODEPLOY_UNIFIED_MODE".into(), "run".into())]);
        let p = DeploymentPlan::with_launch_overrides(&cfg, &env).unwrap();
        assert_eq!(p.value["decisions"]["collection"]["enabled"], false);
    }

    #[test]
    fn explicit_collection_configuration_controls_stream_requirement() {
        let mut cfg =
            crate::load_profile("profiles/real_g1_backpack_holomotion_operator.yaml", &[]).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("collect.yaml");
        std::fs::write(&path, "teleop_stream: {required: false}\n").unwrap();
        cfg = hd_core::config::apply_overrides(
            &cfg,
            &[
                format!("collection.config={}", path.display()),
                "collection.label_mode=executed_actions".into(),
                "collection.enabled=true".into(),
            ],
        )
        .unwrap();
        let p = DeploymentPlan::from_config(&cfg).unwrap();
        let c = &p.value["decisions"]["collection"];
        assert_eq!(c["teleop_stream_required"], false);
        assert_eq!(c["label_mode"], "executed_actions");
        assert_eq!(c["require_sonic_token"], false);
    }
    #[test]
    fn sonic_plan_requires_the_same_model_directory_as_runtime() {
        let cfg = config("controller: {kind: sonic}\nhal: {kind: 'null'}");
        let error = DeploymentPlan::from_config(&cfg).unwrap_err();
        assert!(error.to_string().contains("SONIC config needs `model_dir`"));
    }

    #[test]
    fn sonic_model_overrides_match_path_or_and_keep_planner_pin() {
        let p = plan("controller:\n  kind: sonic\n  model_dir: /missing/model-directory\n  encoder: relative/encoder.onnx\n  decoder: /explicit/decoder.onnx\n  observation_config: relative/observations.yaml\n  planner: {model: /explicit/planner.onnx}\n  sha256: {planner: planner-sha, decoder: dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd}\nhal: {kind: 'null'}");
        let models = p.value["controller"]["models"].as_array().unwrap();
        let path = |field| {
            models.iter().find(|v| v["field"] == field).unwrap()["path"]
                .as_str()
                .unwrap()
        };
        assert_eq!(path("controller.encoder"), "relative/encoder.onnx");
        assert_eq!(path("controller.decoder"), "/explicit/decoder.onnx");
        assert_eq!(
            path("controller.observation_config"),
            "relative/observations.yaml"
        );
        assert_eq!(path("controller.planner.model"), "/explicit/planner.onnx");
        let planner = models
            .iter()
            .find(|v| v["field"] == "controller.planner.model")
            .unwrap();
        assert_eq!(planner["sha256"], "planner-sha");
        let decoder = models
            .iter()
            .find(|v| v["field"] == "controller.decoder")
            .unwrap();
        assert_eq!(
            decoder["sha256"],
            "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"
        );
        let defaults = plan(
            "controller: {kind: sonic, model_dir: /missing/model-directory}\nhal: {kind: 'null'}",
        );
        let models = defaults.value["controller"]["models"].as_array().unwrap();
        assert_eq!(models.len(), 3);
        assert!(models
            .iter()
            .any(|v| v["path"] == "/missing/model-directory/model_encoder.onnx"));
        assert!(models
            .iter()
            .any(|v| v["path"] == "/missing/model-directory/model_decoder.onnx"));
        assert!(models
            .iter()
            .any(|v| v["path"] == "/missing/model-directory/observation_config.yaml"));
    }

    #[test]
    fn custom_model_directory_does_not_imply_sonic_files() {
        let p = plan("controller:\n  kind: custom\n  model_dir: /custom/folder\n  model: /custom/model.onnx\n  engine: /custom/model.engine\n  onnx: /custom/extra.onnx\n  capabilities: {inputs: [], accepts_legacy: true}\nhal: {kind: 'null'}");
        let models = p.value["controller"]["models"].as_array().unwrap();
        assert_eq!(models.len(), 3);
        assert!(models.iter().all(|v| matches!(
            v["field"].as_str(),
            Some("controller.model" | "controller.engine" | "controller.onnx")
        )));
    }
}
