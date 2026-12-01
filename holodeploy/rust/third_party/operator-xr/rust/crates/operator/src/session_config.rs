use crate::{CaptureStreamsConfig, SessionError, SessionResult, VideoFeedConfig};
use serde::{Deserialize, Serialize};
use std::net::IpAddr;

/// Adapter-free SDK configuration. Defaults match the existing Python SDK.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BridgeConfig {
    pub name: String,
    pub pose_port: u16,
    pub discovery_port: u16,
    pub pose_udp_port: u16,
    pub telemetry_port: u16,
    #[serde(deserialize_with = "discovery_targets")]
    pub discovery_unicast_targets: Vec<IpAddr>,
    pub streams: Vec<String>,
    pub video_feeds: Vec<VideoFeedConfig>,
    pub capture_streams: Option<CaptureStreamsConfig>,
    pub media_up_port: u16,
    pub media_down_port: u16,
}
impl Default for BridgeConfig {
    fn default() -> Self {
        Self {
            name: "pyoperator".into(),
            pose_port: 63901,
            discovery_port: 63900,
            pose_udp_port: 63902,
            telemetry_port: 63903,
            discovery_unicast_targets: vec![],
            streams: xr_bridge::config::default_xr_streams(),
            video_feeds: vec![],
            capture_streams: None,
            media_up_port: 63905,
            media_down_port: 63906,
        }
    }
}
impl BridgeConfig {
    pub fn validate(&self) -> SessionResult<()> {
        xr_bridge::config::validate_xr_streams(&self.streams)
            .map_err(|e| SessionError::invalid(e.to_string()))?;
        xr_bridge::config::validate_video_feeds(&self.video_feeds)
            .map_err(|e| SessionError::invalid(e.to_string()))?;
        if let Some(capture) = &self.capture_streams {
            capture.validate().map_err(SessionError::invalid)?;
        }
        Ok(())
    }
    pub(crate) fn into_bridge(self) -> xr_bridge::config::BridgeConfig {
        xr_bridge::config::BridgeConfig {
            name: self.name,
            pose_port: self.pose_port,
            discovery_port: self.discovery_port,
            pose_udp_port: self.pose_udp_port,
            telemetry_port: self.telemetry_port,
            discovery_unicast_targets: self.discovery_unicast_targets,
            xr_streams: self.streams,
            video: crate::VideoConfig {
                feeds: self.video_feeds,
            },
            capture_streams: self.capture_streams,
            media_up_port: self.media_up_port,
            media_down_port: self.media_down_port,
            ..Default::default()
        }
    }
}

fn discovery_targets<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<IpAddr>, D::Error> {
    Vec::<String>::deserialize(deserializer)?
        .into_iter()
        .map(|s| {
            s.parse().map_err(|e| {
                serde::de::Error::custom(format!("invalid discovery target {s:?}: {e}"))
            })
        })
        .collect()
}
