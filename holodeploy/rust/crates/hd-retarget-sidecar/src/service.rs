//! ZMQ I/O + fixed-rate clock around [`RetargetCore`] (`sidecar.py` `Sidecar`):
//!
//! * SUB skeleton (CONFLATE, RCVHWM 1, latest wins), PUB reference (SNDHWM `sndhwm`,
//!   non-blocking sends);
//! * tick `k` is scheduled at `t0 + k / rate_hz` and published with `frame_index = k`, so
//!   the index advances by exactly 1 per tick, also on ticks that publish nothing; an
//!   overrun of one period or more skips the missed slots (`skipped_slots`);
//! * between deadlines the SUB socket is polled and drained.

use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result};
use serde_json::{json, Value};

use crate::config::{Endpoint, Mode};
use crate::core::{Ik, RetargetCore, TickResult};
use crate::status::StatusFile;
use crate::util::{mono_ns, percentile, process_cpu_s, realtime_s, Log};
use crate::wire::{encode_reference, RefMeta};

pub struct Sidecar<R: Ik> {
    pub core: RetargetCore<R>,
    _ctx: zmq::Context,
    sub: zmq::Socket,
    publ: zmq::Socket,
    status: Option<StatusFile>,
    status_extra: Value,
    stop: &'static AtomicBool,
    log: Log,
    pub frame_index: i64,
    last_retarget_ms: Option<f64>,
}

fn open(sock: &zmq::Socket, ep: &Endpoint) -> Result<()> {
    match ep.mode {
        Mode::Bind => sock.bind(&ep.endpoint),
        Mode::Connect => sock.connect(&ep.endpoint),
    }
    .with_context(|| format!("{} {}", ep.mode.as_str(), ep.endpoint))
}

impl<R: Ik> Sidecar<R> {
    /// Open the sockets (errors: bad endpoint, port in use). `stop` ends [`Self::run`] at
    /// the next tick (set from a signal handler).
    pub fn new(core: RetargetCore<R>, stop: &'static AtomicBool, log: Log) -> Result<Self> {
        let cfg = &core.cfg;
        let ctx = zmq::Context::new();
        let sub = ctx.socket(zmq::SUB)?;
        sub.set_conflate(true)?;
        sub.set_rcvhwm(1)?;
        sub.set_linger(0)?;
        sub.set_subscribe(cfg.skeleton.topic.as_bytes())?;
        let publ = ctx.socket(zmq::PUB)?;
        publ.set_sndhwm(cfg.sndhwm)?;
        publ.set_linger(0)?;
        open(&sub, &cfg.skeleton)?;
        open(&publ, &cfg.reference)?;
        Ok(Sidecar {
            core,
            _ctx: ctx,
            sub,
            publ,
            status: None,
            status_extra: json!({}),
            stop,
            log,
            frame_index: -1,
            last_retarget_ms: None,
        })
    }

    /// Status file + extra fields written with every status update.
    pub fn set_status(&mut self, status: Option<StatusFile>, extra: Value) {
        self.status = status;
        self.status_extra = extra;
    }

    pub fn take_status(&mut self) -> Option<StatusFile> {
        self.status.take()
    }

    /// `ready` / `streaming` / `stale` from the core state.
    pub fn public_state(&self) -> &'static str {
        match self.core.state {
            "idle" => "ready",
            "active" => "streaming",
            _ => "stale",
        }
    }

    pub fn write_status(&mut self, state: Option<&str>) {
        let st = state.unwrap_or(self.public_state()).to_string();
        let recent: Vec<f64> = self
            .core
            .latency_ms
            .iter()
            .rev()
            .take(250)
            .copied()
            .collect();
        let cfg = &self.core.cfg;
        let mut fields = json!({
            "detail": self.core.state,
            "frame_index": self.frame_index,
            "last_retarget_ms": self.last_retarget_ms,
            "retarget_ms_p50_recent": if recent.is_empty() { None } else { Some(percentile(&recent, 50.0)) },
            "retarget_ms_max_recent": recent.iter().copied().reduce(f64::max),
            "counters": self.core.c,
            "skeleton": format!("{} {}", cfg.skeleton.mode.as_str(), cfg.skeleton.endpoint),
            "reference": format!("{} {}", cfg.reference.mode.as_str(), cfg.reference.endpoint),
            "backend": "rust",
        });
        if let (Value::Object(m), Value::Object(extra)) = (&mut fields, &self.status_extra) {
            m.extend(extra.clone());
        }
        if let Some(s) = &mut self.status {
            s.write(&st, fields);
        }
    }

    fn drain(&mut self, timeout_ms: i64) {
        let mut items = [self.sub.as_poll_item(zmq::POLLIN)];
        match zmq::poll(&mut items, timeout_ms.max(0)) {
            Ok(n) if n > 0 && items[0].is_readable() => {}
            _ => return,
        }
        while let Ok(msg) = self.sub.recv_bytes(zmq::DONTWAIT) {
            self.core.on_packet(&msg, mono_ns());
        }
    }

    fn publish(&mut self, k: i64, res: &TickResult) {
        let meta = RefMeta {
            frame_index: k,
            timestamp_realtime: realtime_s(),
            timestamp_monotonic: mono_ns() as f64 * 1e-9,
            retarget_ms: res.retarget_ms,
            source_frame_seq: res.source_frame_seq,
            source_age_ms: res.source_age_ms,
        };
        let pkt = encode_reference(&res.qpos, &meta, self.core.cfg.reference.topic.as_bytes());
        // EAGAIN (no subscriber / HWM reached) drops the frame like the Python sidecar
        if self.publ.send(pkt, zmq::DONTWAIT).is_ok() {
            self.core.c.published += 1;
        }
    }

    /// Run until stopped (or `duration_s`); returns the exit summary.
    pub fn run(&mut self, duration_s: Option<f64>) -> Value {
        let rate_hz = self.core.cfg.rate_hz;
        let log_every_s = self.core.cfg.log_every_s;
        let period_ns = (1e9 / rate_hz).round() as i64;
        let t0 = mono_ns() + period_ns;
        let end_ns = duration_s.map(|d| t0 + (d * 1e9) as i64);
        let mut k: i64 = 0;
        let (cpu0, wall0) = (process_cpu_s(), mono_ns());
        let mut next_log = mono_ns() + (log_every_s * 1e9) as i64;
        let (mut log_pub, mut log_ticks, mut log_calls) = (0u64, 0u64, 0u64);
        let (mut log_cpu, mut log_wall) = (cpu0, wall0);
        self.write_status(Some("ready"));
        let mut last_state = "ready";
        let mut next_status = mono_ns() + 1_000_000_000;
        {
            let c = &self.core.cfg;
            (self.log)(&format!(
                "[retarget] running at {rate_hz} Hz (rust): SUB {} {} '{}' -> PUB {} {} '{}'",
                c.skeleton.mode.as_str(),
                c.skeleton.endpoint,
                c.skeleton.topic,
                c.reference.mode.as_str(),
                c.reference.endpoint,
                c.reference.topic
            ));
        }
        while !self.stop.load(Ordering::SeqCst) {
            let deadline = t0 + k * period_ns;
            if end_ns.is_some_and(|e| deadline >= e) {
                break;
            }
            loop {
                let now = mono_ns();
                if now >= deadline || self.stop.load(Ordering::SeqCst) {
                    break;
                }
                // poll in ms granularity (ceil), like the Python sidecar
                self.drain((deadline - now + 999_999) / 1_000_000);
            }
            let late = (mono_ns() - deadline) / period_ns;
            if late >= 1 {
                self.core.c.skipped_slots += late as u64;
                k += late;
            }
            self.drain(0);
            let res = self.core.tick(mono_ns());
            self.frame_index = k;
            if let Some(res) = res {
                self.last_retarget_ms = Some(res.retarget_ms);
                self.publish(k, &res);
            }
            k += 1;
            let st = self.public_state();
            let now = mono_ns();
            if st != last_state || now >= next_status {
                self.write_status(Some(st));
                last_state = st;
                next_status = now + 1_000_000_000;
            }
            if now >= next_log {
                let c = &self.core.c;
                let (cpu, wall) = (process_cpu_s(), mono_ns());
                let n = (c.retarget_calls - log_calls) as usize;
                let lat: Vec<f64> = self.core.latency_ms.iter().rev().take(n).copied().collect();
                let (p50, max) = if lat.is_empty() {
                    (0.0, 0.0)
                } else {
                    (
                        percentile(&lat, 50.0),
                        lat.iter().copied().fold(f64::MIN, f64::max),
                    )
                };
                (self.log)(&format!(
                    "[retarget] {} idx={} pub={}/{} rx={} new={} bad={} err={} nan={} resets={} skip={} \
                     ik p50={p50:.3} max={max:.3} ms cpu={:.0}%",
                    self.core.state,
                    k - 1,
                    c.published - log_pub,
                    c.ticks - log_ticks,
                    c.rx,
                    c.new_frames,
                    c.bad,
                    c.retarget_errors,
                    c.nonfinite,
                    c.resets,
                    c.skipped_slots,
                    100.0 * (cpu - log_cpu) / ((wall - log_wall) as f64 * 1e-9)
                ));
                (log_pub, log_ticks, log_calls) = (c.published, c.ticks, c.retarget_calls);
                (log_cpu, log_wall) = (cpu, wall);
                next_log = wall + (log_every_s * 1e9) as i64;
            }
        }
        let wall_s = (mono_ns() - wall0) as f64 * 1e-9;
        let cpu_s = process_cpu_s() - cpu0;
        json!({
            "counters": self.core.c,
            "retarget_ms": self.core.latency_stats(),
            "wall_s": wall_s,
            "cpu_s": cpu_s,
            "cpu_percent": if wall_s > 0.0 { 100.0 * cpu_s / wall_s } else { 0.0 },
            "last_frame_index": self.frame_index,
        })
    }
}
