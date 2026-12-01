//! cxx bridge to the C++ shim (`src/shim.{h,cc}`) around the Unitree SDK2.

#[cxx::bridge(namespace = "hd_unitree")]
pub mod bridge {
    /// Full copy of one `unitree_hg::msg::dds_::LowState_` (motor order, 35 motors).
    #[derive(Clone, Copy, Debug)]
    pub struct LowStatePod {
        pub version: [u32; 2],
        pub mode_pr: u8,
        pub mode_machine: u8,
        pub tick: u32,
        pub imu_quat: [f32; 4],
        pub imu_gyro: [f32; 3],
        pub imu_acc: [f32; 3],
        pub imu_rpy: [f32; 3],
        pub imu_temperature: i16,
        pub motor_mode: [u8; 35],
        pub q: [f32; 35],
        pub dq: [f32; 35],
        pub ddq: [f32; 35],
        pub tau_est: [f32; 35],
        /// `temperature[2 * m + k]`
        pub temperature: [i16; 70],
        pub vol: [f32; 35],
        /// `sensor[2 * m + k]`
        pub sensor: [u32; 70],
        pub motorstate: [u32; 35],
        /// `motor_reserve[4 * m + k]`
        pub motor_reserve: [u32; 140],
        pub wireless_remote: [u8; 40],
        pub reserve: [u32; 4],
        pub crc: u32,
        /// CRC recomputed on arrival matches `crc`.
        pub crc_ok: bool,
        /// CLOCK_MONOTONIC arrival time.
        pub stamp_ns: i64,
        /// CLOCK_MONOTONIC arrival of the first sample carrying this `tick` (a board
        /// whose tick stopped keeps this value while samples keep arriving).
        pub tick_stamp_ns: i64,
        /// 1, 2, ... per accepted sample (0 = none).
        pub seq: u64,
    }

    /// `LowCmd_` content in motor order (reserve fields are always zero).
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct LowCmdPod {
        pub mode: [u8; 35],
        pub q: [f32; 35],
        pub dq: [f32; 35],
        pub tau: [f32; 35],
        pub kp: [f32; 35],
        pub kd: [f32; 35],
        pub mode_pr: u8,
        pub mode_machine: u8,
    }

    /// `unitree_hg::msg::dds_::BmsState_` fields used by the guard (units as sent by
    /// the BMS; `cell_vol` is believed to be mV, `soc` is %).
    #[derive(Clone, Copy, Debug)]
    pub struct BmsPod {
        pub soc: u8,
        pub soh: u8,
        pub current: i32,
        pub bmsvoltage: [u32; 3],
        pub cell_vol: [u16; 40],
        pub temperature: [i16; 12],
        pub cycle: u16,
        /// CLOCK_MONOTONIC arrival time.
        pub stamp_ns: i64,
        /// 1, 2, ... per sample (0 = none).
        pub seq: u64,
    }

    unsafe extern "C++" {
        include!("hd-hal-unitree/src/shim.h");

        type Hal;

        fn new_hal(domain_id: i32, nic: &str) -> Result<UniquePtr<Hal>>;
        fn start_subscriber(self: &Hal, topic: &str, check_crc: bool) -> Result<()>;
        fn start_publisher(self: &Hal, topic: &str) -> Result<()>;
        fn stop_subscriber(self: &Hal);
        fn stop_publisher(self: &Hal);
        fn poll_state(self: &Hal, out: &mut LowStatePod) -> u64;
        fn crc_errors(self: &Hal) -> u64;
        fn received(self: &Hal) -> u64;
        fn mode_machine(self: &Hal) -> i32;
        fn last_stamp_ns(self: &Hal) -> i64;
        fn fill_command(self: &Hal, cmd: &LowCmdPod) -> Result<()>;
        fn publish(self: &Hal) -> bool;
        fn check_mode(self: &Hal, timeout_s: f32) -> Result<String>;
        fn release_mode(self: &Hal) -> Result<i32>;
        fn start_lowcmd_monitor(self: &Hal, topic: &str) -> Result<()>;
        fn lowcmd_seen(self: &Hal) -> u64;
        fn last_lowcmd(self: &Hal, out: &mut LowCmdPod) -> bool;
        fn lowcmd_foreign(self: &Hal) -> u64;
        fn start_bms_subscriber(self: &Hal, topic: &str) -> Result<()>;
        fn poll_bms(self: &Hal, out: &mut BmsPod) -> u64;
        /// TEST ONLY: fake-robot lowstate publisher (see `fake::LowStatePublisher`).
        fn start_lowstate_publisher(self: &Hal, topic: &str) -> Result<()>;
        fn publish_lowstate(self: &Hal, st: &LowStatePod) -> bool;

        type Tts;

        fn new_tts(domain_id: i32, nic: &str, timeout_s: f32) -> Result<UniquePtr<Tts>>;
        fn say(self: &Tts, text: &str, speaker_id: i32) -> i32;
        fn set_volume(self: &Tts, volume: u8) -> i32;

        fn crc32_core(words: &[u32]) -> u32;
        fn lowcmd_crc(cmd: &LowCmdPod) -> u32;
        fn lowstate_crc(st: &LowStatePod) -> u32;
        fn monotonic_now_ns() -> i64;
        fn sizeof_lowcmd() -> u32;
        fn sizeof_lowstate() -> u32;
    }
}

// SAFETY: the shim's `Hal` is internally synchronised: state is guarded by a mutex /
// atomics, and the command path (fill_command/publish) is only driven by the single
// writer thread owned by `UnitreeHg`.
unsafe impl Send for bridge::Hal {}
unsafe impl Sync for bridge::Hal {}
// SAFETY: `Tts` is only used from the announcer's worker thread (moved there once).
unsafe impl Send for bridge::Tts {}

impl Default for bridge::LowStatePod {
    fn default() -> Self {
        Self {
            version: [0; 2],
            mode_pr: 0,
            mode_machine: 0,
            tick: 0,
            imu_quat: [0.0; 4],
            imu_gyro: [0.0; 3],
            imu_acc: [0.0; 3],
            imu_rpy: [0.0; 3],
            imu_temperature: 0,
            motor_mode: [0; 35],
            q: [0.0; 35],
            dq: [0.0; 35],
            ddq: [0.0; 35],
            tau_est: [0.0; 35],
            temperature: [0; 70],
            vol: [0.0; 35],
            sensor: [0; 70],
            motorstate: [0; 35],
            motor_reserve: [0; 140],
            wireless_remote: [0; 40],
            reserve: [0; 4],
            crc: 0,
            crc_ok: false,
            stamp_ns: 0,
            tick_stamp_ns: 0,
            seq: 0,
        }
    }
}

impl Default for bridge::LowCmdPod {
    fn default() -> Self {
        Self {
            mode: [0; 35],
            q: [0.0; 35],
            dq: [0.0; 35],
            tau: [0.0; 35],
            kp: [0.0; 35],
            kd: [0.0; 35],
            mode_pr: 0,
            mode_machine: 0,
        }
    }
}

impl Default for bridge::BmsPod {
    fn default() -> Self {
        Self {
            soc: 0,
            soh: 0,
            current: 0,
            bmsvoltage: [0; 3],
            cell_vol: [0; 40],
            temperature: [0; 12],
            cycle: 0,
            stamp_ns: 0,
            seq: 0,
        }
    }
}
