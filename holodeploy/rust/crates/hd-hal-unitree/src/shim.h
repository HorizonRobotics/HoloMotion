// Thin C++ shim over the Unitree SDK2 (unitree_hg LowState_/LowCmd_ over DDS).
//
// Only plain-old-data crosses the Rust boundary (LowStatePod / LowCmdPod, defined
// by the cxx bridge in src/ffi.rs). Threading contract:
//   * the lowstate DDS callback runs on a DDS thread and only copies into a
//     mutex-protected POD (plus an optional CRC check) -- no allocation;
//   * poll_state() may be called from any thread;
//   * fill_command()/publish() must be called from a single writer thread.
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>

#include "rust/cxx.h"

namespace unitree {
namespace robot {
template <typename MSG>
class ChannelPublisher;
template <typename MSG>
class ChannelSubscriber;
namespace b2 {
class MotionSwitcherClient;
}
namespace g1 {
class AudioClient;
}
}  // namespace robot
}  // namespace unitree
namespace unitree_hg {
namespace msg {
namespace dds_ {
class LowState_;
class LowCmd_;
class BmsState_;
}  // namespace dds_
}  // namespace msg
}  // namespace unitree_hg

namespace hd_unitree {

struct LowStatePod;
struct LowCmdPod;
struct BmsPod;

class Hal {
 public:
  Hal();
  ~Hal();

  void start_subscriber(rust::Str topic, bool check_crc) const;
  void start_publisher(rust::Str topic) const;
  void stop_subscriber() const;
  void stop_publisher() const;

  // Copies the latest sample into `out` if its sequence number differs from
  // `out.seq`. Returns the latest sequence number (0 = nothing received yet).
  uint64_t poll_state(LowStatePod& out) const;
  uint64_t crc_errors() const;
  uint64_t received() const;
  // -1 until the first (valid) LowState arrived.
  int32_t mode_machine() const;
  // CLOCK_MONOTONIC arrival time of the latest accepted sample (0 = none).
  int64_t last_stamp_ns() const;

  // Writer thread only: encode `cmd` into the cached LowCmd_ and compute its CRC.
  void fill_command(const LowCmdPod& cmd) const;
  // Writer thread only: publish the cached LowCmd_. Returns the DDS write result.
  bool publish() const;

  // MotionSwitcher (lazily created). check_mode returns the active mode name
  // ("" = released); throws on RPC failure.
  rust::String check_mode(float timeout_s) const;
  int32_t release_mode() const;

  // Diagnostics / tests: count LowCmd_ samples seen on `topic` (from any publisher,
  // including ourselves) and keep the latest one.
  void start_lowcmd_monitor(rust::Str topic) const;
  uint64_t lowcmd_seen() const;
  // Copies the latest monitored LowCmd_; returns true if its CRC is valid.
  bool last_lowcmd(LowCmdPod& out) const;
  // Monitored LowCmd_ samples that were NOT published by this Hal (their CRC is not
  // among the last kSentRing commands this Hal wrote). Without a publisher every
  // sample counts. Our own samples come back through the local DDS participant.
  uint64_t lowcmd_foreign() const;

  // Battery (unitree_hg BmsState_, e.g. rt/lf/bmsstate). poll_bms has the same
  // contract as poll_state; 0 = nothing received yet.
  void start_bms_subscriber(rust::Str topic) const;
  uint64_t poll_bms(BmsPod& out) const;

  // TEST ONLY (fake robot on loopback): publish LowState_ samples on `topic`.
  // publish_lowstate encodes `st` (motor order) and fills the CRC; `st.crc`,
  // `crc_ok`, `stamp_ns` and `seq` are ignored. Returns the DDS write result.
  // The Rust wrapper (`fake::LowStatePublisher`) refuses any interface but `lo`.
  void start_lowstate_publisher(rust::Str topic) const;
  bool publish_lowstate(const LowStatePod& st) const;

 public:
  // Everything a DDS callback touches lives in a reference-counted block that the
  // callbacks own a share of. Teardown then never races a callback that is still in
  // flight on a DDS thread (it used to memcpy into freed memory at process exit).
  struct Shared;

 private:
  std::shared_ptr<Shared> sh_;

  mutable std::unique_ptr<unitree::robot::ChannelSubscriber<unitree_hg::msg::dds_::LowState_>> sub_;
  mutable std::unique_ptr<unitree::robot::ChannelPublisher<unitree_hg::msg::dds_::LowCmd_>> pub_;
  mutable std::unique_ptr<unitree_hg::msg::dds_::LowCmd_> cmd_;
  mutable std::unique_ptr<unitree::robot::b2::MotionSwitcherClient> msc_;
  mutable std::unique_ptr<unitree::robot::ChannelSubscriber<unitree_hg::msg::dds_::LowCmd_>> mon_;
  mutable std::unique_ptr<unitree::robot::ChannelSubscriber<unitree_hg::msg::dds_::BmsState_>> bms_sub_;
  mutable std::unique_ptr<unitree::robot::ChannelPublisher<unitree_hg::msg::dds_::LowState_>> state_pub_;
  mutable std::unique_ptr<unitree_hg::msg::dds_::LowState_> state_msg_;
};

// Initialises the process-wide Unitree ChannelFactory (idempotent) and creates a HAL.
std::unique_ptr<Hal> new_hal(int32_t domain_id, rust::Str nic);

// G1 voice service client (unitree::robot::g1::AudioClient). Blocking RPCs: call
// from a worker thread only, never from the control thread.
class Tts {
 public:
  explicit Tts(float timeout_s);
  ~Tts();
  // TtsMaker(text, speaker_id); returns the SDK code (0 = accepted).
  int32_t say(rust::Str text, int32_t speaker_id) const;
  int32_t set_volume(uint8_t volume) const;

 private:
  std::unique_ptr<unitree::robot::g1::AudioClient> client_;
};

// Initialises the ChannelFactory (idempotent) and creates a voice client.
std::unique_ptr<Tts> new_tts(int32_t domain_id, rust::Str nic, float timeout_s);

// Unitree crc32_core over little-endian 32-bit words (CRC-32/MPEG-2 fed MSB first).
uint32_t crc32_core(rust::Slice<const uint32_t> words);
// CRC of the packed (zero-padded) hg LowCmd_ / LowState_ layout, identical to
// unitree_sdk2py.utils.crc.CRC().Crc(msg). Used for tests and the hot path.
uint32_t lowcmd_crc(const LowCmdPod& cmd);
uint32_t lowstate_crc(const LowStatePod& st);
// sizeof() of the SDK IDL classes (sanity checks from Rust tests).
int64_t monotonic_now_ns();
uint32_t sizeof_lowcmd();
uint32_t sizeof_lowstate();

}  // namespace hd_unitree
