// See shim.h. Robot-facing C++ for hd-hal-unitree.
#include "hd-hal-unitree/src/shim.h"

#include <array>
#include <cstring>
#include <ctime>
#include <functional>
#include <stdexcept>
#include <string>

#include <unitree/idl/hg/BmsState_.hpp>
#include <unitree/idl/hg/LowCmd_.hpp>
#include <unitree/idl/hg/LowState_.hpp>
#include <unitree/robot/b2/motion_switcher/motion_switcher_client.hpp>
#include <unitree/robot/channel/channel_factory.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <unitree/robot/g1/audio/g1_audio_client.hpp>

#include "hd-hal-unitree/src/ffi.rs.h"

namespace hd_unitree {

using unitree_hg::msg::dds_::BmsState_;
using unitree_hg::msg::dds_::LowCmd_;
using unitree_hg::msg::dds_::LowState_;

namespace {

constexpr int kMotors = 35;
constexpr size_t kSentRing = 64;  // CRCs of our last published LowCmd_ (own-sample filter)
constexpr size_t kLowCmdBytes = 1004;    // unitree_sdk2py '<2B2x' + 'B3x5fI'*35 + '5I'
constexpr size_t kLowStateBytes = 2092;  // '<2I2B2xI' + '13fh2x' + 'B3x4f2hf7I'*35 + '40B5I'

int64_t monotonic_ns() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return int64_t(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
}

// CRC-32 (poly 0x04C11DB7, init 0xFFFFFFFF, no reflection, no xor-out) over the
// bits of each 32-bit word MSB first == Unitree's bitwise crc32_core.
struct CrcTable {
  uint32_t t[256];
  constexpr CrcTable() : t() {
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i << 24;
      for (int b = 0; b < 8; ++b) c = (c & 0x80000000u) ? (c << 1) ^ 0x04C11DB7u : (c << 1);
      t[i] = c;
    }
  }
};
constexpr CrcTable kCrc{};

inline uint32_t crc_words(const uint32_t* w, size_t n) {
  uint32_t crc = 0xFFFFFFFFu;
  for (size_t i = 0; i < n; ++i) {
    const uint32_t d = w[i];
    crc = (crc << 8) ^ kCrc.t[((crc >> 24) ^ (d >> 24)) & 0xFF];
    crc = (crc << 8) ^ kCrc.t[((crc >> 24) ^ (d >> 16)) & 0xFF];
    crc = (crc << 8) ^ kCrc.t[((crc >> 24) ^ (d >> 8)) & 0xFF];
    crc = (crc << 8) ^ kCrc.t[((crc >> 24) ^ d) & 0xFF];
  }
  return crc;
}

template <typename T>
inline void put(uint8_t* buf, size_t off, T v) {
  std::memcpy(buf + off, &v, sizeof(T));
}

// Packs with explicit zero padding (the in-memory IDL classes may carry garbage
// in their padding bytes) and returns the CRC over all words but the last (crc).
template <typename GetMotor>
uint32_t pack_lowcmd_crc(uint8_t mode_pr, uint8_t mode_machine, GetMotor motor) {
  alignas(4) uint8_t buf[kLowCmdBytes] = {};
  put<uint8_t>(buf, 0, mode_pr);
  put<uint8_t>(buf, 1, mode_machine);
  for (int i = 0; i < kMotors; ++i) {
    const size_t o = 4 + 28 * size_t(i);
    uint8_t mode;
    float q, dq, tau, kp, kd;
    uint32_t reserve;
    motor(i, mode, q, dq, tau, kp, kd, reserve);
    put(buf, o + 0, mode);
    put(buf, o + 4, q);
    put(buf, o + 8, dq);
    put(buf, o + 12, tau);
    put(buf, o + 16, kp);
    put(buf, o + 20, kd);
    put(buf, o + 24, reserve);
  }
  // reserve[4] and crc stay zero
  uint32_t words[kLowCmdBytes / 4];
  std::memcpy(words, buf, sizeof(words));
  return crc_words(words, kLowCmdBytes / 4 - 1);
}

uint32_t pack_lowstate_crc(const LowStatePod& s) {
  alignas(4) uint8_t buf[kLowStateBytes] = {};
  put(buf, 0, s.version[0]);
  put(buf, 4, s.version[1]);
  put(buf, 8, s.mode_pr);
  put(buf, 9, s.mode_machine);
  put(buf, 12, s.tick);
  for (int k = 0; k < 4; ++k) put(buf, 16 + 4 * k, s.imu_quat[k]);
  for (int k = 0; k < 3; ++k) put(buf, 32 + 4 * k, s.imu_gyro[k]);
  for (int k = 0; k < 3; ++k) put(buf, 44 + 4 * k, s.imu_acc[k]);
  for (int k = 0; k < 3; ++k) put(buf, 56 + 4 * k, s.imu_rpy[k]);
  put(buf, 68, s.imu_temperature);
  for (int i = 0; i < kMotors; ++i) {
    const size_t o = 72 + 56 * size_t(i);
    put(buf, o + 0, s.motor_mode[i]);
    put(buf, o + 4, s.q[i]);
    put(buf, o + 8, s.dq[i]);
    put(buf, o + 12, s.ddq[i]);
    put(buf, o + 16, s.tau_est[i]);
    put(buf, o + 20, s.temperature[2 * i]);
    put(buf, o + 22, s.temperature[2 * i + 1]);
    put(buf, o + 24, s.vol[i]);
    put(buf, o + 28, s.sensor[2 * i]);
    put(buf, o + 32, s.sensor[2 * i + 1]);
    put(buf, o + 36, s.motorstate[i]);
    for (int k = 0; k < 4; ++k) put(buf, o + 40 + 4 * size_t(k), s.motor_reserve[4 * i + k]);
  }
  std::memcpy(buf + 2032, s.wireless_remote.data(), 40);
  for (int k = 0; k < 4; ++k) put(buf, 2072 + 4 * size_t(k), s.reserve[k]);
  uint32_t words[kLowStateBytes / 4];
  std::memcpy(words, buf, sizeof(words));
  return crc_words(words, kLowStateBytes / 4 - 1);
}

void copy_state(const LowState_& m, LowStatePod& s) {
  s.version[0] = m.version()[0];
  s.version[1] = m.version()[1];
  s.mode_pr = m.mode_pr();
  s.mode_machine = m.mode_machine();
  s.tick = m.tick();
  const auto& imu = m.imu_state();
  for (int k = 0; k < 4; ++k) s.imu_quat[k] = imu.quaternion()[k];
  for (int k = 0; k < 3; ++k) {
    s.imu_gyro[k] = imu.gyroscope()[k];
    s.imu_acc[k] = imu.accelerometer()[k];
    s.imu_rpy[k] = imu.rpy()[k];
  }
  s.imu_temperature = imu.temperature();
  const auto& ms = m.motor_state();
  for (int i = 0; i < kMotors; ++i) {
    const auto& x = ms[i];
    s.motor_mode[i] = x.mode();
    s.q[i] = x.q();
    s.dq[i] = x.dq();
    s.ddq[i] = x.ddq();
    s.tau_est[i] = x.tau_est();
    s.temperature[2 * i] = x.temperature()[0];
    s.temperature[2 * i + 1] = x.temperature()[1];
    s.vol[i] = x.vol();
    s.sensor[2 * i] = x.sensor()[0];
    s.sensor[2 * i + 1] = x.sensor()[1];
    s.motorstate[i] = x.motorstate();
    for (int k = 0; k < 4; ++k) s.motor_reserve[4 * i + k] = x.reserve()[k];
  }
  std::memcpy(s.wireless_remote.data(), m.wireless_remote().data(), 40);
  for (int k = 0; k < 4; ++k) s.reserve[k] = m.reserve()[k];
  s.crc = m.crc();
}

}  // namespace

struct Hal::Shared {
  std::mutex state_mu;
  std::unique_ptr<LowStatePod> latest{new LowStatePod()};  // guarded by state_mu
  std::atomic<uint64_t> seq{0};
  std::atomic<uint64_t> crc_errors{0};
  std::atomic<uint64_t> received{0};
  std::atomic<int32_t> mode_machine{-1};
  std::atomic<int64_t> last_stamp_ns{0};
  std::atomic<bool> check_crc{false};
  uint32_t last_tick = 0;      // guarded by state_mu
  int64_t tick_stamp_ns = 0;   // guarded by state_mu (0 = no sample yet)
  std::mutex mon_mu;
  std::unique_ptr<LowCmdPod> mon_last{new LowCmdPod()};  // guarded by mon_mu
  uint32_t mon_crc = 0;                                   // guarded by mon_mu
  std::atomic<uint64_t> mon_seen{0};
  std::atomic<uint64_t> mon_foreign{0};
  // CRCs of the last kSentRing LowCmd_ this Hal published (writer thread stores,
  // DDS thread reads; a torn read only risks one extra/missed foreign count)
  std::array<std::atomic<uint32_t>, kSentRing> sent_crc{};
  std::atomic<uint64_t> sent_n{0};
  std::mutex bms_mu;
  std::unique_ptr<BmsPod> bms{new BmsPod()};  // guarded by bms_mu
  std::atomic<uint64_t> bms_seq{0};
  // false once the owning Hal is gone: late callbacks return immediately
  std::atomic<bool> alive{true};
};

Hal::Hal() : sh_(std::make_shared<Shared>()) {}
Hal::~Hal() {
  sh_->alive.store(false, std::memory_order_release);
  state_pub_.reset();
  pub_.reset();
  msc_.reset();
  // KNOWN LEAK (docs/rust.md "Known issues"): the Unitree/CycloneDDS subscriber
  // teardown does not reliably wait for a listener callback in flight; destroying it
  // while lowstate streams in corrupted the heap at process exit. Readers are therefore
  // detached (leaked) instead: their callbacks only touch `sh_`, which they keep alive,
  // and return early. The process-wide DDS participant owns them until exit.
  // Cost: one reader + callback per destroyed Hal -- fine for the binaries (one Hal,
  // _exit), accumulates in hd-py / test processes that create Hals repeatedly.
  // Fix directions: one process-wide subscriber per topic fanning out to the current
  // Hal::Shared, or a teardown that provably waits for in-flight callbacks (reset the
  // listener, wait on CycloneDDS entity pins) before destroying the reader.
  (void)sub_.release();
  (void)bms_sub_.release();
  (void)mon_.release();
}

std::unique_ptr<Hal> new_hal(int32_t domain_id, rust::Str nic) {
  unitree::robot::ChannelFactory::Instance()->Init(domain_id, std::string(nic));
  return std::unique_ptr<Hal>(new Hal());
}

Tts::Tts(float timeout_s) : client_(new unitree::robot::g1::AudioClient()) {
  client_->SetTimeout(timeout_s);
  client_->Init();
}

Tts::~Tts() = default;

int32_t Tts::say(rust::Str text, int32_t speaker_id) const {
  return client_->TtsMaker(std::string(text), speaker_id);
}

int32_t Tts::set_volume(uint8_t volume) const { return client_->SetVolume(volume); }

std::unique_ptr<Tts> new_tts(int32_t domain_id, rust::Str nic, float timeout_s) {
  unitree::robot::ChannelFactory::Instance()->Init(domain_id, std::string(nic));
  return std::unique_ptr<Tts>(new Tts(timeout_s));
}

namespace {
void on_state_cb(Hal::Shared& s, const void* msg) {
  if (!s.alive.load(std::memory_order_acquire)) return;
  // DDS thread. thread_local staging so the lock is only held for a memcpy.
  thread_local LowStatePod staging;
  copy_state(*static_cast<const LowState_*>(msg), staging);
  staging.stamp_ns = monotonic_ns();
  staging.crc_ok = pack_lowstate_crc(staging) == staging.crc;
  if (s.check_crc.load(std::memory_order_relaxed) && !staging.crc_ok) {
    s.crc_errors.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  s.received.fetch_add(1, std::memory_order_relaxed);
  {
    std::lock_guard<std::mutex> g(s.state_mu);
    staging.seq = s.seq.load(std::memory_order_relaxed) + 1;
    if (s.tick_stamp_ns == 0 || staging.tick != s.last_tick) {
      s.last_tick = staging.tick;
      s.tick_stamp_ns = staging.stamp_ns;
    }
    staging.tick_stamp_ns = s.tick_stamp_ns;
    *s.latest = staging;
    s.seq.store(staging.seq, std::memory_order_release);
  }
  s.mode_machine.store(int32_t(staging.mode_machine), std::memory_order_release);
  s.last_stamp_ns.store(staging.stamp_ns, std::memory_order_release);
}
}  // namespace

void Hal::start_subscriber(rust::Str topic, bool check_crc) const {
  sh_->check_crc.store(check_crc, std::memory_order_relaxed);
  sub_.reset(new unitree::robot::ChannelSubscriber<LowState_>(std::string(topic)));
  // queue length 0: the handler runs directly on the DDS listener thread.
  std::shared_ptr<Shared> s = sh_;
  sub_->InitChannel([s](const void* m) { on_state_cb(*s, m); }, 0);
}

void Hal::start_publisher(rust::Str topic) const {
  cmd_.reset(new LowCmd_());
  pub_.reset(new unitree::robot::ChannelPublisher<LowCmd_>(std::string(topic)));
  pub_->InitChannel();
}

void Hal::stop_subscriber() const {
  // see ~Hal: detach instead of destroying a reader that may be inside a callback
  sh_->alive.store(false, std::memory_order_release);
  (void)sub_.release();
}
void Hal::stop_publisher() const { pub_.reset(); }

uint64_t Hal::poll_state(LowStatePod& out) const {
  const uint64_t s = sh_->seq.load(std::memory_order_acquire);
  if (s == 0 || s == out.seq) return s;
  std::lock_guard<std::mutex> g(sh_->state_mu);
  out = *sh_->latest;
  return out.seq;
}

uint64_t Hal::crc_errors() const { return sh_->crc_errors.load(std::memory_order_relaxed); }
uint64_t Hal::received() const { return sh_->received.load(std::memory_order_relaxed); }
int32_t Hal::mode_machine() const { return sh_->mode_machine.load(std::memory_order_acquire); }
int64_t Hal::last_stamp_ns() const { return sh_->last_stamp_ns.load(std::memory_order_acquire); }
int64_t monotonic_now_ns() { return monotonic_ns(); }

void Hal::fill_command(const LowCmdPod& c) const {
  if (!cmd_) throw std::runtime_error("publisher not started");
  LowCmd_& m = *cmd_;
  m.mode_pr() = c.mode_pr;
  m.mode_machine() = c.mode_machine;
  auto& mc = m.motor_cmd();
  for (int i = 0; i < kMotors; ++i) {
    mc[i].mode() = c.mode[i];
    mc[i].q() = c.q[i];
    mc[i].dq() = c.dq[i];
    mc[i].tau() = c.tau[i];
    mc[i].kp() = c.kp[i];
    mc[i].kd() = c.kd[i];
    mc[i].reserve() = 0;
  }
  m.reserve() = {};
  m.crc() = lowcmd_crc(c);
}

bool Hal::publish() const {
  if (!pub_ || !cmd_) return false;
  // remember the CRC before writing: our own sample may come back on the monitor
  // (DDS listener thread) before Write() returns
  const uint64_t n = sh_->sent_n.load(std::memory_order_relaxed);
  sh_->sent_crc[n % kSentRing].store(cmd_->crc(), std::memory_order_relaxed);
  sh_->sent_n.store(n + 1, std::memory_order_release);
  return pub_->Write(*cmd_);
}

rust::String Hal::check_mode(float timeout_s) const {
  if (!msc_) {
    msc_.reset(new unitree::robot::b2::MotionSwitcherClient());
    msc_->SetTimeout(timeout_s);
    msc_->Init();
  }
  std::string form, name;
  const int32_t rc = msc_->CheckMode(form, name);
  if (rc != 0) throw std::runtime_error("MotionSwitcher CheckMode failed, code " + std::to_string(rc));
  return rust::String(name);
}

int32_t Hal::release_mode() const {
  if (!msc_) throw std::runtime_error("check_mode() must be called first");
  return msc_->ReleaseMode();
}

void Hal::start_lowcmd_monitor(rust::Str topic) const {
  mon_.reset(new unitree::robot::ChannelSubscriber<LowCmd_>(std::string(topic)));
  std::shared_ptr<Shared> s = sh_;
  mon_->InitChannel(
      [s](const void* p) {
        if (!s->alive.load(std::memory_order_acquire)) return;
        const LowCmd_& m = *static_cast<const LowCmd_*>(p);
        std::lock_guard<std::mutex> g(s->mon_mu);
        LowCmdPod& c = *s->mon_last;
        c.mode_pr = m.mode_pr();
        c.mode_machine = m.mode_machine();
        for (int i = 0; i < kMotors; ++i) {
          const auto& x = m.motor_cmd()[i];
          c.mode[i] = x.mode();
          c.q[i] = x.q();
          c.dq[i] = x.dq();
          c.tau[i] = x.tau();
          c.kp[i] = x.kp();
          c.kd[i] = x.kd();
        }
        s->mon_crc = m.crc();
        s->mon_seen.fetch_add(1, std::memory_order_relaxed);
        const uint64_t sent = s->sent_n.load(std::memory_order_acquire);
        bool own = false;
        for (size_t k = 0; k < kSentRing && k < sent; ++k) {
          if (s->sent_crc[k].load(std::memory_order_relaxed) == m.crc()) {
            own = true;
            break;
          }
        }
        if (!own) s->mon_foreign.fetch_add(1, std::memory_order_relaxed);
      },
      0);
}

uint64_t Hal::lowcmd_seen() const { return sh_->mon_seen.load(std::memory_order_relaxed); }
uint64_t Hal::lowcmd_foreign() const { return sh_->mon_foreign.load(std::memory_order_relaxed); }

void Hal::start_bms_subscriber(rust::Str topic) const {
  bms_sub_.reset(new unitree::robot::ChannelSubscriber<BmsState_>(std::string(topic)));
  std::shared_ptr<Shared> s = sh_;
  bms_sub_->InitChannel(
      [s](const void* p) {
        if (!s->alive.load(std::memory_order_acquire)) return;
        const BmsState_& m = *static_cast<const BmsState_*>(p);
        std::lock_guard<std::mutex> g(s->bms_mu);
        BmsPod& b = *s->bms;
        b.soc = m.soc();
        b.soh = m.soh();
        b.current = m.current();
        for (int k = 0; k < 3; ++k) b.bmsvoltage[k] = m.bmsvoltage()[k];
        for (int k = 0; k < 40; ++k) b.cell_vol[k] = m.cell_vol()[k];
        for (int k = 0; k < 12; ++k) b.temperature[k] = m.temperature()[k];
        b.cycle = m.cycle();
        b.stamp_ns = monotonic_ns();
        b.seq = s->bms_seq.load(std::memory_order_relaxed) + 1;
        s->bms_seq.store(b.seq, std::memory_order_release);
      },
      0);
}

uint64_t Hal::poll_bms(BmsPod& out) const {
  const uint64_t q = sh_->bms_seq.load(std::memory_order_acquire);
  if (q == 0 || q == out.seq) return q;
  std::lock_guard<std::mutex> g(sh_->bms_mu);
  out = *sh_->bms;
  return out.seq;
}

bool Hal::last_lowcmd(LowCmdPod& out) const {
  std::lock_guard<std::mutex> g(sh_->mon_mu);
  out = *sh_->mon_last;
  return lowcmd_crc(out) == sh_->mon_crc;
}

void Hal::start_lowstate_publisher(rust::Str topic) const {
  state_msg_.reset(new LowState_());
  state_pub_.reset(new unitree::robot::ChannelPublisher<LowState_>(std::string(topic)));
  state_pub_->InitChannel();
}

bool Hal::publish_lowstate(const LowStatePod& s) const {
  if (!state_pub_ || !state_msg_) return false;
  LowState_& m = *state_msg_;
  m.version()[0] = s.version[0];
  m.version()[1] = s.version[1];
  m.mode_pr() = s.mode_pr;
  m.mode_machine() = s.mode_machine;
  m.tick() = s.tick;
  auto& imu = m.imu_state();
  for (int k = 0; k < 4; ++k) imu.quaternion()[k] = s.imu_quat[k];
  for (int k = 0; k < 3; ++k) {
    imu.gyroscope()[k] = s.imu_gyro[k];
    imu.accelerometer()[k] = s.imu_acc[k];
    imu.rpy()[k] = s.imu_rpy[k];
  }
  imu.temperature() = s.imu_temperature;
  auto& ms = m.motor_state();
  for (int i = 0; i < kMotors; ++i) {
    auto& x = ms[i];
    x.mode() = s.motor_mode[i];
    x.q() = s.q[i];
    x.dq() = s.dq[i];
    x.ddq() = s.ddq[i];
    x.tau_est() = s.tau_est[i];
    x.temperature()[0] = s.temperature[2 * i];
    x.temperature()[1] = s.temperature[2 * i + 1];
    x.vol() = s.vol[i];
    x.sensor()[0] = s.sensor[2 * i];
    x.sensor()[1] = s.sensor[2 * i + 1];
    x.motorstate() = s.motorstate[i];
    for (int k = 0; k < 4; ++k) x.reserve()[k] = s.motor_reserve[4 * i + k];
  }
  std::memcpy(m.wireless_remote().data(), s.wireless_remote.data(), 40);
  for (int k = 0; k < 4; ++k) m.reserve()[k] = s.reserve[k];
  m.crc() = pack_lowstate_crc(s);
  return state_pub_->Write(m);
}

uint32_t crc32_core(rust::Slice<const uint32_t> words) { return crc_words(words.data(), words.size()); }

uint32_t lowcmd_crc(const LowCmdPod& c) {
  return pack_lowcmd_crc(c.mode_pr, c.mode_machine,
                         [&c](int i, uint8_t& mode, float& q, float& dq, float& tau, float& kp,
                              float& kd, uint32_t& reserve) {
                           mode = c.mode[i];
                           q = c.q[i];
                           dq = c.dq[i];
                           tau = c.tau[i];
                           kp = c.kp[i];
                           kd = c.kd[i];
                           reserve = 0;
                         });
}

uint32_t lowstate_crc(const LowStatePod& st) { return pack_lowstate_crc(st); }
uint32_t sizeof_lowcmd() { return uint32_t(sizeof(LowCmd_)); }
uint32_t sizeof_lowstate() { return uint32_t(sizeof(LowState_)); }

}  // namespace hd_unitree
