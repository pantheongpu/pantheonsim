// Environment variables the host-GPU runtime gives the real driver, without ever calling setenv, unsetenv or putenv after start-up (patch 0035,
// docs/ergo-bigcard.md, "The start-up crash").
//
// Why: glibc's getenv takes no lock and walks `environ` as it finds it (2.39, Ubuntu 24.04), and setenv of a name that is not there reallocates that array
// every time ([measured, round 17] the constructor that "made room" did not prevent it). The driver's start thread used to add CUDA_DEVICE_MAX_CONNECTIONS
// while the program's main thread was still loading its libraries, each of which calls getenv: 4 of 150 fresh PyTorch processes on an L40S rig died in getenv
// on the freed array. So a variable is planted once, while the process has one thread, under a name nobody reads (its first letter in lower case), in a buffer
// that is never freed, moved or resized. Showing it is one byte store that makes the name the real one; hiding it is the store back. A reader on another
// thread sees the old name or the new one, both in memory that stays valid. The array of the environment is not touched after plant().
//
// What a program sees: in turbo mode with a card, one extra variable in its environment with a lower-case first letter (cUDA_DEVICE_MAX_CONNECTIONS=1), and
// its children inherit it; no program or driver reads that name.
#pragma once

#include <cstdlib>
#include <cstring>
#include <string>

namespace vgpu::hostgpu {

class EnvSlot {
 public:
  // Start-up only (one thread): puts NAME=value in the environment under the idle name. False and nothing done when the name is empty, starts with a
  // character that has no other case, is already in the environment under its real name (the user's setting), or this slot is already planted.
  // `take_over` (round 36 part X7, patch 0187): an entry with another value is a parent process's, inherited; a new one takes its place (putenv of a name that
  // is there changes one pointer of the array). Without it such an entry stays and nothing is planted.
  bool plant(const char* name, const std::string& value, bool take_over = false) {
    if (text_ || !name || !*name) return false;
    const char real = name[0];
    const char idle = real >= 'A' && real <= 'Z' ? static_cast<char>(real - 'A' + 'a') : real >= 'a' && real <= 'z' ? static_cast<char>(real - 'a' + 'A') : 0;
    if (!idle) return false;
    std::string idle_name(name);
    idle_name[0] = idle;
    if (std::getenv(name)) return false;
    if (const char* v = std::getenv(idle_name.c_str())) {
      // Another copy of this code in the process has planted it (the runtime is linked into more than one of the shim libraries, and each has its own
      // constructor): share that entry, which stays where it is for the life of the process. A different value is not ours.
      if (value == v) {
        text_ = const_cast<char*>(v) - idle_name.size() - 1;
        real_ = real;
        idle_ = idle;
        return true;
      }
      if (!take_over) return false;
    }
    const std::string s = idle_name + "=" + value;
    char* const t = static_cast<char*>(std::malloc(s.size() + 1));   // never freed: the environment points at it for the life of the process
    if (!t) return false;
    std::memcpy(t, s.c_str(), s.size() + 1);
    if (::putenv(t) != 0) {
      std::free(t);
      return false;
    }
    text_ = t;
    real_ = real;
    idle_ = idle;
    return true;
  }
  bool planted() const { return text_ != nullptr; }
  const char* entry() const { return text_; }   // the environment's own string for it (round 36, patch 0189: the driver's copy of the environment holds this one, not a copy)
  // Any thread. The variable gets its real name (show) or its idle name (hide): one byte, nothing else. A program that has set the real name itself in the
  // meantime has replaced or shadowed this entry; show() then leaves the program's value alone (true only when this call made the name real).
  bool show() {
    if (!text_ || shown()) return false;
    std::string real_name(text_, std::strchr(text_, '=') - text_);
    real_name[0] = real_;
    if (std::getenv(real_name.c_str())) return false;
    __atomic_store_n(&text_[0], real_, __ATOMIC_SEQ_CST);
    return true;
  }
  // (patch 0187) Another value of the same length, while the entry is hidden (nobody reads its name then). False: nothing changed.
  bool put(const std::string& value) {
    if (!text_ || shown()) return false;
    char* const v = std::strchr(text_, '=') + 1;
    if (std::strlen(v) != value.size()) return false;
    std::memcpy(v, value.data(), value.size());
    return true;
  }
  void hide() {
    if (text_) __atomic_store_n(&text_[0], idle_, __ATOMIC_SEQ_CST);
  }
  bool shown() const { return text_ && __atomic_load_n(&text_[0], __ATOMIC_SEQ_CST) == real_; }

 private:
  char* text_ = nullptr;
  char real_ = 0, idle_ = 0;
};

}  // namespace vgpu::hostgpu
