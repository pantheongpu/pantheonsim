// Round 38 part J (docs/notice-r38.md, patch 0227): VGPU_HOST_GPU_NOTICE (vgpu/host_gpu_r38_notice.hpp) without a card: the switch, which cause a shortage is, what the
// router's state says, the texts, once per cause, and a write that cannot hurt the program (a closed pipe, a full one, errno).
#include <fcntl.h>
#include <signal.h>
#include <unistd.h>

#include <cerrno>
#include <map>
#include <string>

#include "vgpu/host_gpu_r38_notice.hpp"
#include "vtest.hpp"

using namespace vgpu::hostgpu;
using namespace vgpu::hostgpu::r38nt;

namespace {
std::map<std::string, std::string> g_env;
const char* env(const char* n) {
  auto it = g_env.find(n);
  return it == g_env.end() ? nullptr : it->second.c_str();
}
constexpr uint64_t G = 1ull << 30, R = 256ull << 20;
bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }
}  // namespace

VTEST(notice_switch) {
  g_env.clear();
  VCHECK(on_with(env) == r28_default_on("VGPU_HOST_GPU_NOTICE"));
  g_env["VGPU_HOST_GPU_DEFAULTS"] = "0";
  VCHECK(!on_with(env));
  g_env["VGPU_HOST_GPU_NOTICE"] = "1";
  VCHECK(on_with(env));
  g_env["VGPU_QUIET"] = "1";
  VCHECK(!on_with(env));
  g_env["VGPU_QUIET"] = "0";
  VCHECK(on_with(env));
  for (const char* v : {"0", ""}) {
    g_env["VGPU_HOST_GPU_NOTICE"] = v;
    VCHECK(!on_with(env));
  }
  VCHECK(after_s_with(env) == kAfterS);
  for (const char* v : {"x", "-1", "3s", ""}) {
    g_env["VGPU_HOST_GPU_NOTICE_AFTER_S"] = v;
    VCHECK(after_s_with(env) == kAfterS);
  }
  g_env["VGPU_HOST_GPU_NOTICE_AFTER_S"] = "0";
  VCHECK(after_s_with(env) == 0);
}

VTEST(notice_which_shortage) {
  // a program larger than the card, alone on it or not
  VCHECK(shortage(30 * G, R, 22 * G, 400ull << 20).cause == Cause::kNoFit);
  VCHECK(shortage(30 * G, R, 22 * G, 15 * G).cause == Cause::kNoFit);
  // it would have fitted alone, and another process holds 14 GiB
  const Shortage s = shortage(12 * G, R, 22 * G, 15 * G);
  VCHECK(s.cause == Cause::kCardHeld && s.others == 15 * G - kContextNow);
  // only this process's own context was there: nobody else is blamed
  VCHECK(shortage(12 * G, R, 22 * G, kOwnContext).cause == Cause::kNoFit);
  // the last bytes: the reserve and the context do not fit beside it
  VCHECK(shortage(22 * G - R - kOwnContext, R, 22 * G, 3 * G).cause == Cause::kCardHeld);
  VCHECK(shortage(22 * G - R - kOwnContext + 1, R, 22 * G, 3 * G).cause == Cause::kNoFit);
}

VTEST(notice_which_route) {
  VCHECK(route(true, true, false, true, false) == Route::kNone);     // the user asked for it
  VCHECK(route(false, true, false, false, false) == Route::kNone);   // not the CPU
  VCHECK(route(false, true, false, true, false) == Route::kChosen);
  VCHECK(route(false, true, true, true, false) == Route::kComparing);
  VCHECK(route(false, false, false, true, true) == Route::kNone);    // a window of a run that explores
  VCHECK(route(false, false, false, true, false) == Route::kMeasured);
}

VTEST(notice_texts) {
  VCHECK(held_at_start(0).empty() && held_at_start(100).empty() && held_at_start(999).empty());
  VCHECK(has(held_at_start(2), "another process") && has(held_at_start(46), "exclusive"));
  VCHECK(has(held_in_part(12 * G, 22 * G, 14 * G), "uses 12.0 GiB") && has(held_in_part(12 * G, 22 * G, 14 * G), "about 14.0 GiB of the host GPU's 22.0 GiB"));
  VCHECK(has(no_fit(30 * G, 22 * G, G), "(30.0 GiB so far) does not fit the host GPU (22.0 GiB, 1.0 GiB of it free)"));
  // the two memory lines name the process (round 39, patch 0240)
  VCHECK(who("llama-server", 1234) == " (llama-server, process 1234)" && who("", 7) == " (process 7)" && who(nullptr, 7) == " (process 7)");
  VCHECK(who("a\nb", 7) == " (a?b, process 7)" && who(std::string(300, 'x').c_str(), 7) == " (" + std::string(64, 'x') + ", process 7)");
  const std::string me = who(program_invocation_short_name, static_cast<long>(::getpid()));
  VCHECK(has(no_fit(30 * G, 22 * G, G), ("this program's" + me + " GPU memory (30.0 GiB so far)").c_str()));
  VCHECK(has(held_in_part(12 * G, 22 * G, 14 * G), ("this program" + me + " uses 12.0 GiB").c_str()));
  VCHECK(has(route_cpu(Route::kChosen, 3.21, 4.06), "(3.2 s, against 4.1 s with the host GPU)"));
  VCHECK(!has(route_cpu(Route::kChosen, 0, 4), "against") && !has(route_cpu(Route::kChosen, 4, 3), "against"));   // (times that do not say it are left out)
  for (const std::string& t : {held_at_start(2), held_at_start(46), held_in_part(G, 2 * G, G), no_fit(G, G, 0), route_cpu(Route::kChosen, 1, 2), route_cpu(Route::kComparing, 1, 2), route_cpu(Route::kMeasured, 1, 2)}) {
    const std::string l = line(t);
    VCHECK(l.rfind("host_gpu: notice: ", 0) == 0 && l.find('\n') == l.size() - 1 && l.size() < 400);   // (one line; under PIPE_BUF, so it is not cut by another writer)
    VCHECK(!has(l, "rror") && !has(l, "ailed"));   // (words log readers look for)
  }
}

VTEST(notice_once_per_cause) {
  Once o;
  VCHECK(!o.said(Cause::kNoFit) && o.first(Cause::kNoFit) && !o.first(Cause::kNoFit) && o.said(Cause::kNoFit));
  VCHECK(!o.said(Cause::kCardHeld) && o.first(Cause::kCardHeld) && o.first(Cause::kRouteCpu) && !o.first(Cause::kRouteCpu));
}

VTEST(notice_write_is_harmless) {
  int p[2];
  VCHECK(::pipe(p) == 0);
  errno = EDOM;
  VCHECK(emit(p[1], "abc\n") && errno == EDOM);
  char b[8] = {};
  VCHECK(::read(p[0], b, sizeof b) == 4 && std::string(b) == "abc\n");
  // a full pipe that nobody reads: skipped, not waited for
  VCHECK(::fcntl(p[1], F_SETFL, O_NONBLOCK) == 0);
  char fill[4096] = {};
  while (::write(p[1], fill, sizeof fill) > 0) {}
  VCHECK(::fcntl(p[1], F_SETFL, 0) == 0);
  errno = EDOM;
  VCHECK(!emit(p[1], "abc\n") && errno == EDOM);
  // the reader is gone: no SIGPIPE, now or later (its default ends this test)
  ::close(p[0]);
  VCHECK(::signal(SIGPIPE, SIG_DFL) != SIG_ERR);
  VCHECK(!emit(p[1], "abc\n") && errno == EDOM);
  sigset_t s;
  VCHECK(::sigpending(&s) == 0 && sigismember(&s, SIGPIPE) == 0);
  VCHECK(::pthread_sigmask(SIG_BLOCK, nullptr, &s) == 0 && sigismember(&s, SIGPIPE) == 0);
  ::close(p[1]);
  VCHECK(!emit(p[1], "abc\n") && errno == EDOM);   // (a closed descriptor)
}

VTEST_MAIN
