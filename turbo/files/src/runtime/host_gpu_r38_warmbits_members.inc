// Round 38 part Y (patch 0234, docs/warmbits-r38.md, vgpu/host_gpu_r38_warmbits.hpp). Inside Runtime::Impl, before lib_call; mu held.
const bool r38wb_on = r38wb::on([](const char* n) -> const char* { return std::getenv(n); });
uint64_t r38wb_calls = 0;    // calls the measured rule would have been asked about
uint64_t r38wb_shapes = 0;   // shapes whose first call loaded the library's kernel on the launching thread
double r38wb_once_s = 0;     // what those calls took, without r38wb_held_s (r28route2_onetime)
double r38wb_held_s = 0;     // ... and those that took a driver finalization, in COLDROUTE's account as the warm thread's were (r35cr_final_s: one-time too, and no reason to end a policy's trial)
// Whether `c` is the first call of a shape patch 0061 would have given to its warm thread: it goes to the library now, and into SAFEWARM's record.
bool r38wb_first(const LibCall& c) {
  if (!r38wb_on || !libs.warm || g_r36h || libs.verify || dead || !lib_warm_fits(c, kLibWarmCap, libs.warm_host_work)) return false;
  const uint64_t shape = lib_shape(c);
  if (lib_seen.count(shape)) return false;
  r34sw_note(c, shape);
  return true;
}
// Whether the program's launches run on the card (so far, most of them): its small products, those the measured rule keeps and those made while the driver starts then go there too.
bool r38wb_card() const { return r38wb_on && r38wb::on_card(stats.offloaded, stats.simulated); }
// Whether a call whose operands still have `push` bytes to move goes to the card without asking the measured rule.
bool r38wb_near(uint64_t push) {
  if (push > r38wb::kNear || !r38wb_card()) return false;
  ++r38wb_calls;
  return true;
}
void r38wb_done(double seconds) {
  ++r38wb_shapes;
  if (r38wb::held(r28route2 && r35cr_on(), seconds, r35cr::final_s())) r38wb_held_s += seconds, r35cr_warm(seconds, false);
  else r38wb_once_s += seconds;
}
void r38wb_summary() const {
  if (r38wb_calls || r38wb_shapes) std::fprintf(stderr, "host_gpu_warmbits: on=1 calls=%llu first_calls=%llu once_s=%.6f held_s=%.6f\n", static_cast<unsigned long long>(r38wb_calls), static_cast<unsigned long long>(r38wb_shapes), r38wb_once_s, r38wb_held_s);
}
