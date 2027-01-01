// Round 28 fold (docs/fold-r28.md), members of Runtime::Impl: where two parts of the round meet and neither part's own file can say it.
//
// Patch 0076 (fusion) guards a ggml-cuda fused kernel launched with its output on its input: Impl::launch gives it a private copy of that input
// (r28fusion_begin, r28fusion_copy). Patch 0077 (pass-through) sends a known kernel to the driver itself from Runtime::try_launch, before
// Impl::launch: with both switches on such a launch reached the card without its copy (smollm2:135m: another broken text in every run, as with
// no guard). So a launch the guard would copy does not take pass-through's short way; it goes the ordinary way, in the state, and gets its copy.
// False at once for every other kernel (two characters of the name) and when VGPU_HOST_GPU_FUSION is not the guard.
//
// And the other way round: 0076 keeps the copy's plan of the launch Impl::launch had last (r28fusion_plan), and r26_note reads it for the note of a
// card graph (r28fusion_note). Pass-through notes its launches with r26_note without passing Impl::launch, so every launch it sent after a guarded
// one was noted with that launch's plan: its argument at the plan's index named the scratch, and the card graph made of the notes failed on the
// card (smollm2:135m, error 700 at the first graph launch). A launch that may take the short way starts with no plan.
bool r28fold_fusion_guarded(const ptx::EntryFn& fn, const exec::LaunchConfig& cfg, const std::vector<std::vector<uint8_t>>& args) {
  if (fn.name.size() >= 18 && fn.name[2] == '1' && fn.name[3] == '3' && r28fusion::mode() == r28fusion::Mode::Guard) {
    const r28fusion::Plan p = r28fusion::consider(fn.name, cfg.grid.data(), args);
    if (p.kind != r28fusion::Kind::None && p.overlap) return true;
  }
  r28fusion_plan = {};
  return false;
}
