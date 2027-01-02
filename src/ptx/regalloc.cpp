#include <cstring>
#include "vgpu/host_gpu_r36_prefill.hpp"   // (round 36 part K5, patch 0175)
#include "vgpu/ptx/regalloc.hpp"

#include <algorithm>
#include <map>
#include <vector>

namespace vgpu::ptx {
namespace {

// NVIDIA parts allocate registers in fixed-size groups; rounding up mirrors
// that and keeps the estimate on the conservative side.
constexpr uint32_t kAllocGranularity = 8;

// How many 32-bit registers a value of this type occupies.
uint32_t slots_for(const Type& t) {
  if (t.kind == Type::Kind::Pred) return 0;  // predicates use their own file
  return t.bits > 32 ? 2u : 1u;
}

// Collects every register referenced by an instruction, separating the
// destination (a definition) from the sources (uses).
void collect(const Instr& ins, std::vector<uint32_t>& defs, std::vector<uint32_t>& uses, bool keyed = false) {
  // keyed: each register as id * 2 + wide, since the 32- and 64-bit files
  // number their registers separately (see ptx::instr_registers).
  auto K = [keyed](const Reg& r) { return keyed ? r.id * 2 + (r.wide ? 1u : 0u) : r.id; };
  auto use_operand = [&](const Operand& o) {
    if (const auto* r = std::get_if<RegOperand>(&o)) uses.push_back(K(r->reg));
  };
  auto use_addr = [&](const Addr& a) {
    if (a.base_kind == Addr::Base::Reg && a.base_id != kNoReg) uses.push_back(keyed ? a.base_id * 2 + (a.base_wide ? 1u : 0u) : a.base_id);
    if (a.index_id != kNoReg) uses.push_back(keyed ? a.index_id * 2 + (a.index_wide ? 1u : 0u) : a.index_id);   // var[%reg]
  };
  if (ins.has_pred && ins.pred.id != kNoReg) uses.push_back(K(ins.pred));

  std::visit(
      [&](const auto& op) {
        if constexpr (requires { op.dst; }) {
          if constexpr (std::is_same_v<std::decay_t<decltype(op.dst)>, Reg>) {
            if (op.dst.id != kNoReg) defs.push_back(K(op.dst));
          } else if constexpr (std::is_same_v<std::decay_t<decltype(op.dst)>, Addr>) {
            // An address-typed destination defines memory, not a register; the
            // register it names is read to form the address.
            use_addr(op.dst);
          }
        }
        if constexpr (requires { op.dsts; })
          for (const auto& d : op.dsts) defs.push_back(K(d));
        if constexpr (requires { op.src; }) {
          if constexpr (std::is_same_v<std::decay_t<decltype(op.src)>, Reg>)
            uses.push_back(K(op.src));
          else if constexpr (std::is_same_v<std::decay_t<decltype(op.src)>, Operand>)
            use_operand(op.src);
          else if constexpr (std::is_same_v<std::decay_t<decltype(op.src)>, Addr>)
            use_addr(op.src);
          else
            for (const auto& s : op.src) use_operand(s);
        }
        if constexpr (requires { op.src_size; }) use_operand(op.src_size);
        if constexpr (std::is_same_v<std::decay_t<decltype(op)>, OpCpAsync>)
          if (op.have_ignore_src) uses.push_back(K(op.ignore_src));
        if constexpr (requires { op.srcs; })
          for (const auto& s : op.srcs) use_operand(s);
        if constexpr (requires { op.a; }) {
          if constexpr (std::is_same_v<std::decay_t<decltype(op.a)>, Reg>) uses.push_back(K(op.a));
          else if constexpr (std::is_same_v<std::decay_t<decltype(op.a)>, Operand>) use_operand(op.a);
          else for (const auto& r : op.a) uses.push_back(K(r));
        }
        if constexpr (requires { op.b; }) {
          if constexpr (std::is_same_v<std::decay_t<decltype(op.b)>, Reg>) uses.push_back(K(op.b));
          else if constexpr (std::is_same_v<std::decay_t<decltype(op.b)>, Operand>) use_operand(op.b);
          else for (const auto& r : op.b) uses.push_back(K(r));
        }
        if constexpr (requires { op.c; }) {
          if constexpr (std::is_same_v<std::decay_t<decltype(op.c)>, Operand>) use_operand(op.c);
          else if constexpr (std::is_same_v<std::decay_t<decltype(op.c)>, Reg>) {
            if (op.c.id != kNoReg) uses.push_back(K(op.c));   // setp/set's predicate operand
          } else for (const auto& r : op.c) uses.push_back(K(r));
        }
        if constexpr (requires { op.dst2; })
          if (op.dst2.id != kNoReg) defs.push_back(K(op.dst2));
        if constexpr (requires { op.d; }) {
          if constexpr (std::is_same_v<std::decay_t<decltype(op.d)>, Operand>) use_operand(op.d);
          else for (const auto& r : op.d) defs.push_back(K(r));
        }
        if constexpr (requires { op.pred; }) uses.push_back(K(op.pred));
        if constexpr (requires { op.pred_dst; })
          if (op.pred_dst.id != kNoReg) defs.push_back(K(op.pred_dst));
        if constexpr (requires { op.member_mask; }) use_operand(op.member_mask);
        if constexpr (requires { op.stride; }) use_operand(op.stride);
        if constexpr (requires { op.addr; }) use_addr(op.addr);
        if constexpr (std::is_same_v<std::decay_t<decltype(op)>, OpAtom>) {
          if (op.b128) {
            if (op.dst_hi.id != kNoReg) defs.push_back(K(op.dst_hi));
            use_operand(op.b_hi);
            if (op.op == AtomOp::Cas) use_operand(op.c_hi);
          }
        }
        if constexpr (std::is_same_v<std::decay_t<decltype(op)>, OpStBulk>) use_operand(op.size);
        if constexpr (std::is_same_v<std::decay_t<decltype(op)>, OpBar> ||
                      std::is_same_v<std::decay_t<decltype(op)>, OpBarRed>) {
          use_operand(op.id);
          if (op.have_count) use_operand(op.count);
        }
        if constexpr (std::is_same_v<std::decay_t<decltype(op)>, OpBulkCopy>) {
          use_addr(op.smem);
          use_addr(op.gmem);
          use_addr(op.mbar);
          use_operand(op.tmap);
          use_operand(op.size);
          use_operand(op.cta_mask);
          for (const auto& c : op.coords) use_operand(c);
        }
        if constexpr (std::is_same_v<std::decay_t<decltype(op)>, OpCvtFp8>) use_operand(op.sf);
        if constexpr (std::is_same_v<std::decay_t<decltype(op)>, OpSpCompress>) {
          for (const auto& r : op.mdata) defs.push_back(K(r));
          for (const auto& r : op.cdata) defs.push_back(K(r));
          for (const auto& o : op.data) use_operand(o);
          use_operand(op.spdesc);
        }
        if constexpr (std::is_same_v<std::decay_t<decltype(op)>, OpSpDecompress>) {
          for (const auto& r : op.data) defs.push_back(K(r));
          for (const auto& o : op.mdata) use_operand(o);
          for (const auto& o : op.cdata) use_operand(o);
        }
        if constexpr (std::is_same_v<std::decay_t<decltype(op)>, OpTex>) {
          use_operand(op.obj);
          for (const auto& c : op.coords) use_operand(c);
          if (op.level) use_operand(op.lod);
          for (const auto& o : op.ddx) use_operand(o);
          for (const auto& o : op.ddy) use_operand(o);
          for (const auto& o : op.offset) use_operand(o);
          if (op.has_dref) use_operand(op.dref);
        }
        if constexpr (std::is_same_v<std::decay_t<decltype(op)>, OpTxq>) {
          use_operand(op.obj);
          if (op.level) use_operand(op.lod);
        }
        if constexpr (std::is_same_v<std::decay_t<decltype(op)>, OpSuld> ||
                      std::is_same_v<std::decay_t<decltype(op)>, OpSust>) {
          use_operand(op.obj);
          for (const auto& c : op.coords) use_operand(c);
        }
        if constexpr (std::is_same_v<std::decay_t<decltype(op)>, OpMma>)
          for (const Operand* o : {&op.sfa, &op.sfa_byte, &op.sfa_thread, &op.sfb, &op.sfb_byte, &op.sfb_thread})
            use_operand(*o);
        if constexpr (std::is_same_v<std::decay_t<decltype(op)>, OpWgmma>) {
          // The accumulator is read as well as written, and the descriptors
          // and the scale-d predicate are ordinary sources.
          for (const auto& r : op.d) uses.push_back(K(r));
          use_operand(op.a_desc);
          use_operand(op.b_desc);
          use_operand(op.scale_d);
          use_operand(op.sp_meta);
        }
        if constexpr (std::is_same_v<std::decay_t<decltype(op)>, OpTcgen05>) {
          for (const auto& r : op.regs) (op.kind == Tcgen05Kind::Ld ? defs : uses).push_back(K(r));
          if (op.red) defs.push_back(K(op.red_dst));
          for (const auto& r : op.sp_mdata) defs.push_back(K(r));
          for (const Operand* o : {&op.taddr, &op.ncols, &op.cta_mask, &op.d_tmem, &op.b_desc,
                                   &op.idesc, &op.enable_d, &op.scale_a, &op.scale_b, &op.sp_meta,
                                   &op.zero_mask})
            use_operand(*o);
          for (const auto& o : op.disable_lanes) use_operand(o);
        }
        if constexpr (std::is_same_v<std::decay_t<decltype(op)>, OpClc>) {
          use_addr(op.mbar);
          for (const Reg* r : {&op.resp_lo, &op.resp_hi})
            if (r->id != kNoReg) uses.push_back(K(*r));
          for (const auto& r : op.dst)
            if (r.id != kNoReg) defs.push_back(K(r));
        }
      },
      ins.op);
}

}  // namespace

void instr_registers(const Instr& ins, std::vector<uint32_t>& defs, std::vector<uint32_t>& uses) {
  collect(ins, defs, uses, /*keyed=*/true);
}

// (round 36 part K5, patch 0175, VGPU_HOST_GPU_FRONT, docs/prefill-r36.md) analyze_registers below with its equations solved over basic blocks
// (vgpu/host_gpu_r36_prefill.hpp, pressure). tests/unit/test_turbo_prefill_r36.cpp compares the two.
static RegisterUsage analyze_registers_r36(const EntryFn& fn, RegisterUsage out) {
  const size_t n = fn.body.size();
  hostgpu::r36pf::RegLists defs, uses;
  std::vector<uint32_t> d, u;
  size_t cap = 2;
  for (const Instr& ins : fn.body) {
    d.clear(), u.clear();
    collect(ins, d, u);
    for (uint32_t id : d) if (id < fn.num_regs) defs.ids.push_back(id);
    for (uint32_t id : u) if (id < fn.num_regs) uses.ids.push_back(id);
    defs.end(), uses.end();
    if (const auto* bx = std::get_if<OpBrx>(&ins.op)) cap = std::max(cap, bx->targets.size() + 1);
  }
  const auto succ = [&](size_t i, size_t* buf) -> int {
    const Instr& ins = fn.body[i];
    int cnt = 0;
    if (std::holds_alternative<OpRet>(ins.op)) return 0;
    const auto* br = std::get_if<OpBra>(&ins.op);
    const auto* bx = std::get_if<OpBrx>(&ins.op);
    if (br && br->target < n) buf[cnt++] = br->target;
    if (bx)
      for (size_t t : bx->targets)
        if (t < n) buf[cnt++] = t;
    if (((!br && !bx) || ins.has_pred) && i + 1 < n) buf[cnt++] = i + 1;
    return cnt;
  };
  std::vector<uint32_t> width(fn.num_regs, 1), is_pred(fn.num_regs, 0);
  for (const auto& [name, id] : fn.reg_ids) {
    if (id >= fn.num_regs) continue;
    auto it = fn.reg_decls.find(name);
    if (it == fn.reg_decls.end()) continue;
    if (it->second.kind == Type::Kind::Pred) is_pred[id] = 1;
    width[id] = slots_for(it->second);
  }
  const hostgpu::r36pf::Pressure p = hostgpu::r36pf::pressure(n, fn.num_regs, defs, uses, width, is_pred, cap, succ);
  out.peak_live = p.live;
  out.pred_regs = p.pred;
  out.regs_per_thread = std::max(((p.live + kAllocGranularity - 1) / kAllocGranularity) * kAllocGranularity, uint32_t{kAllocGranularity});
  return out;
}

RegisterUsage analyze_registers(const EntryFn& fn) {
  RegisterUsage out;
  out.local_bytes = fn.local_frame_size;
  if (fn.num_regs == 0 || fn.body.empty()) return out;

  const size_t n = fn.body.size();
  if (hostgpu::r36pf::front_on()) return analyze_registers_r36(fn, out);   // (round 36 part K5, patch 0175: the same numbers, over basic blocks)

  // Per-instruction definitions and uses, deduplicated.
  std::vector<std::vector<uint32_t>> defs(n), uses(n);
  for (size_t i = 0; i < n; ++i) {
    std::vector<uint32_t> d, u;
    collect(fn.body[i], d, u);
    auto keep = [&](std::vector<uint32_t>& src, std::vector<uint32_t>& dst) {
      std::sort(src.begin(), src.end());
      src.erase(std::unique(src.begin(), src.end()), src.end());
      for (uint32_t id : src)
        if (id < fn.num_regs) dst.push_back(id);
    };
    keep(d, defs[i]);
    keep(u, uses[i]);
  }

  // Successors. An unpredicated branch goes only to its target; a predicated
  // one may also fall through; ret ends the path.
  auto successors = [&](size_t i, size_t* buf) -> int {   // buf: room for succ_cap entries
    const Instr& ins = fn.body[i];
    if (std::holds_alternative<OpRet>(ins.op)) return 0;
    if (const auto* br = std::get_if<OpBra>(&ins.op)) {
      int cnt = 0;
      if (br->target < n) buf[cnt++] = br->target;
      if (ins.has_pred && i + 1 < n) buf[cnt++] = i + 1;
      return cnt;
    }
    if (const auto* bx = std::get_if<OpBrx>(&ins.op)) {
      // Any entry of the list may be taken, so all of them are successors;
      // the buffer is sized for that below.
      int cnt = 0;
      for (size_t t : bx->targets)
        if (t < n) buf[cnt++] = t;
      if (ins.has_pred && i + 1 < n) buf[cnt++] = i + 1;
      return cnt;
    }
    if (i + 1 < n) { buf[0] = i + 1; return 1; }
    return 0;
  };

  // Backward dataflow liveness. The earlier version approximated a live range
  // as first-definition to last-use and then extended everything that touched
  // a loop across the whole loop body -- which made every value in a
  // grid-stride loop look simultaneously live and reported 328 registers for a
  // kernel ptxas compiles into 14. A real fixed-point solve costs a few passes
  // and gets the answer right:
  //     live_out[i] = union of live_in over successors
  //     live_in[i]  = uses[i] + (live_out[i] - defs[i])
  const size_t words = (fn.num_regs + 63) / 64;
  std::vector<uint64_t> live_in(n * words, 0), live_out(n * words, 0), scratch(words, 0);
  auto bit_set = [](uint64_t* w, uint32_t id) { w[id >> 6] |= 1ull << (id & 63); };
  auto bit_clear = [](uint64_t* w, uint32_t id) { w[id >> 6] &= ~(1ull << (id & 63)); };

  // A branch list can name any number of entries; every other instruction has at most two successors.
  size_t succ_cap = 2;
  for (const Instr& in : fn.body)
    if (const auto* bx = std::get_if<OpBrx>(&in.op)) succ_cap = std::max(succ_cap, bx->targets.size() + 1);
  std::vector<size_t> succ(succ_cap);

  bool changed = true;
  while (changed) {
    changed = false;
    for (size_t ii = n; ii-- > 0;) {
      std::fill(scratch.begin(), scratch.end(), 0ull);
      const int ns = successors(ii, succ.data());
      for (int k = 0; k < ns; ++k) {
        const uint64_t* in = &live_in[succ[k] * words];
        for (size_t w = 0; w < words; ++w) scratch[w] |= in[w];
      }
      uint64_t* out_i = &live_out[ii * words];
      for (size_t w = 0; w < words; ++w)
        if (out_i[w] != scratch[w]) { out_i[w] = scratch[w]; changed = true; }

      // live_in = uses + (live_out - defs)
      for (size_t w = 0; w < words; ++w) scratch[w] = out_i[w];
      for (uint32_t id : defs[ii]) bit_clear(scratch.data(), id);
      for (uint32_t id : uses[ii]) bit_set(scratch.data(), id);
      uint64_t* in_i = &live_in[ii * words];
      for (size_t w = 0; w < words; ++w)
        if (in_i[w] != scratch[w]) { in_i[w] = scratch[w]; changed = true; }
    }
  }

  // Width of each register, from its declaration. Undeclared (inline-asm
  // locals) default to 32-bit.
  std::vector<uint32_t> width(fn.num_regs, 1), is_pred(fn.num_regs, 0);
  for (const auto& [name, id] : fn.reg_ids) {
    if (id >= fn.num_regs) continue;
    auto it = fn.reg_decls.find(name);
    if (it == fn.reg_decls.end()) continue;
    if (it->second.kind == Type::Kind::Pred) is_pred[id] = 1;
    width[id] = slots_for(it->second);
  }

  // Peak pressure: at each instruction, what is live on the way out plus
  // whatever this instruction defines -- a dead definition still needs a
  // register while it is being written.
  uint32_t peak = 0, ppeak = 0;
  for (size_t i = 0; i < n; ++i) {
    std::fill(scratch.begin(), scratch.end(), 0ull);
    const uint64_t* out_i = &live_out[i * words];
    for (size_t w = 0; w < words; ++w) scratch[w] = out_i[w];
    for (uint32_t id : defs[i]) bit_set(scratch.data(), id);
    uint32_t live = 0, plive = 0;
    for (size_t w = 0; w < words; ++w) {
      uint64_t bits = scratch[w];
      while (bits) {
        const uint32_t id = static_cast<uint32_t>(w * 64 + __builtin_ctzll(bits));
        bits &= bits - 1;
        if (is_pred[id]) ++plive;
        else live += width[id];
      }
    }
    peak = std::max(peak, live);
    ppeak = std::max(ppeak, plive);
  }

  out.peak_live = peak;
  out.pred_regs = ppeak;
  // Round up to the hardware's allocation granularity.
  out.regs_per_thread = ((peak + kAllocGranularity - 1) / kAllocGranularity) * kAllocGranularity;
  if (out.regs_per_thread == 0) out.regs_per_thread = kAllocGranularity;
  return out;
}

static Occupancy compute_occupancy_uncached(uint32_t regs_per_thread, uint32_t threads_per_block,
                                            uint32_t static_shared_bytes, uint32_t dynamic_shared_bytes,
                                            uint32_t regs_per_sm, uint32_t max_threads_per_sm,
                                            uint32_t max_blocks_per_sm, uint32_t shared_per_sm,
                                            uint32_t warp_size, const OccupancyRules& rules);

// (A launch asks for this each time, with the same numbers as the one before in a loop of launches of one kernel, and the
// answer takes a handful of 64-bit divisions: the last answer of the thread is kept.)
Occupancy compute_occupancy(uint32_t regs_per_thread, uint32_t threads_per_block,
                            uint32_t static_shared_bytes, uint32_t dynamic_shared_bytes,
                            uint32_t regs_per_sm, uint32_t max_threads_per_sm,
                            uint32_t max_blocks_per_sm, uint32_t shared_per_sm,
                            uint32_t warp_size, const OccupancyRules& rules) {
  struct Last {
    uint32_t in[9] = {};
    OccupancyRules rules;
    Occupancy out;
    bool valid = false;
  };
  thread_local Last last;
  const uint32_t in[9] = {regs_per_thread, threads_per_block, static_shared_bytes, dynamic_shared_bytes,
                          regs_per_sm, max_threads_per_sm, max_blocks_per_sm, shared_per_sm, warp_size};
  if (last.valid && std::memcmp(last.in, in, sizeof in) == 0 && last.rules.reg_alloc_unit == rules.reg_alloc_unit &&
      last.rules.sub_partitions == rules.sub_partitions && last.rules.regs_per_block == rules.regs_per_block &&
      last.rules.smem_alloc_unit == rules.smem_alloc_unit && last.rules.reserved_smem == rules.reserved_smem)
    return last.out;
  const Occupancy o = compute_occupancy_uncached(regs_per_thread, threads_per_block, static_shared_bytes, dynamic_shared_bytes,
                                                 regs_per_sm, max_threads_per_sm, max_blocks_per_sm, shared_per_sm, warp_size,
                                                 rules);
  std::memcpy(last.in, in, sizeof in);
  last.rules = rules;
  last.out = o;
  last.valid = true;
  return o;
}

static Occupancy compute_occupancy_uncached(uint32_t regs_per_thread, uint32_t threads_per_block,
                                            uint32_t static_shared_bytes, uint32_t dynamic_shared_bytes,
                                            uint32_t regs_per_sm, uint32_t max_threads_per_sm,
                                            uint32_t max_blocks_per_sm, uint32_t shared_per_sm,
                                            uint32_t warp_size, const OccupancyRules& rules) {
  Occupancy o;
  if (threads_per_block == 0 || warp_size == 0) return o;
  o.warps_per_block = (threads_per_block + warp_size - 1) / warp_size;
  if (o.warps_per_block == 0) return o;

  uint32_t by_warps = max_threads_per_sm / warp_size / o.warps_per_block;
  uint32_t by_blocks = max_blocks_per_sm;
  auto round_up = [](uint64_t v, uint64_t unit) { return unit > 1 ? (v + unit - 1) / unit * unit : v; };
  uint32_t by_regs = ~0u;
  if (regs_per_thread > 0 && regs_per_sm > 0) {
    // cudaOccMaxBlocksPerSMRegsLimit: a warp's registers in the allocation
    // unit; a block too big for the per-block file -- with its warps rounded
    // up to the sub-partitions, as the hardware checks -- fits nowhere; and
    // the warps that fit are counted per sub-partition.
    const uint64_t per_warp = round_up(uint64_t{regs_per_thread} * warp_size, rules.reg_alloc_unit);
    const uint32_t parts = std::max(1u, rules.sub_partitions);
    const uint64_t assumed = per_warp * round_up(o.warps_per_block, parts);
    if (rules.regs_per_block && (assumed > rules.regs_per_block ||
                                 per_warp * o.warps_per_block > rules.regs_per_block)) {
      by_regs = 0;
    } else if (per_warp) {
      const uint64_t warps = (regs_per_sm / parts) / per_warp * parts;
      by_regs = static_cast<uint32_t>(warps / o.warps_per_block);
    }
  }
  uint32_t by_shared = ~0u;
  // cudaOccMaxBlocksPerSMSmemLimit: the block's shared memory with the
  // driver's reservation, in the allocation unit.
  uint64_t shared = static_cast<uint64_t>(static_shared_bytes) + dynamic_shared_bytes;
  if (shared || rules.reserved_smem) shared = round_up(shared + rules.reserved_smem, rules.smem_alloc_unit);
  if (shared > 0 && shared_per_sm > 0)
    by_shared = static_cast<uint32_t>(shared_per_sm / shared);

  o.blocks_per_sm = std::min(std::min(by_warps, by_blocks), std::min(by_regs, by_shared));
  o.warps_per_sm = o.blocks_per_sm * o.warps_per_block;
  o.limited_by = (o.blocks_per_sm == by_regs)     ? "registers"
                 : (o.blocks_per_sm == by_shared) ? "shared memory"
                 : (o.blocks_per_sm == by_warps)  ? "warps"
                                                  : "blocks";
  return o;
}

}  // namespace vgpu::ptx
