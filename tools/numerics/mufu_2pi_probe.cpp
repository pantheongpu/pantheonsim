// sin.approx.2pi.ftz.f32 and cos.approx.2pi.ftz.f32 (PTX ISA 9.5) on a card, as PTX text the driver compiles itself.
//
// The .2pi forms take the angle in turns, which is what the card's MUFU.SIN and MUFU.COS take: ptxas 13.5 makes the one
// instruction of each, with nothing around it (sm_75, sm_89 and sm_90 alike). So their results over all 2^32 operands are
// those of the bare instruction, which tools/numerics/mufu/rtx3060.hashes.txt records; this probe prints the same hashes for
// the PTX forms, so that the two files can be compared line for line, and the card's results on the operands of
// nvidia/tests/data/mufu/rtx3060.vectors.txt in that file's format.
//
//   g++ -O2 -o mufu_2pi_probe mufu_2pi_probe.cpp -I$CUDA_HOME/include -L$CUDA_HOME/lib64/stubs -lcuda
//   mufu_2pi_probe --hash                      "<OP> <first input> <hash>" a chunk of 2^26 inputs, then "<OP> all <hash>"
//   mufu_2pi_probe --vectors <vectors.txt>     "= <OP>" then "<operand> <result>" for the SIN and COS operands of the file
//
// The hash is mufu_probe.cu's: FNV-1a 64 over each block of 4096 consecutive results (one 32-bit result a step), then over
// the blocks' hashes (one 64-bit value a step) for a chunk, and over every block for "all".
#include <cuda.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

const uint64_t kFnvBasis = 0xcbf29ce484222325ull, kFnvPrime = 0x100000001b3ull;
const unsigned kLog2Block = 12;

// dump(out, base, n): out[i] = f(base + i). hash(out, base, log2_block, n): out[t] = FNV-1a 64 of f over 2^log2_block inputs.
std::string ptx(const char* op) {
  return std::string(".version 9.5\n.target sm_75\n.address_size 64\n"
                     ".visible .entry dump(.param .u64 po, .param .u32 pb, .param .u32 pn)\n{\n"
                     " .reg .b32 %r<8>; .reg .b64 %rd<4>; .reg .f32 %f<2>; .reg .pred %p;\n"
                     " ld.param.u64 %rd1, [po]; ld.param.u32 %r1, [pb]; ld.param.u32 %r2, [pn];\n"
                     " mov.u32 %r3, %ctaid.x; mov.u32 %r4, %ntid.x; mov.u32 %r5, %tid.x; mad.lo.u32 %r3, %r3, %r4, %r5;\n"
                     " setp.ge.u32 %p, %r3, %r2; @%p bra done;\n"
                     " add.u32 %r6, %r1, %r3; mov.b32 %f0, %r6;\n"
                     " ") + op + " %f1, %f0;\n"
                     " mov.b32 %r7, %f1; mul.wide.u32 %rd2, %r3, 4; add.u64 %rd2, %rd1, %rd2; st.global.u32 [%rd2], %r7;\n"
                     "done:\n ret;\n}\n"
                     ".visible .entry hash(.param .u64 po, .param .u32 pb, .param .u32 pl, .param .u32 pn)\n{\n"
                     " .reg .b32 %r<12>; .reg .b64 %rd<8>; .reg .f32 %f<2>; .reg .pred %p;\n"
                     " ld.param.u64 %rd1, [po]; ld.param.u32 %r1, [pb]; ld.param.u32 %r2, [pl]; ld.param.u32 %r3, [pn];\n"
                     " mov.u32 %r4, %ctaid.x; mov.u32 %r5, %ntid.x; mov.u32 %r6, %tid.x; mad.lo.u32 %r4, %r4, %r5, %r6;\n"
                     " setp.ge.u32 %p, %r4, %r3; @%p bra done;\n"
                     " shl.b32 %r7, %r4, %r2; add.u32 %r7, %r1, %r7;\n"
                     " shl.b32 %r8, 1, %r2; mov.u32 %r9, 0;\n"
                     " mov.u64 %rd3, 0xcbf29ce484222325;\n"
                     "loop:\n"
                     " add.u32 %r10, %r7, %r9; mov.b32 %f0, %r10;\n"
                     " " + op + " %f1, %f0;\n"
                     " mov.b32 %r11, %f1; cvt.u64.u32 %rd4, %r11; xor.b64 %rd3, %rd3, %rd4; mul.lo.u64 %rd3, %rd3, 0x100000001b3;\n"
                     " add.u32 %r9, %r9, 1; setp.lt.u32 %p, %r9, %r8; @%p bra loop;\n"
                     " mul.wide.u32 %rd5, %r4, 8; add.u64 %rd5, %rd1, %rd5; st.global.u64 [%rd5], %rd3;\n"
                     "done:\n ret;\n}\n";
}

void ok(CUresult r, const char* what) {
  if (r == CUDA_SUCCESS) return;
  const char* s = "?";
  cuGetErrorString(r, &s);
  std::fprintf(stderr, "%s: %s\n", what, s);
  std::exit(1);
}

struct Op {
  const char* name;
  CUmodule mod;
  CUfunction dump, hash;
};

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: mufu_2pi_probe --hash | --vectors <vectors.txt>\n");
    return 2;
  }
  const std::string mode = argv[1];
  ok(cuInit(0), "cuInit");
  CUdevice dev;
  ok(cuDeviceGet(&dev, 0), "cuDeviceGet");
  CUcontext ctx;
  ok(cuCtxCreate(&ctx, nullptr, 0, dev), "cuCtxCreate");
  char name[256] = "?";
  cuDeviceGetName(name, sizeof name, dev);
  int drv = 0;
  cuDriverGetVersion(&drv);
  Op ops[2] = {{"COS", nullptr, nullptr, nullptr}, {"SIN", nullptr, nullptr, nullptr}};
  for (Op& o : ops) {
    const std::string text = ptx(o.name[0] == 'S' ? "sin.approx.2pi.ftz.f32" : "cos.approx.2pi.ftz.f32");
    ok(cuModuleLoadData(&o.mod, text.c_str()), "cuModuleLoadData (the driver compiles the PTX)");
    ok(cuModuleGetFunction(&o.dump, o.mod, "dump"), "dump");
    ok(cuModuleGetFunction(&o.hash, o.mod, "hash"), "hash");
  }
  const uint32_t step = 1u << 22;
  CUdeviceptr buf;
  ok(cuMemAlloc(&buf, static_cast<size_t>(step) * 8), "cuMemAlloc");

  if (mode == "--hash") {
    std::printf("# mufu_2pi_probe hash card=%s driver=%d chunk=2^26 block=2^%u\n", name, drv, kLog2Block);
    const uint64_t chunk = 1ull << 26, blocks = chunk >> kLog2Block;
    std::vector<uint64_t> bh(static_cast<size_t>(blocks));
    for (Op& o : ops) {
      uint64_t total = kFnvBasis;
      for (uint64_t s = 0; s < (1ull << 32); s += chunk) {
        uint32_t base = static_cast<uint32_t>(s), log2b = kLog2Block, n = static_cast<uint32_t>(blocks);
        void* args[] = {&buf, &base, &log2b, &n};
        ok(cuLaunchKernel(o.hash, (n + 255) / 256, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr), "launch (hash)");
        ok(cuCtxSynchronize(), "the kernel (hash)");
        ok(cuMemcpyDtoH(bh.data(), buf, n * 8), "cuMemcpyDtoH");
        uint64_t h = kFnvBasis;
        for (uint32_t i = 0; i < n; ++i) { h = (h ^ bh[i]) * kFnvPrime; total = (total ^ bh[i]) * kFnvPrime; }
        std::printf("%s %08llx %016llx\n", o.name, static_cast<unsigned long long>(s), static_cast<unsigned long long>(h));
        std::fflush(stdout);
      }
      std::printf("%s all %016llx\n", o.name, static_cast<unsigned long long>(total));
    }
    return 0;
  }
  if (mode == "--vectors" && argc > 2) {
    // The operands of the SIN and COS sections of a vectors file.
    std::ifstream in(argv[2]);
    if (!in) { std::fprintf(stderr, "cannot read %s\n", argv[2]); return 1; }
    std::string section, line;
    std::vector<uint32_t> operands[2];
    while (std::getline(in, line)) {
      if (line.empty() || line[0] == '#') continue;
      if (line[0] == '=') { section = line.substr(2); continue; }
      const int k = section == "COS" ? 0 : section == "SIN" ? 1 : -1;
      if (k < 0) continue;
      std::istringstream ls(line);
      std::string a;
      ls >> a;
      operands[k].push_back(static_cast<uint32_t>(std::stoul(a, nullptr, 16)));
    }
    std::printf("# sin.approx.2pi.ftz.f32 and cos.approx.2pi.ftz.f32 on %s (driver %d), the PTX compiled by the driver\n", name, drv);
    for (int k = 0; k < 2; ++k) {
      std::printf("= %s\n", ops[k].name);
      for (uint32_t x : operands[k]) {
        uint32_t base = x, n = 1, r = 0;
        void* args[] = {&buf, &base, &n};
        ok(cuLaunchKernel(ops[k].dump, 1, 1, 1, 32, 1, 1, 0, nullptr, args, nullptr), "launch (dump)");
        ok(cuCtxSynchronize(), "the kernel (dump)");
        ok(cuMemcpyDtoH(&r, buf, 4), "cuMemcpyDtoH");
        std::printf("%08x %08x\n", x, r);
      }
    }
    return 0;
  }
  std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
  return 2;
}
