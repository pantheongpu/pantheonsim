#!/usr/bin/env bash
# Rebuilds the gfx942 code object the code-object tests read. Checked in
# because no ROCm is needed to read one, and a test should not depend on a
# compiler being installed: clang with the amdgcn target builds it.
#
#   amd/tests/data/build.sh [clang]
#
# The kernel is written against clang's AMDGPU builtins rather than HIP, so it
# builds with no ROCm headers present.
set -euo pipefail
cd "$(dirname "$0")"
clang=${1:-clang}
sources="vector_add ops math memory globals grid bytes int64 atomics mixed half calls builtins packed spill crosslane doubles narrow lds idioms counters memruns"
for src in $sources; do
  "$clang" -x c -target amdgcn-amd-amdhsa -mcpu=gfx942 -nogpulib -O2 -c "$src.c" -o "$src.gfx942.o"
  echo "wrote $(pwd)/$src.gfx942.o"
done

# The executor's kernels for gfx1100, gfx1201 and gfx1030 too (RDNA3, RDNA4
# and RDNA2, wave32), which the same tests run with VGPU_TEST_TARGET. builtins, crosslane, idioms and counters
# use CDNA's own instructions (s_memtime, row broadcasts, sdot4, MFMA) and are
# not built for it.
for src in vector_add ops math memory globals grid bytes int64 atomics mixed half calls packed spill doubles narrow lds memruns; do
  "$clang" -x c -target amdgcn-amd-amdhsa -mcpu=gfx1100 -nogpulib -O2 -c "$src.c" -o "$src.gfx1100.o"
  "$clang" -x c -target amdgcn-amd-amdhsa -mcpu=gfx1201 -nogpulib -O2 -c "$src.c" -o "$src.gfx1201.o"
  "$clang" -x c -target amdgcn-amd-amdhsa -mcpu=gfx1030 -nogpulib -O2 -c "$src.c" -o "$src.gfx1030.o"
  echo "wrote $(pwd)/$src.gfx1100.o, $src.gfx1201.o and $src.gfx1030.o"
done

# And for gfx1250 (CDNA 5, MI455X; wave32), with a clang that knows it (ROCm 7.2's). Built by compiler, run by
# the simulator: no card has checked what these kernels do on it.
for src in vector_add ops math memory globals grid bytes int64 atomics mixed half calls packed spill doubles narrow lds memruns; do
  "$clang" -x c -target amdgcn-amd-amdhsa -mcpu=gfx1250 -nogpulib -O2 -c "$src.c" -o "$src.gfx1250.o"
  echo "wrote $(pwd)/$src.gfx1250.o"
done

# Work-groups that wait on one another (test_amd_lockstep_threads): gfx942 and gfx1100 (wave32).
for t in gfx942 gfx1100; do
  "$clang" -x c -target amdgcn-amd-amdhsa -mcpu=$t -nogpulib -O2 -c lockstep_threads.c -o "lockstep_threads.$t.o"
  echo "wrote $(pwd)/lockstep_threads.$t.o"
done

# The narrow-run kernels (test_amd_gcn_narrowruns), for the five targets memruns runs on.
for t in gfx942 gfx1100 gfx1201 gfx1030 gfx1250; do
  "$clang" -x c -target amdgcn-amd-amdhsa -mcpu=$t -nogpulib -O2 -c narrowruns.c -o "narrowruns.$t.o"
  echo "wrote $(pwd)/narrowruns.$t.o"
done

# vector_add for the RDNA generic targets (test_amd_gcn_asm), which need a
# clang that knows them (ROCm's; LLVM 19 and later).
for t in gfx11-generic gfx12-generic; do
  "$clang" -x c -target amdgcn-amd-amdhsa -mcpu=$t -nogpulib -O2 -c vector_add.c -o vector_add.$t.o ||
    echo "this clang has no $t: keeping vector_add.$t.o as it is"
done

# The scratch kernel for gfx90a too, which reaches its private memory through
# a buffer resource rather than flat scratch (test_amd_gcn_memory).
"$clang" -x c -target amdgcn-amd-amdhsa -mcpu=gfx90a -nogpulib -O2 -c memory.c -o memory.gfx90a.o
echo "wrote $(pwd)/memory.gfx90a.o"

# Kernels written in assembly, for instructions a compiler emits only now and
# then (test_amd_gcn_asm).
for src in asm_sopk asm_scalar asm_memory asm_flat_d16 asm_vector asm_libs asm_logic asm_atomics asm_bcast asm_wait asm_realtime asm_isa_gaps asm_lds64 asm_ldsf32 asm_cvt_ubyte asm_dot_clamp asm_hwid asm_quad asm_mulhi asm_xf32 asm_permute_exec asm_barrier_order asm_vop3_gaps asm_mfma_order asm_buffer_lds_cdna3 asm_atomic_race asm_dyn_stack asm_lds_banks; do
  "$clang" -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx942 -c "$src.s" -o "$src.gfx942.o"
  echo "wrote $(pwd)/$src.gfx942.o"
done

# And for gfx950, for what only it has (test_amd_gcn_asm).
for src in asm_lds_dma asm_ds_tr asm_buffer_lds asm_minmax3 asm_scalef32; do
  "$clang" -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx950 -c "$src.s" -o "$src.gfx950.o"
  echo "wrote $(pwd)/$src.gfx950.o"
done

# And for gfx90a (MI200), whose image instructions (MIMG) are its own (test_amd_gcn_asm).
for src in asm_images90a; do
  "$clang" -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx90a -c "$src.s" -o "$src.gfx90a.o"
  echo "wrote $(pwd)/$src.gfx90a.o"
done

# And for gfx1100 (RDNA3, wave32), for what only RDNA has (test_amd_gcn_asm).
for src in asm_permlane asm_images asm_wave asm_literal asm_fminmax11 asm_hwid11; do
  "$clang" -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1100 -c "$src.s" -o "$src.gfx1100.o"
  echo "wrote $(pwd)/$src.gfx1100.o"
done

# And for gfx1201 (RDNA4), for what only it has (test_amd_gcn_asm).
for src in asm_ttmp asm_cycles asm_fminmax12 asm_salu_f16 asm_hwid12; do
  "$clang" -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1201 -c "$src.s" -o "$src.gfx1201.o"
  echo "wrote $(pwd)/$src.gfx1201.o"
done

# What the CDNA ISA guides define and the executor used to refuse (test_amd_gcn_cdna_gaps): one source a target, run through the C
# preprocessor for the spelling of the sc0/glc bit and for what only some parts have (GFX90A, GFX942 or GFX950 is defined).
for src in asm_cdna_mem64 asm_cdna_ldsdma asm_cdna_ds asm_cdna_scalar asm_cdna_valu asm_cdna_formats asm_cdna_pk asm_cdna_refused; do
  for t in gfx90a gfx942 gfx950; do
    "$clang" -x assembler-with-cpp -D"$(echo "$t" | tr a-z A-Z)" -target amdgcn-amd-amdhsa -mcpu=$t -c "$src.s" -o "$src.$t.o"
    echo "wrote $(pwd)/$src.$t.o"
  done
done

# Three bugs other programs ran into (test_amd_gcn_issues_nov11): the same preprocessor scheme, gfx90a and gfx942.
for t in gfx90a gfx942; do
  "$clang" -x assembler-with-cpp -D"$(echo "$t" | tr a-z A-Z)" -target amdgcn-amd-amdhsa -mcpu=$t -c asm_issues_nov11.s -o asm_issues_nov11.$t.o
  echo "wrote $(pwd)/asm_issues_nov11.$t.o"
done

# A whole-wave load into accumulation registers not used yet (test_amd_gcn_issue621): the same scheme.
for t in gfx90a gfx942; do
  "$clang" -x assembler-with-cpp -D"$(echo "$t" | tr a-z A-Z)" -target amdgcn-amd-amdhsa -mcpu=$t -c asm_issue621.s -o asm_issue621.$t.o
  echo "wrote $(pwd)/asm_issue621.$t.o"
done

# The clamp and output modifier of v_div_fmas and v_div_fixup (test_amd_gcn_div_clamp, issue #613): the same scheme, gfx90a and gfx942.
for t in gfx90a gfx942; do
  "$clang" -x assembler-with-cpp -D"$(echo "$t" | tr a-z A-Z)" -target amdgcn-amd-amdhsa -mcpu=$t -c asm_div_clamp.s -o asm_div_clamp.$t.o
  echo "wrote $(pwd)/asm_div_clamp.$t.o"
done

# The clamp bit of the integer instructions (test_amd_gcn_int_clamp): the same scheme, gfx90a, gfx942 and gfx1030 (wave32).
for t in gfx90a gfx942 gfx1030; do
  "$clang" -x assembler-with-cpp -D"$(echo "$t" | tr a-z A-Z)" -target amdgcn-amd-amdhsa -mcpu=$t -c asm_int_clamp.s -o asm_int_clamp.$t.o
  echo "wrote $(pwd)/asm_int_clamp.$t.o"
done

# The modifiers the clamp rounds left (test_amd_gcn_mods): SDWA, DPP, VOP3P, v_div_scale; the same scheme, gfx90a, gfx942, gfx1030 and gfx1100.
for t in gfx90a gfx942 gfx1030 gfx1100; do
  "$clang" -x assembler-with-cpp -D"$(echo "$t" | tr a-z A-Z)" -target amdgcn-amd-amdhsa -mcpu=$t -c asm_mods.s -o asm_mods.$t.o
  echo "wrote $(pwd)/asm_mods.$t.o"
done

# What a 16-bit result leaves in the destination's high half (test_amd_gcn_hi16): the same scheme, gfx90a, gfx942, gfx1030 and gfx1100.
for t in gfx90a gfx942 gfx1030 gfx1100; do
  "$clang" -nogpulib -x assembler-with-cpp -D"$(echo "$t" | tr a-z A-Z)" -target amdgcn-amd-amdhsa -mcpu=$t -c asm_hi16.s -o asm_hi16.$t.o
  echo "wrote $(pwd)/asm_hi16.$t.o"
done

# Which NaN a float instruction gives (test_amd_gcn_nan): gfx1030 (wave32), the object the cards ran.
"$clang" -nogpulib -x assembler-with-cpp -target amdgcn-amd-amdhsa -mcpu=gfx1030 -c asm_nan.s -o asm_nan.gfx1030.o
echo "wrote $(pwd)/asm_nan.gfx1030.o"
# The same for the forms asm_nan.s leaves out (test_amd_gcn_nan2): SDWA, DPP, fmamk/fmaak, packed, doubles, dot products.
"$clang" -nogpulib -x assembler-with-cpp -target amdgcn-amd-amdhsa -mcpu=gfx1030 -c asm_nan2.s -o asm_nan2.gfx1030.o
echo "wrote $(pwd)/asm_nan2.gfx1030.o"
# v_dot2_f32_f16 and v_dot2c_f32_f16 of gfx1030, on the rows of tools/numerics/amd/gfx1030.dot2.txt (test_amd_gcn_dot2).
"$clang" -nogpulib -x assembler-with-cpp -target amdgcn-amd-amdhsa -mcpu=gfx1030 -c asm_dot2.s -o asm_dot2.gfx1030.o
echo "wrote $(pwd)/asm_dot2.gfx1030.o"

# gfx1250's: the same for what the CDNA 5 document defines and the executor refused (test_amd_gcn_cdna_gaps).
for src in asm_cdna5_gaps; do
  "$clang" -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -c "$src.s" -o "$src.gfx1250.o"
  echo "wrote $(pwd)/$src.gfx1250.o"
done

# The same code as the assembler writes it, which the decoder's test compares
# against instruction by instruction. llvm-objdump ships with clang; without
# it the listing already checked in stays as it is.
objdump=${2:-$(dirname "$(readlink -f "$(command -v "$clang")")")/llvm-objdump}
if [[ -x "$objdump" ]]; then
  for src in $sources asm_sopk asm_scalar asm_memory asm_vector asm_libs asm_logic asm_atomics asm_bcast asm_wait asm_isa_gaps asm_lds64 asm_ldsf32 asm_cvt_ubyte asm_dot_clamp; do
    "$objdump" -d --mcpu=gfx942 "$src.gfx942.o" |
      sed -n 's/^\t\(.*\)\/\/ .*/\1/p' | sed 's/[[:space:]]*$//; s/  */ /g' > "$src.gfx942.dis"
    echo "wrote $(pwd)/$src.gfx942.dis ($(wc -l < "$src.gfx942.dis") instructions)"
  done
  # Where each instruction of counters' first kernel sits (hex, no 0x): what
  # the PC sampling test expects the sampled program counters to be.
  "$objdump" -d --mcpu=gfx942 counters.gfx942.o | sed -n '/<counted_mix>:/,/s_endpgm/p' |
    sed -n 's/^\t.*\/\/ \([0-9A-F]*\):.*/\1/p' | sed 's/^0*\(.\)/\1/' > counters.gfx942.pcs
  echo "wrote $(pwd)/counters.gfx942.pcs ($(wc -l < counters.gfx942.pcs) instructions)"
else
  echo "no llvm-objdump beside $clang: keeping the listing as it is"
fi

# Offload bundles as ROCm's libraries carry device code: one code object for
# each of three targets, plain, compressed with zstd by clang's bundler, and
# compressed with zlib in the format clang wrote before (version 2: sizes and
# a hash ahead of the stream). And two kernels linked into one object, as
# Tensile links its libraries, each keeping its own metadata note.
bundler=$(dirname "$(readlink -f "$(command -v "$clang")")")/clang-offload-bundler
lld=$(dirname "$(readlink -f "$(command -v "$clang")")")/ld.lld
if [[ -x "$bundler" && -x "$lld" ]]; then
  targets=host-x86_64-unknown-linux-gnu,hipv4-amdgcn-amd-amdhsa--gfx90a
  targets=$targets,hipv4-amdgcn-amd-amdhsa--gfx942:xnack+,hipv4-amdgcn-amd-amdhsa--gfx942:xnack-
  inputs=(--input=/dev/null --input=asm_sopk.gfx942.o --input=asm_scalar.gfx942.o --input=asm_vector.gfx942.o)
  "$bundler" --type=o --targets=$targets "${inputs[@]}" --output=bundle.bin
  "$bundler" --type=o --targets=$targets "${inputs[@]}" --output=bundle_zstd.bin --compress
  python3 -c '
import hashlib, struct, zlib
raw = open("bundle.bin", "rb").read()
packed = zlib.compress(raw, 9)
head = b"CCOB" + struct.pack("<HHII", 2, 0, 24 + len(packed), len(raw)) + hashlib.md5(raw).digest()[:8]
open("bundle_zlib.bin", "wb").write(head + packed)'
  # A bundle with generic code as well as a processor's own: gfx9-4-generic
  # (asm_sopk) and gfx942 with XNACK off (asm_vector), compressed.
  targets=host-x86_64-unknown-linux-gnu,hipv4-amdgcn-amd-amdhsa--gfx9-4-generic
  targets=$targets,hipv4-amdgcn-amd-amdhsa--gfx942:xnack-
  "$bundler" --type=o --targets=$targets --input=/dev/null --input=asm_sopk.gfx942.o --input=asm_vector.gfx942.o \
    --output=bundle_generic.bin --compress
  "$lld" -shared asm_scalar.gfx942.o asm_vector.gfx942.o -o linked.gfx942.hsaco
  # And the kernels an HSA program loads (amd/tests/hsa), linked as ROCm's
  # loader wants them.
  "$lld" -shared vector_add.gfx942.o -o vector_add.gfx942.hsaco
  echo "wrote the bundles, linked.gfx942.hsaco and vector_add.gfx942.hsaco"
fi

# devmalloc.gfx942.hsaco: device-side malloc and free (devmalloc.cpp), which needs hipcc. Run by
# test_amd_runtime_gaps. hipcc --genco writes an offload bundle; the code object is its gfx942 entry.
#   hipcc --genco --offload-arch=gfx942 -O1 devmalloc.cpp -o devmalloc.co
#   clang-offload-bundler --unbundle --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx942 \
#       --input=devmalloc.co --output=devmalloc.gfx942.hsaco

# One-instruction kernels for the cross-architecture census (test_amd_gcn_cross_arch), every AMD target the simulator runs. gfx1250 needs
# a clang that knows it (ROCm 7.2's).
for t in gfx90a gfx942 gfx950 gfx1030 gfx1100 gfx1201 gfx1250; do
  "$clang" -x c -target amdgcn-amd-amdhsa -mcpu=$t -nogpulib -O2 -c xarch.c -o "xarch.$t.o"
  echo "wrote $(pwd)/xarch.$t.o"
done
