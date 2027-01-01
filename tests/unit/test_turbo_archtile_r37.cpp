// Round 37 part D (patch 0199, docs/torchfirst-a10g-r37.md): which kernels are cub's or thrust's by name, and when the card's image may not run them. No card.
#include "vgpu/host_gpu_r37_archtile.hpp"
#include "vtest.hpp"

namespace at = vgpu::hostgpu::r37at;
using vgpu::hostgpu::CardCandidate;

static const char* const kOnesweep =
    "_ZN14at_cuda_detail3cub6detail10radix_sort29DeviceRadixSortOnesweepKernelINS1_5radix10policy_hubIlN2at4cuda3cub6detail10OpaqueTypeILi8EEEyE10Policy1000ELNS0_9SortOrderE0ElSB_yiiNS1_"
    "21identity_decomposer_tEEEvPT5_SH_PT3_PKSI_PT1_PKSM_PT2_PKSQ_T4_iiT6_";

VTEST(kernels_of_cub_and_thrust_by_their_namespace) {
  VCHECK(at::tuned(kOnesweep));
  VCHECK(at::tuned("_ZN3cub25CUB_300001_SM_860_900_NS_6detail6reduce18DeviceReduceKernelIiEEvv"));
  VCHECK(at::tuned("_ZN6thrust45THRUST_300001_SM_750_800_860_900_1000_1200_NS8cuda_cub4core6detail13_kernel_agentINS1_8__unique9InitAgentEEvDpT0_"));
  VCHECK(at::tuned("_ZN12_GLOBAL__N_13app3cub1fEv"));
}

VTEST(other_kernels_are_not) {
  VCHECK(!at::tuned("_ZN2at4cuda3cub17final_scan_kernelILi128ELi16EN3c107complexIdEEEEvPKT1_PS6_S9_li"));   // (PyTorch's own, sizes fixed in its source)
  VCHECK(!at::tuned("_ZN2at6native18radixSortKVInPlaceILin2ELin1ELi128ELi32ElljEEvNS_4cuda6detail10TensorInfoIT3_T5_EES6_S6_S6_NS4_IT4_S6_EES6_b"));
  VCHECK(!at::tuned("_ZN3app6kernelIN6thrust7complexIfEEEEvPT_"));   // (a thrust type among its template arguments)
  VCHECK(!at::tuned("_Z6kernelIN3cub4TileEEvT_"));
  VCHECK(!at::tuned("cub"));
  VCHECK(!at::tuned(""));
  VCHECK(!at::tuned("_ZN"));
  VCHECK(!at::tuned("_ZN99cub"));                       // (a length past the end)
  VCHECK(!at::tuned("_ZN99999999999999999999999999cub"));
  VCHECK(!at::tuned("_ZN0cub"));
  VCHECK(!at::tuned("_ZN4cubs1fEv"));
}

VTEST(refused_only_between_architectures) {
  VCHECK(at::refused(kOnesweep, 75, 86));
  VCHECK(at::refused(kOnesweep, 90, 86));
  VCHECK(at::refused(kOnesweep, 86, 120));
  VCHECK(!at::refused(kOnesweep, 86, 86));               // (a simulated RTX 4090 on an A10G runs the module's sm_86 image too)
  VCHECK(at::refused(kOnesweep, 0, 86));                 // (not known)
  VCHECK(!at::refused("_Z4axpyPfPKff", 75, 86));
}

VTEST(two_builds_shaped_apart) {
  VCHECK(!at::built_apart({75, 0, 0}, {86, 0, 0}));
  VCHECK(!at::built_apart({75, 256, 4096}, {86, 256, 4096}));
  VCHECK(at::built_apart({75, 256, 4096}, {86, 128, 4096}));
  VCHECK(at::built_apart({75, 0, 4096}, {86, 128, 4096}));
  VCHECK(at::built_apart({75, 256, 4096}, {86, 256, 8192}));
  VCHECK(!at::built_apart({86, 256, 4096}, {86, 128, 8192}));   // (one architecture: whatever the images say)
  VCHECK(at::built_apart({75, 256, 35904}, {86, 384, 32768}));  // (cub's onesweep, PyTorch 2.14.1)
}

VTEST(the_drivers_shared_memory_and_padding_are_not_a_shape) {
  VCHECK(!at::built_apart({90, 0, 1024}, {86, 0, 0}));          // (FlashAttention's kernels)
  VCHECK(!at::built_apart({86, 0, 0}, {120, 0, 1024}));
  VCHECK(!at::built_apart({90, 0, 0}, {120, 0, 1024}));
  VCHECK(!at::built_apart({90, 128, 5120}, {86, 128, 4096}));
  VCHECK(!at::built_apart({75, 0, 72}, {86, 0, 80}));
  VCHECK(at::built_apart({90, 128, 9216}, {86, 128, 4096}));
  VCHECK(at::built_apart({80, 128, 5120}, {86, 128, 4096}));    // (no such bytes before sm_90)
}

VTEST(the_simulated_cards_ptx) {
  std::vector<CardCandidate> v(4);
  const int arch[] = {75, 86, 90, 80};
  for (size_t i = 0; i < v.size(); ++i) v[i].kind = i == 3 ? CardCandidate::Cubin : CardCandidate::Ptx, v[i].arch = arch[i];
  VCHECK(at::ptx_arch(v, 75) == 75);
  VCHECK(at::ptx_arch(v, 80) == 75);   // (its cubin is not PTX)
  VCHECK(at::ptx_arch(v, 89) == 86);
  VCHECK(at::ptx_arch(v, 120) == 90);
  VCHECK(at::ptx_arch(v, 70) == 0);
}

VTEST(ggmls_flash_attention_across_ampere) {
  const char* k = "_Z18flash_attn_ext_f16ILi256ELi256ELi8ELi4ELb0ELb0EEvPKcS1_S1_S1_S1_PKiPfP6float2ffffjfi5uint3iiiiiiiiiiiliiliiiiil";
  VCHECK(at::refused(k, 75, 86));
  VCHECK(at::refused(k, 86, 75));
  VCHECK(!at::refused(k, 80, 86));
  VCHECK(!at::refused(k, 86, 120));
  VCHECK(!at::refused("_Z25flash_attn_stream_k_fixupILi256ELi2ELi4EEvPfPK6float2iiiii", 75, 86));
}

VTEST(the_launch_bound_of_a_ptx_entry) {
  const char* t =
      ".version 8.0\n.target sm_86\n.visible .entry _Z1fPi(\n\t.param .u64 _Z1fPi_param_0\n)\n.maxntid 128, 2, 1\n.minnctapersm 2\n{\n\tret;\n}\n"
      ".visible .entry _Z1fPii(\n\t.param .u64 a\n)\n{\n\t// .maxntid 7\n}\n.entry g(.param .u32 g)\n\t.maxntid 64\n{ call _Z1h; }\n.func _Z1h(\n)\n{ }\n";
  VCHECK(at::ptx_bound(t, "_Z1fPi") == 256);
  VCHECK(at::ptx_bound(t, "_Z1fPii") == 0);
  VCHECK(at::ptx_bound(t, "g") == 64);
  VCHECK(at::ptx_bound(t, "_Z1h") == -1);   // (not an entry)
  VCHECK(at::ptx_bound(t, "_Z1f") == -1);
  VCHECK(at::ptx_bound("", "g") == -1);
}

VTEST(cub_kernels_of_one_policy) {
  const std::string d = "_ZN14at_cuda_detail3cub6detail", sweep = d + "6select23DeviceSelectSweepKernelINS2_10policy_hubIlbiLb0ELNS0_10SelectImplE0EE10Policy1000EPKlEEvT0_",
                    init = d + "4scan23DeviceCompactInitKernelINS0_13ScanTileStateIiLb1EEEPlEEvT_iT0_", single = d + "6reduce28DeviceReduceSingleTileKernelINS2_10policy_hubIiyE10Policy1000EPiEEvT0_",
                    reduce = d + "6reduce18DeviceReduceKernelINS2_10policy_hubIiyE10Policy1000EPiEEvT0_";
  VCHECK(at::tuned(sweep) && at::tuned(init) && at::tuned(single) && at::tuned(reduce));
  VCHECK(!at::refused(sweep, 75, 86));   // (torch.nonzero of a simulated T4 on an A10G)
  VCHECK(!at::refused(sweep, 89, 75));
  for (int a : {80, 90, 120})
    for (int b : {75, 86, 90, 120})
      if (a != b) VCHECK(at::refused(sweep, a, b) && at::refused(sweep, b, a));
  VCHECK(!at::refused(init, 75, 120) && !at::refused(init, 90, 86));
  for (const std::string& k : {single, reduce}) VCHECK(!at::refused(k, 75, 86) && !at::refused(k, 90, 86) && at::refused(k, 86, 120) && at::refused(k, 100, 120) && at::refused(k, 52, 86));
  VCHECK(at::refused(sweep, 0, 86) && at::refused(init, 0, 86));   // (not known)
  // Merge sort: one policy from sm_60 on; the partition takes none. Never below, never with a hub of the program's own or a selector, and the shapes still count.
  const std::string ms = d + "10merge_sort";
  for (const int sim : {60, 75, 80, 86, 90, 100, 120})
    for (const int card : {75, 86, 90, 120}) {
      if (sim == card) continue;
      VCHECK(!at::refused(ms + "26DeviceMergeSortMergeKernelINS2_10policy_hubIPlE9Policy600ES5_PNS0_8NullTypeEEEvbT0_", sim, card));
      VCHECK(!at::refused(ms + "30DeviceMergeSortBlockSortKernelINS2_10policy_hubIPlE9Policy600ES5_PNS0_8NullTypeEEEvbT0_", sim, card));
      VCHECK(!at::refused(ms + "30DeviceMergeSortPartitionKernelIPlyN6thrust4lessIlEElEEvbT_", sim, card));
    }
  VCHECK(at::refused(ms + "26DeviceMergeSortMergeKernelINS2_10policy_hubIPlE9Policy600ES5_EEvbT0_", 52, 86));
  for (const char* k : {"26DeviceMergeSortMergeKernelI", "30DeviceMergeSortBlockSortKernelI"})
    for (const char* hub : {"10policy_hubIPlE", "N3app10policy_hubIPlE", "NS1_10policy_hubIPlE", "NS2_15policy_selectorE", "NS2_26policy_selector_from_typesIPlEE"})
      VCHECK(at::refused(ms + k + hub + "9Policy600ES5_EEvbT0_", 86, 120));
  VCHECK(at::refused(d + "13unique_by_key29DeviceUniqueByKeySweepKernelINS2_10policy_hubIliE10Policy1000EPlEEvT0_", 86, 120));
  VCHECK(at::refused("_ZN14at_cuda_detail3cub26DeviceMergeSortMergeKernelINS0_10policy_hubIPlE9Policy600ES5_EEvbT0_", 75, 86));
  // With cub's version namespace, without a wrapper and with one.
  VCHECK(!at::refused("_ZN3cub25CUB_300001_SM_750_860_NS_6detail6reduce18DeviceReduceKernelINS2_10policy_hubIiyE10Policy1000EPiEEvT0_", 75, 86));
  VCHECK(!at::refused("_ZN14at_cuda_detail3cub25CUB_300001_SM_750_860_NS_6detail6select23DeviceSelectSweepKernelINS3_10policy_hubIiyE10Policy1000EPiEEvT0_", 75, 86));
  // A program's own policy_hub: in the global namespace, in one of its own, in the wrapping namespace or cub's outer ones; and a hub further back in the arguments.
  for (const std::string& f : {d + "6reduce18DeviceReduceKernelI", d + "6reduce28DeviceReduceSingleTileKernelI", d + "6select23DeviceSelectSweepKernelI"})
    for (const char* hub : {"10policy_hubIiyE", "N3app10policy_hubIiyE", "N1a10policy_hubIiyE", "N4apps10policy_hubIiyE", "NS_10policy_hubIiyE", "NS0_10policy_hubIiyE", "NS1_10policy_hubIiyE", "NS3_10policy_hubIiyE",
                            "N3app6policyINS2_10policy_hubIiEEE", "St10policy_hubIiyE"})
      VCHECK(at::refused(f + hub + "10Policy1000EPiEEvT0_", 75, 86));
  // CUB 2.x (CUDA 12: no detail namespace) and the policy selectors of 3.3 on are not matched.
  VCHECK(at::refused("_ZN14at_cuda_detail3cub23DeviceSelectSweepKernelINS0_10policy_hubIiyE10Policy1000EPiEEvT0_", 75, 86));
  VCHECK(at::refused("_ZN14at_cuda_detail3cub23DeviceCompactInitKernelINS0_13ScanTileStateIiLb1EEEPlEEvT_iT0_", 75, 86));
  VCHECK(at::refused(d + "6reduce18DeviceReduceKernelINS2_15policy_selectorEPiEEvT0_", 75, 86));
  VCHECK(at::refused(d + "3rfa18DeviceReduceKernelINS2_10policy_hubIiyE10Policy1000EPiEEvT0_", 75, 86));
  VCHECK(at::refused(d + "6reduce18DeviceReduceKernel", 75, 86) && at::refused(d + "4scan23DeviceCompactInitKernel", 75, 86));   // (cut short)
  VCHECK(at::refused(d + "4scan16DeviceScanKernelINS2_10policy_hubIiiE10Policy1000EPiEEvT0_", 75, 86));
}
VTEST_MAIN
