#!/usr/bin/env bash
# nvidia-smi's query forms, the ones scripts and monitoring agents drive.
#
# Every check here is a way the tool once disagreed with the real one:
#   -i/--id was read and thrown away, so `-i 1` printed every GPU and `-i 7`
#   printed both and exited 0 -- a per-GPU query (Pantheon runs one per card)
#   got the whole rack; -L was only understood as the first argument; CSV
#   headers had no units, though real headers always carry them; -q said CUDA
#   13.0 whatever the session was; --query-compute-apps was an unknown option.
set -uo pipefail
build="${VGPU_BUILD_DIR:-build}"
vgpu="$build/vgpu"
[[ -x "$vgpu" ]] || { echo "no vgpu at $vgpu"; exit 1; }
smi() {
  VGPU_GPU=nvidia/t4 VGPU_DEVICE_COUNT=2 VGPU_DRIVER_VERSION=550.54.15 VGPU_CUDA_VERSION=12.4 \
    VGPU_TELEMETRY_PATH=/nonexistent-so-idle "$vgpu" smi "$@" 2>&1
}
fail=0
expect() {  # expect <name> <expected> <actual>
  if [[ "$3" == "$2" ]]; then echo "ok    $1"; else
    echo "FAIL  $1"; echo "      expected: $2"; echo "      actual:   $3"; fail=1; fi
}

expect "-i selects one GPU" "1, Tesla T4" "$(smi -i 1 --query-gpu=index,name --format=csv,noheader)"
expect "--id=N form" "1" "$(smi --id=1 --query-gpu=index --format=csv,noheader)"
expect "a list of ids" $'0\n1' "$(smi -i 0,1 --query-gpu=index --format=csv,noheader)"
uuid1=$(smi -i 1 --query-gpu=uuid --format=csv,noheader)
expect "-i by UUID, with -L after it" "GPU 1: Tesla T4 (UUID: $uuid1)" "$(smi -i "$uuid1" -L)"
expect "-L before -i" "GPU 0" "$(smi -L -i 0 | cut -d: -f1)"
expect "-i by short bus id" "1" "$(smi -i 02:00.0 --query-gpu=index --format=csv,noheader)"
out=$(smi -i 7 --query-gpu=index --format=csv); rc=$?
expect "a GPU that does not exist is an error" "No devices were found / 6" "$out / $rc"
table=$(smi -i 1)
expect "-i narrows the table to that GPU" "1 0" \
  "$(grep -cE '^\| +1  Tesla T4' <<< "$table") $(grep -cE '^\| +0  Tesla T4' <<< "$table")"

expect "CSV headers carry units, with or without nounits" \
  "name, memory.total [MiB], utilization.gpu [%], power.draw [W], temperature.gpu" \
  "$(smi --query-gpu=name,memory.total,utilization.gpu,power.draw,temperature.gpu --format=csv,nounits | head -1)"
expect "clocks.gr is the graphics clock" "yes" \
  "$( [[ "$(smi --query-gpu=clocks.gr --format=csv,noheader,nounits)" =~ ^[0-9]+$'\n'[0-9]+$ ]] && echo yes || echo no)"
expect "an idle card reports only the idle reason, as a real one does" "0x0000000000000001" \
  "$(smi -i 0 --query-gpu=clocks_throttle_reasons.active --format=csv,noheader)"

expect "--query-compute-apps on an idle machine is a header and no rows" \
  "pid, process_name, used_gpu_memory [MiB] / 0" \
  "$(smi --query-compute-apps=pid,process_name,used_memory --format=csv) / $?"

q=$(smi -q -i 1)
expect "-q reports the session's CUDA version" "CUDA Version : 12.4" \
  "$(grep -m1 '^CUDA Version' <<< "$q" | tr -s ' ')"
expect "-q names the brand" "Product Brand : NVIDIA" "$(grep -m1 'Product Brand' <<< "$q" | tr -s ' ' | sed 's/^ //')"
expect "-q names the architecture" "Product Architecture : Turing" \
  "$(grep -m1 'Product Architecture' <<< "$q" | tr -s ' ' | sed 's/^ //')"

# Clocks, infoROM and accounting, as a real RTX 3060 answers them (and a datacenter part with no card behind it).
rtx() { VGPU_GPU=nvidia/rtx3060 VGPU_DEVICE_COUNT=1 VGPU_TELEMETRY_PATH=/nonexistent-so-idle "$vgpu" smi "$@" 2>&1; }
expect "infoROM versions of the RTX 3060" "G001.0000.03.03, 2.0, [N/A], [N/A]" \
  "$(rtx --query-gpu=inforom.img,inforom.oem,inforom.ecc,inforom.pwr --format=csv,noheader)"
expect "a GeForce card has no application clocks" "[N/A], [N/A], Disabled, 4000" \
  "$(rtx --query-gpu=clocks.applications.gr,clocks.default_applications.mem,accounting.mode,accounting.buffer_size --format=csv,noheader)"
expect "a datacenter card's application clocks are its maximum clocks" "yes" \
  "$( [[ "$(smi -i 0 --query-gpu=clocks.applications.graphics --format=csv,noheader)" == "$(smi -i 0 --query-gpu=clocks.max.graphics --format=csv,noheader)" ]] && echo yes || echo no)"
clocks=$(rtx -q -d SUPPORTED_CLOCKS)
expect "the card's five memory clocks" "7501 7301 5001 810 405" \
  "$(awk '$1 == "Memory" { print $3 }' <<< "$clocks" | xargs)"
expect "graphics clocks listed per memory clock" "233 233 233 227 3" \
  "$(awk '$1 == "Memory" { if (n != "") print n; n = 0 } $1 == "Graphics" { n++ } END { print n }' <<< "$clocks" | xargs)"
expect "-q has the infoROM image and no application clocks" "G001.0000.03.03 / N/A" \
  "$(rtx -q | awk -F': ' '/Image Version/ { print $2 }') / $(rtx -q -d CLOCK | grep -A1 '^    Applications Clocks' | awk -F': ' '/Graphics/ { print $2 }')"

# topo -m: the matrix scripts split on tabs. Links go through the host, so
# every pair is PHB on a profile without NVLinks.
topo=$(smi topo -m)
expect "topo -m header names each GPU and the affinity columns" \
  $'\tGPU0\tGPU1\tCPU Affinity\tNUMA Affinity\tGPU NUMA ID' "$(head -1 <<< "$topo")"
expect "topo -m rows: self is X, peers are PHB" "GPU0| X |PHB GPU1|PHB| X " \
  "$(sed -n 2,3p <<< "$topo" | awk -F'\t' '{printf "%s|%s|%s ", $1, $2, $3}' | sed 's/ $//')"
expect "topo -m has its legend" "yes" "$(grep -q '^  PHB  = ' <<< "$topo" && echo yes || echo no)"
# Two devices of one profile that names its NVLinks print NV<links> (an HGX board, the data sheet's count);
# a PCIe profile with no links keeps PHB (above), and the H100's PCIe sibling too.
smi_gpu() { local g=$1; shift
  VGPU_GPU=$g VGPU_DEVICE_COUNT=2 VGPU_TELEMETRY_PATH=/nonexistent-so-idle "$vgpu" smi "$@" 2>&1; }
for pair in "nvidia/h100 NV18" "nvidia/a100 NV12" "nvidia/b200 NV18" "nvidia/h100-pcie PHB" "nvidia/rtx3060 PHB"; do
  set -- $pair
  expect "topo -m on two $1: peers are $2" "GPU0| X |$2 GPU1|$2| X " \
    "$(smi_gpu "$1" topo -m | sed -n 2,3p | awk -F'\t' '{printf "%s|%s|%s ", $1, $2, $3}' | sed 's/ $//')"
done
# VGPU_TOPOLOGY (pantheonsim #787 step 2): a file gives the pairs it lists their own type; a pair it leaves out keeps
# the default. The matrix row of GPU0, columns 2.. joined with '|'.
topo_file="$(mktemp)"; trap 'rm -f "$topo_file"' EXIT
smi_topo() { local g=$1 n=$2; shift 2
  VGPU_TOPOLOGY="$topo_file" VGPU_GPU=$g VGPU_DEVICE_COUNT=$n VGPU_TELEMETRY_PATH=/nonexistent-so-idle "$vgpu" smi "$@" 2>&1; }
row0() { sed -n 2p | awk -F'\t' -v n="$1" '{s=""; for (i=2;i<=n+1;i++) s=s (i>2?"|":"") $i; print s}'; }
printf '%s\n' '# four GPUs: a pair per PCIe switch, then across the host bridge, the NUMA node and the sockets' \
  'link 0 1 PIX' 'link 0 2 NODE' 'link 0 3 SYS' 'link 1 2 PXB' > "$topo_file"
expect "VGPU_TOPOLOGY: PCIe types on four T4s, GPU0's row" " X |PIX|NODE|SYS" "$(smi_topo nvidia/t4 4 topo -m | row0 4)"
expect "VGPU_TOPOLOGY: symmetric, GPU1's row" "PIX| X |PXB|PHB" \
  "$(smi_topo nvidia/t4 4 topo -m | sed -n 3p | awk -F'\t' '{print $2 "|" $3 "|" $4 "|" $5}')"
printf '%s\n' 'fabric nvswitch' 'link 0 1 NV12' 'link 0 2 NV6' 'link 0 3 NV12 pcie=SYS' > "$topo_file"
expect "VGPU_TOPOLOGY: NV counts per pair on four A100s" " X |NV12|NV6|NV12" "$(smi_topo nvidia/a100 4 topo -m | row0 4)"
printf '%s\n' 'link 0 1 NV13' > "$topo_file"
out=$(smi_topo nvidia/a100 2 topo -m); rc=$?
expect "VGPU_TOPOLOGY: more links than the profile has is refused" "2 yes" \
  "$rc $(grep -q 'NV13 needs that many NVLinks' <<< "$out" && echo yes || echo no)"
printf '%s\n' 'link 0 1 NV2' > "$topo_file"
out=$(smi_topo nvidia/t4 2 topo -m); rc=$?
expect "VGPU_TOPOLOGY: NVLinks on a profile without any are refused" "2" "$rc"
printf '%s\n' 'link 0 5 PIX' > "$topo_file"
out=$(smi_topo nvidia/t4 2 topo -m); rc=$?
expect "VGPU_TOPOLOGY: a device the machine does not have is refused" "2" "$rc"
printf '%s\n' 'link 0 1 FAST' > "$topo_file"
out=$(smi_topo nvidia/t4 2 topo -m); rc=$?
expect "VGPU_TOPOLOGY: a syntax error is refused with its line" "2 yes" \
  "$rc $(grep -q 'line 1: unknown link type' <<< "$out" && echo yes || echo no)"
rm -f "$topo_file"
expect "VGPU_TOPOLOGY naming a missing file is refused" "2" \
  "$(VGPU_TOPOLOGY=/nonexistent-topology VGPU_GPU=nvidia/t4 VGPU_DEVICE_COUNT=2 VGPU_TELEMETRY_PATH=/nonexistent-so-idle "$vgpu" smi topo -m >/dev/null 2>&1; echo $?)"
smi topo >/dev/null 2>&1; expect "bare topo prints its usage, as nvidia-smi does" "0" "$?"
smi topo -p2p r >/dev/null 2>&1; expect "a topo form without link data is refused" "2" "$?"

# -q -x: well-formed XML under the real element names.
if command -v python3 >/dev/null; then
  xml=$(smi -q -x -i 1)
  got=$(python3 -c '
import sys, xml.dom.minidom as m
d = m.parseString(sys.stdin.read())
t = lambda n, e=d: e.getElementsByTagName(n)[0].firstChild.data
gpus = d.getElementsByTagName("gpu")
print(t("driver_version"), t("cuda_version"), t("attached_gpus"), len(gpus),
      gpus[0].getAttribute("id"), t("product_name", gpus[0]), t("product_architecture", gpus[0]),
      t("total", gpus[0].getElementsByTagName("fb_memory_usage")[0]), t("gpu_util", gpus[0]))
' <<< "$xml" 2>&1)
  expect "-q -x parses and carries the -q values" \
    "550.54.15 12.4 2 1 00000000:02:00.0 Tesla T4 Turing 15360 MiB 0 %" "$got"
fi

# Reliability, link and clock-event fields, answered the way real cards answer
# them. smi() is a T4: ECC on, GDDR so pages are retired, no memory sensor, and
# the Gen3 x8 link clouds attach it at.
q() { smi -i 0 --query-gpu="$1" --format=csv,noheader; }
expect "ECC is on for a card that ships with it" "Enabled, Enabled" "$(q ecc.mode.current,ecc.mode.pending)"
expect "ECC counters are zero" "0, 0" \
  "$(q ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.aggregate.device_memory)"
expect "a GDDR card retires pages and does not remap rows" "0, 0, No, [N/A]" \
  "$(q retired_pages.sbe,retired_pages.double_bit.count,retired_pages.pending,remapped_rows.correctable)"
expect "no memory sensor, printed as the real driver prints it" "N/A" "$(q temperature.memory)"
expect "the link real T4s run at" "3, 8, 3, 8" \
  "$(q pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max)"
expect "an idle card reports the idle clock-event reason" \
  "0x00000000000001FF, 0x0000000000000001, Active, Not Active" \
  "$(q clocks_event_reasons.supported,clocks_event_reasons.active,clocks_event_reasons.gpu_idle,clocks_event_reasons.hw_slowdown)"
expect "the throttle spelling is accepted too" "0x0000000000000001" "$(q clocks_throttle_reasons.active)"
expect "the table's ECC column agrees" "yes" \
  "$(smi | grep -q 'Off |                    0 |' && echo yes || echo no)"
# Pantheon's RAS snapshot asks for all of these in one query. One name missing
# failed the whole query, and Pantheon read that as RAS unavailable.
ras="ecc.mode.current"
for sev in corrected uncorrected; do for win in volatile aggregate; do
  for loc in device_memory dram register_file l1_cache l2_cache texture_memory cbu sram total; do
    ras="$ras,ecc.errors.$sev.$win.$loc"
  done
done; done
ras="$ras,ecc.errors.uncorrected.volatile.sram.parity,ecc.errors.uncorrected.aggregate.sram.thresholdExceeded"
ras="$ras,retired_pages.sbe,retired_pages.dbe,retired_pages.pending"
smi -i 0 --query-gpu="$ras" --format=csv,noheader,nounits >/dev/null
expect "Pantheon's whole RAS query is accepted" "0" "$?"
# A GeForce card has no ECC but answers the SRAM breakdown, as a real RTX 3060
# does; an HBM card remaps rows instead of retiring pages.
card() { VGPU_GPU="$1" VGPU_DEVICE_COUNT=1 VGPU_TELEMETRY_PATH=/nonexistent-so-idle \
           "$vgpu" smi --query-gpu="$2" --format=csv,noheader 2>&1; }
expect "no ECC on a GeForce card, SRAM breakdown still answered" "[N/A], [N/A], 0, No" \
  "$(card nvidia/rtx3060 ecc.mode.current,ecc.errors.corrected.volatile.total,ecc.errors.uncorrected.volatile.sram.parity,ecc.errors.uncorrected.aggregate.sram.thresholdExceeded)"
expect "an HBM card remaps rows and does not retire pages" "[N/A], 0, No" \
  "$(card nvidia/h100 retired_pages.sbe,remapped_rows.correctable,remapped_rows.pending)"
expect "a memory sensor where real cards report one" "yes" \
  "$(card nvidia/b200 temperature.memory | grep -qE '^[0-9]+$' && echo yes || echo no)"

exit $fail
