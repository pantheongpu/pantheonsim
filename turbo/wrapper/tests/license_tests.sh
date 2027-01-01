#!/usr/bin/env bash
# Framework-free tests for the license check through the wrapper.
# Usage: tests/license_tests.sh <build-dir>   (contains vgpu-enterprise, sign-license; built with the TEST public key)
#
# Runs the wrapper beside a stub `vgpu`, so only the wrapper's own behaviour is checked.
# tests/license_test.cpp covers the check itself, case by case.
set -u
dir=${1:?usage: license_tests.sh <build-dir>}
keys="$(cd "$(dirname "$0")" && pwd)/keys"
sign="$dir/sign-license"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
fail=0

cp "$dir/vgpu-enterprise" "$work/"
printf '#!/bin/sh\necho "mode=$VGPU_ENTERPRISE_MODE"\n' > "$work/vgpu"
chmod +x "$work/vgpu"
ent="$work/vgpu-enterprise"
export XDG_CACHE_HOME="$work/cache"
export XDG_STATE_HOME="$work/state"   # the last-seen date: never the real home
state="$work/state/pantheonsim-turbo/license-state"
old_state="$work/state/pantheonsim-enterprise/license-state"   # where an install from before the rename kept it
unset VGPU_ENTERPRISE_LICENSE XDG_CONFIG_HOME VGPU_QUIET
today=$(date -u +%F)
other_machine=ffeeddccbbaa99887766554433221100
this_machine=$("$ent" --machine-id 2>/dev/null)   # empty on a host with no /etc/machine-id

check() { local name=$1; shift; if "$@"; then echo "ok   $name"; else echo "FAIL $name"; fail=1; fi; }

# make_license <file> <expires> <modes> [private-key-file] [machines] [issued]
make_license() { "$sign" --key "${4:-$keys/test-private-key.hex}" --id T-42 --customer "Test Customer" --issued "${6:-2026-01-01}" \
                         --expires "$2" --modes "$3" --machines "${5:-any}" -o "$1"; }
# exits 3 and the message has $2
refused()  { local f=$1; shift; "$ent" --mode turbo --license "$f" >"$work/out" 2>&1; [ $? -eq 3 ] && grep -q "$1" "$work/out"; }

make_license "$work/good" 2099-12-31 simple,turbo
make_license "$work/expired" 2000-01-01 simple,turbo "" any 1999-01-01
make_license "$work/other_machine" 2099-12-31 turbo "" "$other_machine"
make_license "$work/this_machine" 2099-12-31 turbo "" "$other_machine,${this_machine:-$other_machine}"
make_license "$work/future" 2099-12-31 turbo "" any 2099-01-01
sed "s/^machines=.*/machines=any/" "$work/other_machine" > "$work/tampered_machine"
make_license "$work/simple_only" 2099-12-31 simple
make_license "$work/wrong_key" 2099-12-31 turbo "$keys/other-private-key.hex"
sed 's/Test Customer/Someone Else/' "$work/good" > "$work/tampered"
echo 'customer=nobody' > "$work/malformed"

t_valid_flag()    { [ "$("$ent" --mode turbo --license "$work/good" | head -1)" = "mode=turbo" ]; }
t_valid_equals()  { [ "$("$ent" --mode turbo --license="$work/good" | head -1)" = "mode=turbo" ]; }
t_valid_env()     { [ "$(VGPU_ENTERPRISE_LICENSE="$work/good" "$ent" --mode turbo | head -1)" = "mode=turbo" ]; }
t_valid_default() { mkdir -p "$work/home/.config/pantheonsim-turbo"; cp "$work/good" "$work/home/.config/pantheonsim-turbo/license"
                    [ "$(HOME="$work/home" "$ent" --mode turbo | head -1)" = "mode=turbo" ]; }
t_xdg_config()    { mkdir -p "$work/xdg/pantheonsim-turbo"; cp "$work/good" "$work/xdg/pantheonsim-turbo/license"
                    [ "$(HOME=/nonexistent XDG_CONFIG_HOME="$work/xdg" "$ent" --mode turbo | head -1)" = "mode=turbo" ]; }
t_flag_beats_env(){ VGPU_ENTERPRISE_LICENSE="$work/good" refused "$work/expired" expired; }
t_simple_free() { [ "$(HOME=/nonexistent "$ent" --mode simple | head -1)" = "mode=simple" ] &&
                    [ "$(HOME=/nonexistent "$ent" | head -1)" = "mode=simple" ]; }
t_simple_ignores_bad() { [ "$("$ent" --mode simple --license "$work/tampered" | head -1)" = "mode=simple" ]; }
t_flag_consumed() { printf '#!/bin/sh\nfor a in "$@"; do echo "arg=$a"; done\n' > "$work/vgpu"
                    [ "$("$ent" --license "$work/good" x y | tr '\n' ' ')" = "arg=x arg=y " ]; local r=$?
                    printf '#!/bin/sh\necho "mode=$VGPU_ENTERPRISE_MODE"\n' > "$work/vgpu"; return $r; }
t_no_license()    { HOME="$work/empty" "$ent" --mode turbo >"$work/out" 2>&1; [ $? -eq 3 ] && grep -q 'none was found' "$work/out"; }
t_named_missing() { refused "$work/nope" 'cannot read'; }
t_flag_no_value() { "$ent" --mode turbo --license >"$work/out" 2>&1; [ $? -eq 2 ] && grep -q 'needs a file name' "$work/out"; }
t_stub_not_run()  { "$ent" --mode turbo --license "$work/expired" 2>&1 | grep -q '^mode='; [ $? -ne 0 ]; }
t_key_matches()   { [ "$("$sign" --key "$keys/test-private-key.hex" --public)" = "$(cat "$keys/test-public-key.hex")" ]; }
t_sign_bad_date() { "$sign" --key "$keys/test-private-key.hex" --id X --customer X --expires 2030-02-30 --machines any >/dev/null 2>&1; [ $? -eq 2 ]; }
t_sign_bad_mode() { "$sign" --key "$keys/test-private-key.hex" --id X --customer X --expires 2030-01-01 --machines any --modes accuracy >/dev/null 2>&1; [ $? -eq 2 ]; }

# Machine binding. The host's real id is used: nothing in the product can override it.
t_machine_id()    { if [ -z "$this_machine" ]; then echo "     (no /etc/machine-id here: not run)"; return 0; fi
                    [[ $this_machine =~ ^[0-9a-f]{32}$ ]] && [ "$("$ent" --machine-id)" = "$this_machine" ] &&
                    ! grep -qs "$this_machine" /etc/machine-id; }
t_machine_right() { if [ -z "$this_machine" ]; then echo "     (no /etc/machine-id here: not run)"; return 0; fi
                    [ "$("$ent" --mode turbo --license "$work/this_machine" 2>/dev/null | head -1)" = "mode=turbo" ]; }
t_machine_id_arg(){ printf '#!/bin/sh\nfor a in "$@"; do echo "arg=$a"; done\n' > "$work/vgpu"
                    [ "$("$ent" run prog --machine-id --license-info | tr '\n' ' ')" = "arg=run arg=prog arg=--machine-id arg=--license-info " ]; local r=$?
                    printf '#!/bin/sh\necho "mode=$VGPU_ENTERPRISE_MODE"\n' > "$work/vgpu"; return $r; }

# Customer identity: one stderr line in turbo, nothing on stdout, nothing in simple; --license-info.
t_banner()        { "$ent" --mode turbo --license "$work/good" >"$work/out" 2>"$work/err"
                    [ "$(cat "$work/out")" = "mode=turbo" ] && [ "$(grep -c 'licensed to' "$work/err")" = 1 ] &&
                    grep -q 'turbo mode licensed to Test Customer (license T-42, expires 2099-12-31)' "$work/err"; }
t_banner_simple() { "$ent" --mode simple --license "$work/good" 2>&1 | grep -q 'licensed to'; [ $? -ne 0 ]; }
t_info()          { "$ent" --license "$work/good" --license-info >"$work/out" 2>&1 && grep -q '^customer: *Test Customer$' "$work/out" &&
                    grep -q '^id: *T-42$' "$work/out" && grep -q '^machines: *any$' "$work/out" && grep -q '^turbo mode: *allowed$' "$work/out" &&
                    ! grep -q '^mode=' "$work/out"; }
t_info_refused()  { "$ent" --license-info --license "$work/expired" >"$work/out" 2>&1; [ $? -eq 3 ] && grep -q '^turbo mode: *refused: .*expired' "$work/out"; }
t_info_bad_file() { "$ent" --license-info --license "$work/tampered" >"$work/out" 2>&1; [ $? -eq 3 ] && grep -q 'signature is not valid' "$work/out"; }

# Clock guard. A run records today's date; a recorded date in the future means the clock went back.
t_state_written() { rm -rf "$work/state"; "$ent" --mode turbo --license "$work/good" >/dev/null 2>&1 && [ "$(cat "$state")" = "last-seen=$today" ]; }
t_clock_back()    { mkdir -p "$(dirname "$state")"; echo 'last-seen=2098-01-01' > "$state"
                    refused "$work/good" "last ran here on 2098-01-01"; local r=$?
                    grep -q "delete $state" "$work/out" && [ "$(cat "$state")" = 'last-seen=2098-01-01' ] || r=1; rm -f "$state"; return $r; }
t_state_garbage() { mkdir -p "$(dirname "$state")"; echo 'not a date' > "$state"
                    [ "$("$ent" --mode turbo --license "$work/good" 2>/dev/null | head -1)" = "mode=turbo" ] && [ "$(cat "$state")" = "last-seen=$today" ]; }
t_state_missing_dir() { [ "$(XDG_STATE_HOME=/proc/nonexistent/state "$ent" --mode turbo --license "$work/good" 2>/dev/null | head -1)" = "mode=turbo" ] &&
                    [ "$(env -u XDG_STATE_HOME -u HOME "$ent" --mode turbo --license "$work/good" 2>/dev/null | head -1)" = "mode=turbo" ]; }
t_state_readonly(){ mkdir -p "$work/ro/pantheonsim-turbo"; chmod 500 "$work/ro/pantheonsim-turbo"
                    [ "$(XDG_STATE_HOME="$work/ro" "$ent" --mode turbo --license "$work/good" 2>/dev/null | head -1)" = "mode=turbo" ]; local r=$?
                    chmod 700 "$work/ro/pantheonsim-turbo"; return $r; }
t_simple_no_state() { rm -rf "$work/state"; "$ent" --mode simple --license "$work/good" >/dev/null 2>&1 && [ ! -e "$work/state" ]; }
t_info_no_state() { rm -rf "$work/state"; "$ent" --license "$work/good" --license-info >/dev/null 2>&1 && [ ! -e "$work/state" ]; }
t_sign_needs_machines() { "$sign" --key "$keys/test-private-key.hex" --id X --customer X --expires 2030-01-01 >/dev/null 2>"$work/out"; [ $? -eq 2 ] && grep -q -- '--machines is required' "$work/out"; }
t_sign_bad_machine() { "$sign" --key "$keys/test-private-key.hex" --id X --customer X --expires 2030-01-01 --machines my-laptop >/dev/null 2>&1; [ $? -eq 2 ]; }
t_sign_needs_id() { "$sign" --key "$keys/test-private-key.hex" --customer X --expires 2030-01-01 --machines any >/dev/null 2>&1; [ $? -eq 2 ]; }

# Hostile input. Every read has a size limit, and the state file is never read or written through a link.
# `timeout` turns an endless read into a failure.
turbo_runs()      { [ "$(timeout 30 "$ent" --mode turbo --license "$work/good" 2>/dev/null | head -1)" = "mode=turbo" ]; }
t_endless_license() { timeout 30 "$ent" --mode turbo --license /dev/zero >"$work/out" 2>&1; [ $? -eq 3 ] && grep -q 'too large' "$work/out"; }
t_padded_license(){ { cat "$work/good"; head -c 70000 /dev/zero | tr '\0' '\n'; } > "$work/padded"; refused "$work/padded" 'too large'; }
t_dir_license()   { refused "$work" 'cannot read'; }
t_pipe_license()  { [ "$("$ent" --mode turbo --license <(cat "$work/good") 2>/dev/null | head -1)" = "mode=turbo" ]; }
t_state_endless() { rm -rf "$work/state"; mkdir -p "$(dirname "$state")"; ln -s /dev/zero "$state"
                    turbo_runs && [ ! -L "$state" ] && [ "$(cat "$state")" = "last-seen=$today" ]; }
t_state_fifo()    { rm -rf "$work/state"; mkdir -p "$(dirname "$state")"; mkfifo "$state"
                    turbo_runs && [ -f "$state" ] && [ "$(cat "$state")" = "last-seen=$today" ]; }
# The temporary name is "<state file>.<pid>": plant a link there (exec keeps the shell's pid) and it must not be written through.
t_state_tmp_link(){ rm -rf "$work/state"; mkdir -p "$(dirname "$state")"; echo keep > "$work/victim"
                    sh -c 'ln -s "$1" "$2.$$"; exec "$3" --mode turbo --license "$4"' sh "$work/victim" "$state" "$ent" "$work/good" >/dev/null 2>&1
                    [ "$(cat "$work/victim")" = keep ] && [ "$(cat "$state")" = "last-seen=$today" ] && [ "$(ls -A "$(dirname "$state")")" = license-state ]; }
t_state_dir_link(){ rm -rf "$work/state" "$work/elsewhere"; mkdir -p "$work/state" "$work/elsewhere"; ln -s "$work/elsewhere" "$work/state/pantheonsim-turbo"
                    turbo_runs && [ -z "$(ls -A "$work/elsewhere")" ]; local r=$?; rm -rf "$work/state"; return $r; }
# A relative XDG_STATE_HOME or HOME is ignored: nothing appears under the current directory.
t_state_relative(){ rm -rf "$work/cwd" "$work/home2"; mkdir -p "$work/cwd" "$work/home2"
                    ( cd "$work/cwd" && XDG_STATE_HOME=rel HOME="$work/home2" "$ent" --mode turbo --license "$work/good" >/dev/null 2>&1 ) &&
                    [ "$(cat "$work/home2/.local/state/pantheonsim-turbo/license-state")" = "last-seen=$today" ] &&
                    ( cd "$work/cwd" && XDG_STATE_HOME=rel HOME=. "$ent" --mode turbo --license "$work/good" >/dev/null 2>&1 ) && [ -z "$(ls -A "$work/cwd")" ]; }
# The machine-id file in odd shapes, put over /etc/machine-id in a mount namespace of our own.
mid_with()        { unshare -rm sh -c 'mount --bind "$1" /etc/machine-id || exit 9
                      [ -L /var/lib/dbus/machine-id ] || [ ! -e /var/lib/dbus/machine-id ] || mount --bind "$1" /var/lib/dbus/machine-id || exit 9
                      exec "$2" --machine-id' sh "$1" "$ent" 2>/dev/null; }
t_machine_file()  { if ! unshare -rm sh -c 'mount --bind /dev/null /etc/machine-id' 2>/dev/null; then echo "     (no mount namespaces or no /etc/machine-id here: not run)"; return 0; fi
                    printf 'abc' > "$work/m1"; printf 'abc\nsecond line\n' > "$work/m2"; : > "$work/m3"
                    head -c 1000000 /dev/zero | tr '\0' a > "$work/m4"; head -c 4096 "$work/m4" > "$work/m5"
                    local a b; a=$(mid_with "$work/m1"); b=$(mid_with "$work/m4")
                    [[ $a =~ ^[0-9a-f]{32}$ ]] && [ "$a" != "$this_machine" ] && [ "$(mid_with "$work/m2")" = "$a" ] &&
                    [[ $b =~ ^[0-9a-f]{32}$ ]] && [ "$b" != "$a" ] && [ "$(mid_with "$work/m5")" = "$b" ] && ! mid_with "$work/m3" >/dev/null; }

# The product was pantheonsim-enterprise before it was renamed: an install from then keeps its license and state
# under that name. Both are read from there when the pantheonsim-turbo one does not exist; the state is written to the new name.
t_old_default()   { mkdir -p "$work/oldhome/.config/pantheonsim-enterprise"; cp "$work/good" "$work/oldhome/.config/pantheonsim-enterprise/license"
                    [ "$(HOME="$work/oldhome" "$ent" --mode turbo | head -1)" = "mode=turbo" ]; }
t_old_xdg_config(){ mkdir -p "$work/oldxdg/pantheonsim-enterprise"; cp "$work/good" "$work/oldxdg/pantheonsim-enterprise/license"
                    [ "$(HOME=/nonexistent XDG_CONFIG_HOME="$work/oldxdg" "$ent" --mode turbo | head -1)" = "mode=turbo" ]; }
t_new_beats_old() { mkdir -p "$work/bothhome/.config/pantheonsim-enterprise" "$work/bothhome/.config/pantheonsim-turbo"
                    cp "$work/good" "$work/bothhome/.config/pantheonsim-enterprise/license"
                    cp "$work/expired" "$work/bothhome/.config/pantheonsim-turbo/license"
                    HOME="$work/bothhome" "$ent" --mode turbo >"$work/out" 2>&1; [ $? -eq 3 ] && grep -q "expired" "$work/out" &&
                    grep -q "pantheonsim-turbo/license" "$work/out"; }
t_old_state_read(){ rm -rf "$work/state"; mkdir -p "$(dirname "$old_state")"; echo 'last-seen=2098-01-01' > "$old_state"
                    refused "$work/good" "last ran here on 2098-01-01" && grep -q "delete $old_state" "$work/out" && [ ! -e "$state" ]; }
t_old_state_moves_on(){ rm -rf "$work/state"; mkdir -p "$(dirname "$old_state")"; echo 'last-seen=2020-01-01' > "$old_state"
                    turbo_runs && [ "$(cat "$state")" = "last-seen=$today" ] && [ "$(cat "$old_state")" = 'last-seen=2020-01-01' ]; }
t_new_state_first(){ rm -rf "$work/state"; mkdir -p "$(dirname "$old_state")" "$(dirname "$state")"
                    echo 'last-seen=2098-01-01' > "$old_state"; echo 'last-seen=2020-01-01' > "$state"
                    turbo_runs && [ "$(cat "$state")" = "last-seen=$today" ]; local r=$?; rm -rf "$work/state"; return $r; }

# No network: the binary does not even import the calls, and (where unprivileged user
# namespaces exist) turbo mode still works with no network interface at all.
t_no_net_symbols() { ! nm -D --undefined-only "$dir/vgpu-enterprise" | grep -Eq ' (socket|connect|getaddrinfo|gethostbyname|sendto|recvfrom)(@|$)'; }
t_no_net_run()     { if ! unshare -rn true 2>/dev/null; then echo "     (no network namespaces here: not run)"; return 0; fi
                     [ "$(unshare -rn "$ent" --mode turbo --license "$work/good" | head -1)" = "mode=turbo" ]; }

check license_valid_flag t_valid_flag
check license_valid_equals_form t_valid_equals
check license_valid_env t_valid_env
check license_valid_default_path t_valid_default
check license_xdg_config_home t_xdg_config
check license_flag_beats_env t_flag_beats_env
check license_simple_needs_none t_simple_free
check license_simple_ignores_bad_file t_simple_ignores_bad
check license_flag_not_passed_on t_flag_consumed
check license_expired_refused refused "$work/expired" "expired on 2000-01-01"
check license_tampered_refused refused "$work/tampered" "signature is not valid"
check license_wrong_key_refused refused "$work/wrong_key" "signature is not valid"
check license_mode_not_allowed refused "$work/simple_only" "does not allow turbo"
check license_malformed_refused refused "$work/malformed" "signature="
check license_other_machine_refused refused "$work/other_machine" "does not cover this machine"
check license_this_machine_in_list t_machine_right
check license_tampered_machine_refused refused "$work/tampered_machine" "signature is not valid"
check license_machine_id_printed t_machine_id
check license_machine_id_flag_after_program_passed_on t_machine_id_arg
check license_banner_names_customer t_banner
check license_no_banner_in_simple t_banner_simple
check license_info t_info
check license_info_refused t_info_refused
check license_info_bad_file t_info_bad_file
check license_issued_in_future_refused refused "$work/future" "correct the clock"
check license_state_records_today t_state_written
check license_clock_set_back_refused t_clock_back
check license_state_garbage_ignored t_state_garbage
check license_state_dir_missing t_state_missing_dir
check license_state_dir_readonly t_state_readonly
check license_simple_writes_no_state t_simple_no_state
check license_info_writes_no_state t_info_no_state
check license_missing_default t_no_license
check license_missing_named_file t_named_missing
check license_flag_needs_value t_flag_no_value
check license_refusal_does_not_run_vgpu t_stub_not_run
check license_signer_key_matches_build t_key_matches
check license_signer_rejects_bad_date t_sign_bad_date
check license_signer_rejects_bad_mode t_sign_bad_mode
check license_signer_needs_machines t_sign_needs_machines
check license_signer_rejects_bad_machine t_sign_bad_machine
check license_signer_needs_id t_sign_needs_id
check license_endless_file_refused t_endless_license
check license_oversized_file_refused t_padded_license
check license_directory_refused t_dir_license
check license_read_from_pipe t_pipe_license
check license_state_link_to_endless_file t_state_endless
check license_state_fifo t_state_fifo
check license_state_planted_temporary_link t_state_tmp_link
check license_state_dir_is_a_link t_state_dir_link
check license_state_relative_path_ignored t_state_relative
check license_machine_id_file_shapes t_machine_file
check license_old_dir_default_path t_old_default
check license_old_dir_xdg_config_home t_old_xdg_config
check license_new_dir_beats_old t_new_beats_old
check license_old_state_read t_old_state_read
check license_old_state_written_to_new t_old_state_moves_on
check license_new_state_beats_old t_new_state_first
check license_no_network_symbols t_no_net_symbols
check license_no_network_run t_no_net_run
exit $fail
