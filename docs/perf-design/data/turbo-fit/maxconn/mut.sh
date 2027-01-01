cd ~/ent-maxconn/engine
export PATH=/usr/local/cuda-13.0/bin:$PATH
F=src/runtime/host_gpu.cpp
cp $F /tmp/host_gpu.orig
mkdir -p ~/ent-maxconn/mut
runit() {  # name
  cmake --build build -j8 --target vgpucuda vgpucudart >/dev/null 2>&1 || { echo "build failed $1"; return; }
  bash nvidia/tests/e2e/trim_stub.sh > ~/ent-maxconn/mut/$1.txt 2>&1
  echo "== $1: $(grep -c '^FAIL' ~/ent-maxconn/mut/$1.txt) FAIL lines (clean run has 1: de_exact, an artifact of the trimmed script)"
  grep '^FAIL' ~/ent-maxconn/mut/$1.txt | grep -v "exact mode did not start" | cut -c1-200 | head -4
  cp /tmp/host_gpu.orig $F
}
# M1: the queue count is never taken out again
python3 - <<'PY'
p="src/runtime/host_gpu.cpp"; s=open(p).read()
a="  if (--g_queue_users != 0 || !g_queue_set) return;"
assert a in s; s=s.replace(a,"  if (true) return;"); open(p,"w").write(s)
PY
runit M1_never_removed
# M2: the end removes the variable whatever its value (the user's too)
python3 - <<'PY'
p="src/runtime/host_gpu.cpp"; s=open(p).read()
a="  if (--g_queue_users != 0 || !g_queue_set) return;\n  g_queue_set = false;\n  const char* v = std::getenv(\"CUDA_DEVICE_MAX_CONNECTIONS\");\n  if (v && std::string(v) == \"1\") unsetenv("
assert a in s; s=s.replace(a,"  if (--g_queue_users != 0) return;\n  g_queue_set = false;\n  const char* v = std::getenv(\"CUDA_DEVICE_MAX_CONNECTIONS\");\n  if (v) unsetenv("); open(p,"w").write(s)
PY
runit M2_unsets_users_value
# M3: begin overwrites the user's value
python3 - <<'PY'
p="src/runtime/host_gpu.cpp"; s=open(p).read()
a="  if (!std::getenv(\"CUDA_DEVICE_MAX_CONNECTIONS\")) {\n    setenv(\"CUDA_DEVICE_MAX_CONNECTIONS\", \"1\", 0);\n    g_queue_set = true;\n  }"
assert a in s; s=s.replace(a,"  setenv(\"CUDA_DEVICE_MAX_CONNECTIONS\", \"1\", 1);\n  g_queue_set = true;"); open(p,"w").write(s)
PY
runit M3_overwrites_users_value
# M4: the driver is never told
python3 - <<'PY'
p="src/runtime/host_gpu.cpp"; s=open(p).read()
a="  if (g_queue_users++ != 0) return;"
assert a in s; s=s.replace(a,"  if (g_queue_users++ != 0 || true) return;"); open(p,"w").write(s)
PY
runit M4_never_set
# M5: only removed when the driver's start thread ends (after the context), not at cuInit: the child test runs after the start, so instead: end never called from the scope on a failed cuInit
python3 - <<'PY'
p="src/runtime/host_gpu.cpp"; s=open(p).read()
a="        queue_scope.end();   // (the driver has read"
assert a in s; s=s.replace(a,"        if (!init_r) queue_scope.end();   // (the driver has read"); open(p,"w").write(s)
PY
runit M5_not_removed_when_cuinit_fails
# M6: exact mode takes part too
python3 - <<'PY'
p="src/runtime/host_gpu.cpp"; s=open(p).read()
a="      } queue_scope(!exact_gate);"
assert a in s; s=s.replace(a,"      } queue_scope(true);"); open(p,"w").write(s)
PY
runit M6_exact_sets_it_too
cmake --build build -j8 --target vgpucuda vgpucudart >/dev/null 2>&1; diff -q $F /tmp/host_gpu.orig && echo restored
