# The AMX / AVX512-FP16 prototype of round 4 (docs/turbo-cpu.md, "AMX: measured, not built"; numbers in docs/turbo-cpu-results.md).
# Not part of the product and not built by CMake or CI. Needs a CPU with AMX-BF16, AMX-INT8 and AVX512-FP16 (Sapphire Rapids) and g++ 12 or later.
#   make && taskset -c <cpu> ./bench            correctness, then the tables
#   ./bench only "<shape>|<kernel>" 2           one row in a loop (under perf stat -e cycles,ref-cycles: the clock it runs at)
#   ./bench yield                               the cost of live tile state at a context switch
#   ./altstack perm-first 8192 ; ./altstack alt-first 8192      what the tile permission does to a small alternate signal stack
# The engine's kernels are compiled in as they are: the two sed lines open their anonymous namespace so that this program can call them.
ROOT ?= ../../..
CXX ?= g++
FLAGS = -O2 -std=c++20 -ffp-contract=off -I$(ROOT)/engine/include -I$(ROOT)/turbo/files/include -I.
all: bench altstack
bench: bench.cpp amx_proto.cpp base_tensor.cpp base_half.cpp proto.hpp
	sed 's/^namespace {$$/inline namespace proto_anon {/' $(ROOT)/turbo/files/src/simd/lanes_turbo_tensor.cpp > src_tensor.inc
	sed 's/^namespace {$$/inline namespace proto_anon {/' $(ROOT)/turbo/files/src/simd/lanes_turbo_half.cpp > src_half.inc
	$(CXX) $(FLAGS) -mf16c -c bench.cpp
	$(CXX) $(FLAGS) -o bench bench.o amx_proto.cpp base_tensor.cpp base_half.cpp -lpthread
altstack: altstack.c
	$(CC) -O1 -o altstack altstack.c -lpthread
clean:
	rm -f bench altstack bench.o src_tensor.inc src_half.inc
