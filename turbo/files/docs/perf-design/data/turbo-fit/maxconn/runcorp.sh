cd ~/ent-maxconn
ONLY=polybench/2DCONV,polybench/ATAX,polybench/GEMM,polybench/FDTD-2D,polybench/LU,rodinia/backprop,rodinia/gaussian,rodinia/srad_v2,rodinia/hotspot,rodinia/bfs,rodinia/lud,rodinia/needle,rodinia/pathfinder,rodinia/nn,rodinia/lavaMD
ALLH=$(python3 -I -c "
import sys; sys.path.insert(0,'engine/tools/bench/real')
import real
print(','.join(p[0]+'/'+p[1] for p in real.manifest('corp',['hecbench'])))")
exec python3 -I t/mc_bench.py --build $HOME/ent-maxconn/engine/build --corp $HOME/ent-maxconn/corp --runs 3 --timeout 60 --only "$ONLY,$ALLH" --json corpus_runs.json "$@"
