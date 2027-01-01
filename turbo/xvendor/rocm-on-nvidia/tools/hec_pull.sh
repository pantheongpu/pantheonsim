#!/bin/bash
# dev box: pull server2's HeCBench binaries + native dumps, push them (and the CUDA originals) to the rig
cd "$(dirname "$0")/.."
mkdir -p data/hec
rsync -a user@server2:/tmp/xvendor-b/bins/ data/hec/bins/
rsync -a user@server2:/tmp/xvendor-b/natd/ data/hec/natd/
cat > /tmp/hec_logs.sh <<'EOS'
cat /tmp/xvendor-b/hec_log_ok.txt /tmp/xvendor-b/hec_log_a.txt /tmp/xvendor-b/hec_log_b.txt /tmp/xvendor-b/hec_log_b2.txt 2>/dev/null | grep -v ALLDONE
EOS
ssh user@server2 'bash -s' < /tmp/hec_logs.sh > data/hec/build_log.txt
IP=${RIGIP:-203.0.113.1}
rsync -az -e "ssh -i $HOME/.ssh/id_rsa" data/hec/ ubuntu@$IP:/home/ubuntu/xvb/data/hec/
for n in $(awk '{print $1}' data/hec/build_log.txt | sort -u); do [ -d ~/.cache/HeCBench/src/$n ] && echo $n; done > /tmp/hec_names.txt
(cd ~/.cache/HeCBench/src && rsync -a --prune-empty-dirs --exclude=main --exclude='*.o' --exclude='*.log' --exclude='*.card' --exclude='*.sim' --exclude='red*' --exclude='run.*' --max-size=20m $(cat /tmp/hec_names.txt) ubuntu@$IP:/home/ubuntu/xvb/hec_cuda/ -e "ssh -i $HOME/.ssh/id_rsa") 
