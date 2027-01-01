#!/bin/bash
# dev box: pull what server2 finished, push to the rig, run the not-yet-processed programs there (results appended to data/hec_results_all.tsv)
cd "$(dirname "$0")/.."
tools/hec_pull.sh >/dev/null 2>&1; tools/sync.sh
grep "build=ok" data/hec/build_log.txt | awk '{print $1}' | sort -u > /tmp/okn.txt
touch data/hec_results_all.tsv
awk -F'\t' '{print $1}' data/hec_results_all.tsv | sort -u > /tmp/donen.txt
grep -vxFf /tmp/donen.txt /tmp/okn.txt > /tmp/todo.txt
grep -F -f <(sed 's/$/|/' /tmp/todo.txt) data/hec_list.txt > /tmp/todolist.txt
wc -l < /tmp/todolist.txt
scp -q -i ~/.ssh/id_rsa /tmp/todolist.txt ubuntu@203.0.113.1:xvb/oklist.txt
ssh -i ~/.ssh/id_rsa ubuntu@203.0.113.1 "cd xvb && timeout ${1:-500} python3 tools/hec_rig.py oklist.txt --cuda 2>&1" | tee -a data/hec_results_all.tsv | cut -c1-200
