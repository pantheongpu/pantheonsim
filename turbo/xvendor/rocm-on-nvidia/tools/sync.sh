#!/bin/bash
IP=${RIGIP:-203.0.113.1}
rsync -az --delete -e "ssh -i $HOME/.ssh/id_rsa -o StrictHostKeyChecking=no" --exclude .git --exclude __pycache__ --exclude 'shim/build' --exclude 'out_*' --exclude rod_out --exclude hec_cuda --exclude hec_src --exclude hec_out --exclude oklist.txt --exclude hec_results.tsv "$(dirname "$0")/../" ubuntu@$IP:/home/ubuntu/xvb/
