#!/usr/bin/env bash
# idle.sh: exit 0 when server2 is idle (no Runner.Worker has a child job, 1-min load < 3); prints the state.
busy=0
for p in $(pgrep -f 'Runner.Worker spawnclient'); do
  n=$(pgrep -P "$p" | wc -l); [[ $n -gt 0 ]] && busy=1
done
load=$(cut -d' ' -f1 /proc/loadavg)
echo "$(date -u +%H:%M:%S) jobs_busy=$busy load=$load"
[[ $busy == 0 ]] && awk -v l="$load" 'BEGIN{exit !(l<3)}'
