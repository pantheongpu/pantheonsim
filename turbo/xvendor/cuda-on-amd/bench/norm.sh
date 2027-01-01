#!/bin/bash
# norm.sh < stdout > normalised   (see norm.sed for the line classes dropped; the timer value after "... Time in seconds:" too)
awk 'prev ~ /Time in seconds:$/ && $0 ~ /^[0-9.]+$/ { prev=$0; next } { print; prev=$0 }' | sed -f "$(dirname "$0")/norm.sed"
