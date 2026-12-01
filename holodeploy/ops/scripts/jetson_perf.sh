#!/usr/bin/env bash
# Max-performance clocks on Jetson (Thor / Orin) before running controllers.
set -euo pipefail
sudo nvpmodel -m 0
sudo jetson_clocks
echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor >/dev/null || true
