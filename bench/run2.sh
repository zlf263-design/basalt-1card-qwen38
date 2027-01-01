#!/bin/bash
cd /home/user/basalt-turing
ulimit -l 8388608
export FNX_EXPERT_DISK=1
export FNX_EXPERT_VRAM_GIB=${VRAM:-9.4}
export FNX_EXPERT_HOST_GIB=${HOST:-14}
export FNX_TABLE_PRELOAD=0
export FNX_MEMINFO=1
if [ "$VERB" = "1" ]; then export FNX_DISK_VERBOSE=1; else unset FNX_DISK_VERBOSE; fi
if [ -n "$PFROWS" ]; then export FNX_PF_ROWS=$PFROWS; fi
if [ -n "$KEEP" ]; then export FNX_KEEP_CONVERTED=1; fi
unset FNX_PF_TIMING FNX_NANDBG FNX_EAGER
M=/home/user/models-native/qwen3.8-gsq-q20/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
printf 'GEN %s 3710,369,314,760,314,284,314,6511\nGEN %s 3710,369,314,760,314,284,314,6511\nGEN %s 3710,369,314,760,314,284,314,6511\n' ${N:-128} ${N:-128} ${N:-128} | timeout 1500 ./bin/basalt-1card --serve --native $M --draft none --max-context 4096
echo EXIT=$?
