#!/bin/bash
S=/home/cloud/nvme/strata-dsf-latest
cd "$S" || exit 1
pkill -TERM -f "strata-dsf-latest/serve/server[.]py" 2>/dev/null
pkill -TERM -f "strata-dsf-latest/build-dsv41/strata-dsv4[1]" 2>/dev/null
sleep 3
export LD_LIBRARY_PATH=/usr/local/cuda-12.4/lib64:$LD_LIBRARY_PATH
mv -f strata-dsv41.log strata-dsv41.prev.log 2>/dev/null
nohup ./run-dsv41.sh > server-dsv41.out 2>&1 &
echo "[dsv41-latest] started"
