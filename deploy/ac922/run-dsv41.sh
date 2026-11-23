#!/bin/sh
cd "/home/cloud/nvme/strata-dsf-latest"
exec /opt/conda/envs/vllm/bin/python serve/server.py --engine strata --config "/home/cloud/nvme/strata-dsf-latest/strata-dsv41.json" --port 8080
