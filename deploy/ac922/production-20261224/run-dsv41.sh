#!/bin/sh
cd "/home/cloud/projects/strata-dsf-latest"
exec /opt/conda/envs/vllm/bin/python serve/server.py --engine strata --config "/home/cloud/projects/strata-dsf-latest/strata-dsv41.json" --port 8080
