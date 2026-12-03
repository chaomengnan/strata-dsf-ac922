#!/bin/bash
pkill -TERM -f "strata-dsv41[.]json" 2>/dev/null
pkill -TERM -f "strata-dsf-latest/build-dsv41/strata-dsv4[1]" 2>/dev/null
sleep 3
pkill -KILL -f "strata-dsv41[.]json" 2>/dev/null
pkill -KILL -f "strata-dsf-latest/build-dsv41/strata-dsv4[1]" 2>/dev/null
echo "dsv41 stopped"
