# AC922 deployment (DeepSeek-V4.1-Flash-1017)

Files for the IBM AC922 (POWER9, 5x V100 16 GB + 1x V100 32 GB) build of the
DeepSeek engine in Strata v0.2.13.

- `strata-dsv41.example.json` - server config; replace `api_key`, adjust `exe`,
  `args` (`--pack`, `--max-context`, `--gpus`) for your paths.
- `run-dsv41.sh` - runs `serve/server.py` with that config on port 8080.
- `start-dsv41.sh` - stops an earlier instance and starts `run-dsv41.sh` with a log.

Build instructions and measured numbers: `docs/AC922_BUILD.md`.
