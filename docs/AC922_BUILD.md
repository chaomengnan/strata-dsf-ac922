# AC922 build notes: DeepSeek-V4.1-Flash-1017 (ppc64le, V100)

Base: Strata **v0.2.13** (`d2f0964`), DeepSeek engine **0.1.59**.
Upstream `main` (0.2.20) no longer ships DeepSeek; 0.2.13 is the last release
that runs it (`docs/DEEPSEEK41.md` in main says so).

Hardware: IBM AC922, POWER9 (ppc64le), 5x Tesla V100 16 GB + 1x V100 32 GB,
CUDA 12.4, 63 GB RAM.

## Build

```sh
cmake -S . -B build-dsv41 -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_DSV41=ON \
  -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build-dsv41 --target strata-dsv41 -j8
```

Three local fixes are required on this machine:

1. **V100 (sm_70)**: 0.1.59 requires compute capability >= 7.5 by default;
   `-DSTRATA_EXPERIMENTAL_SM60=ON` enables the Pascal/Volta path.
2. **POWER CPU kernels**: the vendored `third_party/strata-ggml` snapshot omits
   `ggml-cpu/arch/powerpc/quants.c` and `cpu-feats.cpp`; they are restored from
   the 0.2.x llama.cpp tree (same ggml 0.24).
3. **`simd-mappings.h`**: GCC 12 with `-std=c++17` does not treat `vector` as a
   keyword. The POWER9 block uses `__vector` (GCC spelling) instead. Without this
   patch `ggml-cpu` fails to compile. AltiVec acceleration is kept.

## Run

```sh
cp deploy/ac922/strata-dsv41.example.json strata-dsv41.json   # set api_key / paths
./deploy/ac922/start-dsv41.sh
curl -s http://127.0.0.1:8080/health
```

Loading the 250 GB pack takes a few minutes. The engine places, on this box:
CUDA5 (32 GB) 3091 of 4224 experts in VRAM (28.04 GB), 6062 experts on the CPU
lane (51.6 GB).

## Measured (1M context, 6 GPUs, greedy, thinking off)

| prompt tokens | prefill tok/s | decode tok/s |
| ---: | ---: | ---: |
| 819 | 100.0 | 32.25 |
| 3,164 | 259.6 | 30.55 |
| 6,295 | 418.5 | 33.50 |
| 16,344 | 662.9 | 31.40 |
| 32,660 | 874.1 | 33.50 |

Compared with engine 0.1.54 on the same prompts: decode is within run-to-run
noise (+3% on average), short-context prefill is faster; see the project report
`性能测试报告-DeepSeek-V4.1-Flash-Strata-0.1.59.md`.


## Token usage and cost (Monitor tab)

The server counts, since it started:

- input tokens, split into **cache hit** (reused prompt tokens) and **cache miss** (the rest),
- output tokens, **including the thinking tokens** the model writes before the answer.

The Monitor tab shows them in a separate **Token usage & cost** card, with the input,
output and total cost and the rates in use.

Rates live in the run config, under `billing`:

```json
"billing": {
  "currency": "CNY",
  "input_cache_hit_per_million": 0.04,
  "input_cache_miss_per_million": 2.0,
  "output_per_million": 8.0
}
```

Edit them and restart the server; the defaults above apply when the block or a key is
missing. The cost is `hit/1e6*hit_rate + miss/1e6*miss_rate + output/1e6*output_rate`.


### Persistence and windows

Every completed request is appended to `usage-tokens.jsonl` next to the run config
(override with `"usage_log": "path"`). The Monitor's card has **最近 7 天 / 最近 30 天**
(30 days by default); records older than 31 days are dropped at startup. Each record keeps
the cost computed with the rates in force when the request finished, so changing the
rates affects new requests only.
