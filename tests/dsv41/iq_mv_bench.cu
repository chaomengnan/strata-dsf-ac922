// Strata. A micro-benchmark for the expert GEMV path (ds4_iq.cu's iq::mv): the real kernels, the real block layouts and
// the shapes of DeepSeek-V4.1-Flash (n_embd 5120, n_ff 2304), timed per launch.  It prints the weight bytes a launch
// reads and the effective rate, and a checksum of y so an optimised kernel can be compared bit for bit with the old one.
//
//   iq_mv_bench [--type 29] [--n 2304] [--k 5120] [--cols 1,4,7,8] [--iters 30] [--evict 48] [--jobs 1]
//
// --evict MB: write an MB-sized buffer before every timed launch, so the weight stream comes from HBM and not from the
// 6 MiB L2 (the ABBA cold-cache contract the 1Cat/Volta work uses).  --jobs N: batch N experts in one launch (iq::mv's
// kMaxJobs), which is what the engine does for experts of one layer.
#include "../../src/dsv41/ds4_iq.cuh"

#include "strata/dsv41/hip_or_cuda.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace iq = strata::ds4::gguf::iq;
#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::printf("error %s at %d\n", hipGetErrorString(e_), __LINE__); std::exit(2); } } while (0)

static int block_bytes(int type) { return iq::block_bytes(type); }
static int block_values(int type) { return iq::block_values(type); }

// random legal blocks: any bit pattern of the code fields, a sane F16 scale
static std::vector<uint8_t> make_matrix(int type, int n, int k, unsigned seed) {
    const int B = block_bytes(type), QK = block_values(type);
    const size_t rb = (size_t) (k / QK) * B;
    std::vector<uint8_t> v(rb * (size_t) n);
    std::mt19937 rng(seed);
    for (size_t i = 0; i < v.size(); ++i) v[i] = (uint8_t) (rng() & 0xff);
    const uint16_t dhalf = 0x3800;   // 0.5h: keeps IQ1_M's nibble scales finite too
    for (size_t r = 0; r < (size_t) n; ++r)
        for (size_t b = 0; b < (size_t) (k / QK); ++b) {
            uint8_t* p = v.data() + r * rb + b * B;
            p[0] = (uint8_t) (dhalf & 0xff);
            p[1] = (uint8_t) (dhalf >> 8);
        }
    return v;
}

static void quant_rows(int8_t* q, float* d, int rows, int k, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < k / 32; ++b) {
            float am = 0, x[32];
            for (int j = 0; j < 32; ++j) { x[j] = nd(rng); am = std::max(am, std::fabs(x[j])); }
            const float sc = am / 127.0f;
            d[(size_t) r * (k / 32) + b] = sc;
            for (int j = 0; j < 32; ++j) q[(size_t) r * k + b * 32 + j] = (int8_t) (am > 0 ? (int) std::nearbyint(x[j] / sc) : 0);
        }
}

int main(int argc, char** argv) {
    int type = 29, n = 2304, k = 5120, iters = 30, jobs = 1, evict_mb = 0, cmp = 0;
    std::string cols = "1,4,7,8";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&] { return std::string(argv[++i]); };
        if (a == "--type") type = std::atoi(val().c_str());
        else if (a == "--n") n = std::atoi(val().c_str());
        else if (a == "--k") k = std::atoi(val().c_str());
        else if (a == "--cols") cols = val();
        else if (a == "--iters") iters = std::atoi(val().c_str());
        else if (a == "--jobs") jobs = std::max(1, std::min(8, std::atoi(val().c_str())));
        else if (a == "--evict") evict_mb = std::atoi(val().c_str());
        else if (a == "--cmp") cmp = 1;   // compare the dp4a path (STRATA_DS4_MMA=0) with the F16 tensor-core path (=1)
    }
    if (block_bytes(type) == 0 || k % block_values(type) != 0 || k % 256 != 0 || n % 8 != 0) {
        std::printf("bad type/size\n");
        return 2;
    }
    const size_t rb = iq::row_bytes(type, k);
    std::vector<uint8_t> w = make_matrix(type, n, k, 12345);
    const int maxc = 16;
    std::vector<int8_t> xq((size_t) maxc * k);
    std::vector<float> xd((size_t) maxc * (k / 32));
    quant_rows(xq.data(), xd.data(), maxc, k, 999);
    std::vector<int> cl;
    for (size_t p = 0; p < cols.size();) {
        size_t q = cols.find(',', p);
        if (q == std::string::npos) q = cols.size();
        cl.push_back(std::atoi(cols.substr(p, q - p).c_str()));
        p = q + 1;
    }
    int8_t* dxq; float* dxd; uint8_t* dw; float* dy;
    CK(hipMalloc(&dw, w.size()));
    CK(hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice));
    CK(hipMalloc(&dxq, xq.size()));
    CK(hipMemcpy(dxq, xq.data(), xq.size(), hipMemcpyHostToDevice));
    CK(hipMalloc(&dxd, xd.size() * sizeof(float)));
    CK(hipMemcpy(dxd, xd.data(), xd.size() * sizeof(float), hipMemcpyHostToDevice));
    CK(hipMalloc(&dy, (size_t) maxc * n * jobs * sizeof(float)));
    uint8_t* dev = nullptr;
    if (evict_mb > 0) CK(hipMalloc(&dev, (size_t) evict_mb << 20));

    std::printf("type %d (%s) n %d k %d jobs %d: %.2f MB a launch (x%d); %d row bytes; block %d B / %d values%s\n", type,
                iq::name(type), n, k, jobs, (double) rb * n / 1e6, jobs, (int) rb, block_bytes(type), block_values(type),
                evict_mb > 0 ? " [cold L2]" : "");
    for (int c : cl) {
        iq::MvJob js[8];
        for (int j = 0; j < jobs; ++j) {
            iq::MvJob& jb = js[j];
            jb.w = dw; jb.ld = rb; jb.type = type; jb.k = k; jb.n = n; jb.ncol = c;
            jb.xq = dxq; jb.xd = dxd; jb.y = dy + (size_t) j * n; jb.ycs = (size_t) n; jb.bias = nullptr; jb.alpha = 1.0f;
        }
        if (!iq::mv(js, jobs, nullptr)) { std::printf("  cols %d: not covered\n", c); continue; }
        CK(hipDeviceSynchronize());
        hipEvent_t e0, e1;
        CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
        std::vector<float> ms;
        for (int it = 0; it < iters; ++it) {
            if (dev != nullptr) CK(hipMemset(dev, it & 0xff, (size_t) evict_mb << 20));   // evict L2
            CK(hipEventRecord(e0));
            iq::mv(js, jobs, nullptr);
            CK(hipEventRecord(e1));
            CK(hipEventSynchronize(e1));
            float t = 0;
            CK(hipEventElapsedTime(&t, e0, e1));
            ms.push_back(t);
        }
        std::sort(ms.begin(), ms.end());
        const float best = ms.front(), med = ms[ms.size() / 2];
        double tot = 0;
        for (float v : ms) tot += v;
        std::vector<float> y((size_t) c * n);
        CK(hipMemcpy(y.data(), dy, y.size() * sizeof(float), hipMemcpyDeviceToHost));
        double sum = 0;
        for (float v : y) sum += (double) v;
        const double bytes = (double) rb * (double) n * jobs;
        std::printf("  cols %2d: best %8.1f us  med %8.1f us  avg %8.1f us  %6.1f GB/s (med %.1f)  checksum %.6e\n", c,
                    best * 1000.0, med * 1000.0, (tot / iters) * 1000.0, bytes / (best * 1e-3) / 1e9,
                    bytes / (med * 1e-3) / 1e9, sum);
        if (cmp) {
            // the same job through the other route, then the relative L2 distance between the two outputs
            setenv("STRATA_DS4_MMA", "0", 1);
            iq::mv(js, jobs, nullptr);
            CK(hipDeviceSynchronize());
            std::vector<float> y0((size_t) c * n * jobs);
            CK(hipMemcpy(y0.data(), dy, y0.size() * sizeof(float), hipMemcpyDeviceToHost));
            setenv("STRATA_DS4_MMA", "1", 1);
            iq::mv(js, jobs, nullptr);
            CK(hipDeviceSynchronize());
            std::vector<float> y1((size_t) c * n * jobs);
            CK(hipMemcpy(y1.data(), dy, y1.size() * sizeof(float), hipMemcpyDeviceToHost));
            double num = 0, den = 0, mx = 0;
            for (size_t i = 0; i < y0.size(); ++i) {
                const double d = (double) y1[i] - (double) y0[i];
                num += d * d;
                den += (double) y0[i] * (double) y0[i];
                mx = std::max(mx, std::fabs(d));
            }
            std::printf("           vs dp4a: rel L2 %.3e  max abs %.3e\n", std::sqrt(num / std::max(den, 1e-30)), mx);
            setenv("STRATA_DS4_MMA", "0", 1);   // (leave the environment as the caller had it: off in this mode)
        }
    }
    return 0;
}
