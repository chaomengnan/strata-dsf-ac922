// Wave-balanced row-block sizing for small GGUF CPU-lane calls (DS4_LANE_WAVE=1), ported from Project Maya.
#pragma once

#include <algorithm>
#include <cstring>

namespace strata::ds4 {

inline constexpr int kLaneWaveDefaultRows = 64;
inline constexpr int kLaneWaveMaxNe = 2;

inline bool lane_wave_enabled(const char* env_val) {
    return env_val != nullptr && std::strcmp(env_val, "1") == 0;
}

inline int lane_wave_rows(int rows_per_node, int ne, int pool_threads, int unit, int max_r) {
    const int fallback = std::min(kLaneWaveDefaultRows, std::max(1, max_r));
    if (ne <= 0 || ne > kLaneWaveMaxNe || rows_per_node <= 0 || pool_threads <= 1 || unit <= 0 || max_r < unit)
        return fallback;
    const int u_max = (max_r / unit) * unit;
    if (u_max < unit) return fallback;
    auto cost_of = [&](int r) -> long long {
        const long long blocks = ((long long) rows_per_node + r - 1) / r;
        const long long jobs = (long long) ne * blocks;
        const long long waves = (jobs + pool_threads - 1) / pool_threads;
        return waves * (long long) r;
    };
    int best_r = std::clamp((fallback / unit) * unit, unit, u_max);
    long long best_cost = cost_of(best_r);
    for (int r = unit; r <= u_max; r += unit) {
        const long long c = cost_of(r);
        if (c < best_cost || (c == best_cost && r > best_r)) {
            best_cost = c;
            best_r = r;
        }
    }
    return best_r;
}

inline int lane_row_block(int rows_per_node, int ne, int pool_threads, long jobs, int jobs_unit, bool wave_on,
                          int wave_unit, int wave_max_r) {
    if (jobs > 0) {
        if (pool_threads <= 0 || jobs_unit <= 0) return kLaneWaveDefaultRows;
        const int per_job = (int) (((long long) ne * rows_per_node / jobs) / pool_threads);
        return std::clamp(per_job / jobs_unit * jobs_unit, jobs_unit, kLaneWaveDefaultRows);
    }
    if (wave_on && ne > 0 && ne <= kLaneWaveMaxNe)
        return lane_wave_rows(rows_per_node, ne, pool_threads, wave_unit, wave_max_r);
    return kLaneWaveDefaultRows;
}

}  // namespace strata::ds4
