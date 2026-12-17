#pragma once
#include <array>

namespace qvac_grid {
// Scheduler queue-time histogram buckets, in seconds.
inline constexpr std::array queue_time_buckets{0., .001, .005, .010, .050,
    .100, .200, .500, 1., 2., 3., 4., 5., 10., 15., 20., 30., 40., 50., 60.,
    70., 80., 90., 100., 200., 300., 400., 500., 600., 700., 800., 900., 1000.,
    1200., 1400., 1600., 1800., 2000., 2500., 3000.};
}
