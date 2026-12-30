#include "s06_orbits.hpp"
#include <cassert>
#include <numeric>

int main() {
    mosaic_ode::s06::SquareOrbits q;
    for (int cid : {2, 3}) {
        const int s = cid == 2 ? 16 : 32, n = cid == 2 ? 512 : 1024;
        std::vector<double> y(n, 1.), lifted(n);
        assert(q.prepare(cid, s, y.data(), n, nullptr));
        assert(q.counts.size() == (cid == 2 ? 72u : 153u));
        assert(std::accumulate(q.counts.begin(), q.counts.end(), 0) == n);
        std::vector<double> e(q.counts.size());
        auto it = std::find(q.counts.begin(), q.counts.end(), 8u);
        assert(it != q.counts.end());
        const auto index = it - q.counts.begin();
        e[index] = 1.02 * std::sqrt(n/8.);
        q.expand(e.data(), lifted.data());
        assert(e[index]*e[index]/e.size() < 1.);
        assert(std::inner_product(lifted.begin(), lifted.end(), lifted.begin(), 0.)/n > 1.);
        y[1] = std::nextafter(1., 2.);
        assert(!q.prepare(cid, s, y.data(), n, nullptr));
        y[1] = std::numeric_limits<double>::infinity();
        assert(!q.prepare(cid, s, y.data(), n, nullptr));
        assert(!q.prepare(0, s, y.data(), n, nullptr));
        assert(!q.prepare(cid, s-1, y.data(), n, nullptr));
    }
}
