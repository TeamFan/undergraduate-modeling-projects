// Parallel-beam products. The two side weights and the middle index
// determine a detector footprint of total mass 1/r^2 for each pixel.
#include <cstdint>
#include <algorithm>
extern "C" void apply(int transpose, int m, int n, int d, double mass,
                      const uint16_t* loc, const double* low, const double* high,
                      const double* x, double* out) {
    for (int a=0; a<m; ++a) {
        const auto j = a*n;
        if (transpose) {
            const auto row = x + a*d;
            for (int i=0; i<n; ++i) {
                auto k = loc[j+i];
                out[i] += low[j+i]*row[k-1] + (mass-low[j+i]-high[j+i])*row[k]
                          + high[j+i]*row[k+1];
            }
        } else {
            auto row = out + a*d;
            for (int i=0; i<n; ++i) {
                auto k = loc[j+i];
                row[k-1] += low[j+i]*x[i];
                row[k] += (mass-low[j+i]-high[j+i])*x[i];
                row[k+1] += high[j+i]*x[i];
            }
        }
    }
}
