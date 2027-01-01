/* Random numbers: xoshiro256** seeded through splitmix64. The derived draws use only basic IEEE operations (and an own
 * logarithm), so a seed gives the same numbers with every compiler. */
#include <math.h>
#include "ffs_ipds.h"

static const double TWO_M53 = 1.0 / 9007199254740992.0;
static const double LN2 = 0.6931471805599453;
static const double SQRT_HALF = 0.7071067811865476;

static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

void rng_seed(Rng *g, uint64_t seed)
{
    uint64_t z = seed;
    for (int i = 0; i < 4; i++) {
        z += 0x9E3779B97F4A7C15ULL;
        uint64_t x = z;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        g->s[i] = x ^ (x >> 31);
    }
}

static uint64_t rng_next(Rng *g)
{
    uint64_t *s = g->s;
    uint64_t result = rotl(s[1] * 5, 7) * 9;
    uint64_t t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl(s[3], 45);
    return result;
}

double rng_random(Rng *g) { return (double)(rng_next(g) >> 11) * TWO_M53; }

int rng_below(Rng *g, int n)
{
    int r = (int)(rng_random(g) * (double)n);
    return r >= n ? n - 1 : r;
}

void rng_two_distinct(Rng *g, int n, int *x, int *y)
{
    *x = rng_below(g, n);
    *y = rng_below(g, n - 1);
    if (*y >= *x) (*y)++;
}

void rng_permutation(Rng *g, int n, int *a)
{
    for (int i = 0; i < n; i++) a[i] = i;
    for (int i = n - 1; i > 0; i--) {
        int j = rng_below(g, i + 1);
        int tmp = a[i];
        a[i] = a[j];
        a[j] = tmp;
    }
}

/* natural logarithm */
static double det_log(double x)
{
    int e;
    double m = frexp(x, &e);
    if (m < SQRT_HALF) {
        m *= 2.0;
        e -= 1;
    }
    double t = (m - 1.0) / (m + 1.0);
    double t2 = t * t;
    double term = t, s = t;
    for (int k = 1; k < 20; k++) {
        term *= t2;
        s += term / (double)(2 * k + 1);
    }
    return 2.0 * s + (double)e * LN2;
}

/* polar method */
double rng_gauss(Rng *g, double mu, double sigma)
{
    double u, v, s;
    for (;;) {
        u = 2.0 * rng_random(g) - 1.0;
        v = 2.0 * rng_random(g) - 1.0;
        s = u * u + v * v;
        if (0.0 < s && s < 1.0) break;
    }
    return mu + sigma * (u * sqrt(-2.0 * det_log(s) / s));
}
