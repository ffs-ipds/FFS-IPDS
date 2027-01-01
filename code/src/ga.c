/* NSGA-II, the frame of all algorithms: start population, crossover, mutation, sorting, selection and main loop.
 * The local search of Q-NSGA-II is in local_search.c. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "ffs_ipds.h"

/* ------------------------------------------------------------------ chromosomes */
Chrom *pool_new(const Instance *ins, int count)
{
    int J = ins->J, n_lots = J * ins->L_max, n_genes = n_lots * ins->S, width = 4 * J + n_genes;
    Chrom *c = xcalloc(count, sizeof(Chrom));
    double *times = xcalloc(count, n_lots * sizeof(double) + width * sizeof(int));      /* all times, then all integers */
    int *ints = (int *)(times + (size_t)count * n_lots);
    for (int i = 0; i < count; i++, times += n_lots, ints += width) {
        c[i].ready = times;
        c[i].pi = ints;
        c[i].L = ints + J;
        c[i].piD = ints + 2 * J;
        c[i].n_ready = ints + 3 * J;
        c[i].mu = ints + 4 * J;
    }
    return c;
}

void pool_free(Chrom *pool)
{
    if (!pool) return;
    free(pool[0].ready);                         /* start of the common block */
    free(pool);
}

void chrom_copy(const Instance *ins, Chrom *dst, const Chrom *src)
{
    int J = ins->J, n_lots = J * ins->L_max;
    memcpy(dst->pi, src->pi, sizeof(int) * J);
    memcpy(dst->L, src->L, sizeof(int) * J);
    memcpy(dst->piD, src->piD, sizeof(int) * J);
    memcpy(dst->mu, src->mu, sizeof(int) * n_lots * ins->S);
    dst->lam = src->lam;
    dst->theta = src->theta;
    memcpy(dst->ready, src->ready, sizeof(double) * n_lots);
    memcpy(dst->n_ready, src->n_ready, sizeof(int) * J);
    dst->cost_processing = src->cost_processing;
    dst->cost_setup = src->cost_setup;
    dst->lam_low = src->lam_low;
    dst->lam_high = src->lam_high;
    memcpy(dst->flips, src->flips, sizeof dst->flips);
    dst->failures = src->failures;
    dst->made_in = src->made_in;
    if (src->made_in) memcpy(dst->phi, src->phi, sizeof dst->phi);
}

double clip01(double v)
{
    double m = v > 0.0 ? v : 0.0;
    return m < 1.0 ? m : 1.0;
}

/* ------------------------------------------------------------------ start population */
static void random_chromosome(const Instance *ins, Rng *g, Chrom *c)
{
    int J = ins->J, n_genes = J * ins->L_max * ins->S;
    rng_permutation(g, J, c->pi);
    rng_permutation(g, J, c->piD);
    for (int j = 0; j < J; j++) c->L[j] = 1 + rng_below(g, ins->L_max);
    for (int k = 0; k < n_genes; k++) c->mu[k] = rng_below(g, ins->M);
    c->lam = rng_random(g);
    c->theta = rng_random(g);
}

typedef struct { double val; int i, j; } Saving;

static int saving_desc(const void *pa, const void *pb)
{
    const Saving *a = pa, *b = pb;
    if (a->val != b->val) return a->val > b->val ? -1 : 1;
    if (a->i != b->i) return a->i > b->i ? -1 : 1;
    if (a->j != b->j) return a->j > b->j ? -1 : 1;
    return 0;
}

/* delivery sequence: routes of the savings heuristic, one after the other */
static void savings_order(const Instance *ins, int *out)
{
    int J = ins->J, Q = ins->Q, n_sav = J * (J - 1) / 2, k = 0;
    int *routes = xcalloc((size_t)J * J, sizeof(int)), *len = xcalloc(J, sizeof(int)), *where = xcalloc(J, sizeof(int));
    int *load = xcalloc(J, sizeof(int)), *active = xcalloc(J, sizeof(int)), *nw = xcalloc(J, sizeof(int));
    Saving *sv = xcalloc(n_sav, sizeof(Saving));
    for (int j = 0; j < J; j++) {
        routes[j * J] = j;
        len[j] = 1;
        where[j] = j;
        load[j] = ins->q[j];
        active[j] = 1;
    }
    for (int i = 0; i < J; i++)
        for (int j = i + 1; j < J; j++) {
            sv[k].val = CD(ins, 0, i + 1) + CD(ins, 0, j + 1) - CD(ins, i + 1, j + 1);
            sv[k].i = i;
            sv[k].j = j;
            k++;
        }
    qsort(sv, n_sav, sizeof(Saving), saving_desc);
    for (k = 0; k < n_sav; k++) {
        int i = sv[k].i, j = sv[k].j, ri = where[i], rj = where[j];
        if (ri == rj || load[ri] + load[rj] > Q) continue;
        int *a = routes + ri * J, *b = routes + rj * J, la = len[ri], lb = len[rj], n = 0;
        if (a[la - 1] == i && b[0] == j) {
            for (int x = 0; x < la; x++) nw[n++] = a[x];
            for (int x = 0; x < lb; x++) nw[n++] = b[x];
        } else if (a[0] == i && b[lb - 1] == j) {
            for (int x = 0; x < lb; x++) nw[n++] = b[x];
            for (int x = 0; x < la; x++) nw[n++] = a[x];
        } else if (a[0] == i && b[0] == j) {
            for (int x = la - 1; x >= 0; x--) nw[n++] = a[x];
            for (int x = 0; x < lb; x++) nw[n++] = b[x];
        } else if (a[la - 1] == i && b[lb - 1] == j) {
            for (int x = 0; x < la; x++) nw[n++] = a[x];
            for (int x = lb - 1; x >= 0; x--) nw[n++] = b[x];
        } else {
            continue;
        }
        memcpy(a, nw, sizeof(int) * n);
        len[ri] = n;
        load[ri] += load[rj];
        active[rj] = 0;
        for (int x = 0; x < n; x++) where[nw[x]] = ri;
    }
    int m = 0;
    for (int r = 0; r < J; r++)
        if (active[r])
            for (int x = 0; x < len[r]; x++) out[m++] = routes[r * J + x];
    free(routes);
    free(len);
    free(where);
    free(load);
    free(active);
    free(nw);
    free(sv);
}

/* production sequence: shortest total processing time on the fastest machines first */
static void spt_order(const Instance *ins, int *out)
{
    double speed = 0.0;
    for (int s = 0; s < ins->S; s++) {
        double mn = ins->p[s * ins->M];
        for (int m = 1; m < ins->M; m++)
            if (ins->p[s * ins->M + m] < mn) mn = ins->p[s * ins->M + m];
        speed += mn;
    }
    /* insertion sort by (q_j * speed, j); J is small */
    for (int j = 0; j < ins->J; j++) out[j] = j;
    for (int i = 1; i < ins->J; i++) {
        int x = out[i], k = i - 1;
        double kx = (double)ins->q[x] * speed;
        while (k >= 0) {
            double ky = (double)ins->q[out[k]] * speed;
            if (ky > kx || (ky == kx && out[k] > x)) {
                out[k + 1] = out[k];
                k--;
            } else {
                break;
            }
        }
        out[k + 1] = x;
    }
}

/* Four heuristic individuals: fastest machines and lambda = theta = 0, or cheapest machines and lambda = theta = 1; each
 * with the largest number of sub-lots and without splitting */
static void heuristic_chromosomes(const Instance *ins, Chrom *pop)
{
    int J = ins->J, S = ins->S, M = ins->M, Lm = ins->L_max;
    int *pi = xcalloc(J, sizeof(int)), *piD = xcalloc(J, sizeof(int));
    spt_order(ins, pi);
    savings_order(ins, piD);
    for (int i = 0; i < 4; i++) {
        int cheap = i / 2, split = i % 2 == 0;
        const double *table = cheap ? ins->gamma : ins->p;
        Chrom *c = &pop[i];
        memcpy(c->pi, pi, sizeof(int) * J);
        memcpy(c->piD, piD, sizeof(int) * J);
        for (int j = 0; j < J; j++) c->L[j] = split ? Lm : 1;
        for (int s = 0; s < S; s++) {
            int best = 0;
            for (int m = 1; m < M; m++)
                if (table[s * M + m] < table[s * M + best]) best = m;
            for (int x = 0; x < J * Lm; x++) c->mu[x * S + s] = best;
        }
        c->lam = cheap;
        c->theta = cheap;
    }
    free(pi);
    free(piD);
}

/* ------------------------------------------------------------------ crossover and mutation */
/* out = the first c items of a, then the others in the order of b */
static void ox_one(const int *a, const int *b, int c, int J, int *out, char *used)
{
    memset(used, 0, J);
    int n = 0;
    for (int i = 0; i < c; i++) {
        out[n++] = a[i];
        used[a[i]] = 1;
    }
    for (int i = 0; i < J; i++)
        if (!used[b[i]]) out[n++] = b[i];
}

/* out = items i0 ... k0 - 1 of a at their places, the other places in the order of b */
static void ox_two(const int *a, const int *b, int i0, int k0, int J, int *out, int *rest, char *used)
{
    memset(used, 0, J);
    for (int i = i0; i < k0; i++) used[a[i]] = 1;
    int nr = 0, n = 0;
    for (int i = 0; i < J; i++)
        if (!used[b[i]]) rest[nr++] = b[i];
    for (int i = 0; i < i0; i++) out[n++] = rest[i];
    for (int i = i0; i < k0; i++) out[n++] = a[i];
    for (int i = i0; i < nr; i++) out[n++] = rest[i];
}

static void sorted_pair(Rng *g, int n, int *lo, int *hi)
{
    int x, y;
    rng_two_distinct(g, n, &x, &y);
    *lo = x < y ? x : y;
    *hi = x < y ? y : x;
}

/* CR1: one cut point; lambda and theta from one of the parents.
 * CR2: two cut points; lambda and theta are random convex combinations of the parents. */
static void crossover(const Instance *ins, Rng *g, const Chrom *p1, const Chrom *p2, int cr, Chrom *y, int *rest,
                      char *used)
{
    int J = ins->J, block = ins->L_max * ins->S;
    if (cr == CR1) {
        int c = 1 + rng_below(g, J - 1);
        ox_one(p1->pi, p2->pi, 1 + rng_below(g, J - 1), J, y->pi, used);
        for (int j = 0; j < J; j++) {
            const Chrom *src = j < c ? p1 : p2;
            y->L[j] = src->L[j];
            memcpy(y->mu + j * block, src->mu + j * block, sizeof(int) * block);
        }
        y->lam = rng_random(g) < 0.5 ? p1->lam : p2->lam;
        ox_one(p1->piD, p2->piD, 1 + rng_below(g, J - 1), J, y->piD, used);
        y->theta = rng_random(g) < 0.5 ? p1->theta : p2->theta;
        return;
    }
    int i, k, iD, kD, g1, g2;
    sorted_pair(g, J + 1, &i, &k);
    sorted_pair(g, J + 1, &iD, &kD);
    sorted_pair(g, J + 1, &g1, &g2);
    double a1 = rng_random(g), a2 = rng_random(g);
    ox_two(p1->pi, p2->pi, i, k, J, y->pi, rest, used);
    for (int j = 0; j < J; j++) {
        const Chrom *src = j >= g1 && j < g2 ? p2 : p1;
        y->L[j] = src->L[j];
        memcpy(y->mu + j * block, src->mu + j * block, sizeof(int) * block);
    }
    y->lam = a1 * p1->lam + (1 - a1) * p2->lam;
    ox_two(p1->piD, p2->piD, iD, kD, J, y->piD, rest, used);
    y->theta = a2 * p1->theta + (1 - a2) * p2->theta;
}

static void swap_random(Rng *g, int *seq, int n)
{
    int a, b, t;
    rng_two_distinct(g, n, &a, &b);
    t = seq[a];
    seq[a] = seq[b];
    seq[b] = t;
}

static void mutate(const Instance *ins, Rng *g, Chrom *y)
{
    swap_random(g, y->pi, ins->J);
    swap_random(g, y->piD, ins->J);
    int j = rng_below(g, ins->J);
    y->L[j] = 1 + rng_below(g, ins->L_max);
    j = rng_below(g, ins->J);
    int a = rng_below(g, ins->L_max), s = rng_below(g, ins->S);
    y->mu[(j * ins->L_max + a) * ins->S + s] = rng_below(g, ins->M);
    y->lam = clip01(y->lam + rng_gauss(g, 0.0, SIGMA));
    y->theta = clip01(y->theta + rng_gauss(g, 0.0, SIGMA));
}

/* ------------------------------------------------------------------ non-dominated sorting, crowding distance */
static int dominates(const double *f, const double *g)
{
    return f[0] <= g[0] && f[1] <= g[1] && (f[0] < g[0] || f[1] < g[1]);
}

typedef struct {
    int nf;                    /* number of fronts */
    int *fr, *fstart;          /* members of front f: fr[fstart[f]] ... fr[fstart[f + 1] - 1] */
    int *rank;                 /* front of every solution, 0 = first */
    double *d;                 /* crowding distance */
    int *count, *better, *nbetter, *srt, *tmp;
} Sorter;

static void sorter_init(Sorter *s, int cap)
{
    s->fr = xcalloc(cap, sizeof(int));
    s->fstart = xcalloc(cap + 2, sizeof(int));
    s->rank = xcalloc(cap, sizeof(int));
    s->count = xcalloc(cap, sizeof(int));
    s->better = xcalloc((size_t)cap * cap, sizeof(int));
    s->nbetter = xcalloc(cap, sizeof(int));
    s->d = xcalloc(cap, sizeof(double));
    s->srt = xcalloc(cap, sizeof(int));
    s->tmp = xcalloc(cap, sizeof(int));
}

static void sorter_free(Sorter *s)
{
    free(s->fr);
    free(s->fstart);
    free(s->rank);
    free(s->count);
    free(s->better);
    free(s->nbetter);
    free(s->d);
    free(s->srt);
    free(s->tmp);
}

static void nondominated_sort(Sorter *s, const double *F, int n)
{
    int m = 0;
    for (int i = 0; i < n; i++) {
        s->nbetter[i] = 0;
        s->count[i] = 0;
        s->rank[i] = 0;
        for (int k = 0; k < n; k++) {
            if (dominates(F + 2 * i, F + 2 * k))
                s->better[(size_t)i * n + s->nbetter[i]++] = k;
            else if (dominates(F + 2 * k, F + 2 * i))
                s->count[i]++;
        }
        if (s->count[i] == 0) s->fr[m++] = i;
    }
    s->nf = 0;
    s->fstart[0] = 0;
    int start = 0, end = m;
    while (end > start) {
        s->nf++;
        s->fstart[s->nf] = end;
        int nxt = end;
        for (int a = start; a < end; a++) {
            int i = s->fr[a];
            for (int b = 0; b < s->nbetter[i]; b++) {
                int k = s->better[(size_t)i * n + b];
                if (--s->count[k] == 0) {
                    s->rank[k] = s->nf;
                    s->fr[nxt++] = k;
                }
            }
        }
        start = end;
        end = nxt;
    }
}

typedef struct { const double *F; int k; } Objective;

static int less_objective(int a, int b, const void *ctx)
{
    const Objective *o = ctx;
    return o->F[2 * a + o->k] < o->F[2 * b + o->k];
}

static int more_crowding(int a, int b, const void *ctx)
{
    const double *d = ctx;
    return d[a] > d[b];
}

/* crowding distances of the members of one front into s->d */
static void crowding(Sorter *s, const double *F, const int *front, int n)
{
    int *srt = s->srt;
    double *d = s->d;
    for (int i = 0; i < n; i++) d[front[i]] = 0.0;
    for (int k = 0; k < 2; k++) {
        Objective o = {F, k};
        memcpy(srt, front, sizeof(int) * n);
        merge_sort(srt, n, s->tmp, less_objective, &o);
        double lo = F[2 * srt[0] + k], hi = F[2 * srt[n - 1] + k];
        d[srt[0]] = INFINITY;
        d[srt[n - 1]] = INFINITY;
        if (hi - lo < 1e-12) continue;
        for (int a = 1; a < n - 1; a++) d[srt[a]] += (F[2 * srt[a + 1] + k] - F[2 * srt[a - 1] + k]) / (hi - lo);
    }
}

static void rank_population(Sorter *s, const double *F, int n)
{
    nondominated_sort(s, F, n);
    for (int f = 0; f < s->nf; f++) crowding(s, F, s->fr + s->fstart[f], s->fstart[f + 1] - s->fstart[f]);
}

/* ------------------------------------------------------------------ selection */
static int tournament(Rng *g, const Sorter *s, int N)
{
    int a = rng_below(g, N);
    int b = rng_below(g, N);
    if (s->rank[a] != s->rank[b]) return s->rank[a] < s->rank[b] ? a : b;
    return s->d[a] >= s->d[b] ? a : b;
}

typedef struct {
    Sorter sorter;
    long long *key;            /* objectives in units of 1e-6 */
    int *idx, *tmp, *keep, *copies;
    char *is_copy;
    double *F;                 /* objectives of the kept solutions */
} Selection;

static void selection_init(Selection *s, int cap)
{
    sorter_init(&s->sorter, cap);
    s->key = xcalloc(2 * (size_t)cap, sizeof(long long));
    s->idx = xcalloc(cap, sizeof(int));
    s->tmp = xcalloc(cap, sizeof(int));
    s->keep = xcalloc(cap, sizeof(int));
    s->copies = xcalloc(cap, sizeof(int));
    s->is_copy = xcalloc(cap, 1);
    s->F = xcalloc(2 * (size_t)cap, sizeof(double));
}

static void selection_free(Selection *s)
{
    sorter_free(&s->sorter);
    free(s->key);
    free(s->idx);
    free(s->tmp);
    free(s->keep);
    free(s->copies);
    free(s->is_copy);
    free(s->F);
}

static int less_key(int a, int b, const void *ctx)
{
    const long long *k = ctx;
    return k[2 * a] != k[2 * b] ? k[2 * a] < k[2 * b] : k[2 * a + 1] < k[2 * b + 1];
}

/* Solutions with the same MLT and TC (6 decimals) are copies: the first one goes to keep[], the others to copies[].
 * Returns the number of kept solutions. */
static int separate_copies(Selection *s, const double *F, int n)
{
    int kept = 0, n_copies = 0;
    for (int i = 0; i < 2 * n; i++) s->key[i] = llround(F[i] * 1e6);
    for (int i = 0; i < n; i++) s->idx[i] = i;
    merge_sort(s->idx, n, s->tmp, less_key, s->key);
    s->is_copy[s->idx[0]] = 0;
    for (int a = 1; a < n; a++) {
        const long long *u = s->key + 2 * s->idx[a - 1], *v = s->key + 2 * s->idx[a];
        s->is_copy[s->idx[a]] = u[0] == v[0] && u[1] == v[1];
    }
    for (int i = 0; i < n; i++) {
        if (s->is_copy[i])
            s->copies[n_copies++] = i;
        else
            s->keep[kept++] = i;
    }
    return kept;
}

/* chosen[0 ... N - 1] = next population out of 2N solutions (parents first) with objectives F: copies are set aside, then
 * front by front, the last front by crowding distance. Copies are used only if there are fewer than N different solutions.
 * Returns 1 in that case. */
static int select_next(Selection *s, const double *F, int N, int *chosen)
{
    Sorter *o = &s->sorter;
    int kept = separate_copies(s, F, 2 * N), n = 0;
    for (int i = 0; i < kept; i++) {
        s->F[2 * i] = F[2 * s->keep[i]];
        s->F[2 * i + 1] = F[2 * s->keep[i] + 1];
    }
    nondominated_sort(o, s->F, kept);
    for (int f = 0; f < o->nf && n < N; f++) {
        int *front = o->fr + o->fstart[f], len = o->fstart[f + 1] - o->fstart[f];
        if (n + len > N) {
            crowding(o, s->F, front, len);
            merge_sort(front, len, o->tmp, more_crowding, o->d);
            len = N - n;
        }
        for (int i = 0; i < len; i++) chosen[n++] = s->keep[front[i]];
    }
    int refill = n < N;
    for (int i = 0; n < N; i++) chosen[n++] = s->copies[i];
    return refill;
}

/* ------------------------------------------------------------------ main loop */
static int less_point(int a, int b, const void *ctx)
{
    const double *f = ctx;
    if (f[2 * a] != f[2 * b]) return f[2 * a] < f[2 * b];
    if (f[2 * a + 1] != f[2 * b + 1]) return f[2 * a + 1] < f[2 * b + 1];
    return a < b;
}

/* distinct points of the first front of the last population, with increasing MLT */
static void final_front(const Instance *ins, Variant v, Workspace *w, Chrom *pop, const double *F, Sorter *s, RunResult *out)
{
    int n = s->fstart[1], *front = s->fr;
    merge_sort(front, n, s->tmp, less_point, F);
    out->obj = xcalloc(2 * (size_t)n, sizeof(double));
    out->det = xcalloc(n, sizeof(Details));
    out->n_front = 0;
    for (int a = 0; a < n; a++) {
        int i = front[a], k = out->n_front;
        if (k && out->obj[2 * k - 2] == F[2 * i] && out->obj[2 * k - 1] == F[2 * i + 1]) continue;
        evaluate(ins, &pop[i], v, w, &out->obj[2 * k], &out->obj[2 * k + 1], &out->det[k]);
        out->n_front++;
    }
}

void run_algorithm(const Instance *ins, Variant v, const Settings *set, uint64_t seed, RunResult *out)
{
    int N = set->N, n_local = set->share * N / 100, n_genetic = N - n_local;
    Rng g;
    rng_seed(&g, seed);
    Workspace *w = workspace_new(ins);
    Chrom *pop = pool_new(ins, N), *next = pool_new(ins, N), *offspring = pool_new(ins, N);
    double *F = xcalloc(2 * (size_t)N, sizeof(double));            /* objectives of the population */
    double *RF = xcalloc(4 * (size_t)N, sizeof(double));           /* of the population and its offspring */
    int *chosen = xcalloc(N, sizeof(int)), *rest = xcalloc(ins->J, sizeof(int));
    char *used = xcalloc(ins->J, 1);
    Sorter s;
    Selection sel;
    sorter_init(&s, N);
    selection_init(&sel, 2 * N);
    LocalSearch *ls = n_local ? local_search_new(ins, v, set, n_local) : NULL;
    memset(out, 0, sizeof *out);

    heuristic_chromosomes(ins, pop);
    for (int i = 4; i < N; i++) random_chromosome(ins, &g, &pop[i]);
    for (int i = 0; i < N; i++) evaluate(ins, &pop[i], v, w, &F[2 * i], &F[2 * i + 1], NULL);
    rank_population(&s, F, N);

    for (int gen = 0; gen < set->G; gen++) {
        /* offspring[0 ... n_genetic - 1] from crossover and mutation, the others from the local search */
        double *OF = RF + 2 * (size_t)N;
        memcpy(RF, F, sizeof(double) * 2 * N);
        if (ls) local_search(ls, &g, w, pop, F, s.rank, s.d, offspring + n_genetic, OF + 2 * (size_t)n_genetic);
        for (int o = 0; o < n_genetic; o++) {
            Chrom *y = &offspring[o];
            const Chrom *p1 = &pop[tournament(&g, &s, N)];
            const Chrom *p2 = &pop[tournament(&g, &s, N)];
            if (rng_random(&g) < P_C)
                crossover(ins, &g, p1, p2, set->crossover, y, rest, used);
            else
                chrom_copy(ins, y, p1);
            if (rng_random(&g) < set->p_mut) mutate(ins, &g, y);
            y->failures = 0;
            y->made_in = 0;
            evaluate(ins, y, v, w, &OF[2 * o], &OF[2 * o + 1], NULL);
        }
        out->refilled += select_next(&sel, RF, N, chosen);
        for (int i = 0; i < N; i++) {
            chrom_copy(ins, &next[i], chosen[i] < N ? &pop[chosen[i]] : &offspring[chosen[i] - N]);
            F[2 * i] = RF[2 * chosen[i]];
            F[2 * i + 1] = RF[2 * chosen[i] + 1];
        }
        Chrom *t = pop;
        pop = next;
        next = t;
        rank_population(&s, F, N);
    }
    final_front(ins, v, w, pop, F, &s, out);
    if (ls) local_search_counts(ls, out->used, out->improved);

    local_search_free(ls);
    selection_free(&sel);
    sorter_free(&s);
    free(used);
    free(rest);
    free(chosen);
    free(RF);
    free(F);
    pool_free(offspring);
    pool_free(next);
    pool_free(pop);
    workspace_free(w);
}

void run_result_free(RunResult *r)
{
    free(r->obj);
    free(r->det);
}
