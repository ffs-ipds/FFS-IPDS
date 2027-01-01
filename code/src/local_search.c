/* Local search of Q-NSGA-II: six operators, and Q-learning that chooses the move to be evaluated.
 *
 * A move applies two random operators one after the other to a random solution of the first front. In every step several
 * candidate moves are made. Their MLT and TC are estimated without scheduling the production again, and only one candidate
 * is evaluated: the one with the highest Q value, or a random one with probability epsilon. The control version
 * (learn = 0) always takes a random candidate.
 *
 * Q(x, y) = w' phi(x, y) is linear in 48 inputs that describe the parent x and the candidate y. The target of a move is
 * its reward (scaled progress in MLT and TC if y is a new non-dominated point, otherwise 0) plus gamma times the Q value
 * of the moves that are later chosen for y. The weights w are computed again after every generation (ridge regression;
 * older data count less). */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "ffs_ipds.h"

#define RIDGE 5.0                 /* ridge coefficient of the regression */
#define KEEP 0.98                 /* weight of the data, multiplied once per generation */
#define FIRST_SCALE 0.01          /* mean progress before the first successful move */
#define RATE 0.02                 /* step of the moving averages */
#define MAX_REWARD 20.0
#define MAX_DRAWS 6               /* draws of a candidate whose plan is the same as that of its parent */
#define HV_REF 1.1                /* reference point of the hypervolume gain, both objectives */

/* Inputs phi(x, y). k = 0 ... 5 stands for the operators O1-O6 and o_k = 0, 1, 2 for the uses of operator k in the move.
 * 'weight' is 1 at the end of the front with the smallest MLT and 0 at the other end. */
enum {
    IN_OPERATOR = 0,              /* + k: o_k */
    IN_PROGRESS = 6,              /* + k: o_k x estimated progress (0 ... 20) */
    IN_PROGRESS2 = 12,            /* + k: o_k x estimated progress, at most 2 */
    IN_LOSS = 18,                 /* estimated deterioration, at most 2 */
    IN_CHEAPER,                   /* 1 if the estimated TC falls */
    IN_WEIGHT,                    /* weight of the parent */
    IN_WEIGHT_PROGRESS,
    IN_SPARSE,                    /* crowding distance of the parent / 0.05, at most 4 */
    IN_SPARSE_PROGRESS2,
    IN_ENTERS = 24,               /* + k: o_k if the estimated point is not dominated by the current front */
    IN_GAIN = 30,                 /* hypervolume gain of the estimated point / mean gain of the successful moves, at most 20 */
    IN_WEIGHT_ENTERS,
    IN_LAMBDA_MLT,                /* change of lambda / 0.1, times weight */
    IN_LAMBDA_TC,                 /* the same times (1 - weight) */
    IN_SUBLOTS_MLT,               /* change of the number of sub-lots, times weight */
    IN_SUBLOTS_TC,                /* the same times (1 - weight) */
    IN_UNSEEN = 36,               /* + k: o_k if the estimated MLT and TC do not change */
    IN_WEIGHT_UNSEEN = 42,
    IN_CHANGED_UNSEEN,
    IN_CHANGED,                   /* share of the production sequence from the first changed order to the end */
    IN_FAILURES,                  /* unsuccessful moves of the parent / 20, at most 2 */
    IN_FAILURES_PROGRESS2,
    IN_FLIPS                      /* ECBS: 3 x share of the machine choices that the change of lambda is expected to turn */
};

typedef struct {
    int parent;                   /* index in the population */
    int o1, o2;                   /* operators */
    double d_mlt, d_tc;           /* estimated changes against the parent, scaled by the ranges of the front */
    double progress;              /* estimated progress, scaled */
    double hv_gain;               /* of the estimated point */
    double changed;               /* see IN_CHANGED */
    double q;                     /* Q value */
    double phi[N_INPUTS];
} Move;

struct LocalSearch {
    const Instance *ins;
    Variant v;
    Settings set;
    int n_new, generation;
    int used[N_OPERATORS], improved[N_OPERATORS];
    /* first front at the start of the generation */
    int *front, n_front, *sorted, *tmp;
    double mlt0, mlt_range, tc0, tc_range;       /* smallest values and ranges: scale of the objectives */
    /* current front: the first front and the new points of the generation, scaled; MLT increasing, TC decreasing */
    double *px, *py;
    int np;
    /* Q function */
    double w[N_INPUTS], A[N_INPUTS][N_INPUTS], b[N_INPUTS];      /* weights, data of the regression (lower triangle of A) */
    double mean_progress, mean_gain;             /* moving averages over the successful moves; 0: none yet */
    /* candidates */
    Chrom *cand;                                 /* one per candidate, and one for the state between the two operators */
    double *estimate;                            /* estimated MLT and TC of the parents */
    int *estimated_in;                           /* generation of these estimates */
};

LocalSearch *local_search_new(const Instance *ins, Variant v, const Settings *set, int n_new)
{
    LocalSearch *ls = xcalloc(1, sizeof *ls);
    int N = set->N;
    ls->ins = ins;
    ls->v = v;
    ls->set = *set;
    ls->n_new = n_new;
    ls->front = xcalloc(N, sizeof(int));
    ls->sorted = xcalloc(N, sizeof(int));
    ls->tmp = xcalloc(N, sizeof(int));
    ls->px = xcalloc(2 * (size_t)N, sizeof(double));
    ls->py = xcalloc(2 * (size_t)N, sizeof(double));
    ls->cand = pool_new(ins, set->candidates + 1);
    ls->estimate = xcalloc(2 * (size_t)N, sizeof(double));
    ls->estimated_in = xcalloc(N, sizeof(int));
    /* start: Q is the estimated progress (a move has two operators) */
    for (int k = 0; k < N_OPERATORS; k++) ls->w[IN_PROGRESS + k] = 0.5;
    return ls;
}

void local_search_free(LocalSearch *ls)
{
    if (!ls) return;
    free(ls->front);
    free(ls->sorted);
    free(ls->tmp);
    free(ls->px);
    free(ls->py);
    pool_free(ls->cand);
    free(ls->estimate);
    free(ls->estimated_in);
    free(ls);
}

void local_search_counts(const LocalSearch *ls, int *used, int *improved)
{
    memcpy(used, ls->used, sizeof ls->used);
    memcpy(improved, ls->improved, sizeof ls->improved);
}

/* ------------------------------------------------------------------ operators */
static double shift(Rng *g, double v) { return clip01(v + (rng_below(g, 2) == 0 ? -STEP : STEP)); }

static int find(const int *seq, int j)
{
    int p = 0;
    while (seq[p] != j) p++;
    return p;
}

static void swap(int *seq, int i, int k)
{
    int t = seq[i];
    seq[i] = seq[k];
    seq[k] = t;
}

/* order j goes right behind order k */
static void put_behind(int *seq, int J, int j, int k)
{
    int p = find(seq, j), pk;
    memmove(seq + p, seq + p + 1, sizeof(int) * (J - 1 - p));
    pk = find(seq, k);
    memmove(seq + pk + 2, seq + pk + 1, sizeof(int) * (J - 2 - pk));
    seq[pk + 1] = j;
}

/* Trips of piD on order level: whole orders are packed one after the other up to the vehicle capacity */
static void pack(const Instance *ins, const Chrom *c, int *trip, int *load)
{
    int t = 0;
    load[0] = 0;
    for (int i = 0; i < ins->J; i++) {
        int j = c->piD[i], q = ins->q[j];
        if (load[t] + q > ins->Q) load[++t] = 0;
        load[t] += q;
        trip[j] = t;
    }
}

/* The orders of a random trip become consecutive in pi: at a random place, or at the place of one of them */
static void trip_block(const Instance *ins, Rng *g, Chrom *y, int anywhere)
{
    int J = ins->J, trip[MAX_ORDERS], load[MAX_ORDERS], block[MAX_ORDERS], rest[MAX_ORDERS], n = 0, m = 0, k = 0;
    pack(ins, y, trip, load);
    int j = rng_below(g, J), at = anywhere ? rng_below(g, J) : find(y->pi, j);
    for (int i = 0; i < J; i++) {
        if (trip[y->pi[i]] == trip[j]) {
            block[n++] = y->pi[i];
        } else {
            if (i < at) k++;
            rest[m++] = y->pi[i];
        }
    }
    memcpy(y->pi, rest, sizeof(int) * k);
    memcpy(y->pi + k, block, sizeof(int) * n);
    memcpy(y->pi + k + n, rest + k, sizeof(int) * (m - k));
}

/* Exchange of two orders of different trips; both loads stay within the capacity. Of up to five such pairs (at most 40
 * draws) the one whose orders come nearest to their new companions is taken; without such a pair two random orders. */
static void trip_exchange(const Instance *ins, Rng *g, Chrom *y)
{
    int J = ins->J, trip[MAX_ORDERS], load[MAX_ORDERS], best_i = -1, best_k = -1, found = 0;
    double best = 0.0;
    pack(ins, y, trip, load);
    for (int t = 0; t < 40 && found < 5; t++) {
        int i, k;
        rng_two_distinct(g, J, &i, &k);
        int a = y->piD[i], b = y->piD[k], A = trip[a], B = trip[b];
        if (A == B || load[A] - ins->q[a] + ins->q[b] > ins->Q || load[B] - ins->q[b] + ins->q[a] > ins->Q) continue;
        double d = 0.0;
        for (int h = 0; h < J; h++) {
            if (h == a || h == b) continue;
            if (trip[h] == A) d += CD(ins, b + 1, h + 1) - CD(ins, a + 1, h + 1);
            if (trip[h] == B) d += CD(ins, a + 1, h + 1) - CD(ins, b + 1, h + 1);
        }
        if (best_i < 0 || d < best) {
            best_i = i;
            best_k = k;
            best = d;
        }
        found++;
    }
    if (best_i < 0) rng_two_distinct(g, J, &best_i, &best_k);
    swap(y->piD, best_i, best_k);
}

/* y = x after operator O(op + 1) */
static void apply_operator(const Instance *ins, Variant v, Rng *g, int op, const Chrom *x, Chrom *y)
{
    int J = ins->J, i, k;
    chrom_copy(ins, y, x);
    switch (op) {
    case 0:                                      /* O1: another machine for a sub-lot (DJS); lambda +- 0.1 (ECBS) */
        if (v.production == DJS) {
            int j = rng_below(g, J), a = rng_below(g, sublot_count(ins, y, j)), s = rng_below(g, ins->S);
            int *gene = &y->mu[(j * ins->L_max + a) * ins->S + s], m = rng_below(g, ins->M - 1);
            *gene = m < *gene ? m : m + 1;
        } else {
            y->lam = shift(g, y->lam);
        }
        break;
    case 1: {                                    /* O2: one sub-lot more or less for an order */
        int j = rng_below(g, J), n = y->L[j] + (rng_below(g, 2) == 0 ? -1 : 1);
        y->L[j] = n < 1 ? 1 : n > ins->L_max ? ins->L_max : n;
        break;
    }
    case 2:                                      /* O3: the orders of a trip follow each other in production, anywhere */
        trip_block(ins, g, y, 1);
        break;
    case 3:                                      /* O4: the same at the place of one of them (CCVA); swap in pi (FFFDVA) */
        if (v.delivery == CCVA) {
            trip_block(ins, g, y, 0);
        } else {
            rng_two_distinct(g, J, &i, &k);
            swap(y->pi, i, k);
        }
        break;
    case 4:                                      /* O5: exchange between two trips (CCVA); theta +- 0.1 (FFFDVA) */
        if (v.delivery == CCVA)
            trip_exchange(ins, g, y);
        else
            y->theta = shift(g, y->theta);
        break;
    default: {                                   /* O6: an order goes behind an order with a near customer */
        int j = rng_below(g, J);
        k = ins->near[j * ins->n_near + rng_below(g, ins->n_near)];
        put_behind(v.delivery == CCVA ? y->piD : y->pi, J, j, k);
    }
    }
}

/* ------------------------------------------------------------------ front of the generation */
static int less_mlt(int a, int b, const void *ctx)
{
    const double *F = ctx;
    return F[2 * a] < F[2 * b];
}

static void start_generation(LocalSearch *ls, const double *F, const int *rank)
{
    int n = 0, *s = ls->sorted;
    for (int i = 0; i < ls->set.N; i++)
        if (rank[i] == 0) ls->front[n++] = i;
    ls->n_front = n;
    memcpy(s, ls->front, sizeof(int) * n);
    merge_sort(s, n, ls->tmp, less_mlt, F);
    double x0 = F[2 * s[0]], x1 = F[2 * s[n - 1]], y0 = F[2 * s[0] + 1], y1 = y0;
    for (int i = 0; i < n; i++) {
        double tc = F[2 * s[i] + 1];
        if (tc < y0) y0 = tc;
        if (tc > y1) y1 = tc;
    }
    ls->mlt0 = x0;
    ls->tc0 = y0;
    ls->mlt_range = x1 - x0 > 1e-9 ? x1 - x0 : 1e-9 + 0.01 * x0;
    ls->tc_range = y1 - y0 > 1e-9 ? y1 - y0 : 1e-9 + 0.01 * y0;
    ls->np = 0;
    for (int i = 0; i < n; i++) {
        double x = (F[2 * s[i]] - x0) / ls->mlt_range, y = (F[2 * s[i] + 1] - y0) / ls->tc_range;
        if (ls->np && ls->px[ls->np - 1] == x && ls->py[ls->np - 1] == y) continue;
        ls->px[ls->np] = x;
        ls->py[ls->np++] = y;
    }
    ls->generation++;
}

/* Hypervolume gain of a point over the current front, 0 if the front (weakly) dominates it; insert = 1 also adds it */
static double hypervolume_gain(LocalSearch *ls, double mlt, double tc, int insert)
{
    double *px = ls->px, *py = ls->py, x = (mlt - ls->mlt0) / ls->mlt_range, y = (tc - ls->tc0) / ls->tc_range;
    int n = ls->np, i = 0;
    while (i < n && px[i] <= x) i++;
    if (i > 0 && py[i - 1] <= y) return 0.0;
    if (x >= HV_REF || y >= HV_REF) return 1e-12;
    double bound = i > 0 && py[i - 1] < HV_REF ? py[i - 1] : HV_REF, cur = x, area = 0.0;
    int k = i;                                   /* points i ... k - 1 are dominated by the new one */
    while (k < n && py[k] >= y) {
        double xk = px[k] < HV_REF ? px[k] : HV_REF;
        if (xk > cur) area += (xk - cur) * (bound - y);
        cur = xk > cur ? xk : cur;
        if (py[k] < bound) bound = py[k];
        k++;
    }
    double end = k < n && px[k] < HV_REF ? px[k] : HV_REF;
    if (end > cur) area += (end - cur) * (bound - y);
    if (insert) {
        int s = i;
        while (s > 0 && px[s - 1] == x) s--;
        memmove(px + s + 1, px + k, sizeof(double) * (n - k));
        memmove(py + s + 1, py + k, sizeof(double) * (n - k));
        px[s] = x;
        py[s] = y;
        ls->np = n - (k - s) + 1;
    }
    return area > 1e-12 ? area : 1e-12;
}

/* ------------------------------------------------------------------ candidate moves */
/* Share of pi from the first order on whose place, number of sub-lots or (DJS) machines changed; 0: no change */
static double changed_share(const LocalSearch *ls, const Chrom *x, const Chrom *y)
{
    const Instance *ins = ls->ins;
    int width = ins->L_max * ins->S;
    for (int i = 0; i < ins->J; i++) {
        int j = x->pi[i], n = sublot_count(ins, x, j), change = y->pi[i] != j || sublot_count(ins, y, j) != n;
        if (!change && ls->v.production == DJS)
            change = memcmp(y->mu + j * width, x->mu + j * width, sizeof(int) * n * ins->S) != 0;
        if (change) return (double)(ins->J - i) / ins->J;
    }
    return 0.0;
}

static double weight_of(const LocalSearch *ls, double mlt) { return clip01(1.0 - (mlt - ls->mlt0) / ls->mlt_range); }

/* A candidate y of a random solution of the first front, with its estimated objectives */
static void draw_candidate(LocalSearch *ls, Rng *g, Workspace *w, const Chrom *pop, const double *F, Chrom *y, Move *m)
{
    const Instance *ins = ls->ins;
    int i = ls->front[rng_below(g, ls->n_front)];
    const Chrom *x = &pop[i];
    Chrom *between = &ls->cand[ls->set.candidates];
    double *ex = &ls->estimate[2 * i], ey[2], weight = weight_of(ls, F[2 * i]);
    if (ls->estimated_in[i] != ls->generation) {
        ls->estimated_in[i] = ls->generation;
        estimate(ins, x, ls->v, w, &ex[0], &ex[1]);
    }
    m->parent = i;
    for (int draw = 0; draw < MAX_DRAWS; draw++) {
        m->o1 = rng_below(g, N_OPERATORS);
        m->o2 = rng_below(g, N_OPERATORS);
        apply_operator(ins, ls->v, g, m->o1, x, between);
        apply_operator(ins, ls->v, g, m->o2, between, y);
        estimate(ins, y, ls->v, w, &ey[0], &ey[1]);
        m->changed = changed_share(ls, x, y);
        /* certainly the same plan as x: draw again */
        int same_lambda = y->lam == x->lam || ls->v.production == DJS || (y->lam > x->lam_low && y->lam < x->lam_high);
        if (!(ey[0] == ex[0] && ey[1] == ex[1] && m->changed == 0.0 && same_lambda)) break;
    }
    m->d_tc = (ey[1] - ex[1]) / ls->tc_range;
    m->d_mlt = (ey[0] - ex[0]) / ls->mlt_range;
    m->progress = -(weight * m->d_mlt + (1.0 - weight) * m->d_tc);
    m->hv_gain = ls->set.learn ? hypervolume_gain(ls, F[2 * i] + ey[0] - ex[0], F[2 * i + 1] + ey[1] - ex[1], 0) : 0.0;
}

/* Inputs phi(x, y) and Q value of a move; 'scale' is the mean progress of the successful moves */
static void describe(const LocalSearch *ls, const Chrom *x, const Chrom *y, double mlt, double crowding, double scale, Move *m)
{
    const Instance *ins = ls->ins;
    double *f = m->phi, weight = weight_of(ls, mlt);
    double progress = m->progress > 0.0 ? m->progress / scale : 0.0, loss = m->progress < 0.0 ? -m->progress / scale : 0.0;
    if (progress > MAX_REWARD) progress = MAX_REWARD;
    if (loss > 2.0) loss = 2.0;
    double progress2 = progress < 2.0 ? progress : 2.0, sparse = crowding < 0.2 ? crowding / 0.05 : 4.0;
    double enters = m->hv_gain > 0.0, gain = ls->mean_gain > 0.0 ? m->hv_gain / ls->mean_gain : 0.0;
    double d_lambda = (y->lam - x->lam) / STEP;
    double unseen = fabs(m->d_tc) < 1e-9 && fabs(m->d_mlt) < 1e-9, failures = x->failures < 40 ? x->failures / 20.0 : 2.0;
    int d_sublots = 0;
    for (int j = 0; j < ins->J; j++)
        if (y->L[j] != x->L[j]) d_sublots += sublot_count(ins, y, j) - sublot_count(ins, x, j);

    for (int k = 0; k < N_OPERATORS; k++) {
        double o = (m->o1 == k) + (m->o2 == k);
        f[IN_OPERATOR + k] = o;
        f[IN_PROGRESS + k] = o * progress;
        f[IN_PROGRESS2 + k] = o * progress2;
        f[IN_ENTERS + k] = o * enters;
        f[IN_UNSEEN + k] = o * unseen;
    }
    f[IN_LOSS] = loss;
    f[IN_CHEAPER] = m->d_tc < -1e-7;
    f[IN_WEIGHT] = weight;
    f[IN_WEIGHT_PROGRESS] = weight * progress;
    f[IN_SPARSE] = sparse;
    f[IN_SPARSE_PROGRESS2] = sparse * progress2;
    f[IN_GAIN] = gain < 20.0 ? gain : 20.0;
    f[IN_WEIGHT_ENTERS] = weight * enters;
    f[IN_LAMBDA_MLT] = d_lambda * weight;
    f[IN_LAMBDA_TC] = d_lambda * (1.0 - weight);
    f[IN_SUBLOTS_MLT] = d_sublots * weight;
    f[IN_SUBLOTS_TC] = d_sublots * (1.0 - weight);
    f[IN_WEIGHT_UNSEEN] = unseen * weight;
    f[IN_CHANGED_UNSEEN] = unseen * m->changed;
    f[IN_CHANGED] = m->changed;
    f[IN_FAILURES] = failures;
    f[IN_FAILURES_PROGRESS2] = failures * progress2;
    f[IN_FLIPS] = 0.0;
    if (y->lam != x->lam && ls->v.production == ECBS) {
        int rises = y->lam > x->lam, last = (int)(fabs(y->lam - x->lam) * 50.0), flips = 0, sublots = 0;
        for (int k = 0; k <= last && k < N_BINS; k++) flips += x->flips[rises * N_BINS + k];
        for (int j = 0; j < ins->J; j++) sublots += x->n_ready[j];
        f[IN_FLIPS] = 3.0 * flips / (sublots * ins->S);
    }
    m->q = 0.0;
    for (int k = 0; k < N_INPUTS; k++) m->q += ls->w[k] * f[k];
}

/* ------------------------------------------------------------------ learning */
/* w = (A + RIDGE I)^-1 b by Cholesky decomposition; afterwards the data lose weight */
static void update_weights(LocalSearch *ls)
{
    double L[N_INPUTS][N_INPUTS], y[N_INPUTS];
    for (int i = 0; i < N_INPUTS; i++)
        for (int j = 0; j <= i; j++) {
            double v = ls->A[i][j] + (i == j ? RIDGE : 0.0);
            for (int k = 0; k < j; k++) v -= L[i][k] * L[j][k];
            L[i][j] = i == j ? sqrt(v > 1e-12 ? v : 1e-12) : v / L[j][j];
        }
    for (int i = 0; i < N_INPUTS; i++) {
        double v = ls->b[i];
        for (int k = 0; k < i; k++) v -= L[i][k] * y[k];
        y[i] = v / L[i][i];
    }
    for (int i = N_INPUTS - 1; i >= 0; i--) {
        double v = y[i];
        for (int k = i + 1; k < N_INPUTS; k++) v -= L[k][i] * ls->w[k];
        ls->w[i] = v / L[i][i];
    }
    for (int i = 0; i < N_INPUTS; i++) {
        ls->b[i] *= KEEP;
        for (int j = 0; j <= i; j++) ls->A[i][j] *= KEEP;
    }
}

/* The parent x was made by an earlier move: gamma times the value of the move now chosen for x is added to its target */
static void add_future_value(LocalSearch *ls, const Chrom *x, double q)
{
    double value = q < 0.0 ? 0.0 : q > MAX_REWARD ? MAX_REWARD : q;
    value *= ls->set.gamma;
    value *= pow(KEEP, ls->generation - x->made_in);
    for (int k = 0; k < N_INPUTS; k++) ls->b[k] += value * x->phi[k];
}

/* Reward: progress from fx to fy in units of the mean progress of the successful moves, 0 without a new non-dominated point */
static double reward(LocalSearch *ls, const double *fx, const double *fy, int success, double scale)
{
    double weight = weight_of(ls, fx[0]), mean = ls->mean_progress;
    double progress = weight * (fx[0] - fy[0]) / ls->mlt_range + (1.0 - weight) * (fx[1] - fy[1]) / ls->tc_range;
    if (!success || progress <= 0.0) return 0.0;
    double capped = progress < MAX_REWARD * mean ? progress : MAX_REWARD * mean;
    ls->mean_progress = mean > 0.0 ? mean + RATE * (capped - mean) : progress;
    return progress / scale < MAX_REWARD ? progress / scale : MAX_REWARD;
}

static void add_observation(LocalSearch *ls, const double *phi, double target)
{
    for (int k = 0; k < N_INPUTS; k++) {
        if (phi[k] == 0.0) continue;
        ls->b[k] += phi[k] * target;
        for (int l = 0; l <= k; l++) ls->A[k][l] += phi[k] * phi[l];
    }
}

/* ------------------------------------------------------------------ one generation */
void local_search(LocalSearch *ls, Rng *g, Workspace *w, Chrom *pop, const double *F, const int *rank, const double *crowding,
                  Chrom *out, double *f_out)
{
    int K = ls->set.candidates, learn = ls->set.learn;
    Move moves[MAX_CANDIDATES];
    start_generation(ls, F, rank);
    for (int e = 0; e < ls->n_new; e++) {
        double scale = ls->mean_progress > 0.0 ? ls->mean_progress : FIRST_SCALE;
        for (int c = 0; c < K; c++) {
            Move *m = &moves[c];
            draw_candidate(ls, g, w, pop, F, &ls->cand[c], m);
            if (learn) describe(ls, &pop[m->parent], &ls->cand[c], F[2 * m->parent], crowding[m->parent], scale, m);
        }

        /* choice of the candidate */
        int chosen = 0, by_value = learn && !(rng_random(g) < ls->set.epsilon);
        if (by_value) {
            double best = moves[0].q;
            int ties = 0;
            for (int c = 1; c < K; c++)
                if (moves[c].q > best) best = moves[c].q;
            for (int c = 0; c < K; c++)
                if (moves[c].q == best && rng_below(g, ++ties) == 0) chosen = c;
        } else {
            chosen = rng_below(g, K);
        }
        const Move *m = &moves[chosen];
        const double *fx = F + 2 * m->parent;
        double *fy = f_out + 2 * e;
        Chrom *x = &pop[m->parent], *y = &out[e];

        /* evaluation */
        chrom_copy(ls->ins, y, &ls->cand[chosen]);
        evaluate(ls->ins, y, ls->v, w, &fy[0], &fy[1], NULL);
        double gain = hypervolume_gain(ls, fy[0], fy[1], 1);
        int success = gain > 0.0;                /* new non-dominated point */
        if (!success) x->failures++;
        y->failures = 0;
        y->made_in = 0;
        ls->used[m->o1]++;
        ls->used[m->o2]++;
        ls->improved[m->o1] += success;
        ls->improved[m->o2] += success;
        if (!learn) continue;

        /* learning */
        memcpy(y->phi, m->phi, sizeof y->phi);
        y->made_in = ls->generation;
        if (by_value && x->made_in) add_future_value(ls, x, m->q);
        if (success) ls->mean_gain = ls->mean_gain > 0.0 ? ls->mean_gain + RATE * (gain - ls->mean_gain) : gain;
        add_observation(ls, m->phi, reward(ls, fx, fy, success, scale));
    }
    if (learn) update_weights(ls);
}
