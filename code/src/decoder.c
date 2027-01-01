/* Decoding of a chromosome into a production schedule and a delivery plan; objectives MLT and TC.
 *
 * Production: sub-lots enter stage 1 in the order pi (sub-lots of an order one after the other) and later stages in
 * order of arrival (first come, first served). DJS takes the machine from mu; ECBS takes the machine with the smallest
 * (1 - lam) * scaled completion time + lam * scaled cost. Setups are anticipatory and not needed between sub-lots of
 * the same order. A sub-lot reaches the shipping area when it is completed at the last stage.
 *
 * Delivery: the shipping units are the orders (ready when all their sub-lots are completed; order-based shipping) or
 * the sub-lots (ready at their own completion; sub-lot-based shipping). CCVA cuts the delivery sequence piD into trips
 * by vehicle capacity; every trip leaves with the first free vehicle once its own units are ready. FFFDVA queues the
 * units in order of their ready time; a free vehicle loads the queued units that fit and waits for the next unit while
 * the load is below theta * Q and the unit fits. Loading and unloading times are proportional to the units carried.
 * Routing inside a trip: SDR minimises the depot-to-depot tour time, EDR the latest delivery (ties: shorter tour); both
 * start from the nearest-neighbour route and try all orders for at most three customers, 2-opt otherwise.
 *
 * TC = processing + setup + inter-stage transfer + fixed trip + distance + waiting cost, where every sub-lot waits from
 * its completion until the loading of its trip starts. MLT is the latest delivery (arrival plus unloading). */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "ffs_ipds.h"

struct Workspace {
    int J;
    /* production */
    int nl;
    int *lot_j, *lot_a, *lot_n, *order, *first_lot, *count_lot, *last_m, *sort_tmp;
    double *ready, *free_m, *opt_end, *opt_cost, *opt_su;
    /* shipping units */
    int nu;
    int *u_order, *u_size, *u_a, *u_lot_start, *u_lot_count;
    double *u_ready;
    /* trips */
    int ntrips;
    int *seq, *queue, *sel, *flag, *pos;
    int *trip_unit_start, *trip_unit_count, *trip_units;     /* units of each trip (flat) */
    int *trip_route_start, *trip_route_len, *trip_route;     /* visiting order (flat) */
    int *trip_carried;                                       /* units carried to route[i] */
    int *plan;                                               /* trips in execution order */
    double *trip_ready, *trip_start, *trip_back, *trip_dist, *trip_arrive, *trip_frac;
    double *free_v;
    /* routing and trip helpers */
    int *carried, *stamp, stamp_id, *customers, *rest, *cand, *best;
    double *load_vals, *done;
};

Workspace *workspace_new(const Instance *ins)
{
    Workspace *w = xcalloc(1, sizeof *w);
    int J = ins->J, M = ins->M, L = J * ins->L_max;
    w->J = J;
    w->lot_j = xcalloc(L, sizeof(int));
    w->lot_a = xcalloc(L, sizeof(int));
    w->lot_n = xcalloc(L, sizeof(int));
    w->order = xcalloc(L, sizeof(int));
    w->first_lot = xcalloc(J, sizeof(int));
    w->count_lot = xcalloc(J, sizeof(int));
    w->last_m = xcalloc(M, sizeof(int));
    w->sort_tmp = xcalloc(L, sizeof(int));
    w->ready = xcalloc(L, sizeof(double));
    w->free_m = xcalloc(M, sizeof(double));
    w->opt_end = xcalloc(M, sizeof(double));
    w->opt_cost = xcalloc(M, sizeof(double));
    w->opt_su = xcalloc(M, sizeof(double));
    w->u_order = xcalloc(L, sizeof(int));
    w->u_size = xcalloc(L, sizeof(int));
    w->u_a = xcalloc(L, sizeof(int));
    w->u_lot_start = xcalloc(L, sizeof(int));
    w->u_lot_count = xcalloc(L, sizeof(int));
    w->u_ready = xcalloc(L, sizeof(double));
    w->seq = xcalloc(L, sizeof(int));
    w->queue = xcalloc(L, sizeof(int));
    w->sel = xcalloc(L, sizeof(int));
    w->flag = xcalloc(L, sizeof(int));
    w->pos = xcalloc(J, sizeof(int));
    w->trip_unit_start = xcalloc(L, sizeof(int));
    w->trip_unit_count = xcalloc(L, sizeof(int));
    w->trip_units = xcalloc(L, sizeof(int));
    w->trip_route_start = xcalloc(L, sizeof(int));
    w->trip_route_len = xcalloc(L, sizeof(int));
    w->trip_route = xcalloc(L, sizeof(int));
    w->trip_carried = xcalloc(L, sizeof(int));
    w->plan = xcalloc(L, sizeof(int));
    w->trip_ready = xcalloc(L, sizeof(double));
    w->trip_start = xcalloc(L, sizeof(double));
    w->trip_back = xcalloc(L, sizeof(double));
    w->trip_dist = xcalloc(L, sizeof(double));
    w->trip_arrive = xcalloc(L, sizeof(double));
    w->trip_frac = xcalloc(L, sizeof(double));
    w->free_v = xcalloc(ins->V, sizeof(double));
    w->carried = xcalloc(J, sizeof(int));
    w->stamp = xcalloc(J, sizeof(int));
    w->customers = xcalloc(J, sizeof(int));
    w->rest = xcalloc(J, sizeof(int));
    w->cand = xcalloc(J, sizeof(int));
    w->best = xcalloc(J, sizeof(int));
    w->load_vals = xcalloc(J, sizeof(double));
    w->done = xcalloc(J, sizeof(double));
    return w;
}

void workspace_free(Workspace *w)
{
    void *ptrs[] = {w->lot_j, w->lot_a, w->lot_n, w->order, w->first_lot, w->count_lot, w->last_m,
                    w->sort_tmp, w->ready, w->free_m, w->opt_end, w->opt_cost, w->opt_su, w->u_order,
                    w->u_size, w->u_a, w->u_lot_start, w->u_lot_count, w->u_ready, w->seq, w->queue, w->sel, w->flag,
                    w->pos, w->trip_unit_start, w->trip_unit_count, w->trip_units, w->trip_route_start,
                    w->trip_route_len, w->trip_route, w->trip_carried, w->plan, w->trip_ready, w->trip_start,
                    w->trip_back, w->trip_dist, w->trip_arrive, w->trip_frac, w->free_v, w->carried,
                    w->stamp, w->customers, w->rest, w->cand, w->best, w->load_vals, w->done};
    for (size_t i = 0; i < sizeof ptrs / sizeof ptrs[0]; i++) free(ptrs[i]);
    free(w);
}

/* ------------------------------------------------------------------ helpers */
/* Neumaier summation */
static double compensated_sum(const double *x, int n)
{
    double s = 0.0, c = 0.0;
    for (int i = 0; i < n; i++) {
        double t = s + x[i];
        if (fabs(s) >= fabs(x[i]))
            c += (s - t) + x[i];
        else
            c += (x[i] - t) + s;
        s = t;
    }
    if (c != 0.0 && isfinite(c)) s += c;
    return s;
}

static double setup_time(const Instance *ins, int last, int j, int s, int m)
{
    int J = ins->J, S = ins->S, M = ins->M;
    if (last < 0) return ins->setup[(((size_t)J * J + j) * S + s) * M + m];
    if (last == j) return 0.0;
    return ins->setup[(((size_t)last * J + j) * S + s) * M + m];
}

static double dmax(double a, double b) { return b > a ? b : a; }

/* order j is split into min(L_j, q_j / l_min_j) sub-lots whose sizes differ by at most one unit */
int sublot_count(const Instance *ins, const Chrom *ch, int j)
{
    int most = ins->q[j] / ins->l_min[j], L = ch->L[j] < most ? ch->L[j] : most;
    return L < 1 ? 1 : L;
}

/* ------------------------------------------------------------------ production */
static int less_ready(int a, int b, const void *ctx)
{
    const double *r = ctx;
    return r[a] < r[b] || (r[a] == r[b] && a < b);
}

static void production(const Instance *ins, Chrom *ch, int rule, Workspace *w, double *cost_proc,
                       double *cost_setup)
{
    int S = ins->S, M = ins->M, Lm = ins->L_max, nl = 0;
    ch->lam_low = -1.0;
    ch->lam_high = 2.0;
    memset(ch->flips, 0, sizeof ch->flips);
    for (int idx = 0; idx < ins->J; idx++) {
        int j = ch->pi[idx], q = ins->q[j], L = sublot_count(ins, ch, j), b = q / L, r = q % L;
        w->first_lot[j] = nl;
        w->count_lot[j] = L;
        for (int a = 0; a < L; a++) {
            w->lot_j[nl] = j;
            w->lot_a[nl] = a;
            w->lot_n[nl] = a < r ? b + 1 : b;
            nl++;
        }
    }
    w->nl = nl;
    for (int x = 0; x < nl; x++) {
        w->ready[x] = 0.0;
        w->order[x] = x;
    }
    double cp = 0.0, cs = 0.0;
    for (int s = 0; s < S; s++) {
        if (s > 0) {
            for (int x = 0; x < nl; x++) w->order[x] = x;
            merge_sort(w->order, nl, w->sort_tmp, less_ready, w->ready);
        }
        for (int m = 0; m < M; m++) {
            w->free_m[m] = 0.0;
            w->last_m[m] = -1;
        }
        const double *p_s = ins->p + s * M, *g_s = ins->gamma + s * M;
        for (int i = 0; i < nl; i++) {
            int x = w->order[i], j = w->lot_j[x], a = w->lot_a[x], n = w->lot_n[x], m;
            double end, su;
            if (rule == DJS) {
                m = ch->mu[(j * Lm + a) * S + s];
                su = setup_time(ins, w->last_m[m], j, s, m);
                end = dmax(w->ready[x], w->free_m[m] + su) + p_s[m] * (double)n;
            } else {
                for (int k = 0; k < M; k++) {
                    double su_k = setup_time(ins, w->last_m[k], j, s, k);
                    double st = dmax(w->ready[x], w->free_m[k] + su_k);
                    w->opt_end[k] = st + p_s[k] * (double)n;
                    w->opt_cost[k] = g_s[k] * (double)n + ins->c_setup * su_k;
                    w->opt_su[k] = su_k;
                }
                double c1 = w->opt_end[0], c2 = w->opt_end[0], k1 = w->opt_cost[0], k2 = w->opt_cost[0];
                for (int k = 1; k < M; k++) {
                    if (w->opt_end[k] < c1) c1 = w->opt_end[k];
                    if (w->opt_end[k] > c2) c2 = w->opt_end[k];
                    if (w->opt_cost[k] < k1) k1 = w->opt_cost[k];
                    if (w->opt_cost[k] > k2) k2 = w->opt_cost[k];
                }
                double lam = ch->lam, best_val = 0.0;
                m = 0;
                for (int k = 0; k < M; k++) {
                    double val = (1 - lam) * (w->opt_end[k] - c1) / (c2 - c1 + 1e-9) +
                                 lam * (w->opt_cost[k] - k1) / (k2 - k1 + 1e-9);
                    if (k == 0 || val < best_val) {
                        m = k;
                        best_val = val;
                    }
                }
                /* lo, hi: the values of lambda between which this choice stays the same */
                double em = (w->opt_end[m] - c1) / (c2 - c1 + 1e-9), km = (w->opt_cost[m] - k1) / (k2 - k1 + 1e-9);
                double lo = -1.0, hi = 2.0;
                for (int k = 0; k < M; k++) {
                    double de = (w->opt_end[k] - c1) / (c2 - c1 + 1e-9) - em;
                    double dk = (w->opt_cost[k] - k1) / (k2 - k1 + 1e-9) - km;
                    if (k == m || de == dk) continue;
                    double at = de / (de - dk);                /* machine k is as good as m */
                    if (de > dk) {
                        if (at < hi) hi = at > lam ? at : lam;
                    } else if (at > lo) {
                        lo = at < lam ? at : lam;
                    }
                }
                if (lo > ch->lam_low) ch->lam_low = lo;
                if (hi < ch->lam_high) ch->lam_high = hi;
                if (lam - lo < 0.02 * N_BINS) ch->flips[(int)((lam - lo) * 50.0)]++;
                if (hi - lam < 0.02 * N_BINS) ch->flips[N_BINS + (int)((hi - lam) * 50.0)]++;
                end = w->opt_end[m];
                su = w->opt_su[m];
            }
            w->free_m[m] = end;
            w->last_m[m] = j;
            cp += g_s[m] * (double)n;
            cs += ins->c_setup * su;
            w->ready[x] = end;
        }
    }
    *cost_proc = cp;
    *cost_setup = cs;
}

/* ------------------------------------------------------------------ routing */
static double tour_time(const Instance *ins, const int *r, int n)
{
    int cur = 0;
    double tot = 0.0;
    for (int i = 0; i < n; i++) {
        tot += T(ins, cur, r[i] + 1);
        cur = r[i] + 1;
    }
    return tot + T(ins, cur, 0);
}

static void edr_key(const Instance *ins, const int *r, int n, double *open, double *closed)
{
    int cur = 0;
    double tot = 0.0;
    for (int i = 0; i < n; i++) {
        tot += T(ins, cur, r[i] + 1);
        cur = r[i] + 1;
    }
    *open = tot;
    *closed = tot + T(ins, cur, 0);
}

static int better(const Instance *ins, const int *nw, const int *cur, int n, int routing)
{
    if (routing == SDR) return tour_time(ins, nw, n) < tour_time(ins, cur, n) - EPS;
    double no, nc, co, cc;
    edr_key(ins, nw, n, &no, &nc);
    edr_key(ins, cur, n, &co, &cc);
    return no < co - EPS || (fabs(no - co) <= EPS && nc < cc - EPS);
}

static void nearest_neighbour(const Instance *ins, const int *customers, int n, int *route, int *rest)
{
    int nr = n, cur = 0;
    memcpy(rest, customers, sizeof(int) * n);
    for (int k = 0; k < n; k++) {
        int bi = 0;
        double bv = T(ins, cur, rest[0] + 1);
        for (int i = 1; i < nr; i++)
            if (T(ins, cur, rest[i] + 1) < bv) {
                bi = i;
                bv = T(ins, cur, rest[i] + 1);
            }
        int best = rest[bi];
        route[k] = best;
        memmove(rest + bi, rest + bi + 1, sizeof(int) * (nr - bi - 1));
        nr--;
        cur = best + 1;
    }
}

static const int PERM2[2][2] = {{0, 1}, {1, 0}};
static const int PERM3[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};

static void improve_route(const Instance *ins, int *r, int n, int routing, int *cand, int *best)
{
    if (n <= 3) {
        if (n == 1) return;
        int np = n == 2 ? 2 : 6, have = 0;
        double bk1 = 0.0, bk2 = 0.0;
        for (int k = 0; k < np; k++) {
            for (int i = 0; i < n; i++) cand[i] = r[n == 2 ? PERM2[k][i] : PERM3[k][i]];
            double k1, k2 = 0.0;
            int less;
            if (routing == SDR) {
                k1 = tour_time(ins, cand, n);
                less = !have || k1 < bk1;
            } else {
                edr_key(ins, cand, n, &k1, &k2);
                less = !have || k1 < bk1 || (k1 == bk1 && k2 < bk2);
            }
            if (less) {
                memcpy(best, cand, sizeof(int) * n);
                bk1 = k1;
                bk2 = k2;
                have = 1;
            }
        }
        memcpy(r, best, sizeof(int) * n);
        return;
    }
    int improved = 1;
    while (improved) {
        improved = 0;
        for (int i = 0; i < n - 1; i++)
            for (int k = i + 1; k < n; k++) {
                for (int a = 0; a < i; a++) cand[a] = r[a];
                for (int a = i; a <= k; a++) cand[a] = r[k - (a - i)];
                for (int a = k + 1; a < n; a++) cand[a] = r[a];
                if (better(ins, cand, r, n, routing)) {
                    memcpy(r, cand, sizeof(int) * n);
                    improved = 1;
                }
            }
    }
}

/* ------------------------------------------------------------------ trips */
/* Customers of the units u[0..n-1] in order of first appearance; carried units per customer in w->carried. */
static int trip_customers(Workspace *w, const int *units, int n)
{
    int nc = 0;
    if (w->stamp_id == 2000000000) {
        memset(w->stamp, 0, sizeof(int) * w->J);
        w->stamp_id = 0;
    }
    w->stamp_id++;
    for (int i = 0; i < n; i++) {
        int u = units[i], j = w->u_order[u];
        if (w->stamp[j] != w->stamp_id) {
            w->stamp[j] = w->stamp_id;
            w->customers[nc++] = j;
            w->carried[j] = 0;
        }
        w->carried[j] += w->u_size[u];
    }
    return nc;
}

/* New trip t from units[0..n-1]: route (routing strategy) and carried units along the route. */
static void make_trip(const Instance *ins, Workspace *w, int t, const int *units, int n, int routing, int *unit_fill,
                      int *route_fill)
{
    w->trip_unit_start[t] = *unit_fill;
    w->trip_unit_count[t] = n;
    memcpy(w->trip_units + *unit_fill, units, sizeof(int) * n);
    *unit_fill += n;
    int nc = trip_customers(w, units, n);
    int *route = w->trip_route + *route_fill;
    nearest_neighbour(ins, w->customers, nc, route, w->rest);
    improve_route(ins, route, nc, routing, w->cand, w->best);
    w->trip_route_start[t] = *route_fill;
    w->trip_route_len[t] = nc;
    for (int i = 0; i < nc; i++) w->trip_carried[*route_fill + i] = w->carried[route[i]];
    *route_fill += nc;
}

/* Load from 'start', leave, unload at each customer, return. */
static void run_trip(const Instance *ins, Workspace *w, int t, double start)
{
    int rs = w->trip_route_start[t], n = w->trip_route_len[t];
    const int *route = w->trip_route + rs;
    double *frac = w->trip_frac + rs, *arrive = w->trip_arrive + rs;
    for (int i = 0; i < n; i++) {
        int c = route[i];
        frac[i] = (double)w->trip_carried[rs + i] / (double)ins->q[c];
        w->load_vals[i] = ins->load_time[c] * frac[i];
    }
    double tm = start + compensated_sum(w->load_vals, n);
    double dist = 0.0;
    int cur = 0;
    w->trip_start[t] = start;
    for (int i = 0; i < n; i++) {
        int c = route[i];
        tm += T(ins, cur, c + 1);
        dist += CD(ins, cur, c + 1);
        arrive[i] = tm;
        tm += ins->unload_time[c] * frac[i];
        cur = c + 1;
    }
    w->trip_back[t] = tm + T(ins, cur, 0);
    w->trip_dist[t] = dist + CD(ins, cur, 0);
}

static int first_free(const double *f, int V)
{
    int v = 0;
    for (int k = 1; k < V; k++)
        if (f[k] < f[v]) v = k;
    return v;
}

static void shipping_units(const Instance *ins, Workspace *w, int mode)
{
    if (mode == MODE_ORDER) {
        w->nu = ins->J;
        for (int j = 0; j < ins->J; j++) {
            w->u_order[j] = j;
            w->u_size[j] = ins->q[j];
            w->u_a[j] = 0;
            w->u_lot_start[j] = w->first_lot[j];
            w->u_lot_count[j] = w->count_lot[j];
            double r = 0.0;
            for (int x = w->first_lot[j]; x < w->first_lot[j] + w->count_lot[j]; x++) r = dmax(r, w->ready[x]);
            w->u_ready[j] = r;
        }
    } else {
        w->nu = w->nl;
        for (int x = 0; x < w->nl; x++) {
            w->u_order[x] = w->lot_j[x];
            w->u_size[x] = w->lot_n[x];
            w->u_a[x] = w->lot_a[x];
            w->u_lot_start[x] = x;
            w->u_lot_count[x] = 1;
            w->u_ready[x] = w->ready[x];
        }
    }
}

static int less_unit_ready_a(int a, int b, const void *ctx)
{
    const Workspace *w = ctx;
    if (w->u_ready[a] != w->u_ready[b]) return w->u_ready[a] < w->u_ready[b];
    return w->u_a[a] < w->u_a[b];
}

static int less_trip(int a, int b, const void *ctx)
{
    const Workspace *w = ctx;
    return w->trip_ready[a] < w->trip_ready[b] || (w->trip_ready[a] == w->trip_ready[b] && a < b);
}

/* CCVA: trips cut from piD by the vehicle capacity, in order of their ready time to the first free vehicle */
static void ccva(const Instance *ins, const Chrom *ch, Workspace *w, int mode, int routing)
{
    int nseq = 0;
    if (mode == MODE_ORDER) {
        for (int i = 0; i < ins->J; i++) w->seq[nseq++] = ch->piD[i];
    } else {
        for (int i = 0; i < ins->J; i++) {
            int j = ch->piD[i], s0 = nseq;
            for (int x = w->first_lot[j]; x < w->first_lot[j] + w->count_lot[j]; x++) w->seq[nseq++] = x;
            merge_sort(w->seq + s0, nseq - s0, w->sort_tmp, less_unit_ready_a, w);
        }
    }
    int unit_fill = 0, route_fill = 0, nt = 0, gs = 0, load = 0;
    for (int i = 0; i <= nseq; i++) {
        if (i == nseq || load + w->u_size[w->seq[i]] > ins->Q) {
            int ge = i;
            double r = w->u_ready[w->seq[gs]];
            for (int k = gs + 1; k < ge; k++) r = dmax(r, w->u_ready[w->seq[k]]);
            w->trip_ready[nt] = r;
            make_trip(ins, w, nt, w->seq + gs, ge - gs, routing, &unit_fill, &route_fill);
            nt++;
            gs = i;
            load = 0;
            if (i == nseq) break;
        }
        load += w->u_size[w->seq[i]];
    }
    w->ntrips = nt;
    for (int t = 0; t < nt; t++) w->plan[t] = t;
    merge_sort(w->plan, nt, w->sort_tmp, less_trip, w);
    for (int v = 0; v < ins->V; v++) w->free_v[v] = 0.0;
    for (int k = 0; k < nt; k++) {
        int t = w->plan[k], v = first_free(w->free_v, ins->V);
        double start = dmax(w->trip_ready[t], w->free_v[v]);
        run_trip(ins, w, t, start);
        w->free_v[v] = w->trip_back[t];
    }
}

static int less_fff(int a, int b, const void *ctx)
{
    const Workspace *w = ctx;
    if (w->u_ready[a] != w->u_ready[b]) return w->u_ready[a] < w->u_ready[b];
    int pa = w->pos[w->u_order[a]], pb = w->pos[w->u_order[b]];
    if (pa != pb) return pa < pb;
    return w->u_a[a] < w->u_a[b];
}

/* first units of the queue that fit into a vehicle; returns their load */
static int select_units(const Workspace *w, int Q, int qn, int *sel, int *nsel)
{
    int load = 0, ns = 0;
    for (int i = 0; i < qn; i++) {
        int u = w->queue[i];
        if (load + w->u_size[u] <= Q) {
            sel[ns++] = u;
            load += w->u_size[u];
        }
    }
    *nsel = ns;
    return load;
}

/* FFFDVA: the first free vehicle takes the ready units and waits for more while its load is below theta * Q */
static void fffdva(const Instance *ins, const Chrom *ch, Workspace *w, int routing)
{
    int Q = ins->Q, n = w->nu, k = 0, qn = 0, nt = 0, unit_fill = 0, route_fill = 0, nsel;
    for (int i = 0; i < ins->J; i++) w->pos[ch->piD[i]] = i;
    for (int u = 0; u < n; u++) w->seq[u] = u;
    merge_sort(w->seq, n, w->sort_tmp, less_fff, w);
    for (int v = 0; v < ins->V; v++) w->free_v[v] = 0.0;
    while (k < n || qn > 0) {
        int v = first_free(w->free_v, ins->V);
        double now;
        if (qn > 0) {
            double mx = w->u_ready[w->queue[0]];
            for (int i = 1; i < qn; i++)
                if (w->u_ready[w->queue[i]] > mx) mx = w->u_ready[w->queue[i]];
            now = dmax(w->free_v[v], mx);
        } else {
            now = dmax(w->free_v[v], w->u_ready[w->seq[k]]);
        }
        while (k < n && w->u_ready[w->seq[k]] <= now + EPS) w->queue[qn++] = w->seq[k++];
        int load = select_units(w, Q, qn, w->sel, &nsel);
        while (k < n && (double)load < ch->theta * (double)Q && load + w->u_size[w->seq[k]] <= Q) {
            now = w->u_ready[w->seq[k]];
            while (k < n && w->u_ready[w->seq[k]] <= now + EPS) w->queue[qn++] = w->seq[k++];
            load = select_units(w, Q, qn, w->sel, &nsel);
        }
        for (int i = 0; i < nsel; i++) w->flag[w->sel[i]] = 1;
        int keep = 0;
        for (int i = 0; i < qn; i++) {
            int u = w->queue[i];
            if (w->flag[u])
                w->flag[u] = 0;
            else
                w->queue[keep++] = u;
        }
        qn = keep;
        make_trip(ins, w, nt, w->sel, nsel, routing, &unit_fill, &route_fill);
        run_trip(ins, w, nt, now);
        w->free_v[v] = w->trip_back[nt];
        w->plan[nt] = nt;
        nt++;
    }
    w->ntrips = nt;
}

/* ------------------------------------------------------------------ objectives */
static void delivery(const Instance *ins, const Chrom *ch, Variant v, Workspace *w)
{
    shipping_units(ins, w, v.mode);
    if (v.delivery == CCVA)
        ccva(ins, ch, w, v.mode, v.routing);
    else
        fffdva(ins, ch, w, v.routing);
}

void evaluate(const Instance *ins, Chrom *ch, Variant v, Workspace *w, double *mlt, double *tc, Details *det)
{
    double cost_proc, cost_setup, dist_total = 0.0, cost_wait = 0.0;
    int J = ins->J;
    production(ins, ch, v.production, w, &cost_proc, &cost_setup);
    delivery(ins, ch, v, w);
    ch->cost_processing = cost_proc;
    ch->cost_setup = cost_setup;
    for (int j = 0; j < J; j++) {
        w->done[j] = 0.0;
        ch->n_ready[j] = w->count_lot[j];
        for (int a = 0; a < w->count_lot[j]; a++) ch->ready[j * ins->L_max + a] = w->ready[w->first_lot[j] + a];
    }
    for (int k = 0; k < w->ntrips; k++) {
        int t = w->plan[k], rs = w->trip_route_start[t];
        dist_total += w->trip_dist[t];
        for (int i = 0; i < w->trip_route_len[t]; i++) {
            int c = w->trip_route[rs + i];
            double dlv = w->trip_arrive[rs + i] + ins->unload_time[c] * w->trip_frac[rs + i];
            if (dlv > w->done[c]) w->done[c] = dlv;
        }
        double start = w->trip_start[t];
        for (int i = 0; i < w->trip_unit_count[t]; i++) {
            int u = w->trip_units[w->trip_unit_start[t] + i];
            for (int x = w->u_lot_start[u]; x < w->u_lot_start[u] + w->u_lot_count[u]; x++)
                cost_wait += ins->c_h * (double)w->lot_n[x] * (start - w->ready[x]);
        }
    }
    double m = w->done[0];
    for (int j = 1; j < J; j++)
        if (w->done[j] > m) m = w->done[j];
    double cost_transfer = ins->c_tr * (double)(ins->S - 1) * (double)w->nl;
    *mlt = m;
    *tc = cost_proc + cost_setup + cost_transfer + ins->F * (double)w->ntrips + dist_total + cost_wait;
    if (det) {
        int sum_q = 0;
        for (int j = 0; j < J; j++) sum_q += ins->q[j];
        double pe = w->ready[0];
        for (int x = 1; x < w->nl; x++)
            if (w->ready[x] > pe) pe = w->ready[x];
        det->processing = cost_proc;
        det->setup = cost_setup;
        det->transfer = cost_transfer;
        det->fixed = ins->F * (double)w->ntrips;
        det->distance = dist_total;
        det->waiting = cost_wait;
        det->trips = w->ntrips;
        det->sublots = w->nl;
        det->mean_lead_time = compensated_sum(w->done, J) / (double)J;
        det->vehicle_fill = (double)sum_q / (double)(w->ntrips * ins->Q);
        det->production_end = pe;
    }
}

/* The completion times of the sub-lots are those stored in ch->ready. If the genes give another number of sub-lots, the
 * stored times are spread over them in ascending order. Trips, routes, waiting, transfer and (DJS) processing cost follow
 * from the genes; the setup cost and (ECBS) the processing cost are those of the last evaluation. */
void estimate(const Instance *ins, const Chrom *ch, Variant v, Workspace *w, double *mlt, double *tc)
{
    int S = ins->S, M = ins->M, Lm = ins->L_max, nl = 0;
    double cost_proc = 0.0;
    for (int idx = 0; idx < ins->J; idx++) {
        int j = ch->pi[idx], q = ins->q[j], L = sublot_count(ins, ch, j), b = q / L, r = q % L, n0 = ch->n_ready[j];
        const double *ready = ch->ready + j * Lm;
        double sorted[MAX_SUBLOTS];
        if (L != n0) {
            for (int a = 0; a < n0; a++) {
                int k = a;
                while (k > 0 && sorted[k - 1] > ready[a]) {
                    sorted[k] = sorted[k - 1];
                    k--;
                }
                sorted[k] = ready[a];
            }
            ready = sorted;
        }
        w->first_lot[j] = nl;
        w->count_lot[j] = L;
        for (int a = 0; a < L; a++) {
            int n = a < r ? b + 1 : b, k = L == n0 ? a : ((a + 1) * n0 + L - 1) / L - 1;
            w->lot_j[nl] = j;
            w->lot_a[nl] = a;
            w->lot_n[nl] = n;
            w->ready[nl] = ready[k < n0 ? k : n0 - 1];
            if (v.production == DJS)
                for (int s = 0; s < S; s++) cost_proc += ins->gamma[s * M + ch->mu[(j * Lm + a) * S + s]] * n;
            nl++;
        }
    }
    w->nl = nl;
    delivery(ins, ch, v, w);
    double dist = 0.0, wait = 0.0, m = 0.0;
    for (int k = 0; k < w->ntrips; k++) {
        int t = w->plan[k], rs = w->trip_route_start[t];
        dist += w->trip_dist[t];
        for (int i = 0; i < w->trip_route_len[t]; i++) {
            double dlv = w->trip_arrive[rs + i] + ins->unload_time[w->trip_route[rs + i]] * w->trip_frac[rs + i];
            if (dlv > m) m = dlv;
        }
        for (int i = 0; i < w->trip_unit_count[t]; i++) {
            int u = w->trip_units[w->trip_unit_start[t] + i];
            for (int x = w->u_lot_start[u]; x < w->u_lot_start[u] + w->u_lot_count[u]; x++)
                wait += ins->c_h * (double)w->lot_n[x] * (w->trip_start[t] - w->ready[x]);
        }
    }
    double cost_transfer = ins->c_tr * (double)(S - 1) * (double)nl;
    if (v.production == ECBS) cost_proc = ch->cost_processing;
    *mlt = m;
    *tc = cost_proc + ch->cost_setup + cost_transfer + ins->F * (double)w->ntrips + dist + wait;
}
