/* Instances: reads instances/instances.txt (format in the README.md of the repository), checks the values and derives the model parameters. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ffs_ipds.h"

#define N_PARAMS 14
static const char *PARAM_NAMES[N_PARAMS] = {"Q_CAP", "KAPPA", "SETUP", "C_TR", "LOAD_RATE", "UNLOAD_RATE", "L_MAX",
                                            "L_MIN", "SPEED", "C_D", "F_TRIP", "C_H", "DEPOT_X", "DEPOT_Y"};
enum { Q_CAP, KAPPA, SETUP, C_TR, LOAD_RATE, UNLOAD_RATE, L_MAX, L_MIN, SPEED, C_D, F_TRIP, C_H, DEPOT_X, DEPOT_Y };

static void *xmalloc(size_t n)
{
    void *p = malloc(n ? n : 1);
    if (!p) {
        fprintf(stderr, "out of memory\n");
        exit(1);
    }
    return p;
}

static void *xrealloc(void *old, size_t n)
{
    void *p = realloc(old, n);
    if (!p) {
        fprintf(stderr, "out of memory\n");
        exit(1);
    }
    return p;
}

static void build(Instance *ins, const double *par, const int *q, const double *x, const double *y, const double *rho,
                  const double *nu)
{
    int S = ins->S, M = ins->M, J = ins->J, n = J + 1;
    ins->Q = (int)par[Q_CAP];
    ins->L_max = (int)par[L_MAX];
    ins->q = xmalloc(sizeof(int) * J);
    ins->l_min = xmalloc(sizeof(int) * J);
    ins->load_time = xmalloc(sizeof(double) * J);
    ins->unload_time = xmalloc(sizeof(double) * J);
    for (int j = 0; j < J; j++) {
        ins->q[j] = q[j];
        ins->l_min[j] = (int)par[L_MIN] < q[j] ? (int)par[L_MIN] : q[j];
        ins->load_time[j] = par[LOAD_RATE] * (double)q[j];
        ins->unload_time[j] = par[UNLOAD_RATE] * (double)q[j];
    }
    ins->c_setup = par[KAPPA];
    ins->c_tr = par[C_TR];
    ins->F = par[F_TRIP];
    ins->c_h = par[C_H];
    double *xs = xmalloc(sizeof(double) * n), *ys = xmalloc(sizeof(double) * n);
    xs[0] = par[DEPOT_X];
    ys[0] = par[DEPOT_Y];
    for (int j = 0; j < J; j++) {
        xs[j + 1] = x[j];
        ys[j + 1] = y[j];
    }
    ins->t = xmalloc(sizeof(double) * n * n);
    ins->cd = xmalloc(sizeof(double) * n * n);
    double *dist = xmalloc(sizeof(double) * n * n);
    for (int i = 0; i < n; i++)
        for (int h = 0; h < n; h++) {
            double d = sqrt((xs[i] - xs[h]) * (xs[i] - xs[h]) + (ys[i] - ys[h]) * (ys[i] - ys[h]));
            dist[i * n + h] = d;
            ins->t[i * n + h] = d / par[SPEED];
            ins->cd[i * n + h] = d * par[C_D];
        }
    /* near[j]: the n_near orders whose customers are nearest to the customer of order j, by (distance, index) */
    ins->n_near = J - 1 < NEAR_CUSTOMERS ? J - 1 : NEAR_CUSTOMERS;
    ins->near = xmalloc(sizeof(int) * (J * ins->n_near + 1));
    for (int j = 0; j < J; j++) {
        int *best = ins->near + j * ins->n_near, cnt = 0;
        for (int h = 0; h < J; h++) {
            if (h == j) continue;
            double dh = dist[(j + 1) * n + h + 1];
            int pos = cnt;           /* h grows, so an equal distance never goes before an earlier order */
            while (pos > 0 && dh < dist[(j + 1) * n + best[pos - 1] + 1]) pos--;
            if (pos >= ins->n_near) continue;
            int last = cnt < ins->n_near ? cnt : ins->n_near - 1;
            for (int k = last; k > pos; k--) best[k] = best[k - 1];
            best[pos] = h;
            if (cnt < ins->n_near) cnt++;
        }
    }
    free(dist);
    free(xs);
    free(ys);
    ins->p = xmalloc(sizeof(double) * S * M);
    ins->gamma = xmalloc(sizeof(double) * S * M);
    for (int s = 0; s < S; s++)
        for (int m = 0; m < M; m++) {
            double nv = nu[s * M + m];
            ins->p[s * M + m] = 1.0 / (rho[s] * nv);
            ins->gamma[s * M + m] = (par[KAPPA] * ins->p[s * M + m]) * (nv * nv);
        }
    size_t ns = (size_t)(J + 1) * J * S * M;
    ins->setup = xmalloc(sizeof(double) * ns);
    for (size_t i = 0; i < ns; i++) ins->setup[i] = par[SETUP];
}

/* reads exactly 'count' numbers; 0 if there are fewer, more or something else */
static int read_values(char *rest, double *out, int count)
{
    int k = 0;
    char *end;
    if (!rest) return 0;
    for (char *tok = strtok(rest, " \t\r\n"); tok; tok = strtok(NULL, " \t\r\n")) {
        if (k == count) return 0;
        out[k++] = strtod(tok, &end);
        if (*end || !isfinite(out[k - 1])) return 0;
    }
    return k == count;
}

static int fail(const char *path, long line_no, const char *message)
{
    fprintf(stderr, "%s, line %ld: %s\n", path, line_no, message);
    return 0;
}

int load_instances(const char *path, InstanceData *data)
{
    FILE *f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "cannot open %s (start the program in its own folder or give --data FILE)\n", path);
        return 0;
    }
    enum { VQ, VX, VY, VRHO, VNU, N_VALUES };
    static const char *VALUE_NAMES[N_VALUES] = {"q", "x", "y", "rho", "nu"};
    static char line[1 << 16];
    double par[N_PARAMS] = {0}, *val[N_VALUES] = {NULL};
    int have[N_PARAMS] = {0}, got[N_VALUES] = {0}, need[N_VALUES] = {0}, open = 0;
    int cap_main = 256, cap_cal = 256;
    long no = 0;
    data->n_main = data->n_cal = 0;
    data->main_set = xmalloc(sizeof(Instance) * cap_main);
    data->cal_set = xmalloc(sizeof(Instance) * cap_cal);
    Instance cur;
    memset(&cur, 0, sizeof cur);
    while (fgets(line, sizeof line, f)) {
        no++;
        char *text = no == 1 && !strncmp(line, "\xEF\xBB\xBF", 3) ? line + 3 : line;      /* UTF-8 mark of some editors */
        char *key = strtok(text, " \t\r\n");
        if (!key || key[0] == '#') continue;
        char *rest = strtok(NULL, "");
        if (!strcmp(key, "param")) {
            char *name = rest ? strtok(rest, " \t\r\n") : NULL;
            int i = 0;
            while (name && i < N_PARAMS && strcmp(name, PARAM_NAMES[i])) i++;
            if (!name || i == N_PARAMS) return fail(path, no, "unknown parameter");
            if (!read_values(strtok(NULL, ""), &par[i], 1)) return fail(path, no, "one number expected");
            have[i] = 1;
        } else if (!strcmp(key, "instance")) {
            if (open) return fail(path, no, "the previous instance has no 'end' line");
            memset(&cur, 0, sizeof cur);
            if (!rest || sscanf(rest, "%15s %d %d %d %d %d %d %lld", cur.set, &cur.id, &cur.S, &cur.M, &cur.J, &cur.V,
                                &cur.replicate, &cur.seed) != 8)
                return fail(path, no, "'instance' needs: main|calibration id S M J V replicate seed");
            if (strcmp(cur.set, "main") && strcmp(cur.set, "calibration"))
                return fail(path, no, "the instance set must be main or calibration");
            if (cur.M < 2) return fail(path, no, "at least 2 machines per stage are needed (M)");
            if (cur.J < 2) return fail(path, no, "at least 2 orders are needed (J)");
            if (cur.S < 1 || cur.V < 1) return fail(path, no, "at least 1 stage (S) and 1 vehicle (V) are needed");
            if (cur.J > MAX_ORDERS || cur.M > MAX_MACHINES)
                return fail(path, no, "too many orders or machines (MAX_ORDERS, MAX_MACHINES in ffs_ipds.h)");
            need[VQ] = need[VX] = need[VY] = cur.J;
            need[VRHO] = cur.S;
            need[VNU] = cur.S * cur.M;
            for (int i = 0; i < N_VALUES; i++) {
                val[i] = xmalloc(sizeof(double) * need[i]);
                got[i] = 0;
            }
            open = 1;
        } else if (!strcmp(key, "end")) {
            if (!open) return fail(path, no, "'end' without 'instance'");
            for (int i = 0; i < N_PARAMS; i++)
                if (!have[i]) {
                    fprintf(stderr, "parameter %s missing in %s\n", PARAM_NAMES[i], path);
                    return 0;
                }
            if (par[Q_CAP] < 1 || par[L_MAX] < 1 || par[L_MIN] < 1 || par[SPEED] <= 0)
                return fail(path, no, "Q_CAP, L_MAX and L_MIN must be at least 1 and SPEED positive");
            if (par[L_MAX] > MAX_SUBLOTS) return fail(path, no, "L_MAX is too large (MAX_SUBLOTS in ffs_ipds.h)");
            for (int i = 0; i < N_VALUES; i++)
                if (!got[i]) {
                    fprintf(stderr, "%s, line %ld: the instance has no '%s' line\n", path, no, VALUE_NAMES[i]);
                    return 0;
                }
            int *q = xmalloc(sizeof(int) * cur.J);
            for (int j = 0; j < cur.J; j++) {
                if (val[VQ][j] < 1 || val[VQ][j] > floor(par[Q_CAP])) {
                    fprintf(stderr, "%s, line %ld: order %d has %g units; every order needs between 1 unit and the "
                                    "vehicle capacity Q_CAP = %g\n", path, no, j + 1, val[VQ][j], par[Q_CAP]);
                    return 0;
                }
                q[j] = (int)val[VQ][j];
            }
            for (int i = VRHO; i <= VNU; i++)
                for (int k = 0; k < need[i]; k++)
                    if (val[i][k] <= 0) return fail(path, no, "rho and nu must be positive");
            build(&cur, par, q, val[VX], val[VY], val[VRHO], val[VNU]);
            free(q);
            for (int i = 0; i < N_VALUES; i++) free(val[i]);
            open = 0;
            if (!strcmp(cur.set, "main")) {
                if (data->n_main == cap_main) data->main_set = xrealloc(data->main_set, sizeof(Instance) * (cap_main *= 2));
                data->main_set[data->n_main++] = cur;
            } else {
                if (data->n_cal == cap_cal) data->cal_set = xrealloc(data->cal_set, sizeof(Instance) * (cap_cal *= 2));
                data->cal_set[data->n_cal++] = cur;
            }
        } else {
            int i = 0;
            while (i < N_VALUES && strcmp(key, VALUE_NAMES[i])) i++;
            if (i == N_VALUES) return fail(path, no, "unknown line");
            if (!open) return fail(path, no, "values outside an instance");
            if (!read_values(rest, val[i], need[i])) {
                fprintf(stderr, "%s, line %ld: '%s' needs %d numbers\n", path, no, key, need[i]);
                return 0;
            }
            got[i] = 1;
        }
    }
    fclose(f);
    if (open) return fail(path, no, "the last instance has no 'end' line");
    for (int i = 0; i < data->n_main; i++)
        if (data->main_set[i].id != i) {
            fprintf(stderr, "the ids of the main instances must be 0, 1, 2, ... in this order\n");
            return 0;
        }
    for (int i = 0; i < data->n_cal; i++)
        if (data->cal_set[i].id != i) {
            fprintf(stderr, "the ids of the calibration instances must be 0, 1, 2, ... in this order\n");
            return 0;
        }
    return 1;
}
