/* FFS-IPDS: flexible flow shop integrated production and distribution scheduling with lot splitting.
 * Two objectives, maximum lead time (MLT) and total cost (TC), solved with NSGA-II and Q-NSGA-II.
 *
 *   rng.c            random numbers
 *   instance.c       reads and checks instances/instances.txt
 *   decoder.c        turns a chromosome into a production schedule and a delivery plan; MLT and TC
 *   local_search.c   the six local-search operators and the Q-learning choice of the move
 *   ga.c             start population, genetic operators, sorting, main loop
 *   experiment.c     main program: options, parallel runs, result files
 *   util.c           memory, sorting
 */
#ifndef FFS_IPDS_H
#define FFS_IPDS_H

#include <stddef.h>
#include <stdint.h>

/* ------------------------------------------------------------------ constants */
#define P_C 0.9                   /* crossover probability */
#define SIGMA 0.15                /* mutation of lambda and theta: standard deviation */
#define STEP 0.1                  /* local search: step of lambda and theta */
#define N_OPERATORS 6             /* local-search operators O1-O6 */
#define N_INPUTS 48               /* inputs of the Q function */
#define N_BINS 10                 /* ECBS: classes of the lambda change that turns a machine choice */
#define NEAR_CUSTOMERS 3          /* O6: number of nearest customers */
#define MAX_ORDERS 256
#define MAX_MACHINES 64           /* per stage */
#define MAX_SUBLOTS 16            /* per order */
#define MAX_CANDIDATES 64
#define MIN_POPULATION 4          /* the start population holds 4 heuristic individuals */
#define EPS 1e-9

enum { DJS = 0, ECBS = 1 };       /* production strategy */
enum { CCVA = 0, FFFDVA = 1 };    /* delivery strategy */
enum { SDR = 0, EDR = 1 };        /* routing strategy */
enum { CR1 = 0, CR2 = 1 };        /* crossover operator */
enum { MODE_ORDER = 0, MODE_SUBLOT = 1 };      /* shipping mode: order-based, sub-lot-based */

/* ------------------------------------------------------------------ memory, sorting (util.c) */
void *xcalloc(size_t n, size_t size);                    /* calloc; ends the program when there is no memory left */
typedef int (*Less)(int a, int b, const void *ctx);
void merge_sort(int *a, int n, int *tmp, Less less, const void *ctx);      /* stable sort of an index array */

/* ------------------------------------------------------------------ random numbers (rng.c) */
typedef struct { uint64_t s[4]; } Rng;
void rng_seed(Rng *g, uint64_t seed);
double rng_random(Rng *g);                               /* uniform in [0, 1) */
int rng_below(Rng *g, int n);                            /* 0 ... n - 1 */
void rng_two_distinct(Rng *g, int n, int *x, int *y);
void rng_permutation(Rng *g, int n, int *a);
double rng_gauss(Rng *g, double mu, double sigma);

/* ------------------------------------------------------------------ instances (instance.c) */
typedef struct {
    char set[16];
    int id, S, M, J, V, replicate;         /* stages, machines per stage, orders, vehicles */
    long long seed;
    int Q, L_max;                          /* vehicle capacity, largest number of sub-lots of an order */
    int *q, *l_min;                        /* order size, smallest sub-lot */
    double c_setup, c_tr, F, c_h;          /* setup cost per minute, transfer, trip and waiting cost */
    double *load_time, *unload_time;       /* of a whole order */
    double *t, *cd;                        /* travel time, distance cost: (J + 1) x (J + 1); depot = 0, order j = j + 1 */
    int *near, n_near;                     /* J x n_near: orders with the nearest customers */
    double *p, *gamma;                     /* processing time and processing cost of a unit, S x M */
    double *setup;                         /* setup time, (J + 1) x J x S x M; row J: first setup of a machine */
} Instance;

typedef struct {
    int n_main, n_cal;
    Instance *main_set, *cal_set;          /* test instances, calibration instances */
} InstanceData;

int load_instances(const char *path, InstanceData *data);      /* 0 after an error (message on stderr) */
#define T(ins, i, h) ((ins)->t[(i) * ((ins)->J + 1) + (h)])
#define CD(ins, i, h) ((ins)->cd[(i) * ((ins)->J + 1) + (h)])

/* ------------------------------------------------------------------ chromosome (ga.c) */
typedef struct {
    /* genes */
    int *pi;                   /* production sequence: order in which the orders enter stage 1 */
    int *L;                    /* number of sub-lots of each order, 1 ... L_max */
    int *mu;                   /* DJS: machine of sub-lot a of order j at stage s = mu[(j * L_max + a) * S + s] */
    int *piD;                  /* delivery priority sequence */
    double lam;                /* ECBS: weight of the cost against the completion time, in [0, 1] */
    double theta;              /* FFFDVA: load, as a share of the capacity, below which a vehicle waits, in [0, 1] */

    /* schedule of the last evaluation; copies keep it, so that a move can be estimated without scheduling the production */
    double *ready;             /* ready[j * L_max + a] = completion time of sub-lot a of order j */
    int *n_ready;              /* number of sub-lots of order j in 'ready' */
    double cost_processing, cost_setup;
    double lam_low, lam_high;  /* ECBS: the schedule is the same for every lambda between these two values */
    int flips[2 * N_BINS];     /* ECBS: number of machine choices that change when lambda falls (0 ...) or rises (N_BINS ...) by
                                  at least 0.02 k and less than 0.02 (k + 1) */

    /* record of the local search */
    int failures;              /* evaluated moves of this solution that gave no new non-dominated point */
    int made_in;               /* generation (1, 2, ...) whose learned local search made this solution; 0: made otherwise */
    double phi[N_INPUTS];      /* inputs of the move that made it (only if made_in > 0) */
} Chrom;

Chrom *pool_new(const Instance *ins, int count);         /* 'count' chromosomes in one block */
void pool_free(Chrom *pool);
void chrom_copy(const Instance *ins, Chrom *dst, const Chrom *src);
double clip01(double v);

/* ------------------------------------------------------------------ decoder (decoder.c) */
typedef struct { int production, delivery, routing, mode; } Variant;

typedef struct {
    double processing, setup, transfer, fixed, distance, waiting;      /* the six terms of TC */
    int trips, sublots;
    double mean_lead_time, vehicle_fill, production_end;
} Details;

typedef struct Workspace Workspace;
Workspace *workspace_new(const Instance *ins);
void workspace_free(Workspace *w);

/* MLT and TC of a chromosome; 'det' may be NULL. Also stores the schedule in the chromosome. */
void evaluate(const Instance *ins, Chrom *ch, Variant v, Workspace *w, double *mlt, double *tc, Details *det);
/* MLT and TC if the sub-lots were completed as in the last evaluation stored in the chromosome */
void estimate(const Instance *ins, const Chrom *ch, Variant v, Workspace *w, double *mlt, double *tc);
int sublot_count(const Instance *ins, const Chrom *ch, int j);         /* number of sub-lots of order j after decoding */

/* ------------------------------------------------------------------ algorithm */
typedef struct {
    int crossover;             /* CR1 or CR2 */
    int N, G;                  /* population size, generations */
    double p_mut;              /* mutation probability */
    int share;                 /* % of the N new solutions of a generation made by the local search; 0 = NSGA-II */
    int learn;                 /* 1: the move is chosen by the Q function; 0: at random (control version) */
    int candidates;            /* candidate moves of a local-search step, one of which is evaluated */
    double gamma, epsilon;     /* discount factor, probability of a random choice */
} Settings;

typedef struct {
    int n_front;               /* distinct points of the final front */
    double *obj;               /* n_front x 2 (MLT, TC), MLT increasing */
    Details *det;
    int used[N_OPERATORS];     /* uses of the local-search operators */
    int improved[N_OPERATORS]; /* uses in moves that gave a new non-dominated point */
    int refilled;              /* generations with fewer than N different solutions, filled up with copies */
} RunResult;

void run_algorithm(const Instance *ins, Variant v, const Settings *set, uint64_t seed, RunResult *out);
void run_result_free(RunResult *r);

/* ------------------------------------------------------------------ local search (local_search.c) */
typedef struct LocalSearch LocalSearch;
LocalSearch *local_search_new(const Instance *ins, Variant v, const Settings *set, int n_new);
void local_search_free(LocalSearch *ls);

/* One generation: n_new solutions from the first front of the population (pop, objectives F, ranks and crowding distances)
 * into out[], with their objectives in f_out */
void local_search(LocalSearch *ls, Rng *g, Workspace *w, Chrom *pop, const double *F, const int *rank, const double *crowding,
                  Chrom *out, double *f_out);
void local_search_counts(const LocalSearch *ls, int *used, int *improved);

#endif
