/* Main program: runs one method on a set of instances in parallel and writes the results.
 *
 *   ffs_ipds_run --method NSGA2|Q20|Q80|R20|R80 [options]          (options: see usage() below and README.md)
 *
 * Every finished run appends its front points to <results>/csv/<name>_points.csv and then its row to <name>_runs.csv;
 * a restart skips the runs that already have a row. */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L                  /* clock_gettime */
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "ffs_ipds.h"
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef _WIN32
#include <direct.h>
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#define MKDIR(p) _mkdir(p)
#else
#include <sys/stat.h>
#define MKDIR(p) mkdir(p, 0777)
#endif

static const char *PRODUCTION_NAMES[2] = {"DJS", "ECBS"};
static const char *DELIVERY_NAMES[2] = {"CCVA", "FFFDVA"};
static const char *ROUTING_NAMES[2] = {"SDR", "EDR"};
static const char *CROSSOVER_NAMES[2] = {"CR1", "CR2"};
static const char *MODE_NAMES[2] = {"order", "sublot"};

#define ID_SIZE 200
typedef struct {
    char id[ID_SIZE];
    int inst, crossover, run;
    Variant v;
    long long weight;                            /* expected length of the run, relative */
} Task;

static int usage(const char *message)
{
    if (message) fprintf(stderr, "%s\n\n", message);
    fprintf(stderr,
            "usage: ffs_ipds_run --method NAME [options]\n"
            "  --method NAME         NSGA2; Q20, Q80 = Q-NSGA-II with 20 %% or 80 %% of the new solutions from the local search;\n"
            "                        R20, R80 = the same with a random choice of the move (any share 1-100 is possible)\n"
            "  --combo NAME|all      production-delivery-routing-crossover (default DJS-CCVA-SDR-CR1; all = 16)\n"
            "  --mode order|sublot|both     shipping mode (default both)\n"
            "  --set main|calibration       instance set (default main)\n"
            "  --instances LIST      instance numbers, for example 0,5,10-14 (default all of the set)\n"
            "  --runs R  --first-run R      runs per instance, number of the first run (default 3, 1)\n"
            "  --N N  --G G  --p-mut P      population size, generations, mutation probability (default 150, 500, 0.3)\n"
            "  --candidates K        candidate moves per local-search step (default Q 16, R 2)\n"
            "  --gamma G  --epsilon E       Q-learning: discount factor, random choice (default 0.5, 0.1)\n"
            "  --data FILE  --results DIR   (default ../instances/instances.txt, results)\n"
            "  --name NAME           name of the result files (default: the method)\n"
            "  --threads N           number of parallel runs (default: all processors)\n");
    return 2;
}

/* ------------------------------------------------------------------ options */
static int find_name(const char *s, const char *const *names, int n)
{
    for (int i = 0; i < n; i++)
        if (!strcmp(s, names[i])) return i;
    return -1;
}

static int read_int(const char *s, int lo, int hi, int *out)
{
    char *end;
    long v = strtol(s, &end, 10);
    *out = (int)v;
    return end != s && !*end && v >= lo && v <= hi;
}

static int read_double(const char *s, double lo, double hi, double *out)
{
    char *end;
    *out = strtod(s, &end);
    return end != s && !*end && *out >= lo && *out <= hi;
}

/* "0,5,10-14": wanted[k] = 1 for the listed numbers; 0 if the text is wrong or a number is not below n */
static int read_list(const char *s, char *wanted, int n)
{
    char *end;
    for (;;) {
        if (*s < '0' || *s > '9') return 0;
        long a = strtol(s, &end, 10), b = a;
        if (*end == '-') {
            s = end + 1;
            if (*s < '0' || *s > '9') return 0;
            b = strtol(s, &end, 10);
        }
        if (a > b || b >= n) return 0;
        for (long k = a; k <= b; k++) wanted[k] = 1;
        if (!*end) return 1;
        if (*end != ',') return 0;
        s = end + 1;
    }
}

static int read_method(const char *s, Settings *set)
{
    if (!strcmp(s, "NSGA2")) {
        set->share = set->learn = 0;
        return 1;
    }
    set->learn = s[0] == 'Q';
    return (s[0] == 'Q' || s[0] == 'R') && read_int(s + 1, 1, 100, &set->share);
}

static void combo_name(char *out, size_t n, int c)
{
    snprintf(out, n, "%s-%s-%s-%s", PRODUCTION_NAMES[c >> 3 & 1], DELIVERY_NAMES[c >> 2 & 1], ROUTING_NAMES[c >> 1 & 1],
             CROSSOVER_NAMES[c & 1]);
}

/* ------------------------------------------------------------------ files and time */
/* shortest text that gives the same number again */
static void format_double(char *buf, size_t n, double x)
{
    for (int p = 15; p <= 17; p++) {
        snprintf(buf, n, "%.*g", p, x);
        if (strtod(buf, NULL) == x) return;
    }
}

static double thread_cpu_seconds(void)
{
#ifdef _WIN32
    FILETIME created, ended, kernel, user;
    if (!GetThreadTimes(GetCurrentThread(), &created, &ended, &kernel, &user)) return 0.0;
    ULARGE_INTEGER k, u;
    k.LowPart = kernel.dwLowDateTime;
    k.HighPart = kernel.dwHighDateTime;
    u.LowPart = user.dwLowDateTime;
    u.HighPart = user.dwHighDateTime;
    return (double)(k.QuadPart + u.QuadPart) * 1e-7;
#elif defined(CLOCK_THREAD_CPUTIME_ID)
    struct timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
#else
    return (double)clock() / CLOCKS_PER_SEC;
#endif
}

static double wall_seconds(void)
{
#ifdef _OPENMP
    return omp_get_wtime();
#else
    return (double)time(NULL);
#endif
}

/* create a folder and its missing parent folders */
static void make_dirs(const char *path)
{
    char buf[1024];
    size_t n = strlen(path);
    if (n >= sizeof buf) return;
    memcpy(buf, path, n + 1);
    for (size_t i = 1; i <= n; i++)
        if (buf[i] == '/' || buf[i] == '\\' || buf[i] == '\0') {
            char c = buf[i];
            if (buf[i - 1] == ':') continue;     /* drive letter "C:\" */
            buf[i] = '\0';
            MKDIR(buf);
            buf[i] = c;
        }
}

static FILE *open_append(const char *path, const char *header)
{
    FILE *f = fopen(path, "ab");
    if (f && fseek(f, 0, SEEK_END) == 0 && ftell(f) == 0) fputs(header, f);
    return f;
}

static int compare_text(const void *a, const void *b) { return strcmp(a, b); }

/* long runs first */
static int compare_tasks(const void *pa, const void *pb)
{
    const Task *a = pa, *b = pb;
    if (a->weight != b->weight) return a->weight > b->weight ? -1 : 1;
    return strcmp(a->id, b->id);
}

/* Ids of the runs that are already in the run file, sorted; -1 if a row was made with other settings */
static int finished_runs(const char *path, const char *settings, char (**ids)[ID_SIZE])
{
    int n = 0, cap = 256;
    char line[4096], key[600];
    snprintf(key, sizeof key, ",%s,", settings);
    *ids = xcalloc(cap, ID_SIZE);
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    if (fgets(line, sizeof line, f))             /* header */
        while (fgets(line, sizeof line, f)) {
            size_t k = strcspn(line, ",");
            if (k == 0 || k >= ID_SIZE || !strchr(line, '\n')) continue;      /* row cut off by an interruption */
            if (!strstr(line, key)) {
                fclose(f);
                return -1;
            }
            if (n == cap) {
                char(*more)[ID_SIZE] = xcalloc(2 * (size_t)cap, ID_SIZE);
                memcpy(more, *ids, (size_t)cap * ID_SIZE);
                free(*ids);
                *ids = more;
                cap *= 2;
            }
            memcpy((*ids)[n], line, k);
            (*ids)[n++][k] = '\0';
        }
    fclose(f);
    qsort(*ids, n, ID_SIZE, compare_text);
    return n;
}

/* ------------------------------------------------------------------ result rows */
static const char *POINTS_HEADER = "run_id,MLT,TC,cost_processing,cost_setup,cost_transfer,cost_fixed,cost_distance,"
                                   "cost_waiting,trips,sublots,mean_lead_time,vehicle_fill,production_end\n";
static const char *RUNS_HEADER = "run_id,method,mode,set,instance,M,J,V,combination,run,seed,settings,n_points,"
                                 "u1,u2,u3,u4,u5,u6,ok1,ok2,ok3,ok4,ok5,ok6,refilled,cpu_seconds\n";

/* rows of the points file for one run; to be freed by the caller */
static char *format_points(const char *id, const RunResult *r)
{
    size_t cap = 1 + (size_t)r->n_front * (ID_SIZE + 400), n = 0;
    char *text = xcalloc(cap, 1), c[11][40];
    for (int k = 0; k < r->n_front; k++) {
        const Details *d = &r->det[k];
        const double x[11] = {r->obj[2 * k], r->obj[2 * k + 1], d->processing, d->setup, d->transfer, d->fixed, d->distance,
                              d->waiting, d->mean_lead_time, d->vehicle_fill, d->production_end};
        for (int i = 0; i < 11; i++) format_double(c[i], sizeof c[i], x[i]);
        n += snprintf(text + n, cap - n, "%s,%s,%s,%s,%s,%s,%s,%s,%s,%d,%d,%s,%s,%s\n", id, c[0], c[1], c[2], c[3], c[4],
                      c[5], c[6], c[7], d->trips, d->sublots, c[8], c[9], c[10]);
    }
    return text;
}

int main(int argc, char **argv)
{
    const char *data = "../instances/instances.txt", *results = "results", *method = NULL, *name = NULL, *list = NULL;
    const char *combo = "DJS-CCVA-SDR-CR1", *mode = "both";
    int calibration = 0, runs = 3, first = 1, threads = 0, candidates = 0, learning_option = 0;
    Settings set = {.N = 150, .G = 500, .p_mut = 0.3, .gamma = 0.5, .epsilon = 0.1};
    char message[200];
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[++i] : NULL;
        int ok = 1;
        if (!v) {
            snprintf(message, sizeof message, "unknown option or missing value: %.100s", a);
            return usage(!strcmp(a, "--help") || !strcmp(a, "-h") ? NULL : message);
        }
        if (!strcmp(a, "--method")) ok = read_method(method = v, &set);
        else if (!strcmp(a, "--combo")) combo = v;
        else if (!strcmp(a, "--mode")) ok = !strcmp(mode = v, "both") || find_name(v, MODE_NAMES, 2) >= 0;
        else if (!strcmp(a, "--set")) ok = (calibration = !strcmp(v, "calibration")) || !strcmp(v, "main");
        else if (!strcmp(a, "--instances")) list = v;
        else if (!strcmp(a, "--runs")) ok = read_int(v, 1, 499, &runs);
        else if (!strcmp(a, "--first-run")) ok = read_int(v, 1, 499, &first);
        else if (!strcmp(a, "--N")) ok = read_int(v, MIN_POPULATION, 10000, &set.N);
        else if (!strcmp(a, "--G")) ok = read_int(v, 1, 10000000, &set.G);
        else if (!strcmp(a, "--p-mut")) ok = read_double(v, 0.0, 1.0, &set.p_mut);
        else if (!strcmp(a, "--candidates")) ok = read_int(v, 1, MAX_CANDIDATES, &candidates);
        else if (!strcmp(a, "--gamma")) ok = learning_option = read_double(v, 0.0, 1.0, &set.gamma);
        else if (!strcmp(a, "--epsilon")) ok = learning_option = read_double(v, 0.0, 1.0, &set.epsilon);
        else if (!strcmp(a, "--data")) data = v;
        else if (!strcmp(a, "--results")) ok = strlen(results = v) < 800;
        else if (!strcmp(a, "--name")) ok = (name = v)[0] && strlen(v) < 100 && !strpbrk(v, "/\\:*?\"<>|,");
        else if (!strcmp(a, "--threads")) ok = read_int(v, 1, 1024, &threads);
        else {
            snprintf(message, sizeof message, "unknown option: %.100s", a);
            return usage(message);
        }
        if (!ok) {
            snprintf(message, sizeof message, "value not allowed: %.80s %.80s", a, v);
            return usage(message);
        }
    }
    if (!method) return usage("--method is required");
    if (set.share && set.share * set.N < 100) return usage("the share of the local search gives no solution with this --N");
    if (candidates && !set.share) return usage("--candidates is only for the methods with a local search");
    if (learning_option && !set.learn) return usage("--gamma and --epsilon are only for the Q methods");
    set.candidates = candidates ? candidates : set.learn ? 16 : 2;
    if (!name) name = method;

    /* the settings are written to every row, so that runs with different settings do not get mixed in one file */
    char settings[400], number[3][40];
    format_double(number[0], 40, set.p_mut);
    format_double(number[1], 40, set.gamma);
    format_double(number[2], 40, set.epsilon);
    int len = snprintf(settings, sizeof settings, "N=%d G=%d p_mut=%s share=%d", set.N, set.G, number[0], set.share);
    if (set.share) len += snprintf(settings + len, sizeof settings - len, " candidates=%d", set.candidates);
    if (set.learn) snprintf(settings + len, sizeof settings - len, " gamma=%s epsilon=%s", number[1], number[2]);

    InstanceData d;
    if (!load_instances(data, &d)) return 1;
    int n_inst = calibration ? d.n_cal : d.n_main;
    const Instance *instances = calibration ? d.cal_set : d.main_set;
    const char *set_name = calibration ? "calibration" : "main";
    if (!n_inst) {
        fprintf(stderr, "%s has no %s instances\n", data, set_name);
        return 1;
    }
    char *wanted = xcalloc(n_inst, 1);
    if (!list) memset(wanted, 1, n_inst);
    else if (!read_list(list, wanted, n_inst)) {
        snprintf(message, sizeof message, "--instances needs numbers from 0 to %d, for example 0,5,10-14", n_inst - 1);
        return usage(message);
    }

    /* files */
    char folder[1024], runs_path[1200], points_path[1200];
    snprintf(folder, sizeof folder, "%s/csv", results);
    make_dirs(folder);
    snprintf(runs_path, sizeof runs_path, "%s/%s_runs.csv", folder, name);
    snprintf(points_path, sizeof points_path, "%s/%s_points.csv", folder, name);
    char(*done)[ID_SIZE];
    int n_done = finished_runs(runs_path, settings, &done);
    if (n_done < 0) {
        fprintf(stderr, "%s holds runs with other settings; choose another --name or --results\n", runs_path);
        return 1;
    }

    /* runs of this call that are not in the file yet */
    Task *tasks = xcalloc(2 * 16 * (size_t)n_inst * runs, sizeof(Task));
    int n_all = 0, n_tasks = 0;
    for (int c = 0; c < 16; c++) {
        char text[40];
        combo_name(text, sizeof text, c);
        if (strcmp(combo, "all") && strcmp(combo, text)) continue;
        for (int m = 0; m < 2; m++) {
            if (strcmp(mode, "both") && strcmp(mode, MODE_NAMES[m])) continue;
            for (int k = 0; k < n_inst; k++)
                for (int r = first; wanted[k] && r < first + runs; r++) {
                    Task t = {.inst = k, .crossover = c & 1, .run = r, .v = {c >> 3 & 1, c >> 2 & 1, c >> 1 & 1, m},
                              .weight = (long long)instances[k].M * instances[k].J * (c >> 3 & 1 ? 3 : 1)};
                    snprintf(t.id, sizeof t.id, "%s_%s_%s%d_%s_r%d", name, MODE_NAMES[m], set_name, k, text, r);
                    n_all++;
                    if (!bsearch(t.id, done, n_done, ID_SIZE, compare_text)) tasks[n_tasks++] = t;
                }
        }
    }
    if (!n_all) return usage("--combo needs a name such as ECBS-CCVA-SDR-CR2, or all");
    free(done);
    free(wanted);
    qsort(tasks, n_tasks, sizeof(Task), compare_tasks);
#ifdef _OPENMP
    if (threads > 0) omp_set_num_threads(threads);
    threads = omp_get_max_threads();
#else
    threads = 1;
#endif
    printf("%s: %s\n%d runs, %d already finished, %d to do with %d threads\n", name, settings, n_all, n_all - n_tasks, n_tasks,
           threads);
    fflush(stdout);
    FILE *f_runs = open_append(runs_path, RUNS_HEADER), *f_points = open_append(points_path, POINTS_HEADER);
    if (!f_runs || !f_points) {
        fprintf(stderr, "cannot write to %s\n", folder);
        return 1;
    }

    double t0 = wall_seconds();
    int finished = 0, i;
#pragma omp parallel for schedule(dynamic, 1)
    for (i = 0; i < n_tasks; i++) {
        const Task *t = &tasks[i];
        const Instance *ins = &instances[t->inst];
        Settings own = set;
        own.crossover = t->crossover;
        long long seed = 1000LL * t->run + t->inst + (calibration ? 500000 : 0);      /* the same for all algorithms */
        RunResult r;
        double cpu = thread_cpu_seconds();
        run_algorithm(ins, t->v, &own, (uint64_t)seed, &r);
        cpu = thread_cpu_seconds() - cpu;

        char *points = format_points(t->id, &r), row[1024], text[40];
        combo_name(text, sizeof text, 8 * t->v.production + 4 * t->v.delivery + 2 * t->v.routing + t->crossover);
        size_t n = snprintf(row, sizeof row, "%s,%s,%s,%s,%d,%d,%d,%d,%s,%d,%lld,%s,%d", t->id, method, MODE_NAMES[t->v.mode],
                            set_name, ins->id, ins->M, ins->J, ins->V, text, t->run, seed, settings, r.n_front);
        for (int k = 0; k < N_OPERATORS; k++) n += snprintf(row + n, sizeof row - n, ",%d", r.used[k]);
        for (int k = 0; k < N_OPERATORS; k++) n += snprintf(row + n, sizeof row - n, ",%d", r.improved[k]);
        snprintf(row + n, sizeof row - n, ",%d,%.3f\n", r.refilled, cpu);
        run_result_free(&r);
#pragma omp critical(output)
        {
            fputs(points, f_points);
            fflush(f_points);
            fputs(row, f_runs);
            fflush(f_runs);
            finished++;
            double elapsed = wall_seconds() - t0;
            printf("\r  %d/%d done, %.1f min, about %.1f min left   ", finished, n_tasks, elapsed / 60.0,
                   elapsed / finished * (n_tasks - finished) / 60.0);
            fflush(stdout);
        }
        free(points);
    }
    int bad = ferror(f_runs) | ferror(f_points);
    bad |= fclose(f_runs) | fclose(f_points);
    if (bad) {
        fprintf(stderr, "\nerror while writing to %s\n", folder);
        return 1;
    }
    free(tasks);
    printf("\nresults: %s and %s\n", runs_path, points_path);
    return 0;
}
