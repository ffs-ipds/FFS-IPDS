/* Memory and sorting. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ffs_ipds.h"

void *xcalloc(size_t n, size_t size)
{
    void *p = calloc(n ? n : 1, size);
    if (!p) {
        fprintf(stderr, "out of memory\n");
        exit(1);
    }
    return p;
}

void merge_sort(int *a, int n, int *tmp, Less less, const void *ctx)
{
    if (n < 2) return;
    int h = n / 2;
    merge_sort(a, h, tmp, less, ctx);
    merge_sort(a + h, n - h, tmp, less, ctx);
    int i = 0, j = h, k = 0;
    while (i < h && j < n) tmp[k++] = less(a[j], a[i], ctx) ? a[j++] : a[i++];
    while (i < h) tmp[k++] = a[i++];
    while (j < n) tmp[k++] = a[j++];
    memcpy(a, tmp, sizeof(int) * n);
}
