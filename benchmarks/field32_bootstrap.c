/* COCO interpolated precision for one category and one area. C11, one thread.
 * Input rows follow the COCO stable score order, then source image ID.
 * state[t,j] = -1 for FP, 0 to ignore, 1 for TP. No matching across images.
 * lengths gives the size in elements of each contiguous buffer below it.
 */
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { IMAGES = 5000, DETS = 100, THRESHOLDS = 10, RECALLS = 101 };
typedef struct { int image, start, end; } Block;

int vv_precision(int n, int m, int draws, const size_t lengths[7],
                 const int32_t *weights, const int32_t *gt, const int32_t *images,
                 const double *scores, const int8_t *state, const double *recall,
                 double *out)
{
    if (n < 1 || n > IMAGES || m < 0 || m > n * DETS ||
        draws < 1 || draws > 10001 || !lengths || !weights || !gt ||
        !images || !scores || !state || !recall || !out)
        return 1;
    const size_t needed[] = {(size_t)n * draws, n, m, m, (size_t)m * THRESHOLDS,
                             RECALLS, (size_t)draws * THRESHOLDS * RECALLS};
    for (int i = 0; i < 7; ++i)
        if (lengths[i] != needed[i]) return 1;

    int per_image[IMAGES] = {0}, max_gt = 0;
    for (int i = 0; i < n; ++i) {
        if (gt[i] < 0 || gt[i] > 1000) return 2;
        if (gt[i] > max_gt) max_gt = gt[i];
    }
    for (int j = 0; j < m; ++j) {
        if (images[j] < 0 || images[j] >= n || ++per_image[images[j]] > DETS ||
            !isfinite(scores[j]) || scores[j] <= 0 || scores[j] > 1 ||
            (j && scores[j] > scores[j-1])) return 2;
    }
    for (int i = 0; i < m * THRESHOLDS; ++i)
        if (state[i] < -1 || state[i] > 1) return 2;
    for (int i = 0; i < RECALLS; ++i)
        if (!isfinite(recall[i]) || recall[i] < 0 || recall[i] > 1 ||
            (i && recall[i] < recall[i-1])) return 2;

    double *best = calloc((size_t)n * max_gt + 1, sizeof(double));
    Block *blocks = calloc((size_t)m + 1, sizeof(Block));
    int result = 0, count = 0;
    if (!best || !blocks) { result = 3; goto done; }
    /* Repeat an image's tied block [a,b] as [a,b,a,b], not [a,a,b,b]. */
    for (int j = 0; j < m;) {
        int end = j + 1;
        while (end < m && images[end] == images[j] && scores[end] == scores[j])
            ++end;
        blocks[count++] = (Block){images[j], j, end};
        j = end;
    }
    for (int d = 0; d < draws; ++d) {
        const int32_t *w = weights + (size_t)d * n;
        int total = 0, positives = 0;
        for (int i = 0; i < n; ++i) {
            if (w[i] < 0 || w[i] > n - total) { result = 4; goto done; }
            total += w[i];
            positives += w[i] * gt[i];
        }
        if (total != n) { result = 4; goto done; }
        /* Caller initialized all precision values to -1 for absent categories. */
        if (!positives) continue;
        for (int t = 0; t < THRESHOLDS; ++t) {
            const int8_t *row = state + t * m;
            memset(best, 0, (positives + 1) * sizeof(double));
            int tp = 0, accepted = 0;
            for (int i = 0; i < count; ++i) {
                const Block b = blocks[i];
                int j = b.start, copies = w[b.image];
                if (b.end == j + 1) {
                    if (row[j]) accepted += copies;
                    if (row[j] > 0 && copies) {
                        tp += copies;
                        if (tp > positives) { result = 5; goto done; }
                        /* Precision peaks at the last of consecutive TPs. */
                        best[tp] = (double)tp / (accepted + DBL_EPSILON);
                    }
                } else {
                    for (int r = 0; r < copies; ++r) {
                        for (int k = j; k < b.end; ++k) {
                            if (row[k]) ++accepted;
                            if (row[k] > 0) {
                                if (++tp > positives) { result = 5; goto done; }
                                best[tp] = (double)tp / (accepted + DBL_EPSILON);
                            }
                        }
                    }
                }
            }
            /* Only TPs can improve the right-to-left precision envelope. */
            for (int k = tp; k > 0; --k)
                if (best[k] > best[k-1]) best[k-1] = best[k];
            double *q = out + ((size_t)d * THRESHOLDS + t) * RECALLS;
            int k = 0;
            for (int i = 0; i < RECALLS; ++i) {
                while (k < positives && (double)k / positives < recall[i]) ++k;
                q[i] = best[k];
            }
        }
    }
done:
    free(blocks);
    free(best);
    return result;
}
