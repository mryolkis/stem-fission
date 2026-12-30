/* Run against the release DLL with the real v1-Small checkpoints. */
#include "stem_fission.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int cancel(size_t done, size_t total, void *user) {
    assert(done == 0 && total == 1);
    *(int *)user = 1;
    return 1;
}
static int stop_at(size_t done, size_t total, void *user) {
    assert(total >= 3 && done <= total);
    return done == *(size_t *)user;
}

static void check_streaming(SfSeparator *h) {
    enum { frames = 32 * 48000 + 321, count = 4 * frames };
    float *pcm = calloc(2 * frames, sizeof(float));
    float *direct = malloc(count * sizeof(float));
    float *staged = calloc(count, sizeof(float));
    assert(pcm && direct && staged);
    for (size_t i = 0; i < frames; i += 127) {
        pcm[2 * i] = 0.25f;
        pcm[2 * i + 1] = -0.5f;
    }
    // Cancel after a finalized span. The callback path leaves the buffer
    // untouched and the same handle can process the next recording.
    size_t stop = 3;
    assert(sf_separate(h, pcm, frames, 2, 48000, staged, count, stop_at, &stop) == -1);
    assert(strstr(sf_last_error(), "Cancelled"));
    for (size_t i = 0; i < count; ++i)
        assert(staged[i] == 0.f);
    stop = SIZE_MAX;
    assert(!sf_separate(h, pcm, frames, 2, 48000, staged, count, stop_at, &stop));
    assert(!sf_separate(h, pcm, frames, 2, 48000, direct, count, NULL, NULL));
    assert(!memcmp(staged, direct, count * sizeof(float)));
    free(staged);
    free(direct);
    free(pcm);
}

int main(void) {
    assert(!sf_create("invalid", NULL, NULL, NULL, 0));
    assert(*sf_last_error());
    sf_destroy(NULL);
    SfSeparator *h = sf_create("v1-Small", "medium", "other,vocals", NULL, 0);
    if (!h) {
        fprintf(stderr, "%s\n", sf_last_error());
        return 1;
    }
    assert(sf_stem_count(h) == 2);
    assert(!strcmp(sf_stem_name(h, 0), "other"));
    assert(!strcmp(sf_stem_name(h, 1), "vocals"));
    assert(!sf_stem_name(h, 2));
    enum { N = 4800 };
    float input[N] = {0}, out[4 * N];
    int called = 0;
    input[1000] = 0.8f;
    assert(sf_separate(h, input, N, 1, 48000, out, 4 * N - 1, NULL, NULL) == -1);
    assert(strstr(sf_last_error(), "small"));
    assert(sf_separate(h, input, N, 1, 48000, out, 4 * N, cancel, &called) == -1);
    assert(called);
    assert(!sf_separate(h, input, N, 1, 48000, out, 4 * N, NULL, NULL));
    float peak = 0.0f;
    for (size_t i = 0; i < 4 * N; ++i) {
        assert(isfinite(out[i]));
        peak = fmaxf(peak, fabsf(out[i]));
    }
    assert(peak > 0.0f);
    uint32_t tta = SF_TTA_SWAP | SF_TTA_POLARITY;
    assert(sf_set_inference(NULL, 1, 0.5, 0) == -1);
    assert(!sf_set_inference(h, 1, 0.5, SF_TTA_SWAP));
    assert(!sf_set_inference(h, 1, 0.5, SF_TTA_POLARITY));
    assert(!sf_set_inference(h, 1, 0.5, tta));
    assert(sf_set_inference(h, 2, 0.5, 0) == -1); // Small is single-pass
    assert(sf_set_inference(h, 1, 1.0, 0) == -1);
    assert(sf_set_inference(h, 1, 0.5, 4u) == -1);
    assert(sf_set_inference(h, 1, 0.5, tta | 4u) == -1);
    assert(strstr(sf_last_error(), "flags"));
    assert(sf_set_inference(h, 1, 0.5, 128) == -1);
    size_t stop = 2;
    memset(out, 0, sizeof(out));
    assert(sf_separate(h, input, N, 1, 48000, out, 4 * N, stop_at, &stop) == -1);
    assert(strstr(sf_last_error(), "Cancelled"));
    for (size_t i = 0; i < 4 * N; ++i)
        assert(out[i] == 0.f);
    assert(!sf_set_inference(h, 1, 0.99, 0));
    assert(!sf_separate(h, input, N, 1, 48000, out, 4 * N, NULL, NULL));
    for (size_t i = 0; i < 4 * N; ++i)
        assert(isfinite(out[i]));
    assert(!sf_set_inference(h, 1, 0.5, 0));
    check_streaming(h);
    sf_destroy(h);
    puts("C ABI OK");
    return 0;
}
