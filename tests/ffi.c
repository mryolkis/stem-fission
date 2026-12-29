/* Run against the release DLL with the real v1-Small checkpoints. */
#include "stem_fission.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static int cancel(size_t done, size_t total, void *user) {
    assert(done == 0 && total == 1);
    *(int *)user = 1;
    return 1;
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
    sf_destroy(h);
    puts("C ABI OK");
    return 0;
}
