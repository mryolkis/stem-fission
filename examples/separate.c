/* cl /Iinclude examples\separate.c target\release\stem_fission_core.dll.lib */
#include "stem_fission.h"
#include <stdio.h>

static int progress(size_t done, size_t total, void *user) {
    (void)user;
    fprintf(stderr, "%zu/%zu\n", done, total);
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "Usage: separate input.wav output_folder\n");
        return 2;
    }
    SfSeparator *net = sf_create("v1-Small", NULL, NULL, NULL, 0);
    int ok = net && sf_separate_file(net, argv[1], argv[2], progress, NULL) == 0;
    if (!ok)
        fprintf(stderr, "%s\n", sf_last_error());
    sf_destroy(net);
    return !ok;
}
