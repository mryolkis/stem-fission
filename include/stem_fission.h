#ifndef STEM_FISSION_H
#define STEM_FISSION_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* All strings are NUL-terminated UTF-8. A handle owns its GPU allocations.
   Keep the handle on one thread. Never use it concurrently or reentrantly. */
typedef struct SfSeparator SfSeparator;

/* Called before the first window (done=0) and after each window. Return
   nonzero to cancel. Either the callback or the user pointer may be NULL. */
typedef int (*SfProgress)(size_t done, size_t total, void *user);

/* NULL selects the default for each string argument.
   model        v1-Large (default), v1-Small, dereverb-v1-Large
   quality      medium, high, highest (default depends on model)
   stems        comma-separated names in desired output order (default all)
   weights_dir  directory of .pt files (default Torch hub checkpoints)
   device       zero-based CUDA device index
   Returns NULL on failure. sf_destroy(NULL) is safe. */
SfSeparator *sf_create(const char *model, const char *quality, const char *stems, const char *weights_dir,
                       uint32_t device);
void sf_destroy(SfSeparator *handle);
size_t sf_stem_count(const SfSeparator *handle);
/* Static string or NULL for an out-of-range index. Do not free. */
const char *sf_stem_name(const SfSeparator *handle, size_t index);

/* Input is interleaved mono or stereo normalized float32 PCM. Output layout
   [sf_stem_count(handle)][frames][2], interleaved stereo per stem.
   output_len counts floats, NOT bytes. Buffers must not overlap. Caller
   owns both buffers. Returns 0 on success and -1 on failure or cancellation.
   With a progress callback, cancellation leaves the output untouched.
   Without a callback, completed spans are written directly during inference.
   Only use the output after a successful return. */
int sf_separate(SfSeparator *handle, const float *input, size_t frames, uint32_t channels,
                uint32_t sample_rate, float *output, size_t output_len, SfProgress progress, void *user);

/* Write <directory>/<stem>.wav directly, without overwriting existing files.
   Returns 0 on success and -1 on failure or cancellation. */
int sf_separate_file(SfSeparator *handle, const char *input, const char *directory, SfProgress progress,
                     void *user);

/* Borrowed thread-local error. Valid until the next failure on that thread. */
const char *sf_last_error(void);
#ifdef __cplusplus
}
#endif
#endif
