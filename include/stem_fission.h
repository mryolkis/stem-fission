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

/* Called with done=0 before the first window and after each completed window.
   total counts all windows across TTA variants. Refinements within a window
   do not advance done. Return nonzero to cancel. Both pointers are optional. */
typedef int (*SfProgress)(size_t done, size_t total, void *user);

/* NULL selects the default for each string argument.
   model        v1-Large (default), v1-Small, dereverb-v1-Large
   quality      medium (1 pass, 0.5 overlap), high (3, 0.5), highest (3, 0.75)
                Small defaults to medium. Large and Dereverb default to highest.
                Only v1-Large uses multiple passes. TTA starts disabled.
   stems        comma-separated names in desired output order (default all)
                vocals,drums,bass,other for Small and Large
                vocals,reverb for Dereverb
   weights_dir  directory of .pt files (default Torch hub checkpoints)
   device       zero-based CUDA device index
   Returns NULL on failure. sf_destroy(NULL) is safe. */
SfSeparator *sf_create(const char *model, const char *quality, const char *stems, const char *weights_dir,
                       uint32_t device);

/* Change all three settings between calls without reloading weights.
   passes   Positive refinement count for v1-Large, exactly 1 for other models.
   overlap  Fraction of the 8-second window shared with the next, in [0, 0.99].
   flags    0 for ordinary inference, either flag below, or their bitwise OR.
            Each flag adds one run. The library restores channel order and
            polarity, then averages the original and the additional results.
   Returns 0 on success. Invalid settings return -1 and keep the old values. */
#define SF_TTA_SWAP 1u
#define SF_TTA_POLARITY 2u
int sf_set_inference(SfSeparator *handle, uint32_t passes, double overlap, uint32_t flags);
void sf_destroy(SfSeparator *handle);

/* Number of selected output stems, or 0 for a NULL handle. */
size_t sf_stem_count(const SfSeparator *handle);
/* Static string or NULL for an out-of-range index. Do not free. */
const char *sf_stem_name(const SfSeparator *handle, size_t index);

/* Supply frames * channels finite float32 values sampled at sample_rate Hz.
   frames must be positive. Mono (channels=1) is duplicated to stereo.
   Stereo (channels=2) is interleaved left, right. The output layout is
   [sf_stem_count(handle)][frames][2] in sf_stem_name order.
   output_len is a count of floats, at least sf_stem_count(handle) * frames * 2.
   The caller owns both buffers. Their memory ranges must be disjoint.
   With a progress callback, cancellation leaves the output untouched.
   Without a callback, the library may write completed spans incrementally.
   Returns 0 on success and -1 on failure or cancellation. Only use the
   output after a successful return. */
int sf_separate(SfSeparator *handle, const float *input, size_t frames, uint32_t channels,
                uint32_t sample_rate, float *output, size_t output_len, SfProgress progress, void *user);

/* Decode one input. Write stereo float32 WAVs to <directory>/<stem>.wav.
   The caller chooses the final directory. Existing files are never overwritten.
   Returns 0 on success and -1 on failure or cancellation. */
int sf_separate_file(SfSeparator *handle, const char *input, const char *directory, SfProgress progress,
                     void *user);

/* Borrowed thread-local error. Valid until the next failure on that thread. */
const char *sf_last_error(void);
#ifdef __cplusplus
}
#endif
#endif
