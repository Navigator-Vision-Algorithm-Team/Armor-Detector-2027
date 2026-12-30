#pragma once
#include <stdint.h>
#ifdef _WIN32
#define ARMOR_API __declspec(dllexport)
#else
#define ARMOR_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

// tl, tr, br, bl, in BGR input pixel coordinates. team: +1 red, -1 blue.
// Class probabilities: background, 1, 3, 4, 7, base, outpost.
typedef struct {
    float xy[8], team, quality, width, height, support[4], prob[7];
} Armor;

// Optional patches output buffer: capacity * 400 floats. Returns proposal count.
// For external proposals set seeded>0 and initialize output[0:seeded].xy and .team.
ARMOR_API int armor_propose(const uint8_t *bgr, int w, int h, int stride, Armor *output,
                            int capacity, float *patches, int seeded);
// Classify and filter in one pass. Negative value indicates invalid input.
ARMOR_API int armor_detect(const uint8_t *bgr, int w, int h, int stride, Armor *out, int capacity,
                           float threshold);
#ifdef __cplusplus
}
#endif
