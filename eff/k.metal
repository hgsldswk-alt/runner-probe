#include <CoreImage/CoreImage.h>

using namespace metal;

extern "C" float4 blurDecontaminate(coreimage::sample_t input, coreimage::sample_t background,
                                        coreimage::sample_t mask, coreimage::sample_t fill) {
    const float a = clamp((mask.r - 0.3f) / 0.55f, 0.0f, 1.0f);
    if (a <= 1e-6f) {
        return float4(fill.rgb, 1.0f);
    }
    float3 foreground = input.rgb;
    if (a > 0.05f && a < 0.98f) {
        foreground = clamp((input.rgb - (1.0f - a) * background.rgb) / a, 0.0f, 1.0f);
    }
    return float4(mix(fill.rgb, foreground, a), 1.0f);
}
