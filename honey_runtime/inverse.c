/* Restore rows before GGUF quantization. Only one 512-element block is live. */
#include <math.h>
#include <stdint.h>

void honey_inverse(const int8_t *coords, const uint8_t *gains, const float *scales,
                   const float *table, const float *signs, int rows, int cols, float *out) {
    for (int r = 0; r < rows; ++r) {
        for (int col = 0; col < cols; col += 512) {
            float buf[512];
            int base = r * cols + col;
            for (int b = 0; b < 512; b += 16) {
                const int8_t *p = coords + base + b;
                int norm2 = 0;
                for (int i = 0; i < 16; ++i) norm2 += p[i] * p[i];
                float factor = (4.0f * table[gains[(base+b)/16]]) / sqrtf((float)norm2);
                for (int i = 0; i < 16; ++i) buf[b+i] = p[i] * factor * scales[r];
            }
            for (int step = 1; step < 512; step *= 2) {
                for (int j = 0; j < 512; j += 2 * step) {
                    for (int k = j; k < j + step; ++k) {
                        float a = buf[k], b = buf[k+step];
                        buf[k] = a + b;
                        buf[k+step] = a - b;
                    }
                }
            }
            for (int i = 0; i < 512; ++i)
                out[base+i] = buf[i] * 0.04419417382415922f * signs[col+i];
        }
    }
}
