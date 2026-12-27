// FMA-chain load that runs until the GPU global timer says dur_ns has passed.
// Compiled to PTX (nvcc -ptx) and loaded through the CUDA driver API by squarewave.py.
extern "C" __global__ void burn(unsigned long long dur_ns, float *out)
{
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    float x = 1.0f + threadIdx.x * 1e-6f;
    float y = 2.0f - blockIdx.x * 1e-6f;
    t = t0;
    while (t - t0 < dur_ns) {
#pragma unroll 64
        for (int i = 0; i < 256; ++i) {
            x = x * 0.9999f + 0.0001f;
            y = y * 1.0001f - 0.0002f;
        }
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    }
    if (x == 12345.0f && y == 54321.0f) out[0] = x + y;   // keeps the chains live
}
