//--*-c-*-

extern "C"
{

__global__ void
interleave(int nthreads, unsigned long long *x, unsigned long long *y,
	   unsigned long long *z, int bits, unsigned long long *dest)
{
    int id = blockIdx.x*blockDim.x + threadIdx.x;

    if (id >= nthreads)
	return;

    unsigned long long xv = x[id];
    unsigned long long yv = y[id];
    unsigned long long zv = z[id];
    unsigned long long out = dest[id];
    for (int i=0; i < bits; i++)
	out |= ((xv & (1ULL << i)) << (2*i)) |
	       ((yv & (1ULL << i)) << (2*i+1)) |
	       ((zv & (1ULL << i)) << (2*i+2));
    dest[id] = out;
}

} // extern "C"
