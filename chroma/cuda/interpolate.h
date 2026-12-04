#ifndef __INTERPOLATE_H__
#define __INTERPOLATE_H__

__device__ float
interp_idx(float x, int n, float *xp)
{
    int lower = 0;
    int upper = n-1;

    if (x <= xp[lower])
	return lower;

    if (x >= xp[upper])
	return upper;

    while (lower < upper-1)
    {
	int half = (lower+upper)/2;

	if (x < xp[half])
	    upper = half;
	else
	    lower = half;
    }

    float dx = xp[upper] - xp[lower];
    if (dx <= 0.0f)
	return (float)lower;

    return lower + (x-xp[lower])/dx;
}


__device__ float
interp(float x, int n, float *xp, float *fp)
{
    int lower = 0;
    int upper = n-1;

    if (x <= xp[lower])
	return fp[lower];

    if (x >= xp[upper])
	return fp[upper];

    while (lower < upper-1)
    {
	int half = (lower+upper)/2;

	if (x < xp[half])
	    upper = half;
	else
	    lower = half;
    }

    float df = fp[upper] - fp[lower];
    float dx = xp[upper] - xp[lower];
    if (dx <= 0.0f)
	return fp[lower];

    return fp[lower] + df*(x-xp[lower])/dx;
}

__device__ float
interp_uniform(float x, int n, float x0, float dx, float *fp)
{
    if (n <= 1 || x <= x0)
	return fp[0];

    float xmax = x0 + dx*(n-1);

    if (x >= xmax)
	return fp[n-1];

    int lower = (int)((x - x0)/dx);
    if (lower >= n - 1)
	lower = n - 2;
    int upper = lower + 1;

    float df = fp[upper] - fp[lower];

    return fp[lower] + df*(x-(x0+dx*lower))/dx;
}

#endif
