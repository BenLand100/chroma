//-*-c-*-

#include <curand_kernel.h>
#include "linalg.h"
#include "physical_constants.h"

__device__ __forceinline__ void
make_orthonormal_basis(const float3 &n, float3 &u, float3 &v)
{
    // Pick the coordinate axis least aligned with n for numerical stability.
    float3 ref = (fabsf(n.z) < 0.9f) ? make_float3(0.0f, 0.0f, 1.0f)
                                     : make_float3(1.0f, 0.0f, 0.0f);
    u = cross(ref, n);
    u *= rsqrtf(dot(u, u));
    v = cross(n, u);
}

__device__ __forceinline__ float3
random_perp_polarization(curandStatePhilox4_32_10_t *rng, const float3 &dir)
{
    float3 u, v;
    make_orthonormal_basis(dir, u, v);
    float psi = 2.0f * PI * curand_uniform(rng);
    float c = cosf(psi);
    float s = sinf(psi);
    return u * c + v * s;
}

__device__ __forceinline__ float3
project_polarization(const float3 &pol_ref, const float3 &dir, curandStatePhilox4_32_10_t *rng)
{
    float3 p = pol_ref - dir * dot(pol_ref, dir);
    float len2 = dot(p, p);
    if (len2 > 1e-12f)
        return p * rsqrtf(len2);
    return random_perp_polarization(rng, dir);
}

__device__ __forceinline__ float
sample_wavelength(curandStatePhilox4_32_10_t *rng, float wl_min, float wl_max)
{
    if (wl_max > wl_min)
        return wl_min + curand_uniform(rng) * (wl_max - wl_min);
    return wl_min;
}

extern "C"
{

__global__ void
gen_isotropic_bombs(int first_photon, int nthreads, int nphotons_per_centre,
                    const float3 * __restrict__ centres,
                    float voxel_size, float wl_min, float wl_max, float t0,
                    unsigned long long seed, unsigned long long id_offset,
                    float3 * __restrict__ positions,
                    float3 * __restrict__ directions,
                    float3 * __restrict__ polarizations,
                    float * __restrict__ wavelengths,
                    float * __restrict__ times,
                    int * __restrict__ last_hit_triangles,
                    unsigned int * __restrict__ flags,
                    float * __restrict__ weights,
                    unsigned int * __restrict__ evidx)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nthreads)
        return;

    int idx = first_photon + tid;
    curandStatePhilox4_32_10_t rng;
    curand_init(seed, id_offset + (unsigned long long)idx, 0ULL, &rng);

    int centre_idx = idx / nphotons_per_centre;
    float3 p = centres[centre_idx];
    if (voxel_size > 0.0f) {
        float half = 0.5f * voxel_size;
        p.x += (curand_uniform(&rng) * voxel_size) - half;
        p.y += (curand_uniform(&rng) * voxel_size) - half;
        p.z += (curand_uniform(&rng) * voxel_size) - half;
    }

    float cos_theta = 2.0f * curand_uniform(&rng) - 1.0f;
    float sin_theta = sqrtf(fmaxf(0.0f, 1.0f - cos_theta * cos_theta));
    float phi = 2.0f * PI * curand_uniform(&rng);
    float3 dir = make_float3(sin_theta * cosf(phi), sin_theta * sinf(phi), cos_theta);

    float3 pol = random_perp_polarization(&rng, dir);
    float wl = sample_wavelength(&rng, wl_min, wl_max);

    positions[idx] = p;
    directions[idx] = dir;
    polarizations[idx] = pol;
    wavelengths[idx] = wl;
    times[idx] = t0;
    last_hit_triangles[idx] = -1;
    flags[idx] = 0u;
    weights[idx] = 1.0f;
    evidx[idx] = 0u;
}

__global__ void
gen_collimated_beam(int first_photon, int nthreads,
                    float3 origin, float3 dir,
                    float inner_radius, float outer_radius,
                    int has_pol, float3 pol_ref,
                    float wl_min, float wl_max, float t0,
                    unsigned long long seed, unsigned long long id_offset,
                    float3 * __restrict__ positions,
                    float3 * __restrict__ directions,
                    float3 * __restrict__ polarizations,
                    float * __restrict__ wavelengths,
                    float * __restrict__ times,
                    int * __restrict__ last_hit_triangles,
                    unsigned int * __restrict__ flags,
                    float * __restrict__ weights,
                    unsigned int * __restrict__ evidx)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nthreads)
        return;

    int idx = first_photon + tid;
    curandStatePhilox4_32_10_t rng;
    curand_init(seed, id_offset + (unsigned long long)idx, 0ULL, &rng);

    float3 u, v;
    make_orthonormal_basis(dir, u, v);

    float3 p = origin;
    if (outer_radius > 0.0f) {
        float r2_in = inner_radius * inner_radius;
        float r2_out = outer_radius * outer_radius;
        float r = sqrtf(r2_in + curand_uniform(&rng) * (r2_out - r2_in));
        float phi = 2.0f * PI * curand_uniform(&rng);
        p = origin + u * (r * cosf(phi)) + v * (r * sinf(phi));
    }

    float3 pol;
    if (has_pol) {
        pol = pol_ref;
    } else {
        float psi = 2.0f * PI * curand_uniform(&rng);
        pol = u * cosf(psi) + v * sinf(psi);
    }

    float wl = sample_wavelength(&rng, wl_min, wl_max);

    positions[idx] = p;
    directions[idx] = dir;
    polarizations[idx] = pol;
    wavelengths[idx] = wl;
    times[idx] = t0;
    last_hit_triangles[idx] = -1;
    flags[idx] = 0u;
    weights[idx] = 1.0f;
    evidx[idx] = 0u;
}

__global__ void
gen_point_cone(int first_photon, int nthreads,
               float3 origin, float3 axis, float cos_half_angle,
               int has_pol, float3 pol_ref,
               float wl_min, float wl_max, float t0,
               unsigned long long seed, unsigned long long id_offset,
               float3 * __restrict__ positions,
               float3 * __restrict__ directions,
               float3 * __restrict__ polarizations,
               float * __restrict__ wavelengths,
               float * __restrict__ times,
               int * __restrict__ last_hit_triangles,
               unsigned int * __restrict__ flags,
               float * __restrict__ weights,
               unsigned int * __restrict__ evidx)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nthreads)
        return;

    int idx = first_photon + tid;
    curandStatePhilox4_32_10_t rng;
    curand_init(seed, id_offset + (unsigned long long)idx, 0ULL, &rng);

    float3 u, v;
    make_orthonormal_basis(axis, u, v);

    float cos_theta = cos_half_angle + curand_uniform(&rng) * (1.0f - cos_half_angle);
    float sin_theta = sqrtf(fmaxf(0.0f, 1.0f - cos_theta * cos_theta));
    float phi = 2.0f * PI * curand_uniform(&rng);

    float3 dir = axis * cos_theta + u * (sin_theta * cosf(phi)) + v * (sin_theta * sinf(phi));
    dir *= rsqrtf(dot(dir, dir));

    float3 pol = has_pol ? project_polarization(pol_ref, dir, &rng)
                         : random_perp_polarization(&rng, dir);

    float wl = sample_wavelength(&rng, wl_min, wl_max);

    positions[idx] = origin;
    directions[idx] = dir;
    polarizations[idx] = pol;
    wavelengths[idx] = wl;
    times[idx] = t0;
    last_hit_triangles[idx] = -1;
    flags[idx] = 0u;
    weights[idx] = 1.0f;
    evidx[idx] = 0u;
}

} // extern "C"
