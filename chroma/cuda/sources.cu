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

__device__ __forceinline__ float
sample_wavelength_spec(curandStatePhilox4_32_10_t *rng,
                       float wl_min, float wl_max,
                       int n_spec,
                       const float * __restrict__ spec_wl,
                       const float * __restrict__ spec_cdf)
{
    if (n_spec <= 0 || spec_wl == NULL || spec_cdf == NULL)
        return sample_wavelength(rng, wl_min, wl_max);
    if (n_spec == 1)
        return spec_wl[0];

    float u = curand_uniform(rng);
    int lo = 0;
    int hi = n_spec - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (spec_cdf[mid] < u)
            lo = mid + 1;
        else
            hi = mid;
    }
    if (lo == 0)
        return spec_wl[0];
    float c0 = spec_cdf[lo - 1];
    float c1 = spec_cdf[lo];
    float dc = c1 - c0;
    if (dc <= 1e-12f)
        return spec_wl[lo];
    float frac = fminf(1.0f, fmaxf(0.0f, (u - c0) / dc));
    return spec_wl[lo - 1] + frac * (spec_wl[lo] - spec_wl[lo - 1]);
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

__global__ void
gen_collimated_star_field(int first_photon, int nthreads,
                          float3 origin, float3 axis,
                          float inner_radius, float outer_radius,
                          int n_stars,
                          const float3 * __restrict__ star_dirs,
                          const float * __restrict__ star_cdf,
                          const float * __restrict__ star_wls,
                          int has_star_wls,
                          float wl_min, float wl_max,
                          int n_spec,
                          const float * __restrict__ spec_wl,
                          const float * __restrict__ spec_cdf,
                          float t0,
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

    // Pick star according to cumulative flux CDF
    int star_idx = 0;
    if (n_stars > 1) {
        float u_star = curand_uniform(&rng);
        int lo = 0;
        int hi = n_stars - 1;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (star_cdf[mid] < u_star)
                lo = mid + 1;
            else
                hi = mid;
        }
        star_idx = lo;
    }

    float3 dir = star_dirs[star_idx];

    // Uniform position on circular/annular entrance aperture perpendicular to axis
    float3 u_ax, v_ax;
    make_orthonormal_basis(axis, u_ax, v_ax);
    float3 p = origin;
    if (outer_radius > 0.0f) {
        float r2_in = inner_radius * inner_radius;
        float r2_out = outer_radius * outer_radius;
        float r = sqrtf(r2_in + curand_uniform(&rng) * (r2_out - r2_in));
        float phi = 2.0f * PI * curand_uniform(&rng);
        p = origin + u_ax * (r * cosf(phi)) + v_ax * (r * sinf(phi));
    }

    float3 pol = random_perp_polarization(&rng, dir);
    float wl = has_star_wls
        ? star_wls[star_idx]
        : sample_wavelength_spec(&rng, wl_min, wl_max, n_spec, spec_wl, spec_cdf);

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
gen_flat_field_aperture(int first_photon, int nthreads,
                        float3 origin, float3 axis,
                        float inner_radius, float outer_radius,
                        float sin2_min, float sin2_max,
                        float cos_max, float cos_min,
                        int lambertian,
                        float wl_min, float wl_max,
                        int n_spec,
                        const float * __restrict__ spec_wl,
                        const float * __restrict__ spec_cdf,
                        float t0,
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

    float3 u_ax, v_ax;
    make_orthonormal_basis(axis, u_ax, v_ax);

    // Uniform position on circular/annular aperture
    float3 p = origin;
    if (outer_radius > 0.0f) {
        float r2_in = inner_radius * inner_radius;
        float r2_out = outer_radius * outer_radius;
        float r = sqrtf(r2_in + curand_uniform(&rng) * (r2_out - r2_in));
        float phi_pos = 2.0f * PI * curand_uniform(&rng);
        p = origin + u_ax * (r * cosf(phi_pos)) + v_ax * (r * sinf(phi_pos));
    }

    // Angular direction within [min_half_angle, half_angle]
    float cos_theta, sin_theta;
    if (lambertian) {
        float sin2_t = sin2_min + curand_uniform(&rng) * (sin2_max - sin2_min);
        sin_theta = sqrtf(fmaxf(0.0f, sin2_t));
        cos_theta = sqrtf(fmaxf(0.0f, 1.0f - sin2_t));
    } else {
        cos_theta = cos_max + curand_uniform(&rng) * (cos_min - cos_max);
        sin_theta = sqrtf(fmaxf(0.0f, 1.0f - cos_theta * cos_theta));
    }
    float phi_dir = 2.0f * PI * curand_uniform(&rng);
    float3 dir = axis * cos_theta + u_ax * (sin_theta * cosf(phi_dir)) + v_ax * (sin_theta * sinf(phi_dir));
    dir *= rsqrtf(dot(dir, dir));

    float3 pol = random_perp_polarization(&rng, dir);
    float wl = sample_wavelength_spec(&rng, wl_min, wl_max, n_spec, spec_wl, spec_cdf);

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

} // extern "C"
