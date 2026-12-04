#ifndef __PHOTON_H__
#define __PHOTON_H__

#include "stdio.h"
#include "linalg.h"
#include "rotate.h"
#include "random.h"
#include "physical_constants.h"
#include "mesh.h"
#include "geometry.h"
#include "cx.h"

#define WEIGHT_LOWER_THRESHOLD 0.0001f

struct Photon
{
    float3 position;
    float3 direction;
    float3 polarization;
    float wavelength;
    float time;
  
    float weight;
  
    unsigned int history;

    int last_hit_triangle;
    
    unsigned int evidx;
};

struct State
{
    bool inside_to_outside;

    float3 surface_normal;

    float refractive_index1, refractive_index2;
    float group_velocity1;
    float absorption_length;
    float scattering_length;
    float reemission_prob;
    Material *material1;

    int surface_index;

    float distance_to_boundary;
};

enum
{
    NO_HIT           = 0x1 << 0,
    BULK_ABSORB      = 0x1 << 1,
    SURFACE_DETECT   = 0x1 << 2,
    SURFACE_ABSORB   = 0x1 << 3,
    RAYLEIGH_SCATTER = 0x1 << 4,
    REFLECT_DIFFUSE  = 0x1 << 5,
    REFLECT_SPECULAR = 0x1 << 6,
    SURFACE_REEMIT   = 0x1 << 7,
    SURFACE_TRANSMIT = 0x1 << 8,
    BULK_REEMIT      = 0x1 << 9,
    CHERENKOV        = 0x1 << 10,
    SCINTILLATION    = 0x1 << 11,
    ROULETTE_KILL    = 0x1 << 29,
    NAN_ABORT        = 0x1 << 31
}; // processes

enum { BREAK, CONTINUE, PASS }; // return value from propagate_to_boundary

template <typename RNG>
__device__ float3
random_polarization(const float3 &dir, RNG &rng)
{
    float3 ref = (fabsf(dir.z) < 0.9f) ? make_float3(0.0f, 0.0f, 1.0f)
                                       : make_float3(1.0f, 0.0f, 0.0f);
    float3 u = normalize(cross(ref, dir));
    float3 v = cross(dir, u);
    float phi = uniform(&rng, 0.0f, 2.0f * PI);
    float sin_phi, cos_phi;
    sincosf(phi, &sin_phi, &cos_phi);
    return normalize(cos_phi * u + sin_phi * v);
}

__device__ float
get_theta(const float3 &a, const float3 &b)
{
    return acosf(fmaxf(-1.0f,fminf(1.0f,dot(a,b))));
}

__device__ void
fill_state(State &s, Photon &p, Geometry *g)
{
    p.last_hit_triangle = intersect_mesh(p.position, p.direction, g,
                                         s.distance_to_boundary,
                                         p.last_hit_triangle);

    if (p.last_hit_triangle == -1) {
        p.history |= NO_HIT;
        return;
    }

    Triangle t = get_triangle(g, p.last_hit_triangle);

    unsigned int material_code = g->material_codes[p.last_hit_triangle];

    int inner_material_index = (int)(0xFF & (material_code >> 24));
    int outer_material_index = (int)(0xFF & (material_code >> 16));
    unsigned int surface_byte = 0xFF & (material_code >> 8);
    s.surface_index = (surface_byte == 0xFF) ? -1 : (int)surface_byte;

    float3 v01 = t.v1 - t.v0;
    float3 v02 = t.v2 - t.v0;

    float3 geo_normal = normalize(cross(v01, v02));

    Material *material1, *material2;
    if (dot(geo_normal,-p.direction) > 0.0f) {
        // outside to inside
        material1 = g->materials[outer_material_index];
        material2 = g->materials[inner_material_index];

        s.inside_to_outside = false;
    }
    else {
        // inside to outside
        material1 = g->materials[inner_material_index];
        material2 = g->materials[outer_material_index];
        geo_normal = -geo_normal;

        s.inside_to_outside = true;
    }

    s.surface_normal = geo_normal;

    if (g->triangle_normals != NULL) {
        unsigned int base = (unsigned int)p.last_hit_triangle * 3u;
        float3 n0 = g->triangle_normals[base];
        float3 n1 = g->triangle_normals[base + 1u];
        float3 n2 = g->triangle_normals[base + 2u];
        if (dot(n0, n0) > 0.0f || dot(n1, n1) > 0.0f || dot(n2, n2) > 0.0f) {
            float3 hit_pos = p.position + s.distance_to_boundary * p.direction;
            float3 vp = hit_pos - t.v0;
            float d00 = dot(v01, v01);
            float d01 = dot(v01, v02);
            float d11 = dot(v02, v02);
            float d20 = dot(vp, v01);
            float d21 = dot(vp, v02);
            float denom = d00 * d11 - d01 * d01;
            if (fabsf(denom) > 0.0f) {
                float inv_denom = 1.0f / denom;
                float w1 = fminf(1.0f, fmaxf(0.0f, (d11 * d20 - d01 * d21) * inv_denom));
                float w2 = fminf(1.0f, fmaxf(0.0f, (d00 * d21 - d01 * d20) * inv_denom));
                float w0 = fmaxf(0.0f, 1.0f - w1 - w2);
                float3 n_interp = w0 * n0 + w1 * n1 + w2 * n2;
                float n_len = norm(n_interp);
                if (n_len > 1e-6f) {
                    n_interp /= n_len;
                    if (dot(n_interp, geo_normal) < 0.0f)
                        n_interp = -n_interp;
                    if (dot(n_interp, -p.direction) > 1e-6f)
                        s.surface_normal = n_interp;
                }
            }
        }
    }

    s.refractive_index1 = interp_property(material1, p.wavelength,
                                          material1->refractive_index);
    s.refractive_index2 = interp_property(material2, p.wavelength,
                                          material2->refractive_index);
    float dn_dlambda = interp_property_deriv(material1, p.wavelength,
                                             material1->refractive_index);
    float n_group = s.refractive_index1 - p.wavelength * dn_dlambda;
    if (n_group <= 0.0f)
        n_group = s.refractive_index1;
    s.group_velocity1 = SPEED_OF_LIGHT / n_group;
    s.absorption_length = interp_property(material1, p.wavelength,
                                          material1->absorption_length);
    s.scattering_length = interp_property(material1, p.wavelength,
                                          material1->scattering_length);

    s.material1 = material1;
} // fill_state

__device__ float3
pick_new_direction(float3 axis, float theta, float phi)
{
    // Taken from SNOMAN rayscatter.for
    float cos_theta, sin_theta;
    sincosf(theta, &sin_theta, &cos_theta);
    float cos_phi, sin_phi;
    sincosf(phi, &sin_phi, &cos_phi);
        
    float sin_axis_theta = sqrtf(fmaxf(0.0f, 1.0f - axis.z*axis.z));
    float cos_axis_phi, sin_axis_phi;
        
    if (isnan(sin_axis_theta) || sin_axis_theta < 0.00001f) {
        cos_axis_phi = 1.0f;
        sin_axis_phi = 0.0f;
    }
    else {
        cos_axis_phi = axis.x / sin_axis_theta;
        sin_axis_phi = axis.y / sin_axis_theta;
    }

    float dirx = cos_theta*axis.x +
        sin_theta*(axis.z*cos_phi*cos_axis_phi - sin_phi*sin_axis_phi);
    float diry = cos_theta*axis.y +
        sin_theta*(cos_phi*axis.z*sin_axis_phi + sin_phi*cos_axis_phi);
    float dirz = cos_theta*axis.z - sin_theta*cos_phi*sin_axis_theta;

    return make_float3(dirx, diry, dirz);
}

template <typename RNG>
__device__ void
rayleigh_scatter(Photon &p, RNG &rng)
{
    float cos_theta = 2.0f*cosf((acosf(1.0f - 2.0f*curand_uniform(&rng))-2*PI)/3.0f);
    if (cos_theta > 1.0f)
        cos_theta = 1.0f;
    else if (cos_theta < -1.0f)
        cos_theta = -1.0f;

    float theta = acosf(cos_theta);
    float phi = uniform(&rng, 0.0f, 2.0f * PI);

    p.direction = pick_new_direction(p.polarization, theta, phi);

    if (1.0f - fabsf(cos_theta) < 1e-6f) {
        p.polarization = pick_new_direction(p.polarization, PI/2.0f, phi);
    }
    else {
        // linear combination of old polarization and new direction
        p.polarization = p.polarization - cos_theta * p.direction;
    }

    p.direction /= norm(p.direction);
    p.polarization /= norm(p.polarization);
} // scatter

template <typename RNG>
__device__
int propagate_to_boundary(Photon &p, State &s, RNG &rng,
                          bool use_weights=false, int scatter_first=0)
{
    float absorption_distance = -s.absorption_length*logf(curand_uniform(&rng));
    float scattering_distance = -s.scattering_length*logf(curand_uniform(&rng));

    if (use_weights && p.weight > WEIGHT_LOWER_THRESHOLD) // Prevent absorption
        absorption_distance = 1e30f;
    else
        use_weights = false;

    if (scatter_first == 1) {
        // Force scatter via exact truncated exponential
        float scatter_prob = 1.0f - expf(-s.distance_to_boundary/s.scattering_length);

        if (scatter_prob > WEIGHT_LOWER_THRESHOLD) {
            float u = curand_uniform(&rng);
            scattering_distance = -s.scattering_length * logf(fmaxf(1e-30f, 1.0f - u * scatter_prob));
            if (scattering_distance > s.distance_to_boundary)
                scattering_distance = s.distance_to_boundary;
            p.weight *= scatter_prob;
        }

    } else if (scatter_first == -1) {
        // Prevent scatter
        float no_scatter_prob = expf(-s.distance_to_boundary/s.scattering_length);

        if (no_scatter_prob > WEIGHT_LOWER_THRESHOLD) {
            scattering_distance = CHROMA_INFINITY;
            p.weight *= no_scatter_prob;
        }
    }

    if (absorption_distance <= scattering_distance) {
        if (absorption_distance <= s.distance_to_boundary) {
            p.time += absorption_distance/s.group_velocity1;
            p.position += absorption_distance*p.direction;
            
            if (s.material1->num_comp == 0) {
                p.last_hit_triangle = -1;
                p.history |= BULK_ABSORB;
                return BREAK;
            }
            
            float uniform_sample_comp = curand_uniform(&rng);
            float prob = 0.0f;
            int comp;
            for (comp = 0; ; comp++) {
                float comp_abs = interp_property(s.material1, p.wavelength, s.material1->comp_absorption_length[comp]);
                prob += s.absorption_length/comp_abs;
                if (uniform_sample_comp < prob or comp+1 == s.material1->num_comp) break;
            }
            
            float uniform_sample_reemit = curand_uniform(&rng);
            float comp_reemit_prob = interp_property(s.material1, p.wavelength, s.material1->comp_reemission_prob[comp]);
            if (uniform_sample_reemit < comp_reemit_prob) {
                p.wavelength = sample_cdf(&rng, s.material1->wavelength_n, 
                                          s.material1->wavelength_start,
                                          s.material1->wavelength_step,
                                          s.material1->comp_reemission_wvl_cdf[comp]);
                p.time += sample_cdf(&rng, s.material1->time_n, 
                                          s.material1->time_start,
                                          s.material1->time_step,
                                          s.material1->comp_reemission_time_cdf[comp]);
                p.direction = uniform_sphere(&rng);
                p.polarization = random_polarization(p.direction, rng);
                p.last_hit_triangle = -1;
                p.history |= BULK_REEMIT;
                return CONTINUE;
            } // photon is reemitted isotropically
            else {
                p.last_hit_triangle = -1;
                p.history |= BULK_ABSORB;
                return BREAK;
            } // photon is absorbed in material1
        }
    }
    else {
        if (scattering_distance <= s.distance_to_boundary) {

            // Scale weight by absorption probability along this distance
            if (use_weights)
                p.weight *= expf(-scattering_distance/s.absorption_length);

            p.time += scattering_distance/s.group_velocity1;
            p.position += scattering_distance*p.direction;

            rayleigh_scatter(p, rng);

            p.history |= RAYLEIGH_SCATTER;

            p.last_hit_triangle = -1;

            return CONTINUE;
        } // photon is scattered in material1
    } // if scattering_distance < absorption_distance

    // Scale weight by absorption probability along this distance
    if (use_weights)
        p.weight *= expf(-s.distance_to_boundary/s.absorption_length);

    p.position += s.distance_to_boundary*p.direction;
    p.time += s.distance_to_boundary/s.group_velocity1;

    return PASS;

} // propagate_to_boundary

template <typename RNG>
__noinline__ __device__ void
propagate_at_boundary(Photon &p, State &s, RNG &rng)
{
    float n1 = s.refractive_index1;
    float n2 = s.refractive_index2;
    float cos_i = fmaxf(0.0f, fminf(1.0f, dot(s.surface_normal, -p.direction)));

    if (n1 == n2) {
        // Virtual boundary: transmit with exact unchanged direction and polarization
        return;
    }

    float eta = n1 / n2;
    float sin2_i = fmaxf(0.0f, 1.0f - cos_i * cos_i);
    float sin2_t = eta * eta * sin2_i;

    // Total internal reflection
    if (sin2_t >= 1.0f) {
        p.direction = normalize(p.direction + 2.0f * cos_i * s.surface_normal);
        p.polarization = normalize(p.polarization - 2.0f * dot(p.polarization, s.surface_normal) * s.surface_normal);
        p.history |= REFLECT_SPECULAR;
        return;
    }

    float cos_t = sqrtf(1.0f - sin2_t);

    // Orthonormal s/p basis for the plane of incidence
    float3 s_vec = cross(p.direction, s.surface_normal);
    float s_len = norm(s_vec);
    if (s_len < 1e-6f)
        s_vec = p.polarization;
    else
        s_vec /= s_len;
    float3 p_in = normalize(cross(s_vec, p.direction));

    float E_s = dot(p.polarization, s_vec);
    float E_p = dot(p.polarization, p_in);

    // Algebraic Fresnel amplitude coefficients
    float denom_s = n1 * cos_i + n2 * cos_t;
    float denom_p = n2 * cos_i + n1 * cos_t;
    float rs = (denom_s > 0.0f) ? (n1 * cos_i - n2 * cos_t) / denom_s : -1.0f;
    float rp = (denom_p > 0.0f) ? (n2 * cos_i - n1 * cos_t) / denom_p : 1.0f;
    float ts = (denom_s > 0.0f) ? (2.0f * n1 * cos_i) / denom_s : 0.0f;
    float tp = (denom_p > 0.0f) ? (2.0f * n1 * cos_i) / denom_p : 0.0f;

    float R = E_s * E_s * rs * rs + E_p * E_p * rp * rp;

    if (curand_uniform(&rng) < R) {
        float3 d_refl = normalize(p.direction + 2.0f * cos_i * s.surface_normal);
        float3 p_refl = normalize(cross(s_vec, d_refl));
        float3 E_out = (rs * E_s) * s_vec + (rp * E_p) * p_refl;
        float E_len = norm(E_out);
        p.direction = d_refl;
        p.polarization = (E_len > 0.0f) ? (E_out / E_len) : s_vec;
        p.history |= REFLECT_SPECULAR;
    }
    else {
        float3 d_trans = normalize(eta * p.direction + (eta * cos_i - cos_t) * s.surface_normal);
        float3 p_trans = normalize(cross(s_vec, d_trans));
        float3 E_out = (ts * E_s) * s_vec + (tp * E_p) * p_trans;
        float E_len = norm(E_out);
        p.direction = d_trans;
        p.polarization = (E_len > 0.0f) ? (E_out / E_len) : s_vec;
    }

} // propagate_at_boundary

__device__ int
propagate_at_specular_reflector(Photon &p, State &s)
{
    p.direction = normalize(p.direction - 2.0f * dot(p.direction, s.surface_normal) * s.surface_normal);
    p.polarization = normalize(p.polarization - 2.0f * dot(p.polarization, s.surface_normal) * s.surface_normal);

    p.history |= REFLECT_SPECULAR;

    return CONTINUE;
} // propagate_at_specular_reflector

template <typename RNG>
__device__ int
propagate_at_diffuse_reflector(Photon &p, State &s, RNG &rng)
{
    float3 n = s.surface_normal;
    float3 ref = (fabsf(n.z) < 0.9f) ? make_float3(0.0f, 0.0f, 1.0f)
                                     : make_float3(1.0f, 0.0f, 0.0f);
    float3 u = normalize(cross(ref, n));
    float3 v = cross(n, u);

    float r2 = curand_uniform(&rng);
    float cos_theta = sqrtf(r2);
    float sin_theta = sqrtf(fmaxf(0.0f, 1.0f - r2));
    float phi = uniform(&rng, 0.0f, 2.0f * PI);
    float sin_phi, cos_phi;
    sincosf(phi, &sin_phi, &cos_phi);

    p.direction = normalize(sin_theta * (cos_phi * u + sin_phi * v) + cos_theta * n);
    p.polarization = random_polarization(p.direction, rng);

    p.history |= REFLECT_DIFFUSE;

    return CONTINUE;
} // propagate_at_diffuse_reflector

template <typename RNG>
__device__ int
propagate_complex(Photon &p, State &s, RNG &rng, Surface* surface, bool use_weights=false)
{
    float detect = interp_property(surface, p.wavelength, surface->detect);
    float reflect_specular = interp_property(surface, p.wavelength, surface->reflect_specular);
    float reflect_diffuse = interp_property(surface, p.wavelength, surface->reflect_diffuse);
    float n2_eta = interp_property(surface, p.wavelength, surface->eta);
    float n2_k = interp_property(surface, p.wavelength, surface->k);

    // thin film optical model, adapted from RAT PMT optical model by P. Jones
    cuFloatComplex n1 = make_cuFloatComplex(s.refractive_index1, 0.0f);
    cuFloatComplex n2 = make_cuFloatComplex(n2_eta, n2_k);
    cuFloatComplex n3 = make_cuFloatComplex(s.refractive_index2, 0.0f);

    float cos_t1 = fmaxf(0.0f, fminf(1.0f, fabsf(dot(p.direction, s.surface_normal))));
    float theta = acosf(cos_t1);

    cuFloatComplex cos1 = make_cuFloatComplex(cos_t1, 0.0f);
    cuFloatComplex sin1 = make_cuFloatComplex(sqrtf(fmaxf(0.0f, 1.0f - cos_t1 * cos_t1)), 0.0f);

    float e = 2.0f * PI * surface->thickness / p.wavelength;
    cuFloatComplex ratio13sin = cuCmulf(cuCmulf(cuCdivf(n1, n3), cuCdivf(n1, n3)), cuCmulf(sin1, sin1));
    cuFloatComplex cos3 = cuCsqrtf(cuCsubf(make_cuFloatComplex(1.0f,0.0f), ratio13sin));
    cuFloatComplex ratio12sin = cuCmulf(cuCmulf(cuCdivf(n1, n2), cuCdivf(n1, n2)), cuCmulf(sin1, sin1));
    cuFloatComplex cos2 = cuCsqrtf(cuCsubf(make_cuFloatComplex(1.0f,0.0f), ratio12sin));
    float u = cuCrealf(cuCmulf(n2, cos2));
    float v = cuCimagf(cuCmulf(n2, cos2));
    float film_atten = 2.0f * v * e;

    // s polarization
    cuFloatComplex s_n1c1 = cuCmulf(n1, cos1);
    cuFloatComplex s_n2c2 = cuCmulf(n2, cos2);
    cuFloatComplex s_n3c3 = cuCmulf(n3, cos3);
    cuFloatComplex s_r12 = cuCdivf(cuCsubf(s_n1c1, s_n2c2), cuCaddf(s_n1c1, s_n2c2));
    cuFloatComplex s_r23 = cuCdivf(cuCsubf(s_n2c2, s_n3c3), cuCaddf(s_n2c2, s_n3c3));
    cuFloatComplex s_t12 = cuCdivf(cuCmulf(make_cuFloatComplex(2.0f,0.0f), s_n1c1), cuCaddf(s_n1c1, s_n2c2));
    cuFloatComplex s_t23 = cuCdivf(cuCmulf(make_cuFloatComplex(2.0f,0.0f), s_n2c2), cuCaddf(s_n2c2, s_n3c3));
    float s_g_re = (cos_t1 > 1e-6f) ? cuCrealf(cuCdivf(s_n3c3, s_n1c1)) : 0.0f;

    float s_abs_r12 = cuCabsf(s_r12);
    float s_abs_r23 = cuCabsf(s_r23);
    float s_abs_t12 = cuCabsf(s_t12);
    float s_abs_t23 = cuCabsf(s_t23);
    float s_arg_r12 = cuCargf(s_r12);
    float s_arg_r23 = cuCargf(s_r23);

    float s_r, s_t;
    if (film_atten > 80.0f) {
        s_r = s_abs_r12 * s_abs_r12;
        s_t = 0.0f;
    } else {
        float s_exp1 = expf(film_atten);
        float s_exp2 = 1.0f / s_exp1;
        float s_denom = s_exp1 +
                        s_abs_r12 * s_abs_r12 * s_abs_r23 * s_abs_r23 * s_exp2 +
                        2.0f * s_abs_r12 * s_abs_r23 * cosf(s_arg_r23 + s_arg_r12 + 2.0f * u * e);
        s_r = (s_abs_r12 * s_abs_r12 * s_exp1 + s_abs_r23 * s_abs_r23 * s_exp2 +
               2.0f * s_abs_r12 * s_abs_r23 * cosf(s_arg_r23 - s_arg_r12 + 2.0f * u * e)) / s_denom;
        s_t = (s_g_re * s_abs_t12 * s_abs_t12 * s_abs_t23 * s_abs_t23) / s_denom;
    }

    // p polarization
    cuFloatComplex p_n2c1 = cuCmulf(n2, cos1);
    cuFloatComplex p_n3c2 = cuCmulf(n3, cos2);
    cuFloatComplex p_n2c3 = cuCmulf(n2, cos3);
    cuFloatComplex p_n1c2 = cuCmulf(n1, cos2);
    cuFloatComplex p_r12 = cuCdivf(cuCsubf(p_n2c1, p_n1c2), cuCaddf(p_n2c1, p_n1c2));
    cuFloatComplex p_r23 = cuCdivf(cuCsubf(p_n3c2, p_n2c3), cuCaddf(p_n3c2, p_n2c3));
    cuFloatComplex p_t12 = cuCdivf(cuCmulf(cuCmulf(make_cuFloatComplex(2.0f,0.0f), n1), cos1), cuCaddf(p_n2c1, p_n1c2));
    cuFloatComplex p_t23 = cuCdivf(cuCmulf(cuCmulf(make_cuFloatComplex(2.0f,0.0f), n2), cos2), cuCaddf(p_n3c2, p_n2c3));
    float p_g_re = (cos_t1 > 1e-6f) ? cuCrealf(cuCdivf(cuCmulf(n3, cos3), cuCmulf(n1, cos1))) : 0.0f;

    float p_abs_r12 = cuCabsf(p_r12);
    float p_abs_r23 = cuCabsf(p_r23);
    float p_abs_t12 = cuCabsf(p_t12);
    float p_abs_t23 = cuCabsf(p_t23);
    float p_arg_r12 = cuCargf(p_r12);
    float p_arg_r23 = cuCargf(p_r23);

    float p_r, p_t;
    if (film_atten > 80.0f) {
        p_r = p_abs_r12 * p_abs_r12;
        p_t = 0.0f;
    } else {
        float p_exp1 = expf(film_atten);
        float p_exp2 = 1.0f / p_exp1;
        float p_denom = p_exp1 +
                        p_abs_r12 * p_abs_r12 * p_abs_r23 * p_abs_r23 * p_exp2 +
                        2.0f * p_abs_r12 * p_abs_r23 * cosf(p_arg_r23 + p_arg_r12 + 2.0f * u * e);
        p_r = (p_abs_r12 * p_abs_r12 * p_exp1 + p_abs_r23 * p_abs_r23 * p_exp2 +
               2.0f * p_abs_r12 * p_abs_r23 * cosf(p_arg_r23 - p_arg_r12 + 2.0f * u * e)) / p_denom;
        p_t = (p_g_re * p_abs_t12 * p_abs_t12 * p_abs_t23 * p_abs_t23) / p_denom;
    }

    // calculate s polarization fraction
    float eta = s.refractive_index1 / s.refractive_index2;
    float sin2_t = eta * eta * fmaxf(0.0f, 1.0f - cos_t1 * cos_t1);

    float3 incident_plane_normal = cross(p.direction, s.surface_normal);
    float incident_plane_normal_length = norm(incident_plane_normal);

    if (incident_plane_normal_length < 1e-6f)
        incident_plane_normal = p.polarization;
    else
        incident_plane_normal /= incident_plane_normal_length;
    float3 p_in = normalize(cross(incident_plane_normal, p.direction));

    float E_s = dot(p.polarization, incident_plane_normal);
    float E_p = dot(p.polarization, p_in);
    float normal_probability = E_s * E_s; // i.e. s polarization fraction

    float transmit = normal_probability * s_t + (1.0f - normal_probability) * p_t;
    if (!surface->transmissive || sin2_t >= 1.0f)
        transmit = 0.0f;

    float reflect = normal_probability * s_r + (1.0f - normal_probability) * p_r;
    float absorb = fmaxf(0.0f, 1.0f - transmit - reflect);
    float p_detect = absorb * detect;

    if (use_weights && p_detect > 0.0f) {
        p.history |= SURFACE_DETECT;
        p.weight *= p_detect;
        return BREAK;
    }

    if (use_weights && p.weight > WEIGHT_LOWER_THRESHOLD && absorb < (1.0f - WEIGHT_LOWER_THRESHOLD)) {
        // Prevent absorption and reweight accordingly
        float survive = 1.0f - absorb;
        absorb = 0.0f;
        p.weight *= survive;
        reflect /= survive;
        transmit /= survive;
    }

    float uniform_sample = curand_uniform(&rng);

    if (uniform_sample < absorb) {
        // detection probability is conditional on absorption here
        float uniform_sample_detect = curand_uniform(&rng);
        if (uniform_sample_detect < detect)
            p.history |= SURFACE_DETECT;
        else
            p.history |= SURFACE_ABSORB;

        return BREAK;
    }
    else if (uniform_sample < absorb + reflect || !surface->transmissive || sin2_t >= 1.0f) {
        // reflect, specularly (default) or diffusely
        float uniform_sample_reflect = curand_uniform(&rng);
        if (uniform_sample_reflect < reflect_diffuse)
            return propagate_at_diffuse_reflector(p, s, rng);
        else
            return propagate_at_specular_reflector(p, s);
    }
    else {
        // refract and transmit, preserving s/p polarization components
        float cos_t3 = sqrtf(fmaxf(0.0f, 1.0f - sin2_t));
        float3 d_trans = normalize(eta * p.direction + (eta * cos_t1 - cos_t3) * s.surface_normal);
        float3 p_trans = normalize(cross(incident_plane_normal, d_trans));
        float3 E_out = (sqrtf(fmaxf(0.0f, s_t)) * E_s) * incident_plane_normal
                     + (sqrtf(fmaxf(0.0f, p_t)) * E_p) * p_trans;
        float E_len = norm(E_out);
        p.direction = d_trans;
        p.polarization = (E_len > 0.0f) ? (E_out / E_len) : incident_plane_normal;
        p.history |= SURFACE_TRANSMIT;
        return CONTINUE;
    }
} // propagate_complex

template <typename RNG>
__device__ int
propagate_at_wls(Photon &p, State &s, RNG &rng, Surface *surface, bool use_weights=false)
{
    float absorb = interp_property(surface, p.wavelength, surface->absorb);
    float reflect_specular = interp_property(surface, p.wavelength, surface->reflect_specular);
    float reflect_diffuse = interp_property(surface, p.wavelength, surface->reflect_diffuse);
    float reemit = interp_property(surface, p.wavelength, surface->reemit);

    float uniform_sample = curand_uniform(&rng);

    float true_absorb = absorb * (1.0f - reemit);
    if (use_weights && p.weight > WEIGHT_LOWER_THRESHOLD && true_absorb < (1.0f - WEIGHT_LOWER_THRESHOLD)) {
        // Prevent non-reemitted absorption while preserving WLS reemission
        float survive = 1.0f - true_absorb;
        p.weight *= survive;
        float wls_reemit_prob = (absorb * reemit) / survive;
        reflect_diffuse /= survive;
        reflect_specular /= survive;
        if (uniform_sample < wls_reemit_prob) {
            p.history |= SURFACE_REEMIT;
            p.wavelength = sample_cdf(&rng, surface->wavelength_n, surface->wavelength_start, surface->wavelength_step, surface->reemission_cdf);
            p.direction = uniform_sphere(&rng);
            p.polarization = random_polarization(p.direction, rng);
            return CONTINUE;
        }
        uniform_sample -= wls_reemit_prob;
        absorb = 0.0f;
    }

    if (uniform_sample < absorb) {
        float uniform_sample_reemit = curand_uniform(&rng);
        if (uniform_sample_reemit < reemit) {
            p.history |= SURFACE_REEMIT;
            p.wavelength = sample_cdf(&rng, surface->wavelength_n, surface->wavelength_start, surface->wavelength_step, surface->reemission_cdf);
            p.direction = uniform_sphere(&rng);
            p.polarization = random_polarization(p.direction, rng);
            return CONTINUE;
        } else {
          p.history |= SURFACE_ABSORB;
          return BREAK;
        }
    }
    else if (uniform_sample < absorb + reflect_specular + reflect_diffuse) {
        // choose how to reflect, defaulting to diffuse
        float uniform_sample_reflect = curand_uniform(&rng) * (reflect_specular + reflect_diffuse);
        if (uniform_sample_reflect < reflect_specular)
            return propagate_at_specular_reflector(p, s);
        else
            return propagate_at_diffuse_reflector(p, s, rng);
    }
    else {
        p.history |= SURFACE_TRANSMIT;
        return PASS;
    }
} // propagate_at_wls


__device__ int
refract_at_boundary(Photon &p, State &s)
{
    float n1 = s.refractive_index1;
    float n2 = s.refractive_index2;
    if (n1 == n2) {
        p.history |= SURFACE_TRANSMIT;
        return CONTINUE;
    }

    float cos_i = fmaxf(0.0f, fminf(1.0f, dot(s.surface_normal, -p.direction)));
    float eta = n1 / n2;
    float sin2_i = fmaxf(0.0f, 1.0f - cos_i * cos_i);
    float sin2_t = eta * eta * sin2_i;

    if (sin2_t >= 1.0f) {
        p.direction = normalize(p.direction + 2.0f * cos_i * s.surface_normal);
        p.polarization = normalize(p.polarization - 2.0f * dot(p.polarization, s.surface_normal) * s.surface_normal);
        p.history |= REFLECT_SPECULAR;
        return CONTINUE;
    }

    float cos_t = sqrtf(1.0f - sin2_t);
    float3 s_vec = cross(p.direction, s.surface_normal);
    float s_len = norm(s_vec);
    if (s_len < 1e-6f)
        s_vec = p.polarization;
    else
        s_vec /= s_len;
    float3 p_in = normalize(cross(s_vec, p.direction));
    float E_s = dot(p.polarization, s_vec);
    float E_p = dot(p.polarization, p_in);

    float denom_s = n1 * cos_i + n2 * cos_t;
    float denom_p = n2 * cos_i + n1 * cos_t;
    float ts = (denom_s > 0.0f) ? (2.0f * n1 * cos_i) / denom_s : 0.0f;
    float tp = (denom_p > 0.0f) ? (2.0f * n1 * cos_i) / denom_p : 0.0f;

    float3 d_trans = normalize(eta * p.direction + (eta * cos_i - cos_t) * s.surface_normal);
    float3 p_trans = normalize(cross(s_vec, d_trans));
    float3 E_out = (ts * E_s) * s_vec + (tp * E_p) * p_trans;
    float E_len = norm(E_out);
    p.direction = d_trans;
    p.polarization = (E_len > 0.0f) ? (E_out / E_len) : s_vec;
    p.history |= SURFACE_TRANSMIT;
    return CONTINUE;
}

template <typename RNG>
__noinline__ __device__ int
propagate_at_dichroic(Photon &p, State &s, RNG &rng, Surface *surface, bool use_weights=false)
{
    float incident_angle = get_theta(s.surface_normal, -p.direction);
    
    const DichroicProps *props = surface->dichroic_props;
    float reflect_prob, transmit_prob;
    if (props->nangles <= 1) {
        reflect_prob = interp_property(surface, p.wavelength, props->dichroic_reflect[0]);
        transmit_prob = interp_property(surface, p.wavelength, props->dichroic_transmit[0]);
    } else {
        float idx = interp_idx(incident_angle, props->nangles, props->angles);
        unsigned int iidx = min((unsigned int)idx, props->nangles - 2);
        float frac = fmaxf(0.0f, fminf(1.0f, idx - (float)iidx));

        float reflect_prob_low = interp_property(surface, p.wavelength, props->dichroic_reflect[iidx]);
        float reflect_prob_high = interp_property(surface, p.wavelength, props->dichroic_reflect[iidx+1]);
        float transmit_prob_low = interp_property(surface, p.wavelength, props->dichroic_transmit[iidx]);
        float transmit_prob_high = interp_property(surface, p.wavelength, props->dichroic_transmit[iidx+1]);

        reflect_prob = reflect_prob_low + (reflect_prob_high - reflect_prob_low) * frac;
        transmit_prob = transmit_prob_low + (transmit_prob_high - transmit_prob_low) * frac;
    }
    
    float uniform_sample = curand_uniform(&rng);
    if ((uniform_sample < reflect_prob)) {
        return propagate_at_specular_reflector(p, s);
    }
    else if (uniform_sample < transmit_prob+reflect_prob) {
        if (surface->transmissive)
            return refract_at_boundary(p, s);
        p.history |= SURFACE_TRANSMIT;
        return PASS;
    }
    else {
        p.history |= SURFACE_ABSORB;
        return BREAK;
    }

} // propagate_at_dichroic

template <typename RNG>
__device__ int
propagate_at_surface(Photon &p, State &s, RNG &rng, Geometry *geometry,
                     bool use_weights=false)
{
    Surface *surface = geometry->surfaces[s.surface_index];

    if (surface->model == SURFACE_COMPLEX)
        return propagate_complex(p, s, rng, surface, use_weights);
    else if (surface->model == SURFACE_WLS)
        return propagate_at_wls(p, s, rng, surface, use_weights);
    else if (surface->model == SURFACE_DICHROIC)
        return propagate_at_dichroic(p, s, rng, surface, use_weights);
    else {
        // use default surface model: do a combination of specular and
        // diffuse reflection, detection, and absorption based on relative
        // probabilties

        // since the surface properties are interpolated linearly, we are
        // guaranteed that they still sum to 1.0.
        float detect = interp_property(surface, p.wavelength, surface->detect);
        float absorb = interp_property(surface, p.wavelength, surface->absorb);
        float reflect_diffuse = interp_property(surface, p.wavelength, surface->reflect_diffuse);
        float reflect_specular = interp_property(surface, p.wavelength, surface->reflect_specular);

        float uniform_sample = curand_uniform(&rng);

        if (use_weights && p.weight > WEIGHT_LOWER_THRESHOLD 
            && absorb < (1.0f - WEIGHT_LOWER_THRESHOLD)) {
            // Prevent absorption and reweight accordingly
            float survive = 1.0f - absorb;
            absorb = 0.0f;
            p.weight *= survive;

            // Renormalize remaining probabilities
            detect /= survive;
            reflect_diffuse /= survive;
            reflect_specular /= survive;
        }

        if (use_weights && detect > 0.0f) {
            p.history |= SURFACE_DETECT;
            p.weight *= detect;
            return BREAK;
        }

        if (uniform_sample < absorb) {
            p.history |= SURFACE_ABSORB;
            return BREAK;
        }
        else if (uniform_sample < absorb + detect) {
            p.history |= SURFACE_DETECT;
            return BREAK;
        }
        else if (uniform_sample < absorb + detect + reflect_diffuse)
            return propagate_at_diffuse_reflector(p, s, rng);
        else if (uniform_sample < absorb + detect + reflect_diffuse + reflect_specular)
            return propagate_at_specular_reflector(p, s);
        else
            return PASS;
    }

} // propagate_at_surface

#endif

