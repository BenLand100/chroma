//-*-c-*-

#ifndef __INTERSECT_H__
#define __INTERSECT_H__

#include "linalg.h"
#include "matrix.h"
#include "geometry.h"
#include <float.h>


// INFINITY is already defined elsewhere
#define CHROMA_INFINITY __int_as_float(0x7f800000)
#define CHROMA_EPSILON 1e-6f

/* Watertight ray/triangle intersection (Woop, Benthin, Wald, JCGT 2013).
   If the ray intersects the triangle at distance > `min_t`, set `distance`
   and return true, else return false. `direction` must be normalized to one. */
__device__ bool
intersect_triangle(const float3 &origin, const float3 &direction,
		   const Triangle &triangle, float &distance,
		   float min_t = CHROMA_EPSILON)
{
    float dx = fabsf(direction.x);
    float dy = fabsf(direction.y);
    float dz = fabsf(direction.z);

    int kz;
    if (dx >= dy && dx >= dz)
        kz = 0;
    else if (dy >= dz)
        kz = 1;
    else
        kz = 2;

    int kx = (kz + 1 == 3) ? 0 : kz + 1;
    int ky = (kx + 1 == 3) ? 0 : kx + 1;

    float d_arr[3] = {direction.x, direction.y, direction.z};
    if (d_arr[kz] < 0.0f) {
        int tmp = kx;
        kx = ky;
        ky = tmp;
    }

    float Sz = 1.0f / d_arr[kz];
    float Sx = d_arr[kx] * Sz;
    float Sy = d_arr[ky] * Sz;

    float3 A3 = triangle.v0 - origin;
    float3 B3 = triangle.v1 - origin;
    float3 C3 = triangle.v2 - origin;

    float A[3] = {A3.x, A3.y, A3.z};
    float B[3] = {B3.x, B3.y, B3.z};
    float C[3] = {C3.x, C3.y, C3.z};

    float Ax = __fsub_rn(A[kx], __fmul_rn(Sx, A[kz]));
    float Ay = __fsub_rn(A[ky], __fmul_rn(Sy, A[kz]));
    float Bx = __fsub_rn(B[kx], __fmul_rn(Sx, B[kz]));
    float By = __fsub_rn(B[ky], __fmul_rn(Sy, B[kz]));
    float Cx = __fsub_rn(C[kx], __fmul_rn(Sx, C[kz]));
    float Cy = __fsub_rn(C[ky], __fmul_rn(Sy, C[kz]));

    // Non-contracted IEEE-754 edge functions so shared edges are strictly
    // antisymmetric even when compiled with --use_fast_math.
    float U = __fsub_rn(__fmul_rn(Cx, By), __fmul_rn(Cy, Bx));
    float V = __fsub_rn(__fmul_rn(Ax, Cy), __fmul_rn(Ay, Cx));
    float W = __fsub_rn(__fmul_rn(Bx, Ay), __fmul_rn(By, Ax));

    // Double-precision fallback on exact edge tie for strict watertightness
    if (U == 0.0f || V == 0.0f || W == 0.0f) {
        U = (float)((double)Cx * (double)By - (double)Cy * (double)Bx);
        V = (float)((double)Ax * (double)Cy - (double)Ay * (double)Cx);
        W = (float)((double)Bx * (double)Ay - (double)By * (double)Ax);
    }

    if ((U < 0.0f || V < 0.0f || W < 0.0f) &&
        (U > 0.0f || V > 0.0f || W > 0.0f))
        return false;

    float det = U + V + W;
    if (det == 0.0f)
        return false;

    float Az = Sz * A[kz];
    float Bz = Sz * B[kz];
    float Cz = Sz * C[kz];
    float T = U * Az + V * Bz + W * Cz;

    float t = T / det;
    if (t > min_t && t < CHROMA_INFINITY) {
        distance = t;
        return true;
    }
    return false;
}

/* Tests the intersection between a ray and an axis-aligned box defined by
   an upper and lower bound. If the ray intersects the box, set
   `distance_to_box` to the distance from `origin` to the intersection and
   return true, else return false. `direction` must be normalized to one.

    Source: Optimizing ray tracing for CUDA by Hannu Saransaari
    https://wiki.aalto.fi/download/attachments/40023967/gpgpu.pdf
*/

__device__ bool
intersect_box(const float3 &origin, const float3 &neg_origin_inv_dir, const float3 &inv_dir,
	      const float3 &lower_bound, const float3 &upper_bound,
	      float& distance_to_box, float min_t = 0.0f)
{
	float tmin = min_t, tmax = CHROMA_INFINITY;
	float t0, t1;

	// X
	if (isfinite(inv_dir.x)) {
	  t0 = lower_bound.x * inv_dir.x + neg_origin_inv_dir.x;
	  t1 = upper_bound.x * inv_dir.x + neg_origin_inv_dir.x;
	
	  tmin = fmaxf(tmin, fminf(t0, t1));
	  tmax = fminf(tmax, fmaxf(t0, t1));
	} else if (origin.x < lower_bound.x + min_t || origin.x > upper_bound.x - min_t) {
	  return false;
	}

	// Y
	if (isfinite(inv_dir.y)) {
	  t0 = lower_bound.y * inv_dir.y + neg_origin_inv_dir.y;
	  t1 = upper_bound.y * inv_dir.y + neg_origin_inv_dir.y;
	
	  tmin = fmaxf(tmin, fminf(t0, t1));
	  tmax = fminf(tmax, fmaxf(t0, t1));
	} else if (origin.y < lower_bound.y + min_t || origin.y > upper_bound.y - min_t) {
	  return false;
	}

	// Z
	if (isfinite(inv_dir.z)) {
	  t0 = lower_bound.z * inv_dir.z + neg_origin_inv_dir.z;
	  t1 = upper_bound.z * inv_dir.z + neg_origin_inv_dir.z;
	
	  tmin = fmaxf(tmin, fminf(t0, t1));
	  tmax = fminf(tmax, fmaxf(t0, t1));
	} else if (origin.z < lower_bound.z + min_t || origin.z > upper_bound.z - min_t) {
	  return false;
	}

	float widen = 1e-6f * fmaxf(1.0f, fmaxf(fabsf(tmin), fabsf(tmax)));
	if (tmin > tmax + widen)
		return false;

	distance_to_box = fmaxf(0.0f, tmin - widen);

	return true;
}

#endif
