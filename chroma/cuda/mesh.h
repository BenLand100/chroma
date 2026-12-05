#ifndef __MESH_H__
#define __MESH_H__

#include "intersect.h"
#include "geometry.h"

#include "stdio.h"

#define STACK_SIZE 128
#define SAH_STACK_SIZE 48

/* Tests the intersection between a ray and a node in the bounding volume
   hierarchy. If the ray intersects the bounding volume and `min_distance`
   is less than zero or the distance from `origin` to the intersection is
   less than `min_distance`, return true, else return false. */
__device__ bool
intersect_node(const float3 &origin, const float3 &neg_origin_inv_dir, const float3 &inv_dir,
	       Geometry *g, const Node &node, const float min_distance=-1.0f,
	       const float box_min_t=0.0f)
{
    float distance_to_box;

    if (intersect_box(origin, neg_origin_inv_dir, inv_dir, node.lower, node.upper,
		      distance_to_box, box_min_t)) {
	if (min_distance < 0.0f)
	    return true;

	if (distance_to_box > min_distance)
	    return false;

	return true;
    }
    else {
	return false;
    }
}

__device__ __forceinline__ void
test_mesh_triangle(const float3 &origin, const float3 &direction, Geometry *g,
		   unsigned int tri_id, int last_hit_triangle,
		   unsigned int last_code, int current_mat,
		   float plane_tol, float coplanar_tol,
		   int &triangle_index, float &min_distance)
{
    if ((int)tri_id == last_hit_triangle)
	return;

    float distance;
    Triangle t = get_triangle(g, tri_id);
    unsigned int cand_code = g->material_codes[tri_id];
    bool same_code = (last_hit_triangle != -1 && cand_code == last_code);
    bool allow_coplanar = (last_hit_triangle != -1 && !same_code);
    float tri_min_t = allow_coplanar ? -coplanar_tol : CHROMA_EPSILON;
    if (intersect_triangle(origin, direction, t, distance, tri_min_t)) {
	if (same_code && distance <= coplanar_tol) {
	    // Reject curved-mesh seam double-hits where a ray leaving last_hit_triangle
	    // into current_mat grazes an adjacent triangle on the same surface from the
	    // wrong medium side (cand_mat1 != current_mat).
	    float3 n_cand = cross(t.v1 - t.v0, t.v2 - t.v0);
	    int cand_mat1 = (dot(direction, n_cand) > 0.0f)
		? (int)((cand_code >> 24) & 0xFFu)
		: (int)((cand_code >> 16) & 0xFFu);
	    if (cand_mat1 != current_mat)
		return;
	}
	if (allow_coplanar && distance <= coplanar_tol) {
	    // Coplanar face check: for hits within plane_tol of the ray origin's
	    // plane, accept only when photon is on the incident side of the face.
	    float3 n_cand = cross(t.v1 - t.v0, t.v2 - t.v0);
	    float n_len = norm(n_cand);
	    bool near_plane = (n_len > 0.0f &&
			       fabsf(distance) * fabsf(dot(direction, n_cand)) <= plane_tol * n_len);
	    if (distance <= CHROMA_EPSILON && !near_plane)
		return;
	    if (near_plane) {
		int cand_mat1 = (dot(direction, n_cand) > 0.0f)
		    ? (int)((cand_code >> 24) & 0xFFu)
		    : (int)((cand_code >> 16) & 0xFFu);
		if (cand_mat1 != current_mat)
		    return;
		distance = fmaxf(0.0f, distance);
	    }
	}

	if (triangle_index == -1 || distance < min_distance) {
	    triangle_index = (int)tri_id;
	    min_distance = distance;
	}
    }
}

/* Finds the intersection between a ray and `geometry`. If the ray does
   intersect the mesh and the index of the intersected triangle is not equal
   to `last_hit_triangle`, set `min_distance` to the distance from `origin` to
   the intersection and return the index of the triangle which the ray
   intersected, else return -1. */
__device__ int
intersect_mesh(const float3 &origin, const float3& direction, Geometry *g,
	       float &min_distance, int last_hit_triangle = -1)
{
    int triangle_index = -1;

    min_distance = -1.0f;

    float plane_tol = 0.0f;
    float coplanar_tol = 0.0f;
    unsigned int last_code = 0;
    int current_mat = -1;
    if (last_hit_triangle != -1) {
	float max_coord = fmaxf(1.0f, fmaxf(fabsf(origin.x),
					    fmaxf(fabsf(origin.y), fabsf(origin.z))));
	plane_tol = fmaxf(CHROMA_EPSILON, 16.0f * FLT_EPSILON * max_coord);
	coplanar_tol = fmaxf(CHROMA_EPSILON, 128.0f * FLT_EPSILON * max_coord);
	Triangle last_t = get_triangle(g, last_hit_triangle);
	last_code = g->material_codes[last_hit_triangle];
	float3 n_last = cross(last_t.v1 - last_t.v0, last_t.v2 - last_t.v0);
	current_mat = (dot(direction, n_last) > 0.0f)
	    ? (int)((last_code >> 16) & 0xFFu)
	    : (int)((last_code >> 24) & 0xFFu);
    }
    float box_min_t = -coplanar_tol;

    float3 neg_origin_inv_dir = -origin / direction;
    float3 inv_dir = 1.0f / direction;

#ifdef CHROMA_SAH_BVH
    const float4 *nodes = g->sah_nodes;

    float4 ra = __ldg(&nodes[0]);
    float4 rb = __ldg(&nodes[1]);
    float t_root;
    if (!intersect_box(origin, neg_origin_inv_dir, inv_dir,
		       make_float3(ra.x, ra.y, ra.z),
		       make_float3(ra.w, rb.x, rb.y),
		       t_root, box_min_t))
	return -1;

    int cur_first = __float_as_int(rb.z);
    int cur_count = __float_as_int(rb.w);

    int stack_idx[SAH_STACK_SIZE];
    float stack_t[SAH_STACK_SIZE];
    int sp = 0;

    for (;;) {
	if (cur_count > 0) {
	    for (int k = 0; k < cur_count; k++) {
		unsigned int tri_id = __ldg(&g->tri_order[cur_first + k]);
		test_mesh_triangle(origin, direction, g, tri_id,
				   last_hit_triangle, last_code, current_mat,
				   plane_tol, coplanar_tol,
				   triangle_index, min_distance);
	    }
	} else {
	    // Load sibling pair (cur_first, cur_first + 1) from one 64B cache line
	    size_t l_off = 2 * (size_t)cur_first;
	    float4 la = __ldg(&nodes[l_off]);
	    float4 lb = __ldg(&nodes[l_off + 1]);
	    float4 ra2 = __ldg(&nodes[l_off + 2]);
	    float4 rb2 = __ldg(&nodes[l_off + 3]);

	    float t_l, t_r;
	    bool hit_l = intersect_box(origin, neg_origin_inv_dir, inv_dir,
				       make_float3(la.x, la.y, la.z),
				       make_float3(la.w, lb.x, lb.y),
				       t_l, box_min_t) &&
			 (min_distance < 0.0f || t_l <= min_distance);
	    bool hit_r = intersect_box(origin, neg_origin_inv_dir, inv_dir,
				       make_float3(ra2.x, ra2.y, ra2.z),
				       make_float3(ra2.w, rb2.x, rb2.y),
				       t_r, box_min_t) &&
			 (min_distance < 0.0f || t_r <= min_distance);

	    if (hit_l || hit_r) {
		if (hit_l && hit_r) {
		    bool left_near = (t_l <= t_r);
		    if (sp >= SAH_STACK_SIZE) {
			printf("warning: intersect_mesh() aborted; SAH BVH stack overflow\n");
			return triangle_index;
		    }
		    stack_idx[sp] = left_near ? (cur_first + 1) : cur_first;
		    stack_t[sp] = left_near ? t_r : t_l;
		    sp++;
		    cur_first = __float_as_int(left_near ? lb.z : rb2.z);
		    cur_count = __float_as_int(left_near ? lb.w : rb2.w);
		} else if (hit_l) {
		    cur_first = __float_as_int(lb.z);
		    cur_count = __float_as_int(lb.w);
		} else {
		    cur_first = __float_as_int(rb2.z);
		    cur_count = __float_as_int(rb2.w);
		}
		continue;
	    }
	}

	// Pop next unpruned node without loading pruned subtrees
	int next_idx = -1;
	while (sp > 0) {
	    sp--;
	    if (min_distance < 0.0f || stack_t[sp] <= min_distance) {
		next_idx = stack_idx[sp];
		break;
	    }
	}
	if (next_idx < 0)
	    return triangle_index;

	float4 pb = __ldg(&nodes[2 * (size_t)next_idx + 1]);
	cur_first = __float_as_int(pb.z);
	cur_count = __float_as_int(pb.w);
    }
#else
    Node root = get_node(g, 0);

    if (!intersect_node(origin, neg_origin_inv_dir, inv_dir, g, root, min_distance, box_min_t))
	return -1;

    uint2 stack[STACK_SIZE];
    stack[0] = make_uint2(root.child, root.nchild);

    int curr = 0;

    while (curr >= 0) {
	uint2 entry = stack[curr--];
	unsigned int first_child = entry.x;
	unsigned int nchild = entry.y;

	for (unsigned int i=first_child; i < first_child + nchild; i++) {
	    Node node = get_node(g, i);

	    if (intersect_node(origin, neg_origin_inv_dir, inv_dir, g, node, min_distance, box_min_t)) {

		if (node.nchild == 0) { /* leaf node */
		    // This node wraps a triangle
		    test_mesh_triangle(origin, direction, g, node.child,
				       last_hit_triangle, last_code, current_mat,
				       plane_tol, coplanar_tol,
				       triangle_index, min_distance);
		} else {
		    if (curr + 1 >= STACK_SIZE) {
			printf("warning: intersect_mesh() aborted; BVH stack overflow\n");
			return triangle_index;
		    }
		    stack[++curr] = make_uint2(node.child, node.nchild);
		} // leaf or internal node?
	    } // hit node?
	} // loop over children, starting with first_child

    } // while nodes on stack
#endif

    return triangle_index;
}

extern "C"
{

__global__ void
distance_to_mesh(int nthreads, float3 *_origin, float3 *_direction,
		 Geometry *g, float *_distance)
{
    __shared__ Geometry sg;

    if (threadIdx.x == 0)
	sg = *g;

    __syncthreads();

    int id = blockIdx.x*blockDim.x + threadIdx.x;

    if (id >= nthreads)
	return;

    g = &sg;

    float3 origin = _origin[id];
    float3 direction = _direction[id];
    direction /= norm(direction);

    float distance;

    int triangle_index = intersect_mesh(origin, direction, g, distance);

    if (triangle_index != -1)
	_distance[id] = distance;
}

__global__ void
color_solids(int first_triangle, int nthreads, int *solid_id_map,
	     bool *solid_hit, unsigned int *solid_colors, Geometry *g)
{
    int id = blockIdx.x*blockDim.x + threadIdx.x;

    if (id >= nthreads)
	return;

    int triangle_id = first_triangle + id;
    int solid_id = solid_id_map[triangle_id];
    if (solid_hit[solid_id])
	g->colors[triangle_id] = solid_colors[solid_id];
}

} // extern "C"

#endif
