//-*-c-*-

#include "linalg.h"
#include "intersect.h"
#include "mesh.h"
#include "sorting.h"
#include "geometry.h"

#include "stdio.h"

__device__ float4
get_color(const float3 &direction, const Triangle &t, unsigned int rgba)
{
    float3 v01 = t.v1 - t.v0;
    float3 v12 = t.v2 - t.v1;
    
    float3 surface_normal = normalize(cross(v01,v12));

    float cos_theta = dot(surface_normal,-direction);

    if (cos_theta < 0.0f)
	cos_theta = -cos_theta;

    unsigned int a0 = 0xff & (rgba >> 24);
    unsigned int r0 = 0xff & (rgba >> 16);
    unsigned int g0 = 0xff & (rgba >> 8);
    unsigned int b0 = 0xff & rgba;

    float alpha = (255 - a0)/255.0f;

    return make_float4(r0*cos_theta, g0*cos_theta, b0*cos_theta, alpha);
}

extern "C"
{

__global__ void
render(int nthreads, float3 *_origin, float3 *_direction, Geometry *g,
       unsigned int alpha_depth, unsigned int *pixels, float *_dx,
       unsigned int *dxlen, float4 *_color, unsigned int bg_color)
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
    unsigned int n = dxlen[id];

    float distance;

    float3 neg_origin_inv_dir = -origin / direction;
    float3 inv_dir = 1.0f / direction;

    float *dx = _dx + id*alpha_depth;
    float4 *color_a = _color + id*alpha_depth;

#ifdef CHROMA_SAH_BVH
    const float4 *nodes = g->sah_nodes;
    int stack[SAH_STACK_SIZE];
    int sp = 0;
    stack[sp++] = 0;

    while (sp > 0) {
	int node_idx = stack[--sp];
	size_t off = 2 * (size_t)node_idx;
	float4 a = __ldg(&nodes[off]);
	float4 b = __ldg(&nodes[off + 1]);
	float distance_to_box;
	if (intersect_box(origin, neg_origin_inv_dir, inv_dir,
			  make_float3(a.x, a.y, a.z),
			  make_float3(a.w, b.x, b.y),
			  distance_to_box)) {
	    int first = __float_as_int(b.z);
	    int count = __float_as_int(b.w);
	    if (count > 0) {
		for (int k = 0; k < count; k++) {
		    unsigned int tri_id = __ldg(&g->tri_order[first + k]);
		    Triangle t = get_triangle(g, tri_id);
		    if (intersect_triangle(origin, direction, t, distance)) {
			if (n < 1) {
			    dx[0] = distance;
			    unsigned int rgba = g->colors[tri_id];
			    color_a[0] = get_color(direction, t, rgba);
			} else {
			    unsigned long j = searchsorted(n, dx, distance);
			    if (j <= alpha_depth-1) {
				insert(alpha_depth, dx, j, distance);
				unsigned int rgba = g->colors[tri_id];
				insert(alpha_depth, color_a, j, get_color(direction, t, rgba));
			    }
			}
			if (n < alpha_depth)
			    n++;
		    }
		}
	    } else if (sp + 2 <= SAH_STACK_SIZE) {
		stack[sp++] = first + 1;
		stack[sp++] = first;
	    }
	}
    }
#else
    Node root = get_node(g, 0);

    if (n < 1 && !intersect_node(origin, neg_origin_inv_dir, inv_dir, g, root)) {
	pixels[id] = bg_color;
	return;
    }

    uint2 stack[STACK_SIZE];
    stack[0] = make_uint2(root.child, root.nchild);

    int curr = 0;

    while (curr >= 0) {
	uint2 entry = stack[curr--];
	unsigned int first_child = entry.x;
	unsigned int nchild = entry.y;

	for (unsigned int i=first_child; i < first_child + nchild; i++) {
	    Node node = get_node(g, i);

	    if (intersect_node(origin, neg_origin_inv_dir, inv_dir, g, node)) {

	      if (node.nchild == 0) { /* leaf node */

		// This node wraps a triangle
		Triangle t = get_triangle(g, node.child);
		if (intersect_triangle(origin, direction, t, distance)) {
		  if (n < 1) {
		    dx[0] = distance;
		    
		    unsigned int rgba = g->colors[node.child];
		    float4 color = get_color(direction, t, rgba);
		    
		    color_a[0] = color;
		  }
		  else {
		    unsigned long j = searchsorted(n, dx, distance);
		    
		    if (j <= alpha_depth-1) {
		      insert(alpha_depth, dx, j, distance);
		      
		      unsigned int rgba = g->colors[node.child];
		      float4 color = get_color(direction, t, rgba);
		      
		      insert(alpha_depth, color_a, j, color);
		    }
		  }
		  
		  if (n < alpha_depth)
		    n++;
		  
		} // if hit triangle
		
	      } else {
		if (curr + 1 < STACK_SIZE) {
		  stack[++curr] = make_uint2(node.child, node.nchild);
		}
	      } // leaf or internal node?
	    } // hit node?
	} // loop over children, starting with first_child
	
    } // while nodes on stack
#endif
    

    if (n < 1) {
	pixels[id] = bg_color;
	return;
    }

    dxlen[id] = n;

    float scale = 1.0f;
    float fr = 0.0f;
    float fg = 0.0f;
    float fb = 0.0f;
    for (int i=0; i < n; i++) {
	float alpha = color_a[i].w;
	
	fr += scale*color_a[i].x*alpha;
	fg += scale*color_a[i].y*alpha;
	fb += scale*color_a[i].z*alpha;
	
	scale *= (1.0f-alpha);
    }
    float alpha = ((float)((bg_color & 0xFF000000) >> 24))/255.0f;
    fr += scale*((float)((bg_color & 0xFF0000) >> 16))*alpha;
    fg += scale*((float)((bg_color & 0xFF00) >> 8))*alpha;
    fb += scale*((float)(bg_color & 0xFF))*alpha;
    scale *= (1.0f-alpha);
    
    unsigned int a;
    if (n < alpha_depth)
	a = floorf(255.0f*(1.0f-scale));
    else
    	a = 255;

    float inv_opacity = (scale < 1.0f) ? (1.0f / (1.0f - scale)) : 0.0f;
    unsigned int red = floorf(fr * inv_opacity);
    unsigned int green = floorf(fg * inv_opacity);
    unsigned int blue = floorf(fb * inv_opacity);

    pixels[id] = a << 24 | red << 16 | green << 8 | blue;
}

} // extern "C"
