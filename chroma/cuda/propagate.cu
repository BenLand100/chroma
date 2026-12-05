//-*-c-*-

#include "linalg.h"
#include "geometry.h"
#include "detector.h"
#include "photon.h"

#include "stdio.h"

__device__ __forceinline__ unsigned int
warp_atomic_inc(unsigned int *counter)
{
    unsigned int active = __activemask();
    int lane = threadIdx.x & 31;
    int leader = __ffs(active) - 1;
    unsigned int base = 0;
    if (lane == leader)
        base = atomicAdd(counter, __popc(active));
    base = __shfl_sync(active, base, leader);
    unsigned int rank = __popc(active & ((1u << lane) - 1u));
    return base + rank;
}

extern "C"
{

__global__ void
photon_duplicate(int first_photon, int nthreads,
		 float3 *positions, float3 *directions,
		 float *wavelengths, float3 *polarizations,
		 float *times, unsigned int *histories,
		 int *last_hit_triangles, float *weights, unsigned int *evidx,
		 int copies, int stride)
{
    int id = blockIdx.x*blockDim.x + threadIdx.x;

    if (id >= nthreads)
	return;

    int photon_id = first_photon + id;

    Photon p;
    p.position = positions[photon_id];
    p.direction = directions[photon_id];
    p.polarization = polarizations[photon_id];
    p.wavelength = wavelengths[photon_id];
    p.time = times[photon_id];
    p.last_hit_triangle = last_hit_triangles[photon_id];
    p.history = histories[photon_id];
    p.weight = weights[photon_id];
    p.evidx = evidx[photon_id];

    for (int i=1; i <= copies; i++) {
      int target_photon_id = photon_id + stride * i;

      positions[target_photon_id] = p.position;
      directions[target_photon_id] = p.direction;
      polarizations[target_photon_id] = p.polarization;
      wavelengths[target_photon_id] = p.wavelength;
      times[target_photon_id] = p.time;
      last_hit_triangles[target_photon_id] = p.last_hit_triangle;
      histories[target_photon_id] = p.history;
      weights[target_photon_id] = p.weight;
      evidx[target_photon_id] = p.evidx;
    }
}

__global__ void
count_photons(int first_photon, int nthreads, unsigned int target_flag,
	      unsigned int *index_counter,
	      unsigned int *histories)
{
    int id = blockIdx.x*blockDim.x + threadIdx.x;
    __shared__ unsigned int counter;

    if (threadIdx.x == 0)
	counter = 0;
    __syncthreads();

    if (id < nthreads) {
	int photon_id = first_photon + id;

	if (histories[photon_id] & target_flag) {
	    atomicAdd(&counter, 1);
	}
	    
    }

    __syncthreads();

    if (threadIdx.x == 0)
	atomicAdd(index_counter, counter);
}

__global__ void
copy_photons(int first_photon, int nthreads, unsigned int target_flag,
	     unsigned int *index_counter,
	     float3 *positions, float3 *directions,
	     float *wavelengths, float3 *polarizations,
	     float *times, unsigned int *histories,
	     int *last_hit_triangles, float *weights, unsigned int *evidx,
	     float3 *new_positions, float3 *new_directions,
	     float *new_wavelengths, float3 *new_polarizations,
	     float *new_times, unsigned int *new_histories,
	     int *new_last_hit_triangles, float *new_weights, unsigned int *new_evidx)
{
    int id = blockIdx.x*blockDim.x + threadIdx.x;
    
    if (id >= nthreads)
	return;
    
    int photon_id = first_photon + id;

    if (histories[photon_id] & target_flag) {
	int offset = warp_atomic_inc(index_counter);

	new_positions[offset] = positions[photon_id];
	new_directions[offset] = directions[photon_id];
	new_polarizations[offset] = polarizations[photon_id];
	new_wavelengths[offset] = wavelengths[photon_id];
	new_times[offset] = times[photon_id];
	new_histories[offset] = histories[photon_id];
	new_last_hit_triangles[offset] = last_hit_triangles[photon_id];
	new_weights[offset] = weights[photon_id];
	new_evidx[offset] = evidx[photon_id];
	
    }
}

__global__ void
copy_photon_queue(int first_photon, int nthreads, unsigned int *queue,
	     float3 *positions, float3 *directions,
	     float *wavelengths, float3 *polarizations,
	     float *times, unsigned int *histories,
	     int *last_hit_triangles, float *weights, unsigned int *evidx,
	     float3 *new_positions, float3 *new_directions,
	     float *new_wavelengths, float3 *new_polarizations,
	     float *new_times, unsigned int *new_histories,
	     int *new_last_hit_triangles, float *new_weights, unsigned int *new_evidx)
{
    int id = blockIdx.x*blockDim.x + threadIdx.x;
    
    if (id >= nthreads)
	return;
    
    int offset = first_photon + id;
    int photon_id = queue[offset];

    new_positions[offset] = positions[photon_id];
    new_directions[offset] = directions[photon_id];
    new_polarizations[offset] = polarizations[photon_id];
    new_wavelengths[offset] = wavelengths[photon_id];
    new_times[offset] = times[photon_id];
    new_histories[offset] = histories[photon_id];
    new_last_hit_triangles[offset] = last_hit_triangles[photon_id];
    new_weights[offset] = weights[photon_id];
    new_evidx[offset] = evidx[photon_id];
}


__global__ void
count_photon_hits(int first_photon, int nphotons, unsigned int detection_state,
            unsigned int *histories, int *solid_map, int *last_hit_triangles,
            Detector *detector, unsigned int *index_counter)
{
    int id = blockIdx.x*blockDim.x + threadIdx.x;
    __shared__ unsigned int counter;

    if (threadIdx.x == 0) counter = 0;
    
    __syncthreads();

    if (id < nphotons) {
	    int photon_id = first_photon + id;
	    if (histories[photon_id] & detection_state) {
	        int triangle_id = last_hit_triangles[photon_id];
        	if (triangle_id > -1) {
	            int solid_id = solid_map[triangle_id];
	            int channel_index = detector->solid_id_to_channel_index[solid_id];
	            if (channel_index >= 0) atomicAdd(&counter, 1);
	        }
	    }
    }
    
    __syncthreads();

    if (threadIdx.x == 0) atomicAdd(index_counter, counter);
}

__global__ void
copy_photon_hits(int first_photon, int nphotons, unsigned int detection_state, 
            int *solid_map, Detector *detector, unsigned int *index_counter,
            float3 *positions, float3 *directions,
            float *wavelengths, float3 *polarizations,
            float *times, unsigned int *histories,
            int *last_hit_triangles, float *weights, unsigned int *evidx,
            float3 *new_positions, float3 *new_directions,
            float *new_wavelengths, float3 *new_polarizations,
            float *new_times, unsigned int *new_histories,
            int *new_last_hit_triangles, float *new_weights, unsigned int *new_evidx,
            int *new_channels, int *new_indices)
{
    int id = blockIdx.x*blockDim.x + threadIdx.x;
    
    if (id < nphotons) {
	    int photon_id = first_photon + id;
	    if (histories[photon_id] & detection_state) {
	        int triangle_id = last_hit_triangles[photon_id];
        	if (triangle_id > -1) {
	            int solid_id = solid_map[triangle_id];
	            int channel_index = detector->solid_id_to_channel_index[solid_id];
	            if (channel_index >= 0) {
	                int offset = warp_atomic_inc(index_counter);	
	                new_positions[offset] = positions[photon_id];
	                new_directions[offset] = directions[photon_id];
	                new_polarizations[offset] = polarizations[photon_id];
	                new_wavelengths[offset] = wavelengths[photon_id];
	                new_times[offset] = times[photon_id];
	                new_histories[offset] = histories[photon_id];
	                new_last_hit_triangles[offset] = last_hit_triangles[photon_id];
	                new_weights[offset] = weights[photon_id];
	                new_evidx[offset] = evidx[photon_id];
	                new_channels[offset] = channel_index;
	                new_indices[offset] = photon_id;
	            }
	        }
	    }
    }
}

	      
struct AttributionState
{
    unsigned int bounce_count;
    unsigned int stray_count;
    int first_stray_solid;
    int stray_solid;
    unsigned int stray_flags;
    float3 stray_pos;
    unsigned long long path_hash;
};

__device__ __forceinline__ bool
propagate_one_step(Photon &p, State &s,
		   unsigned long long rng_seed,
		   unsigned long long rng_photon_id,
		   unsigned int global_step,
		   int use_weights,
		   int &local_scatter_first,
		   float roulette_threshold,
		   Geometry *g,
		   const unsigned int *solid_ids,
		   const unsigned int *solid_nominal_masks,
		   int record_attr,
		   AttributionState &attr)
{
    const unsigned int DONE_MASK = NO_HIT | BULK_ABSORB | SURFACE_DETECT | SURFACE_ABSORB | ROULETTE_KILL | NAN_ABORT;

    unsigned long long seq = (rng_photon_id << 20) |
			     ((unsigned long long)global_step & 0xFFFFFULL);
    curandStatePhilox4_32_10_t rng;
    curand_init(rng_seed, seq, 0ULL, &rng);

    // check for NaN and fail
    if (isnan(p.direction.x) || isnan(p.direction.y) || isnan(p.direction.z) ||
	isnan(p.position.x) || isnan(p.position.y) || isnan(p.position.z) ||
	isnan(p.polarization.x) || isnan(p.polarization.y) || isnan(p.polarization.z) ||
	isnan(p.wavelength) || isnan(p.time) || isnan(p.weight)) {
	p.history |= NO_HIT | NAN_ABORT;
	return false;
    }

    fill_state(s, p, g);

    if (p.last_hit_triangle == -1)
	return false;

    int hit_tri = p.last_hit_triangle;
    int command = propagate_to_boundary(p, s, rng, use_weights, local_scatter_first);
    local_scatter_first = 0; // Only use the scatter_first value once

    if (command == BREAK)
	return false;

    if (command == PASS) {
	unsigned int prev_hist = p.history;
	if (record_attr)
	    p.history = 0u;

	if (s.surface_index != -1) {
	    command = propagate_at_surface(p, s, rng, g, use_weights);
	}
	if (command == PASS) {
	    propagate_at_boundary(p, s, rng);
	}

	if (record_attr) {
	    unsigned int step_flags = p.history;
	    p.history |= prev_hist;

	    attr.bounce_count += 1u;
	    unsigned int eff = (step_flags == 0u) ? (unsigned int)SURFACE_TRANSMIT : step_flags;
	    unsigned int sid = (solid_ids != NULL && hit_tri >= 0) ? solid_ids[hit_tri] : 0xFFFFFFFFu;
	    unsigned long long token = (((unsigned long long)sid) << 32) | (unsigned long long)eff;
	    attr.path_hash = (attr.path_hash ^ token) * 1099511628211ULL;

	    if (solid_nominal_masks != NULL && sid != 0xFFFFFFFFu) {
		if ((eff & solid_nominal_masks[sid]) == 0u) {
		    if (attr.stray_count == 0u)
			attr.first_stray_solid = (int)sid;
		    attr.stray_count += 1u;
		    attr.stray_solid = (int)sid;
		    attr.stray_flags = eff;
		    attr.stray_pos = p.position;
		}
	    }
	}

	if (command == BREAK)
	    return false;
    }

    if (use_weights && roulette_threshold > 0.0f && p.weight < roulette_threshold &&
	(p.history & DONE_MASK) == 0) {
	float survive_prob = p.weight / roulette_threshold;
	if (curand_uniform(&rng) < survive_prob) {
	    p.weight = roulette_threshold;
	} else {
	    p.weight = 0.0f;
	    p.history |= ROULETTE_KILL;
	    return false;
	}
    }

    return true;
}


__global__ void
gather_attribution(int first_idx, int nthreads,
		   const int * __restrict__ indices,
		   const unsigned int * __restrict__ in_bounce_count,
		   const unsigned int * __restrict__ in_stray_count,
		   const int * __restrict__ in_first_stray_solid,
		   const int * __restrict__ in_stray_solid,
		   const unsigned int * __restrict__ in_stray_flags,
		   const float3 * __restrict__ in_stray_pos,
		   const unsigned long long * __restrict__ in_path_hash,
		   unsigned int * __restrict__ out_bounce_count,
		   unsigned int * __restrict__ out_stray_count,
		   int * __restrict__ out_first_stray_solid,
		   int * __restrict__ out_stray_solid,
		   unsigned int * __restrict__ out_stray_flags,
		   float3 * __restrict__ out_stray_pos,
		   unsigned long long * __restrict__ out_path_hash)
{
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= nthreads)
	return;
    int dst = first_idx + id;
    int src = indices[dst];
    out_bounce_count[dst] = in_bounce_count[src];
    out_stray_count[dst] = in_stray_count[src];
    out_first_stray_solid[dst] = in_first_stray_solid[src];
    out_stray_solid[dst] = in_stray_solid[src];
    out_stray_flags[dst] = in_stray_flags[src];
    out_stray_pos[dst] = in_stray_pos[src];
    out_path_hash[dst] = in_path_hash[src];
}


__global__ void
propagate(int first_photon, int nthreads, unsigned int * __restrict__ input_queue,
	  unsigned int * __restrict__ output_queue,
	  unsigned long long rng_seed, unsigned long long photon_id_offset,
	  unsigned int step_offset,
	  float3 * __restrict__ positions, float3 * __restrict__ directions,
	  float * __restrict__ wavelengths, float3 * __restrict__ polarizations,
	  float * __restrict__ times, unsigned int * __restrict__ histories,
	  int * __restrict__ last_hit_triangles, float * __restrict__ weights, unsigned int * __restrict__ evidx,
	  int max_steps, int use_weights, int scatter_first,
	  float roulette_threshold,
	  Geometry *g,
	  const unsigned long long * __restrict__ rng_photon_ids,
	  const unsigned int * __restrict__ solid_ids,
	  const unsigned int * __restrict__ solid_nominal_masks,
	  unsigned int * __restrict__ attr_bounce_count,
	  unsigned int * __restrict__ attr_stray_count,
	  int * __restrict__ attr_first_stray_solid,
	  int * __restrict__ attr_stray_solid,
	  unsigned int * __restrict__ attr_stray_flags,
	  float3 * __restrict__ attr_stray_pos,
	  unsigned long long * __restrict__ attr_path_hash)
{
    __shared__ Geometry sg;

    if (threadIdx.x == 0)
	sg = *g;

    __syncthreads();

    int id = blockIdx.x*blockDim.x + threadIdx.x;

    if (id >= nthreads)
	return;

    g = &sg;

    int photon_id = input_queue[first_photon + id];

    Photon p;
    p.position = positions[photon_id];
    p.direction = directions[photon_id];
    p.polarization = polarizations[photon_id];
    if (step_offset == 0) {
	p.direction /= norm(p.direction);
	p.polarization /= norm(p.polarization);
    }
    p.wavelength = wavelengths[photon_id];
    p.time = times[photon_id];
    p.last_hit_triangle = last_hit_triangles[photon_id];
    p.history = histories[photon_id];
    p.weight = weights[photon_id];
    p.evidx = evidx[photon_id];

    const unsigned int DONE_MASK = NO_HIT | BULK_ABSORB | SURFACE_DETECT | SURFACE_ABSORB | ROULETTE_KILL | NAN_ABORT;
    if (p.history & DONE_MASK)
	return;

    int record_attr = (attr_bounce_count != NULL) ? 1 : 0;
    AttributionState attr;
    if (record_attr) {
	attr.bounce_count = attr_bounce_count[photon_id];
	attr.stray_count = attr_stray_count[photon_id];
	attr.first_stray_solid = attr_first_stray_solid[photon_id];
	attr.stray_solid = attr_stray_solid[photon_id];
	attr.stray_flags = attr_stray_flags[photon_id];
	attr.stray_pos = attr_stray_pos[photon_id];
	attr.path_hash = attr_path_hash[photon_id];
    }

    unsigned long long rng_pid = (rng_photon_ids != NULL)
	? rng_photon_ids[photon_id]
	: ((unsigned long long)photon_id + photon_id_offset);

    State s;

    int steps = 0;
    while (steps < max_steps) {
	unsigned int global_step = step_offset + (unsigned int)steps;
	steps++;

	if (!propagate_one_step(p, s, rng_seed, rng_pid,
				global_step, use_weights, scatter_first,
				roulette_threshold, g,
				solid_ids, solid_nominal_masks,
				record_attr, attr))
	    break;
    } // while (steps < max_steps)

    positions[photon_id] = p.position;
    directions[photon_id] = p.direction;
    polarizations[photon_id] = p.polarization;
    wavelengths[photon_id] = p.wavelength;
    times[photon_id] = p.time;
    histories[photon_id] = p.history;
    last_hit_triangles[photon_id] = p.last_hit_triangle;
    weights[photon_id] = p.weight;
    evidx[photon_id] = p.evidx;
    if (record_attr) {
	attr_bounce_count[photon_id] = attr.bounce_count;
	attr_stray_count[photon_id] = attr.stray_count;
	attr_first_stray_solid[photon_id] = attr.first_stray_solid;
	attr_stray_solid[photon_id] = attr.stray_solid;
	attr_stray_flags[photon_id] = attr.stray_flags;
	attr_stray_pos[photon_id] = attr.stray_pos;
	attr_path_hash[photon_id] = attr.path_hash;
    }

    // Not done, put photon in output queue
    if ((p.history & DONE_MASK) == 0) {
	int out_idx = warp_atomic_inc(output_queue);
	output_queue[out_idx] = photon_id;
    }
} // propagate


__global__ void
propagate_persistent(int nphotons, int true_nphotons, int ncopies,
		     unsigned int * __restrict__ counters,
		     unsigned long long rng_seed, unsigned long long photon_id_offset,
		     unsigned int step_offset,
		     float3 * __restrict__ positions, float3 * __restrict__ directions,
		     float * __restrict__ wavelengths, float3 * __restrict__ polarizations,
		     float * __restrict__ times, unsigned int * __restrict__ histories,
		     int * __restrict__ last_hit_triangles, float * __restrict__ weights,
		     int max_steps, int use_weights, int scatter_first,
		     float roulette_threshold,
		     Geometry *g,
		     const unsigned int * __restrict__ solid_ids,
		     const unsigned int * __restrict__ solid_nominal_masks,
		     unsigned int * __restrict__ attr_bounce_count,
		     unsigned int * __restrict__ attr_stray_count,
		     int * __restrict__ attr_first_stray_solid,
		     int * __restrict__ attr_stray_solid,
		     unsigned int * __restrict__ attr_stray_flags,
		     float3 * __restrict__ attr_stray_pos,
		     unsigned long long * __restrict__ attr_path_hash)
{
    __shared__ Geometry sg;

    if (threadIdx.x == 0)
	sg = *g;

    __syncthreads();

    g = &sg;

    const unsigned int DONE_MASK = NO_HIT | BULK_ABSORB | SURFACE_DETECT | SURFACE_ABSORB | ROULETTE_KILL | NAN_ABORT;
    const unsigned int full_mask = 0xFFFFFFFFu;
    const int lane = threadIdx.x & 31;
    const int record_attr = (attr_bounce_count != NULL) ? 1 : 0;

    unsigned int *next_photon = counters;
    unsigned int *aborted_flag = counters + 1;

    bool has_photon = false;
    bool queue_exhausted = false;
    int photon_id = -1;
    int steps = 0;
    int local_scatter_first = 0;

    Photon p;
    State s;
    AttributionState attr;

    while (true) {
	// Refill all idle lanes in this warp from the global work queue until
	// every lane holds an active photon or the queue is exhausted.
	while (!queue_exhausted) {
	    unsigned int need_mask = __ballot_sync(full_mask, !has_photon);
	    if (need_mask == 0u)
		break;

	    int need_count = __popc(need_mask);
	    int leader = __ffs(need_mask) - 1;
	    unsigned int base = 0u;
	    if (lane == leader)
		base = atomicAdd(next_photon, (unsigned int)need_count);
	    base = __shfl_sync(full_mask, base, leader);

	    if (base >= (unsigned int)nphotons) {
		queue_exhausted = true;
		break;
	    }

	    if (base + (unsigned int)need_count >= (unsigned int)nphotons)
		queue_exhausted = true;

	    if (!has_photon) {
		unsigned int rank = __popc(need_mask & ((1u << lane) - 1u));
		unsigned int work_idx = base + rank;
		if (work_idx < (unsigned int)nphotons) {
		    if (ncopies > 1) {
			unsigned int copy = work_idx % (unsigned int)ncopies;
			unsigned int orig = work_idx / (unsigned int)ncopies;
			photon_id = (int)(copy * (unsigned int)true_nphotons + orig);
		    } else {
			photon_id = (int)work_idx;
		    }

		    unsigned int hist = histories[photon_id];
		    if (hist & DONE_MASK) {
			if (hist & (unsigned int)NAN_ABORT)
			    atomicOr(aborted_flag, 1u);
		    } else if (max_steps > 0) {
			p.position = positions[photon_id];
			p.direction = directions[photon_id];
			p.polarization = polarizations[photon_id];
			if (step_offset == 0u) {
			    p.direction /= norm(p.direction);
			    p.polarization /= norm(p.polarization);
			}
			p.wavelength = wavelengths[photon_id];
			p.time = times[photon_id];
			p.last_hit_triangle = last_hit_triangles[photon_id];
			p.history = hist;
			p.weight = weights[photon_id];
			p.evidx = 0u;
			if (record_attr) {
			    attr.bounce_count = attr_bounce_count[photon_id];
			    attr.stray_count = attr_stray_count[photon_id];
			    attr.first_stray_solid = attr_first_stray_solid[photon_id];
			    attr.stray_solid = attr_stray_solid[photon_id];
			    attr.stray_flags = attr_stray_flags[photon_id];
			    attr.stray_pos = attr_stray_pos[photon_id];
			    attr.path_hash = attr_path_hash[photon_id];
			}
			steps = 0;
			local_scatter_first = scatter_first;
			has_photon = true;
		    }
		}
	    }
	}

	if (__ballot_sync(full_mask, has_photon) == 0u)
	    break;

	if (has_photon) {
	    unsigned int global_step = step_offset + (unsigned int)steps;
	    steps++;

	    bool alive = propagate_one_step(p, s, rng_seed,
					    (unsigned long long)photon_id + photon_id_offset,
					    global_step, use_weights, local_scatter_first,
					    roulette_threshold, g,
					    solid_ids, solid_nominal_masks,
					    record_attr, attr);

	    if (!alive || steps >= max_steps) {
		positions[photon_id] = p.position;
		directions[photon_id] = p.direction;
		polarizations[photon_id] = p.polarization;
		wavelengths[photon_id] = p.wavelength;
		times[photon_id] = p.time;
		histories[photon_id] = p.history;
		last_hit_triangles[photon_id] = p.last_hit_triangle;
		weights[photon_id] = p.weight;
		if (record_attr) {
		    attr_bounce_count[photon_id] = attr.bounce_count;
		    attr_stray_count[photon_id] = attr.stray_count;
		    attr_first_stray_solid[photon_id] = attr.first_stray_solid;
		    attr_stray_solid[photon_id] = attr.stray_solid;
		    attr_stray_flags[photon_id] = attr.stray_flags;
		    attr_stray_pos[photon_id] = attr.stray_pos;
		    attr_path_hash[photon_id] = attr.path_hash;
		}
		if (p.history & (unsigned int)NAN_ABORT)
		    atomicOr(aborted_flag, 1u);
		has_photon = false;
	    }
	}

	__syncwarp(full_mask);
    }
} // propagate_persistent

} // extern "C"
