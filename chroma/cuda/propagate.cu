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

	      
__device__ __forceinline__ bool
propagate_one_step(Photon &p, State &s,
		   unsigned long long rng_seed,
		   unsigned long long photon_id_offset,
		   int photon_id,
		   unsigned int global_step,
		   int use_weights,
		   int &local_scatter_first,
		   float roulette_threshold,
		   Geometry *g)
{
    const unsigned int DONE_MASK = NO_HIT | BULK_ABSORB | SURFACE_DETECT | SURFACE_ABSORB | ROULETTE_KILL | NAN_ABORT;

    unsigned long long seq = (((unsigned long long)photon_id + photon_id_offset) << 20) |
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

    int command = propagate_to_boundary(p, s, rng, use_weights, local_scatter_first);
    local_scatter_first = 0; // Only use the scatter_first value once

    if (command == BREAK)
	return false;

    if (command == PASS) {
	if (s.surface_index != -1) {
	    command = propagate_at_surface(p, s, rng, g, use_weights);
	    if (command == BREAK)
		return false;
	}
	if (command == PASS) {
	    propagate_at_boundary(p, s, rng);
	}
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
	  Geometry *g)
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

    State s;

    int steps = 0;
    while (steps < max_steps) {
	unsigned int global_step = step_offset + (unsigned int)steps;
	steps++;

	if (!propagate_one_step(p, s, rng_seed, photon_id_offset, photon_id,
				global_step, use_weights, scatter_first,
				roulette_threshold, g))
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
		     Geometry *g)
{
    __shared__ Geometry sg;

    if (threadIdx.x == 0)
	sg = *g;

    __syncthreads();

    g = &sg;

    const unsigned int DONE_MASK = NO_HIT | BULK_ABSORB | SURFACE_DETECT | SURFACE_ABSORB | ROULETTE_KILL | NAN_ABORT;
    const unsigned int full_mask = 0xFFFFFFFFu;
    const int lane = threadIdx.x & 31;

    unsigned int *next_photon = counters;
    unsigned int *aborted_flag = counters + 1;

    bool has_photon = false;
    bool queue_exhausted = false;
    int photon_id = -1;
    int steps = 0;
    int local_scatter_first = 0;

    Photon p;
    State s;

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

	    bool alive = propagate_one_step(p, s, rng_seed, photon_id_offset, photon_id,
					    global_step, use_weights, local_scatter_first,
					    roulette_threshold, g);

	    if (!alive || steps >= max_steps) {
		positions[photon_id] = p.position;
		directions[photon_id] = p.direction;
		polarizations[photon_id] = p.polarization;
		wavelengths[photon_id] = p.wavelength;
		times[photon_id] = p.time;
		histories[photon_id] = p.history;
		last_hit_triangles[photon_id] = p.last_hit_triangle;
		weights[photon_id] = p.weight;
		if (p.history & (unsigned int)NAN_ABORT)
		    atomicOr(aborted_flag, 1u);
		has_photon = false;
	    }
	}

	__syncwarp(full_mask);
    }
} // propagate_persistent

} // extern "C"
