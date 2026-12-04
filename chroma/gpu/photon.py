import numpy as np
import sys
import gc
from pycuda import gpuarray as ga
import pycuda.driver as cuda

from chroma.tools import profile_if_possible
from chroma import event
from chroma.gpu.tools import get_cu_module, cuda_options, GPUFuncs, \
    chunk_iterator, to_float3, get_rng_seed


class GPUPhotons(object):
    def __init__(self, photons, ncopies=1, copy_flags=True, copy_triangles=True, copy_weights=True):
        """Load ``photons`` onto the GPU, replicating as requested.

           Args:
               - photons: chroma.Event.Photons
                   Photon state information to load onto GPU
               - ncopies: int, *optional*
                   Number of times to replicate the photons
                   on the GPU.  This is used if you want
                   to propagate the same event many times,
                   for example in a likelihood calculation.

                   The amount of GPU storage will be proportionally
                   larger if ncopies > 1, so be careful.
        """
        nphotons = len(photons)
        self.pos = ga.empty(shape=nphotons*ncopies, dtype=ga.vec.float3)
        self.dir = ga.empty(shape=nphotons*ncopies, dtype=ga.vec.float3)
        self.pol = ga.empty(shape=nphotons*ncopies, dtype=ga.vec.float3)
        self.wavelengths = ga.empty(shape=nphotons*ncopies, dtype=np.float32)
        self.t = ga.empty(shape=nphotons*ncopies, dtype=np.float32)
        self.last_hit_triangles = ga.empty(shape=nphotons*ncopies, dtype=np.int32)
        if not copy_triangles and nphotons > 0:
            self.last_hit_triangles.fill(-1)
        if not copy_flags and nphotons > 0:
            self.flags = ga.zeros(shape=nphotons*ncopies, dtype=np.uint32)
        else:
            self.flags = ga.empty(shape=nphotons*ncopies, dtype=np.uint32)
        self.weights = ga.empty(shape=nphotons*ncopies, dtype=np.float32)
        if not copy_weights and nphotons > 0:
            self.weights.fill(1.0)
        self.evidx = ga.empty(shape=nphotons*ncopies, dtype=np.uint32)

        # Assign the provided photons to the beginning (possibly
        # the entire array if ncopies is 1)
        if nphotons > 0:
            self.pos[:nphotons].set(to_float3(photons.pos))
            self.dir[:nphotons].set(to_float3(photons.dir))
            self.pol[:nphotons].set(to_float3(photons.pol))
            self.wavelengths[:nphotons].set(np.ascontiguousarray(photons.wavelengths, dtype=np.float32))
            self.t[:nphotons].set(np.ascontiguousarray(photons.t, dtype=np.float32))
            if copy_triangles:
                self.last_hit_triangles[:nphotons].set(np.ascontiguousarray(photons.last_hit_triangles, dtype=np.int32))
            if copy_flags:
                self.flags[:nphotons].set(np.ascontiguousarray(photons.flags, dtype=np.uint32))
            if copy_weights:
                self.weights[:nphotons].set(np.ascontiguousarray(photons.weights, dtype=np.float32))
            self.evidx[:nphotons].set(np.ascontiguousarray(photons.evidx, dtype=np.uint32))

        module = get_cu_module('propagate.cu', options=cuda_options + ('-DCHROMA_SAH_BVH',))
        self.gpu_funcs = GPUFuncs(module)

        # Replicate the photons to the rest of the slots if needed
        if ncopies > 1:
            max_blocks = 1024
            nthreads_per_block = 64
            for first_photon, photons_this_round, blocks in \
                    chunk_iterator(nphotons, nthreads_per_block, max_blocks):
                self.gpu_funcs.photon_duplicate(np.int32(first_photon), np.int32(photons_this_round),
                                                self.pos, self.dir, self.wavelengths, self.pol, self.t, 
                                                self.flags, self.last_hit_triangles, self.weights, self.evidx,
                                                np.int32(ncopies-1), 
                                                np.int32(nphotons),
                                                block=(nthreads_per_block,1,1), grid=(blocks, 1))


        # Save the duplication information for the iterate_copies() method
        self.true_nphotons = nphotons
        self.ncopies = ncopies
        self._steps_propagated = 0

    def get(self):
        pos = self.pos.get().view(np.float32).reshape((len(self.pos),3))
        dir = self.dir.get().view(np.float32).reshape((len(self.dir),3))
        pol = self.pol.get().view(np.float32).reshape((len(self.pol),3))
        wavelengths = self.wavelengths.get()
        t = self.t.get()
        last_hit_triangles = self.last_hit_triangles.get()
        flags = self.flags.get()
        weights = self.weights.get()
        evidx = self.evidx.get()
        return event.Photons(pos, dir, pol, wavelengths, t, last_hit_triangles, flags, weights, evidx)
        
    def get_hits(self, *args, **kwargs):
        '''Return a map of Photons objects containing only photons that
        have a particular bit set in their history word and were detected by
        a channel.'''
        flat_hits = self.get_flat_hits(*args, **kwargs)
        if len(flat_hits) == 0:
            return {}
        order = np.argsort(flat_hits.channel, kind='mergesort')
        sorted_hits = flat_hits[order]
        uniq_ch, ch_idx = np.unique(sorted_hits.channel, return_index=True)
        ch_ends = np.append(ch_idx[1:], len(sorted_hits))
        return {
            int(chan): sorted_hits[s:e]
            for chan, s, e in zip(uniq_ch, ch_idx, ch_ends)
        }

    def get_flat_hits(self, gpu_detector, target_flag=(0x1<<2), nthreads_per_block=64, max_blocks=1024,
               start_photon=None, nphotons=None, no_map=False):
        '''Return a Photons object containing only photons that
        have a particular bit set in their history word and were detected by
        a channel.'''
        if start_photon is None:
            start_photon = 0
        if nphotons is None:
            nphotons = self.pos.size - start_photon
        if nphotons <= 0:
            return event.Photons()

        index_counter_gpu = ga.zeros(shape=1, dtype=np.uint32)

        # First count how much space we need
        for first_photon, photons_this_round, blocks in chunk_iterator(nphotons, nthreads_per_block, max_blocks):
            self.gpu_funcs.count_photon_hits(np.int32(start_photon+first_photon), 
                                         np.int32(photons_this_round),
                                         np.uint32(target_flag),
                                         self.flags,
                                         gpu_detector.solid_id_map,
                                         self.last_hit_triangles,
                                         gpu_detector.detector_gpu,
                                         index_counter_gpu,
                                         block=(nthreads_per_block,1,1), 
                                         grid=(blocks, 1))
        reduced_nphotons = int(index_counter_gpu.get()[0])
        if reduced_nphotons == 0:
            return event.Photons()
        
        # Then allocate new storage space
        pos = ga.empty(shape=reduced_nphotons, dtype=ga.vec.float3)
        dir = ga.empty(shape=reduced_nphotons, dtype=ga.vec.float3)
        pol = ga.empty(shape=reduced_nphotons, dtype=ga.vec.float3)
        wavelengths = ga.empty(shape=reduced_nphotons, dtype=np.float32)
        t = ga.empty(shape=reduced_nphotons, dtype=np.float32)
        last_hit_triangles = ga.empty(shape=reduced_nphotons, dtype=np.int32)
        flags = ga.empty(shape=reduced_nphotons, dtype=np.uint32)
        weights = ga.empty(shape=reduced_nphotons, dtype=np.float32)
        evidx = ga.empty(shape=reduced_nphotons, dtype=np.uint32)
        channels = ga.empty(shape=reduced_nphotons, dtype=np.int32)
        indices = ga.empty(shape=reduced_nphotons, dtype=np.int32)

        # Copy hits
        index_counter_gpu.fill(0)
        for first_photon, photons_this_round, blocks in \
                chunk_iterator(nphotons, nthreads_per_block, max_blocks):
            self.gpu_funcs.copy_photon_hits(np.int32(start_photon+first_photon), 
                                        np.int32(photons_this_round), 
                                        np.uint32(target_flag),
                                        gpu_detector.solid_id_map,
                                        gpu_detector.detector_gpu,
                                        index_counter_gpu, 
                                        self.pos, self.dir, self.wavelengths, self.pol, self.t, self.flags, self.last_hit_triangles, self.weights, self.evidx,
                                        pos, dir, wavelengths, pol, t, flags, last_hit_triangles, weights, evidx, channels, indices,
                                        block=(nthreads_per_block,1,1), 
                                        grid=(blocks, 1))
        assert index_counter_gpu.get()[0] == reduced_nphotons
            
        pos = pos.get().view(np.float32).reshape((len(pos),3))
        dir = dir.get().view(np.float32).reshape((len(dir),3))
        pol = pol.get().view(np.float32).reshape((len(pol),3))
        wavelengths = wavelengths.get()
        t = t.get()
        last_hit_triangles = last_hit_triangles.get()
        flags = flags.get()
        weights = weights.get()
        evidx = evidx.get()
        channels = channels.get()
        indices = indices.get() - np.int32(start_photon)
        return event.Photons(pos, dir, pol, wavelengths, t, last_hit_triangles, flags, weights, evidx, channels, indices)
        
    def iterate_copies(self):
        '''Returns an iterator that yields GPUPhotonsSlice objects
        corresponding to the event copies stored in ``self``.'''
        for i in range(self.ncopies):
            window = slice(self.true_nphotons*i, self.true_nphotons*(i+1))
            yield GPUPhotonsSlice(pos=self.pos[window],
                                  dir=self.dir[window],
                                  pol=self.pol[window],
                                  wavelengths=self.wavelengths[window],
                                  t=self.t[window],
                                  last_hit_triangles=self.last_hit_triangles[window],
                                  flags=self.flags[window],
                                  weights=self.weights[window],
                                  evidx=self.evidx[window])

    @profile_if_possible
    def propagate(self, gpu_geometry, rng_states=None, nthreads_per_block=64,
                  max_blocks=1024, max_steps=10, use_weights=False,
                  scatter_first=0, track=False, seed=None,
                  photon_id_offset=0, step_offset=None,
                  roulette_threshold=0.0, persistent=True):
        """Propagate photons on GPU to termination or max_steps, whichever
        comes first.

        Uses stateless counter-based Philox-4x32-10 RNG keyed by
        ``(seed, photon_id + photon_id_offset, step)``, so results are
        deterministic independent of batch size, thread/block configuration,
        or tracking mode.

        When ``persistent=True`` (the default, used whenever ``track=False``
        and ``nthreads_per_block`` is a positive multiple of 32), launches a
        single persistent-thread work-stealing kernel that keeps photons in
        registers and refills idle warp lanes dynamically from a global work
        counter.

        When ``use_weights=True`` and ``roulette_threshold > 0``, unbiased
        Russian roulette is applied after each surviving step when a photon's
        weight falls below ``roulette_threshold``.

        May be called repeatedly without reloading photon information if
        single-stepping through photon history.
        """
        if roulette_threshold < 0.0 or roulette_threshold > 1.0:
            raise ValueError('roulette_threshold must be in [0.0, 1.0].')
        nphotons = self.pos.size
        if nphotons == 0:
            return ([], []) if track else None
        if max_steps <= 0:
            if track:
                input_queue = np.empty(shape=nphotons, dtype=np.uint32)
                for copy in range(self.ncopies):
                    input_queue[copy::self.ncopies] = np.arange(self.true_nphotons, dtype=np.uint32) + copy * self.true_nphotons
                input_queue_gpu = ga.to_gpu(input_queue)
                return ([input_queue], [self.copy_queue(input_queue_gpu, nphotons).get()])
            return None

        rng_seed = int(seed) if seed is not None else get_rng_seed(rng_states)
        base_step = self._steps_propagated if step_offset is None else int(step_offset)
        propagate_funcs = GPUFuncs(get_cu_module('propagate.cu', options=gpu_geometry.cuda_options))

        if persistent and not track and nthreads_per_block >= 32 and (nthreads_per_block % 32 == 0):
            func = propagate_funcs.propagate_persistent
            dev = cuda.Context.get_device()
            num_sms = dev.get_attribute(cuda.device_attribute.MULTIPROCESSOR_COUNT)
            max_regs_sm = dev.get_attribute(cuda.device_attribute.MAX_REGISTERS_PER_MULTIPROCESSOR)
            max_threads_sm = dev.get_attribute(cuda.device_attribute.MAX_THREADS_PER_MULTIPROCESSOR)
            regs_per_thread = max(1, int(func.num_regs))
            # Estimate resident blocks/SM from register and thread limits
            # (warp register granularity is 256 regs on Volta/Turing/Ampere/Ada/Hopper).
            warps_per_block = nthreads_per_block // 32
            regs_per_warp = ((regs_per_thread * 32 + 255) // 256) * 256
            blocks_by_regs = max_regs_sm // max(1, regs_per_warp * warps_per_block)
            blocks_by_threads = max_threads_sm // nthreads_per_block
            blocks_per_sm = max(1, min(blocks_by_regs, blocks_by_threads))
            needed_blocks = (nphotons + nthreads_per_block - 1) // nthreads_per_block
            grid_blocks = min(needed_blocks, num_sms * blocks_per_sm)
            if max_blocks is not None and max_blocks > 0:
                grid_blocks = min(grid_blocks, int(max_blocks))
            grid_blocks = max(1, int(grid_blocks))

            counters_gpu = getattr(self, '_persistent_counters', None)
            if counters_gpu is None:
                counters_gpu = ga.zeros(shape=2, dtype=np.uint32)
                self._persistent_counters = counters_gpu
            else:
                counters_gpu.fill(0)

            func(
                np.int32(nphotons), np.int32(self.true_nphotons), np.int32(self.ncopies),
                counters_gpu,
                np.uint64(rng_seed), np.uint64(photon_id_offset),
                np.uint32(base_step),
                self.pos, self.dir, self.wavelengths, self.pol, self.t,
                self.flags, self.last_hit_triangles, self.weights,
                np.int32(max_steps), np.int32(use_weights), np.int32(scatter_first),
                np.float32(roulette_threshold),
                gpu_geometry.gpudata,
                block=(nthreads_per_block, 1, 1), grid=(grid_blocks, 1))

            if step_offset is None:
                self._steps_propagated += int(max_steps)

            if counters_gpu[1:2].get()[0]:
                print("WARNING: ABORTED PHOTONS", file=sys.stderr)
            return

        step = 0
        input_queue = np.empty(shape=nphotons+1, dtype=np.uint32)
        input_queue[0] = 0
        # Order photons initially in the queue to put the clones next to each other
        for copy in range(self.ncopies):
            input_queue[1+copy::self.ncopies] = np.arange(self.true_nphotons, dtype=np.uint32) + copy * self.true_nphotons
        input_queue_gpu = ga.to_gpu(input_queue)
        output_queue = np.zeros(shape=nphotons+1, dtype=np.uint32)
        output_queue[0] = 1
        output_queue_gpu = ga.to_gpu(output_queue)
        
        if track:
            step_photon_ids = []
            step_photons = []
            #save the first step for all photons in the input queue
            step_photon_ids.append(input_queue_gpu[1:nphotons+1].get())
            step_photons.append(self.copy_queue(input_queue_gpu[1:],nphotons).get())

        while step < max_steps:
            # Just finish the rest of the steps if the # of photons is low and not tracking
            if not track and (nphotons < nthreads_per_block * 16 * 8 or use_weights):
                nsteps = max_steps - step
            else:
                nsteps = 1

            for first_photon, photons_this_round, blocks in \
                    chunk_iterator(nphotons, nthreads_per_block, max_blocks):
                propagate_funcs.propagate(
                    np.int32(first_photon), np.int32(photons_this_round),
                    input_queue_gpu[1:], output_queue_gpu,
                    np.uint64(rng_seed), np.uint64(photon_id_offset),
                    np.uint32(base_step + step),
                    self.pos, self.dir, self.wavelengths, self.pol, self.t,
                    self.flags, self.last_hit_triangles, self.weights, self.evidx,
                    np.int32(nsteps), np.int32(use_weights), np.int32(scatter_first),
                    np.float32(roulette_threshold),
                    gpu_geometry.gpudata,
                    block=(nthreads_per_block,1,1), grid=(blocks, 1))
            
            if track: #save the next step for all photons in the input queue
                step_photon_ids.append(input_queue_gpu[1:nphotons+1].get())
                step_photons.append(self.copy_queue(input_queue_gpu[1:],nphotons).get())
            
            step += nsteps
            scatter_first = 0 # Only allow non-zero in first pass

            if step < max_steps:
                temp = input_queue_gpu
                input_queue_gpu = output_queue_gpu
                output_queue_gpu = temp
                # Assign with a numpy array of length 1 to silence
                # warning from PyCUDA about setting array with different strides/storage orders.
                output_queue_gpu[:1].set(np.ones(shape=1, dtype=np.uint32))
                nphotons = input_queue_gpu[:1].get()[0] - 1
                if nphotons == 0:
                    break

        if step_offset is None:
            self._steps_propagated += step

        if ga.max(self.flags).get() & (1 << 31):
            print("WARNING: ABORTED PHOTONS", file=sys.stderr)
        
        if track:
            return step_photon_ids,step_photons

    @profile_if_possible
    def copy_queue(self, queue_gpu, nphotons, nthreads_per_block=64, max_blocks=1024,
               start_photon=0):
               
        # Allocate new storage space
        pos = ga.empty(shape=nphotons, dtype=ga.vec.float3)
        dir = ga.empty(shape=nphotons, dtype=ga.vec.float3)
        pol = ga.empty(shape=nphotons, dtype=ga.vec.float3)
        wavelengths = ga.empty(shape=nphotons, dtype=np.float32)
        t = ga.empty(shape=nphotons, dtype=np.float32)
        last_hit_triangles = ga.empty(shape=nphotons, dtype=np.int32)
        flags = ga.empty(shape=nphotons, dtype=np.uint32)
        weights = ga.empty(shape=nphotons, dtype=np.float32)
        evidx = ga.empty(shape=nphotons, dtype=np.uint32)

        # And finaly copy photons, if there are any
        if nphotons > 0:
            for first_photon, photons_this_round, blocks in chunk_iterator(nphotons, nthreads_per_block, max_blocks):
                self.gpu_funcs.copy_photon_queue(np.int32(start_photon+first_photon), 
                                            np.int32(photons_this_round), 
                                            queue_gpu, 
                                            self.pos, self.dir, self.wavelengths, self.pol, self.t, self.flags, self.last_hit_triangles, self.weights, self.evidx,
                                            pos, dir, wavelengths, pol, t, flags, last_hit_triangles, weights, evidx,
                                            block=(nthreads_per_block,1,1), 
                                            grid=(blocks, 1))
        return GPUPhotonsSlice(pos, dir, pol, wavelengths, t, last_hit_triangles, flags, weights, evidx)
        
    @profile_if_possible
    def select(self, target_flag, nthreads_per_block=64, max_blocks=1024,
               start_photon=None, nphotons=None):
        '''Return a new GPUPhoton object containing only photons that
        have a particular bit set in their history word.'''
        if start_photon is None:
            start_photon = 0
        if nphotons is None:
            nphotons = self.pos.size - start_photon

        index_counter_gpu = ga.zeros(shape=1, dtype=np.uint32)

        # First count how much space we need
        for first_photon, photons_this_round, blocks in \
                chunk_iterator(nphotons, nthreads_per_block, max_blocks):
            self.gpu_funcs.count_photons(np.int32(start_photon+first_photon), 
                                         np.int32(photons_this_round),
                                         np.uint32(target_flag),
                                         index_counter_gpu, self.flags,
                                         block=(nthreads_per_block,1,1), 
                                         grid=(blocks, 1))
        reduced_nphotons = int(index_counter_gpu.get()[0])
        # Then allocate new storage space
        pos = ga.empty(shape=reduced_nphotons, dtype=ga.vec.float3)
        dir = ga.empty(shape=reduced_nphotons, dtype=ga.vec.float3)
        pol = ga.empty(shape=reduced_nphotons, dtype=ga.vec.float3)
        wavelengths = ga.empty(shape=reduced_nphotons, dtype=np.float32)
        t = ga.empty(shape=reduced_nphotons, dtype=np.float32)
        last_hit_triangles = ga.empty(shape=reduced_nphotons, dtype=np.int32)
        flags = ga.empty(shape=reduced_nphotons, dtype=np.uint32)
        weights = ga.empty(shape=reduced_nphotons, dtype=np.float32)
        evidx = ga.empty(shape=reduced_nphotons, dtype=np.uint32)

        # And finaly copy photons, if there are any
        if reduced_nphotons > 0:
            index_counter_gpu.fill(0)
            for first_photon, photons_this_round, blocks in \
                    chunk_iterator(nphotons, nthreads_per_block, max_blocks):
                self.gpu_funcs.copy_photons(np.int32(start_photon+first_photon), 
                                            np.int32(photons_this_round), 
                                            np.uint32(target_flag),
                                            index_counter_gpu, 
                                            self.pos, self.dir, self.wavelengths, self.pol, self.t, self.flags, self.last_hit_triangles, self.weights, self.evidx,
                                            pos, dir, wavelengths, pol, t, flags, last_hit_triangles, weights, evidx,
                                            block=(nthreads_per_block,1,1), 
                                            grid=(blocks, 1))
            assert index_counter_gpu.get()[0] == reduced_nphotons
        return GPUPhotonsSlice(pos, dir, pol, wavelengths, t, last_hit_triangles, flags, weights, evidx)

    def __len__(self):
        return self.pos.size

class GPUPhotonsSlice(GPUPhotons):
    '''A `slice`-like view of a subrange of another GPU photons array.
    Works exactly like an instance of GPUPhotons, but the GPU storage
    is taken from another GPUPhotons instance.

    Returned by the GPUPhotons.iterate_copies() iterator.'''
    def __init__(self, pos, dir, pol, wavelengths, t, last_hit_triangles,
                 flags, weights, evidx):
        '''Create new object using slices of GPUArrays from an instance
        of GPUPhotons.  NOTE THESE ARE NOT CPU ARRAYS!'''
        self.pos = pos
        self.dir = dir
        self.pol = pol
        self.wavelengths = wavelengths
        self.t = t
        self.last_hit_triangles = last_hit_triangles
        self.flags = flags
        self.weights = weights
        self.evidx = evidx

        module = get_cu_module('propagate.cu', options=cuda_options + ('-DCHROMA_SAH_BVH',))
        self.gpu_funcs = GPUFuncs(module)

        self.true_nphotons = len(pos)
        self.ncopies = 1
        self._steps_propagated = 0

    def __del__(self):
        pass # Do nothing, because we don't own any of our GPU memory
