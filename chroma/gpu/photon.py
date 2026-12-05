import numpy as np
import sys
import gc
from pycuda import gpuarray as ga
import pycuda.driver as cuda

from chroma.tools import profile_if_possible
from chroma import event
from chroma.log import logger
from chroma.gpu.tools import get_cu_module, cuda_options, GPUFuncs, \
    chunk_iterator, to_float3, get_rng_seed, is_cuda_array, as_gpuarray

_FLOAT32_ONE_BITS = 0x3F800000
_INT32_NEG_ONE_BITS = 0xFFFFFFFF


def _memset_d32(dst_gpu, value_bits, count, stream=None):
    if count <= 0:
        return
    if stream is not None:
        cuda.memset_d32_async(int(dst_gpu.gpudata), int(value_bits), int(count), stream)
    else:
        cuda.memset_d32(int(dst_gpu.gpudata), int(value_bits), int(count))


def _memcpy_dtod(dst_ptr, src_ptr, nbytes, stream=None):
    if nbytes <= 0:
        return
    if stream is not None:
        cuda.memcpy_dtod_async(int(dst_ptr), int(src_ptr), int(nbytes), stream)
    else:
        cuda.memcpy_dtod(int(dst_ptr), int(src_ptr), int(nbytes))


def _photon_len(photons):
    try:
        return len(photons)
    except TypeError:
        pass
    if hasattr(photons, 'wavelengths') and photons.wavelengths is not None:
        return int(photons.wavelengths.shape[0])
    return int(photons.pos.shape[0])


def _upload_field(dst_gpu, src, n, dtype, stream=None):
    if n <= 0:
        return
    if is_cuda_array(src):
        src_gpu = as_gpuarray(src, dtype=dtype, shape=(n,))
        _memcpy_dtod(dst_gpu.gpudata, src_gpu.gpudata, n * np.dtype(dtype).itemsize, stream=stream)
    else:
        if dtype == ga.vec.float3:
            host_arr = to_float3(src)
        else:
            host_arr = np.ascontiguousarray(src, dtype=dtype)
        if stream is not None:
            cuda.memcpy_htod_async(int(dst_gpu.gpudata), host_arr, stream)
        else:
            dst_gpu.set(host_arr)


class GPUPhotons(object):
    def __init__(self, photons, ncopies=1, copy_flags=True, copy_triangles=True, copy_weights=True, stream=None):
        """Load ``photons`` onto the GPU, replicating as requested.

           ``photons`` may be a host :class:`chroma.event.Photons` or any
           object whose fields expose ``__cuda_array_interface__`` (PyCUDA
           ``GPUArray``, CuPy, PyTorch CUDA tensors, etc.). Device fields are
           copied directly GPU-to-GPU without a host round-trip.

           Args:
               - photons: chroma.event.Photons or GPU photon container
                   Photon state information to load onto GPU
               - ncopies: int, *optional*
                   Number of times to replicate the photons
                   on the GPU.  This is used if you want
                   to propagate the same event many times,
                   for example in a likelihood calculation.

                   The amount of GPU storage will be proportionally
                   larger if ncopies > 1, so be careful.
               - stream: pycuda.driver.Stream, *optional*
                   CUDA stream for asynchronous copies/fills.
        """
        nphotons = _photon_len(photons)
        total = nphotons * ncopies
        self.pos = ga.empty(shape=total, dtype=ga.vec.float3)
        self.dir = ga.empty(shape=total, dtype=ga.vec.float3)
        self.pol = ga.empty(shape=total, dtype=ga.vec.float3)
        self.wavelengths = ga.empty(shape=total, dtype=np.float32)
        self.t = ga.empty(shape=total, dtype=np.float32)
        self.last_hit_triangles = ga.empty(shape=total, dtype=np.int32)
        self.flags = ga.empty(shape=total, dtype=np.uint32)
        self.weights = ga.empty(shape=total, dtype=np.float32)
        self.evidx = ga.empty(shape=total, dtype=np.uint32)

        # Assign the provided photons to the beginning (possibly
        # the entire array if ncopies is 1)
        if nphotons > 0:
            _upload_field(self.pos[:nphotons], photons.pos, nphotons, ga.vec.float3, stream=stream)
            _upload_field(self.dir[:nphotons], photons.dir, nphotons, ga.vec.float3, stream=stream)
            _upload_field(self.pol[:nphotons], photons.pol, nphotons, ga.vec.float3, stream=stream)
            _upload_field(self.wavelengths[:nphotons], photons.wavelengths, nphotons, np.float32, stream=stream)

            t_src = getattr(photons, 't', None)
            if t_src is not None:
                _upload_field(self.t[:nphotons], t_src, nphotons, np.float32, stream=stream)
            else:
                _memset_d32(self.t, 0, total, stream=stream)

            tri_src = getattr(photons, 'last_hit_triangles', None)
            if copy_triangles and tri_src is not None:
                _upload_field(self.last_hit_triangles[:nphotons], tri_src, nphotons, np.int32, stream=stream)
            else:
                _memset_d32(self.last_hit_triangles, _INT32_NEG_ONE_BITS, total, stream=stream)

            flags_src = getattr(photons, 'flags', None)
            if copy_flags and flags_src is not None:
                _upload_field(self.flags[:nphotons], flags_src, nphotons, np.uint32, stream=stream)
            else:
                _memset_d32(self.flags, 0, total, stream=stream)

            weights_src = getattr(photons, 'weights', None)
            if copy_weights and weights_src is not None:
                _upload_field(self.weights[:nphotons], weights_src, nphotons, np.float32, stream=stream)
            else:
                _memset_d32(self.weights, _FLOAT32_ONE_BITS, total, stream=stream)

            evidx_src = getattr(photons, 'evidx', None)
            if evidx_src is not None:
                _upload_field(self.evidx[:nphotons], evidx_src, nphotons, np.uint32, stream=stream)
            else:
                _memset_d32(self.evidx, 0, total, stream=stream)

        module = get_cu_module('propagate.cu', options=cuda_options + ('-DCHROMA_SAH_BVH',))
        self.gpu_funcs = GPUFuncs(module)

        # Replicate the photons to the rest of the slots if needed
        if ncopies > 1 and nphotons > 0:
            max_blocks = 1024
            nthreads_per_block = 64
            for first_photon, photons_this_round, blocks in \
                    chunk_iterator(nphotons, nthreads_per_block, max_blocks):
                self.gpu_funcs.photon_duplicate(np.int32(first_photon), np.int32(photons_this_round),
                                                self.pos, self.dir, self.wavelengths, self.pol, self.t, 
                                                self.flags, self.last_hit_triangles, self.weights, self.evidx,
                                                np.int32(ncopies-1), 
                                                np.int32(nphotons),
                                                block=(nthreads_per_block,1,1), grid=(blocks, 1),
                                                stream=stream)

        # Save the duplication information for the iterate_copies() method
        self.true_nphotons = nphotons
        self.ncopies = ncopies
        self._steps_propagated = 0

    @classmethod
    def from_device(cls, pos, dir, pol, wavelengths, t=None,
                    last_hit_triangles=None, flags=None, weights=None,
                    evidx=None, copy=False, stream=None):
        """Construct a :class:`GPUPhotons` directly from GPU arrays exposing
        ``__cuda_array_interface__`` (PyCUDA, CuPy, PyTorch, Numba, etc.).

        When ``copy=False`` (the default), the returned ``GPUPhotons`` wraps
        the caller's device buffers with zero copy (allocating defaults on GPU
        only for omitted optional fields). Note that :meth:`propagate` mutates
        photon arrays in place; pass ``copy=True`` to preserve the inputs.
        """
        pos_gpu = as_gpuarray(pos, dtype=ga.vec.float3)
        n = int(pos_gpu.size)
        dir_gpu = as_gpuarray(dir, dtype=ga.vec.float3, shape=(n,))
        pol_gpu = as_gpuarray(pol, dtype=ga.vec.float3, shape=(n,))
        wl_gpu = as_gpuarray(wavelengths, dtype=np.float32, shape=(n,))

        if copy:
            src = type('_DevicePhotons', (), {
                'pos': pos_gpu, 'dir': dir_gpu, 'pol': pol_gpu,
                'wavelengths': wl_gpu, 't': t,
                'last_hit_triangles': last_hit_triangles,
                'flags': flags, 'weights': weights, 'evidx': evidx,
            })()
            return cls(src, copy_flags=(flags is not None),
                       copy_triangles=(last_hit_triangles is not None),
                       copy_weights=(weights is not None), stream=stream)

        if t is None:
            t_gpu = ga.empty(shape=n, dtype=np.float32)
            _memset_d32(t_gpu, 0, n, stream=stream)
        else:
            t_gpu = as_gpuarray(t, dtype=np.float32, shape=(n,))

        if last_hit_triangles is None:
            tri_gpu = ga.empty(shape=n, dtype=np.int32)
            _memset_d32(tri_gpu, _INT32_NEG_ONE_BITS, n, stream=stream)
        else:
            tri_gpu = as_gpuarray(last_hit_triangles, dtype=np.int32, shape=(n,))

        if flags is None:
            flags_gpu = ga.empty(shape=n, dtype=np.uint32)
            _memset_d32(flags_gpu, 0, n, stream=stream)
        else:
            flags_gpu = as_gpuarray(flags, dtype=np.uint32, shape=(n,))

        if weights is None:
            weights_gpu = ga.empty(shape=n, dtype=np.float32)
            _memset_d32(weights_gpu, _FLOAT32_ONE_BITS, n, stream=stream)
        else:
            weights_gpu = as_gpuarray(weights, dtype=np.float32, shape=(n,))

        if evidx is None:
            evidx_gpu = ga.empty(shape=n, dtype=np.uint32)
            _memset_d32(evidx_gpu, 0, n, stream=stream)
        else:
            evidx_gpu = as_gpuarray(evidx, dtype=np.uint32, shape=(n,))

        obj = cls.__new__(cls)
        obj.pos = pos_gpu
        obj.dir = dir_gpu
        obj.pol = pol_gpu
        obj.wavelengths = wl_gpu
        obj.t = t_gpu
        obj.last_hit_triangles = tri_gpu
        obj.flags = flags_gpu
        obj.weights = weights_gpu
        obj.evidx = evidx_gpu
        module = get_cu_module('propagate.cu', options=cuda_options + ('-DCHROMA_SAH_BVH',))
        obj.gpu_funcs = GPUFuncs(module)
        obj.true_nphotons = n
        obj.ncopies = 1
        obj._steps_propagated = 0
        return obj

    @classmethod
    def from_batch(cls, photon_list, copy_flags=True, copy_triangles=False,
                   copy_weights=False, stream=None, host_staging=None):
        """Gather a list of event photon containers (host :class:`event.Photons`
        or GPU photon containers exposing ``__cuda_array_interface__``) into a
        single contiguous :class:`GPUPhotons`, assigning ``evidx`` to each
        event's index in the batch.

        GPU inputs are copied device-to-device with zero host round-trip.
        """
        counts = [_photon_len(p) for p in photon_list]
        total = int(sum(counts))

        # Fast path: all inputs are host event.Photons and no async staging needed
        all_host = all(
            (not is_cuda_array(p.pos)) for p in photon_list if _photon_len(p) > 0
        )
        if all_host and stream is None:
            batch_photons = event.Photons.join(photon_list)
            batch_photons.evidx = np.repeat(np.arange(len(photon_list), dtype=np.uint32), counts)
            return cls(batch_photons, copy_flags=copy_flags,
                       copy_triangles=copy_triangles, copy_weights=copy_weights)

        obj = cls.__new__(cls)
        obj.pos = ga.empty(shape=total, dtype=ga.vec.float3)
        obj.dir = ga.empty(shape=total, dtype=ga.vec.float3)
        obj.pol = ga.empty(shape=total, dtype=ga.vec.float3)
        obj.wavelengths = ga.empty(shape=total, dtype=np.float32)
        obj.t = ga.empty(shape=total, dtype=np.float32)
        obj.last_hit_triangles = ga.empty(shape=total, dtype=np.int32)
        obj.flags = ga.empty(shape=total, dtype=np.uint32)
        obj.weights = ga.empty(shape=total, dtype=np.float32)
        obj.evidx = ga.empty(shape=total, dtype=np.uint32)

        module = get_cu_module('propagate.cu', options=cuda_options + ('-DCHROMA_SAH_BVH',))
        obj.gpu_funcs = GPUFuncs(module)
        obj.true_nphotons = total
        obj.ncopies = 1
        obj._steps_propagated = 0

        if total == 0:
            return obj

        if not copy_triangles:
            _memset_d32(obj.last_hit_triangles, _INT32_NEG_ONE_BITS, total, stream=stream)
        if not copy_flags:
            _memset_d32(obj.flags, 0, total, stream=stream)
        if not copy_weights:
            _memset_d32(obj.weights, _FLOAT32_ONE_BITS, total, stream=stream)

        if all_host and host_staging is not None and stream is not None:
            # Pack host batch into pinned staging buffer for true async H2D
            batch_photons = event.Photons.join(photon_list)
            batch_evidx = np.repeat(np.arange(len(photon_list), dtype=np.uint32), counts)
            fields = [
                (obj.pos, to_float3(batch_photons.pos), ga.vec.float3),
                (obj.dir, to_float3(batch_photons.dir), ga.vec.float3),
                (obj.pol, to_float3(batch_photons.pol), ga.vec.float3),
                (obj.wavelengths, np.ascontiguousarray(batch_photons.wavelengths, dtype=np.float32), np.float32),
                (obj.t, np.ascontiguousarray(batch_photons.t, dtype=np.float32), np.float32),
                (obj.evidx, batch_evidx, np.uint32),
            ]
            if copy_triangles:
                fields.append((obj.last_hit_triangles, np.ascontiguousarray(batch_photons.last_hit_triangles, dtype=np.int32), np.int32))
            if copy_flags:
                fields.append((obj.flags, np.ascontiguousarray(batch_photons.flags, dtype=np.uint32), np.uint32))
            if copy_weights:
                fields.append((obj.weights, np.ascontiguousarray(batch_photons.weights, dtype=np.float32), np.float32))

            total_bytes = sum(total * np.dtype(dt).itemsize for _, _, dt in fields)
            host_staging.ensure(total_bytes)
            offset_bytes = 0
            for dst_gpu, src_arr, dt in fields:
                nbytes = total * np.dtype(dt).itemsize
                pinned_view = host_staging.view(total, dt, byte_offset=offset_bytes)
                pinned_view[...] = src_arr
                cuda.memcpy_htod_async(int(dst_gpu.gpudata), pinned_view, stream)
                offset_bytes += nbytes
            return obj

        offset = 0
        for ev_i, (p, count) in enumerate(zip(photon_list, counts)):
            if count <= 0:
                continue
            sl = slice(offset, offset + count)
            _upload_field(obj.pos[sl], p.pos, count, ga.vec.float3, stream=stream)
            _upload_field(obj.dir[sl], p.dir, count, ga.vec.float3, stream=stream)
            _upload_field(obj.pol[sl], p.pol, count, ga.vec.float3, stream=stream)
            _upload_field(obj.wavelengths[sl], p.wavelengths, count, np.float32, stream=stream)

            t_src = getattr(p, 't', None)
            if t_src is not None:
                _upload_field(obj.t[sl], t_src, count, np.float32, stream=stream)
            else:
                _memset_d32(obj.t[sl], 0, count, stream=stream)

            if copy_triangles:
                tri_src = getattr(p, 'last_hit_triangles', None)
                if tri_src is not None:
                    _upload_field(obj.last_hit_triangles[sl], tri_src, count, np.int32, stream=stream)
                else:
                    _memset_d32(obj.last_hit_triangles[sl], _INT32_NEG_ONE_BITS, count, stream=stream)

            if copy_flags:
                flags_src = getattr(p, 'flags', None)
                if flags_src is not None:
                    _upload_field(obj.flags[sl], flags_src, count, np.uint32, stream=stream)
                else:
                    _memset_d32(obj.flags[sl], 0, count, stream=stream)

            if copy_weights:
                weights_src = getattr(p, 'weights', None)
                if weights_src is not None:
                    _upload_field(obj.weights[sl], weights_src, count, np.float32, stream=stream)
                else:
                    _memset_d32(obj.weights[sl], _FLOAT32_ONE_BITS, count, stream=stream)

            _memset_d32(obj.evidx[sl], ev_i, count, stream=stream)
            offset += count

        return obj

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

    def _queue_d2h_fields(self, fields, stream, pinned_buf, byte_offset=0):
        """Queue async D2H copies of ``fields`` (list of ``(gpu_array, shape, dtype)``)
        into ``pinned_buf`` on ``stream``. Returns ``(views, next_byte_offset)``."""
        total_bytes = byte_offset
        specs = []
        for gpu_arr, shape, dtype in fields:
            dt = np.dtype(dtype)
            count = int(np.prod(shape)) if isinstance(shape, tuple) else int(shape)
            nbytes = count * dt.itemsize
            specs.append((gpu_arr, shape, dt, total_bytes, nbytes))
            total_bytes += nbytes
        pinned_buf.ensure(total_bytes)
        views = []
        for gpu_arr, shape, dt, off, nbytes in specs:
            view = pinned_buf.view(shape, dt, byte_offset=off)
            if nbytes > 0:
                cuda.memcpy_dtoh_async(view, int(gpu_arr.gpudata), stream)
            views.append(view)
        return views, total_bytes

    def queue_get_async(self, stream, pinned_buf, byte_offset=0):
        """Queue async D2H copy of all photon fields on ``stream`` into
        ``pinned_buf``. Returns ``(views, next_byte_offset)``; call
        :meth:`unpack_photons_views` after synchronizing ``stream``."""
        n = self.pos.size
        fields = [
            (self.pos, (n, 3), np.float32),
            (self.dir, (n, 3), np.float32),
            (self.pol, (n, 3), np.float32),
            (self.wavelengths, (n,), np.float32),
            (self.t, (n,), np.float32),
            (self.last_hit_triangles, (n,), np.int32),
            (self.flags, (n,), np.uint32),
            (self.weights, (n,), np.float32),
            (self.evidx, (n,), np.uint32),
        ]
        return self._queue_d2h_fields(fields, stream, pinned_buf, byte_offset=byte_offset)

    @staticmethod
    def unpack_photons_views(views, start_photon=0):
        """Copy unpacked pinned host views into an independent :class:`event.Photons`."""
        pos = views[0].copy()
        dir = views[1].copy()
        pol = views[2].copy()
        wavelengths = views[3].copy()
        t = views[4].copy()
        last_hit_triangles = views[5].copy()
        flags = views[6].copy()
        weights = views[7].copy()
        evidx = views[8].copy()
        if len(views) == 9:
            return event.Photons(pos, dir, pol, wavelengths, t,
                                 last_hit_triangles, flags, weights, evidx)
        channels = views[9].copy()
        indices = views[10].copy()
        if start_photon:
            indices = (indices - np.int32(start_photon)).astype(np.int32)
        return event.Photons(pos, dir, pol, wavelengths, t,
                             last_hit_triangles, flags, weights, evidx,
                             channels, indices)

    def queue_flat_hits_async(self, gpu_detector, stream, pinned_buf,
                              count_pinned, target_flag=(0x1 << 2),
                              nthreads_per_block=64, max_blocks=1024,
                              start_photon=0, nphotons=None, byte_offset=0):
        """Compact detected hits and queue async D2H copies into ``pinned_buf``
        on ``stream`` (synchronizing only ``stream`` to read the 4-byte hit
        count, without blocking other CUDA streams).

        Returns ``(views, gpu_refs, next_byte_offset)``. Keep ``gpu_refs``
        alive until ``stream`` completes the queued D2H copies.
        """
        if nphotons is None:
            nphotons = self.pos.size - start_photon
        if nphotons <= 0:
            return None, (), byte_offset

        index_counter_gpu = ga.empty(shape=1, dtype=np.uint32)
        _memset_d32(index_counter_gpu, 0, 1, stream=stream)

        for first_photon, photons_this_round, blocks in chunk_iterator(nphotons, nthreads_per_block, max_blocks):
            self.gpu_funcs.count_photon_hits(
                np.int32(start_photon + first_photon),
                np.int32(photons_this_round),
                np.uint32(target_flag),
                self.flags,
                gpu_detector.solid_id_map,
                self.last_hit_triangles,
                gpu_detector.detector_gpu,
                index_counter_gpu,
                block=(nthreads_per_block, 1, 1),
                grid=(blocks, 1),
                stream=stream)

        cuda.memcpy_dtoh_async(count_pinned, int(index_counter_gpu.gpudata), stream)
        count_event = cuda.Event(cuda.event_flags.DISABLE_TIMING)
        count_event.record(stream)
        count_event.synchronize()
        reduced_nphotons = int(count_pinned[0])
        if reduced_nphotons == 0:
            return None, (), byte_offset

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

        _memset_d32(index_counter_gpu, 0, 1, stream=stream)
        for first_photon, photons_this_round, blocks in chunk_iterator(nphotons, nthreads_per_block, max_blocks):
            self.gpu_funcs.copy_photon_hits(
                np.int32(start_photon + first_photon),
                np.int32(photons_this_round),
                np.uint32(target_flag),
                gpu_detector.solid_id_map,
                gpu_detector.detector_gpu,
                index_counter_gpu,
                self.pos, self.dir, self.wavelengths, self.pol, self.t,
                self.flags, self.last_hit_triangles, self.weights, self.evidx,
                pos, dir, wavelengths, pol, t, flags, last_hit_triangles,
                weights, evidx, channels, indices,
                block=(nthreads_per_block, 1, 1),
                grid=(blocks, 1),
                stream=stream)

        gpu_refs = (index_counter_gpu, pos, dir, pol, wavelengths, t,
                    last_hit_triangles, flags, weights, evidx, channels, indices)
        fields = [
            (pos, (reduced_nphotons, 3), np.float32),
            (dir, (reduced_nphotons, 3), np.float32),
            (pol, (reduced_nphotons, 3), np.float32),
            (wavelengths, (reduced_nphotons,), np.float32),
            (t, (reduced_nphotons,), np.float32),
            (last_hit_triangles, (reduced_nphotons,), np.int32),
            (flags, (reduced_nphotons,), np.uint32),
            (weights, (reduced_nphotons,), np.float32),
            (evidx, (reduced_nphotons,), np.uint32),
            (channels, (reduced_nphotons,), np.int32),
            (indices, (reduced_nphotons,), np.int32),
        ]
        views, next_offset = self._queue_d2h_fields(fields, stream, pinned_buf, byte_offset=byte_offset)
        return views, gpu_refs, next_offset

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
                  roulette_threshold=0.0, persistent=True,
                  stream=None, check_abort=True,
                  record_attribution=False, solid_nominal_masks=None,
                  rng_photon_ids=None):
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

        When ``stream`` is provided with ``persistent=True``, launches
        asynchronously on that CUDA stream. Pass ``check_abort=False`` to
        avoid synchronizing the host on the abort-flag readback.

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

        if solid_nominal_masks is not None:
            record_attribution = True

        if record_attribution:
            attr = getattr(self, '_attribution', None)
            if attr is None or base_step == 0:
                attr = {
                    'bounce_count': ga.zeros(shape=nphotons, dtype=np.uint32),
                    'stray_count': ga.zeros(shape=nphotons, dtype=np.uint32),
                    'first_stray_solid': ga.empty(shape=nphotons, dtype=np.int32),
                    'stray_solid': ga.empty(shape=nphotons, dtype=np.int32),
                    'stray_flags': ga.zeros(shape=nphotons, dtype=np.uint32),
                    'stray_pos': ga.zeros(shape=nphotons, dtype=ga.vec.float3),
                    'path_hash': ga.empty(shape=nphotons, dtype=np.uint64),
                }
                _memset_d32(attr['first_stray_solid'], _INT32_NEG_ONE_BITS, nphotons, stream=stream)
                _memset_d32(attr['stray_solid'], _INT32_NEG_ONE_BITS, nphotons, stream=stream)
                fnv_basis = np.full(nphotons, np.uint64(14695981039346656037), dtype=np.uint64)
                if stream is not None:
                    cuda.memcpy_htod_async(int(attr['path_hash'].gpudata), fnv_basis, stream)
                else:
                    attr['path_hash'].set(fnv_basis)
                self._attribution = attr
            solid_ids_arg = gpu_geometry.solid_id_map
            if solid_nominal_masks is not None:
                if isinstance(solid_nominal_masks, ga.GPUArray):
                    solid_masks_gpu = solid_nominal_masks
                else:
                    solid_masks_gpu = ga.to_gpu(np.ascontiguousarray(solid_nominal_masks, dtype=np.uint32))
                solid_masks_arg = solid_masks_gpu
            else:
                solid_masks_gpu = None
                solid_masks_arg = np.uint64(0)
            attr_args = (
                solid_ids_arg, solid_masks_arg,
                attr['bounce_count'], attr['stray_count'],
                attr['first_stray_solid'], attr['stray_solid'],
                attr['stray_flags'], attr['stray_pos'], attr['path_hash'],
            )
        else:
            solid_masks_gpu = None
            null_ptr = np.uint64(0)
            attr_args = (null_ptr, null_ptr, null_ptr, null_ptr, null_ptr, null_ptr, null_ptr, null_ptr, null_ptr)

        if rng_photon_ids is not None:
            if isinstance(rng_photon_ids, ga.GPUArray):
                rng_ids_gpu = rng_photon_ids
            else:
                rng_ids_gpu = ga.to_gpu(np.ascontiguousarray(rng_photon_ids, dtype=np.uint64))
            rng_ids_arg = rng_ids_gpu
            persistent = False
        else:
            rng_ids_gpu = None
            rng_ids_arg = np.uint64(0)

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
                counters_gpu = ga.empty(shape=2, dtype=np.uint32)
                self._persistent_counters = counters_gpu
            _memset_d32(counters_gpu, 0, 2, stream=stream)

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
                *attr_args,
                block=(nthreads_per_block, 1, 1), grid=(grid_blocks, 1),
                stream=stream)

            if step_offset is None:
                self._steps_propagated += int(max_steps)

            if check_abort:
                if stream is not None:
                    stream.synchronize()
                if counters_gpu[1:2].get()[0]:
                    logger.warning("Aborted photons detected (NAN_ABORT flag set)")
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
                    rng_ids_arg,
                    *attr_args,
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
            logger.warning("Aborted photons detected (NAN_ABORT flag set)")
        
        if track:
            return step_photon_ids,step_photons

    def get_attribution(self, indices=None, nthreads_per_block=64, max_blocks=1024):
        """Return a :class:`chroma.event.PathAttribution` recorded during propagation.

        If ``indices`` is provided (1D array of photon indices), only those
        photons' attribution records are gathered on GPU before D2H transfer.
        """
        attr = getattr(self, '_attribution', None)
        if attr is None:
            return None
        if indices is None:
            pos = attr['stray_pos'].get().view(np.float32).reshape((-1, 3))
            return event.PathAttribution(
                bounce_count=attr['bounce_count'].get(),
                stray_count=attr['stray_count'].get(),
                first_stray_solid=attr['first_stray_solid'].get(),
                stray_solid=attr['stray_solid'].get(),
                stray_flags=attr['stray_flags'].get(),
                stray_pos=pos,
                path_hash=attr['path_hash'].get(),
            )

        idx_arr = np.ascontiguousarray(indices, dtype=np.int32).reshape(-1)
        m = len(idx_arr)
        if m == 0:
            return event.PathAttribution()

        idx_gpu = ga.to_gpu(idx_arr)
        out_bounce = ga.empty(shape=m, dtype=np.uint32)
        out_stray_count = ga.empty(shape=m, dtype=np.uint32)
        out_first_stray_solid = ga.empty(shape=m, dtype=np.int32)
        out_stray_solid = ga.empty(shape=m, dtype=np.int32)
        out_stray_flags = ga.empty(shape=m, dtype=np.uint32)
        out_stray_pos = ga.empty(shape=m, dtype=ga.vec.float3)
        out_hash = ga.empty(shape=m, dtype=np.uint64)

        for first_idx, count_round, blocks in chunk_iterator(m, nthreads_per_block, max_blocks):
            self.gpu_funcs.gather_attribution(
                np.int32(first_idx), np.int32(count_round),
                idx_gpu,
                attr['bounce_count'], attr['stray_count'],
                attr['first_stray_solid'], attr['stray_solid'],
                attr['stray_flags'], attr['stray_pos'], attr['path_hash'],
                out_bounce, out_stray_count,
                out_first_stray_solid, out_stray_solid,
                out_stray_flags, out_stray_pos, out_hash,
                block=(nthreads_per_block, 1, 1), grid=(blocks, 1))

        return event.PathAttribution(
            bounce_count=out_bounce.get(),
            stray_count=out_stray_count.get(),
            first_stray_solid=out_first_stray_solid.get(),
            stray_solid=out_stray_solid.get(),
            stray_flags=out_stray_flags.get(),
            stray_pos=out_stray_pos.get().view(np.float32).reshape((m, 3)),
            path_hash=out_hash.get(),
        )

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

    def __getitem__(self, key):
        '''Return a zero-copy :class:`GPUPhotonsSlice` view for a contiguous slice.'''
        if not isinstance(key, slice):
            raise TypeError('GPUPhotons indexing supports slices only, got %s' % type(key).__name__)
        if key.step not in (None, 1):
            raise ValueError('GPUPhotons slicing only supports step=1 (contiguous views)')
        return GPUPhotonsSlice(
            pos=self.pos[key],
            dir=self.dir[key],
            pol=self.pol[key],
            wavelengths=self.wavelengths[key],
            t=self.t[key],
            last_hit_triangles=self.last_hit_triangles[key],
            flags=self.flags[key],
            weights=self.weights[key],
            evidx=self.evidx[key],
        )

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
