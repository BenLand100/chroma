import numpy as np
import pytools
import pycuda.tools
from pycuda import characterize
import pycuda.driver as cuda
import pycuda.compiler
from pycuda import gpuarray as ga

from chroma.cuda import srcdir

# standard nvcc options
cuda_options = ('--use_fast_math',)#, '--ptxas-options=-v']

@pycuda.tools.context_dependent_memoize
def get_cu_module(name, options=None, include_source_directory=True):
    """Returns a pycuda.compiler.SourceModule object from a CUDA source file
    located in the chroma cuda directory at cuda/[name]."""
    if options is None:
        options = []
    elif isinstance(options, tuple):
        options = list(options)
    else:
        raise TypeError('`options` must be a tuple.')

    if include_source_directory:
        options += ['-I' + srcdir]

    with open('%s/%s' % (srcdir, name)) as f:
        source = f.read()

    return pycuda.compiler.SourceModule(source, options=options,
                                        no_extern_c=True)

@pytools.memoize
def get_cu_source(name):
    """Get the source code for a CUDA source file located in the chroma cuda
    directory at src/[name]."""
    with open('%s/%s' % (srcdir, name)) as f:
        source = f.read()
    return source

class GPUFuncs(object):
    """Simple container class for GPU functions as attributes."""
    def __init__(self, module):
        self.module = module
        self.funcs = {}

    def __getattr__(self, name):
        try:
            return self.funcs[name]
        except KeyError:
            f = self.module.get_function(name)
            self.funcs[name] = f
            return f

init_rng_src = """
#include <curand_kernel.h>

extern "C"
{

__global__ void init_rng(int nthreads, curandState *s, unsigned long long seed, unsigned long long offset)
{
	int id = blockIdx.x*blockDim.x + threadIdx.x;

	if (id >= nthreads)
		return;

	curand_init(seed, id, offset, &s[id]);
}

} // extern "C"
"""

@pycuda.tools.context_dependent_memoize
def _get_init_rng_info():
    state_size = characterize.sizeof('curandStateXORWOW', '#include <curand_kernel.h>')
    module = pycuda.compiler.SourceModule(init_rng_src, no_extern_c=True)
    return state_size, module.get_function('init_rng')

_rng_state_seeds = {}

def get_rng_states(size, seed=1):
    "Return `size` number of CUDA random number generator states."
    state_size, init_rng = _get_init_rng_info()
    rng_states = cuda.mem_alloc(size * state_size)

    init_rng(np.int32(size), rng_states, np.uint64(seed), np.uint64(0), block=(64,1,1), grid=(size//64+1,1))
    _rng_state_seeds[int(rng_states)] = int(seed)

    return rng_states

def get_rng_seed(rng_states, default=1):
    "Return the seed associated with an allocation from `get_rng_states`."
    if rng_states is None:
        return int(default)
    return _rng_state_seeds.get(int(rng_states), int(default))

def to_float3(arr):
    "Returns an pycuda.gpuarray.vec.float3 array from an (N,3) array."
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    return arr.view(ga.vec.float3)[:,0]

def to_uint3(arr):
    "Returns a pycuda.gpuarray.vec.uint3 array from an (N,3) array."
    arr = np.ascontiguousarray(arr, dtype=np.uint32)
    return arr.view(ga.vec.uint3)[:,0]

def chunk_iterator(nelements, nthreads_per_block=64, max_blocks=1024):
    """Iterator that yields tuples with the values requried to process
    a long array in multiple kernel passes on the GPU.

    Each yielded value is of the form,
        (first_index, elements_this_iteration, nblocks_this_iteration)

    Example:
        >>> list(chunk_iterator(300, 32, 2))
        [(0, 64, 2), (64, 64, 2), (128, 64, 2), (192, 64, 2), (256, 9, 1)]
    """
    first = 0
    while first < nelements:
        elements_left = nelements - first
        blocks = int(elements_left // nthreads_per_block)
        if elements_left % nthreads_per_block != 0:
            blocks += 1 # Round up only if needed
        blocks = min(max_blocks, blocks)
        elements_this_round = min(elements_left, blocks * nthreads_per_block)

        yield (first, elements_this_round, blocks)
        first += elements_this_round

def create_cuda_context(device_id=None):
    """Initialize and return a CUDA context on the specified device.
    If device_id is None, the default device is used."""
    if device_id is None:
        try:
            context = pycuda.tools.make_default_context()
        except cuda.LogicError:
            # initialize cuda
            cuda.init()
            context = pycuda.tools.make_default_context()
    else:
        try:
            device = cuda.Device(device_id)
        except cuda.LogicError:
            # initialize cuda
            cuda.init()
            device = cuda.Device(device_id)
        context = device.make_context()

    context.set_cache_config(cuda.func_cache.PREFER_L1)

    return context

vec_dtypes = set([ x for x in list(ga.vec.__dict__.values()) if isinstance(x,np.dtype) ])

def make_gpu_struct(size, members):
    buf = bytearray(size)

    i = 0
    for member in members:
        if isinstance(member, ga.GPUArray):
            member = member.gpudata

        if isinstance(member, cuda.DeviceAllocation):
            if i % 8:
                raise Exception('cannot align 64-bit pointer. '
                                'arrange struct member variables in order of '
                                'decreasing size.')

            raw = np.intp(int(member)).tobytes()
            if i + 8 > size:
                raise ValueError('struct buffer overflow: %d > %d' % (i + 8, size))
            buf[i:i+8] = raw
            i += 8
        elif hasattr(member, 'dtype') and (np.isscalar(member) or (member.dtype in vec_dtypes and member.shape == ())):
            raw = member.tobytes()
            nbytes = len(raw)
            if i + nbytes > size:
                raise ValueError('struct buffer overflow: %d > %d' % (i + nbytes, size))
            buf[i:i+nbytes] = raw
            i += nbytes
        else:
            raise TypeError('expected a GPU device pointer or numpy scalar/vector type.')

    struct = cuda.mem_alloc(size)
    cuda.memcpy_htod(struct, bytes(buf))
    return struct

def format_size(size):
    if size < 1e3:
        return '%.1f%s' % (size, ' ')
    elif size < 1e6:
        return '%.1f%s' % (size/1e3, 'K')
    elif size < 1e9:
        return '%.1f%s' % (size/1e6, 'M')
    else:
        return '%.1f%s' % (size/1e9, 'G')

def format_array(name, array):
    return '%-15s %6s %6s' % \
        (name, format_size(len(array)), format_size(array.nbytes))

def Mapped(array):
    '''Analog to pycuda.driver.InOut(), but indicates this array
    is memory mapped to the device space and should not be copied.

    To simplify coding, Mapped() will pass anything with a gpudata
    member, like a gpuarray, through unchanged.
    '''
    if hasattr(array, 'gpudata'):
        return array
    else:
        return np.intp(array.base.get_device_pointer())

def mapped_alloc(pagelocked_alloc_func, shape, dtype, write_combined):
    '''Returns a pagelocked host array mapped into the CUDA device
    address space, with a gpudata field set so it just works with CUDA 
    functions.'''
    flags = cuda.host_alloc_flags.DEVICEMAP
    if write_combined:
        flags |= cuda.host_alloc_flags.WRITECOMBINED
    array = pagelocked_alloc_func(shape=shape, dtype=dtype, mem_flags=flags)
    return array

def mapped_empty(shape, dtype, write_combined=False):
    '''See mapped_alloc()'''
    return mapped_alloc(cuda.pagelocked_empty, shape, dtype, write_combined)

def mapped_empty_like(other, write_combined=False):
    '''See mapped_alloc()'''
    return mapped_alloc(cuda.pagelocked_empty, other.shape, other.dtype,
                        write_combined)

def mapped_zeros(shape, dtype, write_combined=False):
    '''See mapped_alloc()'''
    return mapped_alloc(cuda.pagelocked_zeros, shape, dtype, write_combined)

def mapped_zeros_like(other, write_combined=False):
    '''See mapped_alloc()'''
    return mapped_alloc(cuda.pagelocked_zeros, other.shape, other.dtype,
                        write_combined)


def is_cuda_array(obj):
    '''Return True if ``obj`` is a PyCUDA GPUArray or exposes ``__cuda_array_interface__``.'''
    return isinstance(obj, ga.GPUArray) or hasattr(obj, '__cuda_array_interface__')


def _is_c_contiguous(shape, strides, itemsize):
    '''Return True if ``strides`` represent a C-contiguous layout for ``shape``.'''
    if strides is None:
        return True
    expected = []
    stride = int(itemsize)
    for extent in reversed(shape):
        expected.insert(0, stride)
        stride *= max(1, int(extent))
    for extent, actual, exp in zip(shape, strides, expected):
        if int(extent) > 1 and int(actual) != exp:
            return False
    return True


def as_gpuarray(obj, dtype=None, shape=None, allow_int_reinterpret=True):
    '''Wrap any ``__cuda_array_interface__`` object (PyCUDA, CuPy, PyTorch,
    Numba, etc.) as a PyCUDA :class:`GPUArray` without any host round-trip.

    Returns a zero-copy view whenever the source buffer is C-contiguous and
    has a compatible dtype/layout (including viewing ``(N, 3) float32`` as
    ``(N,) float3`` and reinterpreting 32-bit signed/unsigned integers when
    ``allow_int_reinterpret=True``). If a dtype conversion is required (e.g.
    ``float64`` -> ``float32``), the cast is performed on the GPU.

    Raises ``TypeError`` if ``obj`` does not reside on a CUDA device, or
    ``ValueError`` if the device array is non-contiguous or has incompatible
    shape/size.
    '''
    if isinstance(obj, ga.GPUArray):
        if not obj.flags.c_contiguous and obj.size > 1:
            raise ValueError('non-contiguous GPUArray is not supported')
        src_shape = obj.shape
        src_dtype = obj.dtype
        ptr = int(obj.gpudata) if obj.gpudata is not None else 0
        owner = obj
    else:
        iface = getattr(obj, '__cuda_array_interface__', None)
        if iface is None:
            raise TypeError('object does not expose __cuda_array_interface__')
        src_shape = tuple(int(s) for s in iface['shape'])
        src_dtype = np.dtype(iface['typestr'])
        strides = iface.get('strides', None)
        if not _is_c_contiguous(src_shape, strides, src_dtype.itemsize):
            raise ValueError('non-contiguous CUDA array is not supported')
        ptr = int(iface['data'][0])
        owner = obj

    src_size = int(np.prod(src_shape)) if src_shape else 1
    target_dtype = src_dtype if dtype is None else np.dtype(dtype)

    # Handle zero-size arrays cleanly without dereferencing null pointers.
    if src_size == 0:
        if shape is not None:
            out_shape = tuple(int(s) for s in shape)
        elif target_dtype == ga.vec.float3 and len(src_shape) == 2 and src_shape[1] == 3:
            out_shape = (0,)
        else:
            out_shape = src_shape
        return ga.empty(shape=out_shape, dtype=target_dtype)

    # Special case: viewing (N, 3) float32 (or float64 -> cast) as (N,) float3
    if target_dtype == ga.vec.float3:
        if src_dtype == ga.vec.float3 or (src_dtype.kind == 'V' and src_dtype.itemsize == 12):
            out_shape = (src_size,) if shape is None else tuple(int(s) for s in shape)
            if int(np.prod(out_shape)) != src_size:
                raise ValueError('cannot reshape CUDA array of size %d into shape %s' % (src_size, out_shape))
            if isinstance(obj, ga.GPUArray) and obj.dtype == ga.vec.float3 and obj.shape == out_shape:
                return obj
            return ga.GPUArray(shape=out_shape, dtype=ga.vec.float3, gpudata=ptr, base=owner)
        if len(src_shape) == 2 and src_shape[1] == 3:
            n = src_shape[0]
            out_shape = (n,) if shape is None else tuple(int(s) for s in shape)
            if int(np.prod(out_shape)) != n:
                raise ValueError('cannot reshape CUDA array of %d vectors into shape %s' % (n, out_shape))
            if src_dtype == np.float32:
                return ga.GPUArray(shape=out_shape, dtype=ga.vec.float3, gpudata=ptr, base=owner)
            # Cast on GPU to float32, then view as float3
            raw = ga.GPUArray(shape=src_shape, dtype=src_dtype, gpudata=ptr, base=owner)
            f32 = raw.astype(np.float32)
            return ga.GPUArray(shape=out_shape, dtype=ga.vec.float3, gpudata=int(f32.gpudata), base=f32)
        raise ValueError('expected (N, 3) float32 or (N,) float3 CUDA array, got shape=%s dtype=%s' % (src_shape, src_dtype))

    out_shape = src_shape if shape is None else tuple(int(s) for s in shape)
    if int(np.prod(out_shape)) != src_size:
        raise ValueError('cannot reshape CUDA array of size %d into shape %s' % (src_size, out_shape))

    same_dtype = (src_dtype == target_dtype)
    reinterpret_int = (
        allow_int_reinterpret
        and src_dtype.kind in ('i', 'u')
        and target_dtype.kind in ('i', 'u')
        and src_dtype.itemsize == target_dtype.itemsize
    )
    if same_dtype or reinterpret_int:
        if isinstance(obj, ga.GPUArray) and same_dtype and obj.shape == out_shape:
            return obj
        return ga.GPUArray(shape=out_shape, dtype=target_dtype, gpudata=ptr, base=owner)

    raw = ga.GPUArray(shape=src_shape, dtype=src_dtype, gpudata=ptr, base=owner)
    casted = raw.astype(target_dtype)
    if casted.shape != out_shape:
        casted = ga.GPUArray(shape=out_shape, dtype=target_dtype, gpudata=int(casted.gpudata), base=casted)
    return casted


class PinnedBuffer(object):
    '''Reusable page-locked host byte buffer to avoid repeated ``cuMemHostAlloc``
    overhead across pipelined batches.'''
    def __init__(self, initial_bytes=0):
        self._buf = None
        self._capacity = 0
        if initial_bytes > 0:
            self.ensure(initial_bytes)

    def ensure(self, nbytes):
        nbytes = int(nbytes)
        if nbytes > self._capacity:
            # Grow geometrically to amortize allocations
            new_cap = max(nbytes, self._capacity * 2, 4096)
            self._buf = cuda.pagelocked_empty(new_cap, dtype=np.uint8)
            self._capacity = new_cap
        return self._buf

    def view(self, shape, dtype, byte_offset=0):
        dtype = np.dtype(dtype)
        count = int(np.prod(shape)) if isinstance(shape, tuple) else int(shape)
        nbytes = count * dtype.itemsize
        end = int(byte_offset) + nbytes
        self.ensure(end)
        return self._buf[byte_offset:end].view(dtype).reshape(shape)
