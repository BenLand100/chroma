"""GPU-side photon source generators.

All generators draw photons directly on the active CUDA device using stateless
Philox-4x32-10 RNG and return a :class:`chroma.gpu.photon.GPUPhotons` instance
with zero host round-trip. Returned objects can be sliced (``photons[a:b]``),
wrapped in :class:`chroma.event.Event`, or passed directly to
:meth:`chroma.sim.Simulation.simulate`.
"""

import numpy as np
from pycuda import gpuarray as ga
import pycuda.driver as cuda

from chroma.gpu.photon import GPUPhotons
from chroma.gpu.tools import get_cu_module, cuda_options, GPUFuncs, \
    chunk_iterator, to_float3


def _make_empty_gpu_photons(nphotons):
    obj = GPUPhotons.__new__(GPUPhotons)
    obj.pos = ga.empty(shape=nphotons, dtype=ga.vec.float3)
    obj.dir = ga.empty(shape=nphotons, dtype=ga.vec.float3)
    obj.pol = ga.empty(shape=nphotons, dtype=ga.vec.float3)
    obj.wavelengths = ga.empty(shape=nphotons, dtype=np.float32)
    obj.t = ga.empty(shape=nphotons, dtype=np.float32)
    obj.last_hit_triangles = ga.empty(shape=nphotons, dtype=np.int32)
    obj.flags = ga.empty(shape=nphotons, dtype=np.uint32)
    obj.weights = ga.empty(shape=nphotons, dtype=np.float32)
    obj.evidx = ga.empty(shape=nphotons, dtype=np.uint32)
    propagate_mod = get_cu_module('propagate.cu', options=cuda_options + ('-DCHROMA_SAH_BVH',))
    obj.gpu_funcs = GPUFuncs(propagate_mod)
    obj.true_nphotons = int(nphotons)
    obj.ncopies = 1
    obj._steps_propagated = 0
    return obj


def _get_source_funcs():
    return GPUFuncs(get_cu_module('sources.cu', options=cuda_options))


def _parse_wavelength(wavelength):
    if isinstance(wavelength, (tuple, list, np.ndarray)):
        if len(wavelength) != 2:
            raise ValueError('wavelength range must be a 2-tuple (min, max)')
        wl_min = float(wavelength[0])
        wl_max = float(wavelength[1])
        if wl_max < wl_min:
            raise ValueError('wavelength max (%g) must be >= min (%g)' % (wl_max, wl_min))
        return np.float32(wl_min), np.float32(wl_max)
    wl = np.float32(wavelength)
    return wl, wl


def _make_float3_scalar(vec):
    arr = np.asarray(vec, dtype=np.float32).reshape(3)
    return ga.vec.make_float3(float(arr[0]), float(arr[1]), float(arr[2]))


def _normalize_vec3(vec, name='direction'):
    arr = np.asarray(vec, dtype=np.float64).reshape(3)
    norm = np.linalg.norm(arr)
    if norm <= 0.0 or not np.isfinite(norm):
        raise ValueError('%s must be a non-zero finite 3-vector' % name)
    return (arr / norm).astype(np.float32)


def _resolve_seed(seed):
    if seed is None:
        return int(np.random.randint(0, 2**32 - 1, dtype=np.uint64))
    return int(seed)


def photon_bombs(nphotons, centres, voxel_size=0.0, wavelength=400.0, t0=0.0,
                 seed=None, offset=0, nthreads_per_block=256, max_blocks=1024,
                 stream=None):
    """Generate ``nphotons`` isotropic photons with random linear polarization
    for each row of ``centres`` (shape ``(K, 3)``), uniform in a cube of side
    ``voxel_size`` mm centered on each centre.

    Args:
        nphotons: int
            Photons per centre.
        centres: array-like of shape ``(K, 3)``
            Centre coordinates (mm).
        voxel_size: float, optional
            Side length (mm) of cubic emission volume around each centre.
            ``0.0`` emits from the exact centre point.
        wavelength: float or ``(wl_min, wl_max)``, optional
            Constant wavelength (nm) or uniform range.
        t0: float, optional
            Initial photon time (ns).
        seed: int, optional
            Philox-4x32-10 RNG seed.
        offset: int, optional
            Starting photon ID offset in the RNG stream.
        stream: pycuda.driver.Stream, optional
            CUDA stream for asynchronous generation.

    Returns:
        :class:`chroma.gpu.photon.GPUPhotons` of length ``K * nphotons``.
    """
    nphotons = int(nphotons)
    if nphotons < 0:
        raise ValueError('nphotons must be >= 0')
    if voxel_size < 0.0:
        raise ValueError('voxel_size must be >= 0')
    centres_arr = np.asarray(centres, dtype=np.float32).reshape(-1, 3)
    ncentres = centres_arr.shape[0]
    total = nphotons * ncentres
    out = _make_empty_gpu_photons(total)
    if total == 0:
        return out

    wl_min, wl_max = _parse_wavelength(wavelength)
    rng_seed = _resolve_seed(seed)
    centres_f3 = to_float3(centres_arr)
    centres_gpu = ga.empty(shape=ncentres, dtype=ga.vec.float3)
    if stream is not None:
        cuda.memcpy_htod_async(int(centres_gpu.gpudata), centres_f3, stream)
    else:
        centres_gpu.set(centres_f3)
    funcs = _get_source_funcs()

    for first, count, blocks in chunk_iterator(total, nthreads_per_block, max_blocks):
        funcs.gen_isotropic_bombs(
            np.int32(first), np.int32(count), np.int32(nphotons),
            centres_gpu,
            np.float32(voxel_size), wl_min, wl_max, np.float32(t0),
            np.uint64(rng_seed), np.uint64(offset),
            out.pos, out.dir, out.pol, out.wavelengths, out.t,
            out.last_hit_triangles, out.flags, out.weights, out.evidx,
            block=(nthreads_per_block, 1, 1), grid=(blocks, 1),
            stream=stream)
    return out


def isotropic_bomb(nphotons, pos=(0.0, 0.0, 0.0), voxel_size=0.0,
                   wavelength=400.0, t0=0.0, seed=None, offset=0,
                   nthreads_per_block=256, max_blocks=1024, stream=None):
    """Generate ``nphotons`` isotropic photons centered at ``pos`` (mm).

    See :func:`photon_bombs` for full parameter documentation.
    """
    return photon_bombs(
        nphotons, np.asarray(pos, dtype=np.float32).reshape(1, 3),
        voxel_size=voxel_size, wavelength=wavelength, t0=t0,
        seed=seed, offset=offset,
        nthreads_per_block=nthreads_per_block, max_blocks=max_blocks,
        stream=stream)


# TriChroma-compatible alias
photon_bomb = isotropic_bomb


def collimated_beam(nphotons, origin=(0.0, 0.0, 0.0), direction=(0.0, 0.0, 1.0),
                    radius=0.0, inner_radius=0.0, wavelength=400.0,
                    polarization=None, t0=0.0, seed=None, offset=0,
                    nthreads_per_block=256, max_blocks=1024, stream=None):
    """Generate ``nphotons`` collimated photons uniformly across a circular disk
    or annulus of ``inner_radius <= r <= radius`` (mm) centered at ``origin``
    in the plane perpendicular to ``direction``.

    Args:
        nphotons: int
            Number of photons to generate.
        origin: 3-vector
            Disk center (mm).
        direction: 3-vector
            Propagation direction (normalized automatically).
        radius: float, optional
            Outer beam radius (mm). ``0.0`` produces a pencil beam at ``origin``.
        inner_radius: float, optional
            Inner obscuration radius (mm), e.g. for a telescope secondary mirror.
        wavelength: float or ``(wl_min, wl_max)``, optional
            Constant wavelength (nm) or uniform range.
        polarization: 3-vector or None, optional
            If provided, projected perpendicular to ``direction`` and normalized.
            If ``None``, draws random linear polarization per photon.
        t0: float, optional
            Initial photon time (ns).
        seed: int, optional
            Philox-4x32-10 RNG seed.
        offset: int, optional
            Starting photon ID offset in the RNG stream.
        stream: pycuda.driver.Stream, optional
            CUDA stream for asynchronous generation.

    Returns:
        :class:`chroma.gpu.photon.GPUPhotons`.
    """
    nphotons = int(nphotons)
    if nphotons < 0:
        raise ValueError('nphotons must be >= 0')
    if radius < 0.0 or inner_radius < 0.0:
        raise ValueError('radius and inner_radius must be >= 0')
    if inner_radius > radius:
        raise ValueError('inner_radius (%g) must be <= radius (%g)' % (inner_radius, radius))

    dir_unit = _normalize_vec3(direction, 'direction')
    if polarization is not None:
        pol_arr = np.asarray(polarization, dtype=np.float64).reshape(3)
        pol_perp = pol_arr - np.dot(pol_arr, dir_unit.astype(np.float64)) * dir_unit.astype(np.float64)
        pol_norm = np.linalg.norm(pol_perp)
        if pol_norm <= 1e-12:
            raise ValueError('polarization must not be parallel to direction')
        pol_f3 = _make_float3_scalar(pol_perp / pol_norm)
        has_pol = np.int32(1)
    else:
        pol_f3 = ga.vec.make_float3(0.0, 0.0, 0.0)
        has_pol = np.int32(0)

    out = _make_empty_gpu_photons(nphotons)
    if nphotons == 0:
        return out

    wl_min, wl_max = _parse_wavelength(wavelength)
    rng_seed = _resolve_seed(seed)
    origin_f3 = _make_float3_scalar(origin)
    dir_f3 = _make_float3_scalar(dir_unit)
    funcs = _get_source_funcs()

    for first, count, blocks in chunk_iterator(nphotons, nthreads_per_block, max_blocks):
        funcs.gen_collimated_beam(
            np.int32(first), np.int32(count),
            origin_f3, dir_f3,
            np.float32(inner_radius), np.float32(radius),
            has_pol, pol_f3,
            wl_min, wl_max, np.float32(t0),
            np.uint64(rng_seed), np.uint64(offset),
            out.pos, out.dir, out.pol, out.wavelengths, out.t,
            out.last_hit_triangles, out.flags, out.weights, out.evidx,
            block=(nthreads_per_block, 1, 1), grid=(blocks, 1),
            stream=stream)
    return out


def point_cone(nphotons, origin=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0),
               half_angle=np.pi / 6.0, wavelength=400.0, polarization=None,
               t0=0.0, seed=None, offset=0, nthreads_per_block=256,
               max_blocks=1024, stream=None):
    """Generate ``nphotons`` from a point at ``origin`` uniformly in solid angle
    within a cone of ``half_angle`` (radians, in ``[0, pi]``) around ``axis``.

    Args:
        nphotons: int
            Number of photons to generate.
        origin: 3-vector
            Point source position (mm).
        axis: 3-vector
            Cone central axis (normalized automatically).
        half_angle: float, optional
            Cone half-angle in radians (``0`` = pencil beam, ``pi`` = isotropic).
        wavelength: float or ``(wl_min, wl_max)``, optional
            Constant wavelength (nm) or uniform range.
        polarization: 3-vector or None, optional
            If provided, projected perpendicular to each photon's direction.
            If ``None``, draws random linear polarization per photon.
        t0: float, optional
            Initial photon time (ns).
        seed: int, optional
            Philox-4x32-10 RNG seed.
        offset: int, optional
            Starting photon ID offset in the RNG stream.
        stream: pycuda.driver.Stream, optional
            CUDA stream for asynchronous generation.

    Returns:
        :class:`chroma.gpu.photon.GPUPhotons`.
    """
    nphotons = int(nphotons)
    if nphotons < 0:
        raise ValueError('nphotons must be >= 0')
    half_angle = float(half_angle)
    if half_angle < 0.0 or half_angle > np.pi:
        raise ValueError('half_angle must be in [0, pi]')

    axis_unit = _normalize_vec3(axis, 'axis')
    if polarization is not None:
        pol_unit = _normalize_vec3(polarization, 'polarization')
        pol_f3 = _make_float3_scalar(pol_unit)
        has_pol = np.int32(1)
    else:
        pol_f3 = ga.vec.make_float3(0.0, 0.0, 0.0)
        has_pol = np.int32(0)

    out = _make_empty_gpu_photons(nphotons)
    if nphotons == 0:
        return out

    wl_min, wl_max = _parse_wavelength(wavelength)
    rng_seed = _resolve_seed(seed)
    origin_f3 = _make_float3_scalar(origin)
    axis_f3 = _make_float3_scalar(axis_unit)
    cos_half_angle = np.float32(np.cos(half_angle))
    funcs = _get_source_funcs()

    for first, count, blocks in chunk_iterator(nphotons, nthreads_per_block, max_blocks):
        funcs.gen_point_cone(
            np.int32(first), np.int32(count),
            origin_f3, axis_f3, cos_half_angle,
            has_pol, pol_f3,
            wl_min, wl_max, np.float32(t0),
            np.uint64(rng_seed), np.uint64(offset),
            out.pos, out.dir, out.pol, out.wavelengths, out.t,
            out.last_hit_triangles, out.flags, out.weights, out.evidx,
            block=(nthreads_per_block, 1, 1), grid=(blocks, 1),
            stream=stream)
    return out


def _prepare_spectrum(spectrum):
    """Convert an optional ``(wavelengths_nm, weights)`` spectrum into GPU CDF arrays.

    Returns ``(n_spec, spec_wl_gpu_or_null, spec_cdf_gpu_or_null, keepalive_refs)``.
    """
    if spectrum is None:
        null = np.uint64(0)
        return np.int32(0), null, null, ()

    wls, weights = spectrum
    wls = np.asarray(wls, dtype=np.float64).reshape(-1)
    weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    if len(wls) == 0 or len(wls) != len(weights):
        raise ValueError('spectrum must be a pair of equal-length non-empty 1D arrays')
    if np.any(weights < 0.0) or not np.all(np.isfinite(weights)) or not np.all(np.isfinite(wls)):
        raise ValueError('spectrum wavelengths and weights must be finite with weights >= 0')

    order = np.argsort(wls)
    wls = wls[order]
    weights = weights[order]

    if len(wls) == 1:
        cdf = np.array([1.0], dtype=np.float32)
    else:
        # Trapezoidal CDF for continuous spectra; fallback to discrete cumulative sum
        # if all widths are zero or integral is zero.
        dw = np.diff(wls)
        seg = 0.5 * (weights[:-1] + weights[1:]) * dw
        total = float(np.sum(seg))
        if total > 0.0:
            cdf = np.empty(len(wls), dtype=np.float64)
            cdf[0] = 0.0
            cdf[1:] = np.cumsum(seg) / total
            cdf[-1] = 1.0
        else:
            wsum = float(np.sum(weights))
            if wsum <= 0.0:
                raise ValueError('spectrum total weight must be > 0')
            cdf = np.cumsum(weights) / wsum
            cdf[-1] = 1.0
        cdf = cdf.astype(np.float32)

    spec_wl_gpu = ga.to_gpu(np.ascontiguousarray(wls, dtype=np.float32))
    spec_cdf_gpu = ga.to_gpu(np.ascontiguousarray(cdf, dtype=np.float32))
    return np.int32(len(wls)), spec_wl_gpu, spec_cdf_gpu, (spec_wl_gpu, spec_cdf_gpu)


def collimated_star_field(nphotons, origin, axis, radius,
                          directions=None, field_angles=None,
                          fluxes=None, star_wavelengths=None,
                          inner_radius=0.0, wavelength=550.0, spectrum=None,
                          t0=0.0, seed=None, offset=0,
                          nthreads_per_block=256, max_blocks=1024,
                          stream=None):
    """Generate ``nphotons`` from a field of K collimated stars illuminating a
    circular/annular entrance aperture centered at ``origin`` perpendicular to
    ``axis``.

    Specify star directions via either:
      - ``directions``: array of shape ``(K, 3)`` (unit vectors), OR
      - ``field_angles``: array of shape ``(K, 2)`` of ``(theta_x, theta_y)``
        in radians relative to ``axis`` (small-angle tangent projection:
        ``dir = normalize(axis + tan(theta_x)*u + tan(theta_y)*v)``).

    Args:
        nphotons: int
            Total number of photons across all stars.
        origin: 3-vector
            Entrance aperture center (mm).
        axis: 3-vector
            Inward optical axis normal to the entrance aperture.
        radius: float
            Outer aperture radius (mm).
        directions: array-like of shape ``(K, 3)``, optional
            Star propagation directions.
        field_angles: array-like of shape ``(K, 2)``, optional
            Star field angles ``(theta_x, theta_y)`` in radians.
        fluxes: array-like of shape ``(K,)``, optional
            Relative photon flux per star (defaults to uniform).
        star_wavelengths: array-like of shape ``(K,)``, optional
            Per-star monochromatic wavelength (nm). Overrides ``wavelength``
            and ``spectrum``.
        inner_radius: float, optional
            Inner annular obscuration radius (mm).
        wavelength: float or ``(wl_min, wl_max)``, optional
            Shared wavelength or uniform range (nm) when ``spectrum`` and
            ``star_wavelengths`` are not given.
        spectrum: tuple ``(wavelengths_nm, weights)``, optional
            Tabulated polychromatic SED sampled for all stars.
    """
    nphotons = int(nphotons)
    if nphotons < 0:
        raise ValueError('nphotons must be >= 0')
    if radius < 0.0 or inner_radius < 0.0 or inner_radius > radius:
        raise ValueError('require 0 <= inner_radius <= radius')
    if (directions is None) == (field_angles is None):
        raise ValueError('specify exactly one of directions or field_angles')

    axis_unit = _normalize_vec3(axis, 'axis')
    if directions is not None:
        dirs = np.asarray(directions, dtype=np.float64)
        if dirs.ndim == 1:
            dirs = dirs.reshape(1, 3)
        if dirs.ndim != 2 or dirs.shape[1] != 3 or len(dirs) == 0:
            raise ValueError('directions must have shape (K, 3) with K >= 1')
        norms = np.linalg.norm(dirs, axis=1, keepdims=True)
        if np.any(norms <= 0.0) or not np.all(np.isfinite(norms)):
            raise ValueError('all star directions must be non-zero finite vectors')
        dirs_unit = (dirs / norms).astype(np.float32)
    else:
        ang = np.asarray(field_angles, dtype=np.float64)
        if ang.ndim == 1:
            ang = ang.reshape(1, 2)
        if ang.ndim != 2 or ang.shape[1] != 2 or len(ang) == 0:
            raise ValueError('field_angles must have shape (K, 2) with K >= 1')
        ax64 = axis_unit.astype(np.float64)
        ref = np.array([0.0, 0.0, 1.0]) if abs(ax64[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u = np.cross(ref, ax64)
        u /= np.linalg.norm(u)
        v = np.cross(ax64, u)
        tx = np.tan(ang[:, 0])[:, None]
        ty = np.tan(ang[:, 1])[:, None]
        dirs = ax64[None, :] + tx * u[None, :] + ty * v[None, :]
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        dirs_unit = dirs.astype(np.float32)

    n_stars = len(dirs_unit)
    if fluxes is None:
        star_cdf = (np.arange(1, n_stars + 1, dtype=np.float64) / n_stars).astype(np.float32)
    else:
        fl = np.asarray(fluxes, dtype=np.float64).reshape(-1)
        if len(fl) != n_stars or np.any(fl < 0.0) or np.sum(fl) <= 0.0:
            raise ValueError('fluxes must have length K, all >= 0, with positive sum')
        star_cdf = (np.cumsum(fl) / np.sum(fl)).astype(np.float32)
    star_cdf[-1] = 1.0

    out = _make_empty_gpu_photons(nphotons)
    if nphotons == 0:
        return out

    star_dirs_gpu = ga.to_gpu(to_float3(dirs_unit))
    star_cdf_gpu = ga.to_gpu(np.ascontiguousarray(star_cdf, dtype=np.float32))
    if star_wavelengths is not None:
        swl = np.asarray(star_wavelengths, dtype=np.float32).reshape(-1)
        if len(swl) != n_stars:
            raise ValueError('star_wavelengths must have length K')
        star_wls_gpu = ga.to_gpu(np.ascontiguousarray(swl, dtype=np.float32))
        has_star_wls = np.int32(1)
    else:
        star_wls_gpu = np.uint64(0)
        has_star_wls = np.int32(0)

    wl_min, wl_max = _parse_wavelength(wavelength)
    n_spec, spec_wl_gpu, spec_cdf_gpu, _spec_refs = _prepare_spectrum(spectrum)
    rng_seed = _resolve_seed(seed)
    origin_f3 = _make_float3_scalar(origin)
    axis_f3 = _make_float3_scalar(axis_unit)
    funcs = _get_source_funcs()

    for first, count, blocks in chunk_iterator(nphotons, nthreads_per_block, max_blocks):
        funcs.gen_collimated_star_field(
            np.int32(first), np.int32(count),
            origin_f3, axis_f3,
            np.float32(inner_radius), np.float32(radius),
            np.int32(n_stars),
            star_dirs_gpu, star_cdf_gpu, star_wls_gpu, has_star_wls,
            wl_min, wl_max,
            n_spec, spec_wl_gpu, spec_cdf_gpu,
            np.float32(t0),
            np.uint64(rng_seed), np.uint64(offset),
            out.pos, out.dir, out.pol, out.wavelengths, out.t,
            out.last_hit_triangles, out.flags, out.weights, out.evidx,
            block=(nthreads_per_block, 1, 1), grid=(blocks, 1),
            stream=stream)
    return out


def flat_field_aperture(nphotons, origin, axis, radius,
                        half_angle=np.deg2rad(2.0), min_half_angle=0.0,
                        inner_radius=0.0, lambertian=True,
                        wavelength=550.0, spectrum=None,
                        t0=0.0, seed=None, offset=0,
                        nthreads_per_block=256, max_blocks=1024,
                        stream=None):
    """Generate ``nphotons`` uniformly over a circular/annular entrance
    aperture with directions distributed within ``[min_half_angle, half_angle]``
    around ``axis`` (Lambertian cosine-weighted by default, or uniform in solid
    angle when ``lambertian=False``).

    Useful for both nominal flat-field illumination (small ``half_angle``
    covering the FOV) and out-of-field stray-light stress tests
    (``min_half_angle > 0``).
    """
    nphotons = int(nphotons)
    if nphotons < 0:
        raise ValueError('nphotons must be >= 0')
    if radius < 0.0 or inner_radius < 0.0 or inner_radius > radius:
        raise ValueError('require 0 <= inner_radius <= radius')
    half_angle = float(half_angle)
    min_half_angle = float(min_half_angle)
    max_allowed = 0.5 * np.pi if lambertian else np.pi
    if min_half_angle < 0.0 or half_angle < min_half_angle or half_angle > max_allowed:
        raise ValueError('require 0 <= min_half_angle <= half_angle <= %g' % max_allowed)

    axis_unit = _normalize_vec3(axis, 'axis')
    out = _make_empty_gpu_photons(nphotons)
    if nphotons == 0:
        return out

    wl_min, wl_max = _parse_wavelength(wavelength)
    n_spec, spec_wl_gpu, spec_cdf_gpu, _spec_refs = _prepare_spectrum(spectrum)
    rng_seed = _resolve_seed(seed)
    origin_f3 = _make_float3_scalar(origin)
    axis_f3 = _make_float3_scalar(axis_unit)
    sin2_min = np.float32(np.sin(min_half_angle) ** 2)
    sin2_max = np.float32(np.sin(half_angle) ** 2)
    cos_max = np.float32(np.cos(half_angle))
    cos_min = np.float32(np.cos(min_half_angle))
    funcs = _get_source_funcs()

    for first, count, blocks in chunk_iterator(nphotons, nthreads_per_block, max_blocks):
        funcs.gen_flat_field_aperture(
            np.int32(first), np.int32(count),
            origin_f3, axis_f3,
            np.float32(inner_radius), np.float32(radius),
            sin2_min, sin2_max, cos_max, cos_min,
            np.int32(1 if lambertian else 0),
            wl_min, wl_max,
            n_spec, spec_wl_gpu, spec_cdf_gpu,
            np.float32(t0),
            np.uint64(rng_seed), np.uint64(offset),
            out.pos, out.dir, out.pol, out.wavelengths, out.t,
            out.last_hit_triangles, out.flags, out.weights, out.evidx,
            block=(nthreads_per_block, 1, 1), grid=(blocks, 1),
            stream=stream)
    return out


cone_source = point_cone
