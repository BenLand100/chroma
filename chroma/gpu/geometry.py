import numpy as np
import pycuda.driver as cuda
from pycuda import gpuarray as ga
from pycuda import characterize

from chroma.geometry import standard_wavelengths
from chroma.gpu.tools import get_cu_module, get_cu_source, cuda_options, \
    chunk_iterator, format_array, format_size, to_uint3, to_float3, \
    make_gpu_struct, GPUFuncs, mapped_empty, Mapped

from chroma.log import logger


def _validate_cdf(name, cdf):
    if not np.all(np.isfinite(cdf)):
        raise ValueError(f'{name} contains non-finite values.')
    if np.any(cdf < -1e-5) or np.any(cdf > 1.0 + 1e-5):
        raise ValueError(f'{name} values must be in [0, 1].')
    if len(cdf) >= 2 and np.any(np.diff(cdf) < -1e-5):
        raise ValueError(f'{name} must be monotonically non-decreasing.')
    if len(cdf) > 0 and cdf[-1] < 1.0 - 1e-3:
        raise ValueError(f'{name} must be normalized to end at 1.0 (got {float(cdf[-1])}).')


def _validate_material_tables(material, refractive_index, absorption_length, scattering_length,
                              comp_probs, comp_wvl_cdfs, comp_time_cdfs, comp_abs_lengths):
    mname = getattr(material, 'name', repr(material))
    if not np.all(np.isfinite(refractive_index)) or np.any(refractive_index <= 0.0):
        raise ValueError(f'Material "{mname}" refractive_index must be finite and positive.')
    if np.any(np.isnan(absorption_length)) or np.any(absorption_length < 0.0):
        raise ValueError(f'Material "{mname}" absorption_length must be non-negative and not NaN.')
    if np.any(np.isnan(scattering_length)) or np.any(scattering_length < 0.0):
        raise ValueError(f'Material "{mname}" scattering_length must be non-negative and not NaN.')
    for idx, (prob, wvl_cdf, time_cdf, comp_abs) in enumerate(
            zip(comp_probs, comp_wvl_cdfs, comp_time_cdfs, comp_abs_lengths)):
        if not np.all(np.isfinite(prob)) or np.any(prob < -1e-5) or np.any(prob > 1.0 + 1e-5):
            raise ValueError(f'Material "{mname}" comp_reemission_prob[{idx}] must be in [0, 1].')
        if np.any(np.isnan(comp_abs)) or np.any(comp_abs < 0.0):
            raise ValueError(f'Material "{mname}" comp_absorption_length[{idx}] must be non-negative and not NaN.')
        if np.any(prob > 0.0):
            _validate_cdf(f'Material "{mname}" comp_reemission_wvl_cdf[{idx}]', wvl_cdf)
            _validate_cdf(f'Material "{mname}" comp_reemission_time_cdf[{idx}]', time_cdf)


def _validate_surface_tables(surface, detect, absorb, reemit, reflect_diffuse, reflect_specular,
                             eta, k, reemission_cdf, dichroic_reflects=None, dichroic_transmits=None):
    sname = getattr(surface, 'name', repr(surface))
    model = int(surface.model)
    if model in (0, 2):  # SURFACE_DEFAULT, SURFACE_WLS
        for field_name, arr in (
            ('detect', detect),
            ('absorb', absorb),
            ('reemit', reemit),
            ('reflect_diffuse', reflect_diffuse),
            ('reflect_specular', reflect_specular),
        ):
            if not np.all(np.isfinite(arr)) or np.any(arr < -1e-5) or np.any(arr > 1.0 + 1e-5):
                raise ValueError(f'Surface "{sname}" {field_name} must be finite and in [0, 1].')
        if model == 0:  # SURFACE_DEFAULT: all 5 channels are mutually exclusive
            total = detect + absorb + reemit + reflect_diffuse + reflect_specular
        else:  # SURFACE_WLS: reemit is conditional on absorb
            total = detect + absorb + reflect_diffuse + reflect_specular
        if np.any(total > 1.0 + 1e-4):
            raise ValueError(
                f'Surface "{sname}" probabilities sum to > 1.0 (max {float(np.max(total)):.6f}).'
            )
        if np.any(reemit > 0.0):
            _validate_cdf(f'Surface "{sname}" reemission_cdf', reemission_cdf)
    elif model == 1:  # SURFACE_COMPLEX
        if not np.all(np.isfinite(eta)) or np.any(eta <= 0.0):
            raise ValueError(f'Surface "{sname}" eta must be finite and positive for complex model.')
        if not np.all(np.isfinite(k)) or np.any(k < 0.0):
            raise ValueError(f'Surface "{sname}" k must be finite and non-negative for complex model.')
        if not np.all(np.isfinite(detect)) or np.any(detect < -1e-5) or np.any(detect > 1.0 + 1e-5):
            raise ValueError(f'Surface "{sname}" detect must be finite and in [0, 1].')
        if not np.isfinite(surface.thickness) or surface.thickness < 0.0:
            raise ValueError(f'Surface "{sname}" thickness must be finite and non-negative.')
    elif model == 3:  # SURFACE_DICHROIC
        if not surface.dichroic_props or len(surface.dichroic_props.angles) == 0:
            raise ValueError(f'Surface "{sname}" dichroic model requires non-empty dichroic_props.')
        angles = np.asarray(surface.dichroic_props.angles, dtype=np.float32)
        if not np.all(np.isfinite(angles)) or (len(angles) >= 2 and np.any(np.diff(angles) < 0.0)):
            raise ValueError(f'Surface "{sname}" dichroic_props.angles must be finite and non-decreasing.')
        for idx, (r, t) in enumerate(zip(dichroic_reflects, dichroic_transmits)):
            if not np.all(np.isfinite(r)) or np.any(r < -1e-5) or np.any(r > 1.0 + 1e-5):
                raise ValueError(f'Surface "{sname}" dichroic_reflect[{idx}] must be finite and in [0, 1].')
            if not np.all(np.isfinite(t)) or np.any(t < -1e-5) or np.any(t > 1.0 + 1e-5):
                raise ValueError(f'Surface "{sname}" dichroic_transmit[{idx}] must be finite and in [0, 1].')
            if np.any(r + t > 1.0 + 1e-4):
                raise ValueError(f'Surface "{sname}" dichroic reflect + transmit exceeds 1.0 at angle index {idx}.')


class GPUGeometry(object):
    def __init__(self, geometry, wavelengths=None, times=None, print_usage=False, min_free_gpu_mem=300e6):
        if wavelengths is None:
            wavelengths = standard_wavelengths

        w_diffs = np.diff(np.asarray(wavelengths, dtype=np.float64))
        if len(w_diffs) == 0 or not np.allclose(w_diffs, w_diffs[0], rtol=1e-4, atol=1e-5):
            raise ValueError('wavelengths must be equally spaced apart.')
        wavelength_step = float(wavelengths[-1] - wavelengths[0]) / (len(wavelengths) - 1)
            
        if times is None:
            time_step = 0.05
            times = np.arange(0,1000,time_step)
        else:
            t_diffs = np.diff(np.asarray(times, dtype=np.float64))
            if len(t_diffs) == 0 or not np.allclose(t_diffs, t_diffs[0], rtol=1e-4, atol=1e-5):
                raise ValueError('times must be equally spaced apart.')
            time_step = float(times[-1] - times[0]) / (len(times) - 1)

        geometry_source = get_cu_source('geometry_types.h')
        material_struct_size = characterize.sizeof('Material', geometry_source)
        surface_struct_size = characterize.sizeof('Surface', geometry_source)
        dichroicprops_struct_size = characterize.sizeof('DichroicProps', geometry_source)
        geometry_struct_size = characterize.sizeof('Geometry', geometry_source)

        self.material_data = []
        self.material_ptrs = []

        def interp_material_property(wavelengths, property):
            # note that it is essential that the material properties be
            # interpolated linearly. this fact is used in the propagation
            # code to guarantee that probabilities still sum to one.
            return np.interp(wavelengths, property[:,0], property[:,1]).astype(np.float32)

        for i in range(len(geometry.unique_materials)):
            material = geometry.unique_materials[i]

            if material is None:
                raise Exception('one or more triangles is missing a material.')

            refractive_index = interp_material_property(wavelengths, material.refractive_index)
            absorption_length = interp_material_property(wavelengths, material.absorption_length)
            scattering_length = interp_material_property(wavelengths, material.scattering_length)
            num_comp = len(material.comp_reemission_prob)
            assert num_comp == len(material.comp_reemission_wvl_cdf), 'component arrays must be same length'
            assert num_comp == len(material.comp_reemission_time_cdf), 'component arrays must be same length'
            assert num_comp == len(material.comp_absorption_length), 'component arrays must be same length'
            comp_probs = [interp_material_property(wavelengths, component) for component in material.comp_reemission_prob]
            comp_wvl_cdfs = [interp_material_property(wavelengths, component) for component in material.comp_reemission_wvl_cdf]
            comp_time_cdfs = [interp_material_property(times, component) for component in material.comp_reemission_time_cdf]
            comp_abs_lengths = [interp_material_property(wavelengths, component) for component in material.comp_absorption_length]

            _validate_material_tables(material, refractive_index, absorption_length, scattering_length,
                                      comp_probs, comp_wvl_cdfs, comp_time_cdfs, comp_abs_lengths)

            refractive_index_gpu = ga.to_gpu(refractive_index)
            absorption_length_gpu = ga.to_gpu(absorption_length)
            scattering_length_gpu = ga.to_gpu(scattering_length)
            comp_reemission_prob_gpu = [ga.to_gpu(arr) for arr in comp_probs]
            self.material_data.append(comp_reemission_prob_gpu)
            comp_reemission_prob_gpu = np.uint64(0) if len(comp_reemission_prob_gpu) == 0 else make_gpu_struct(8*len(comp_reemission_prob_gpu), comp_reemission_prob_gpu)
            comp_reemission_wvl_cdf_gpu = [ga.to_gpu(arr) for arr in comp_wvl_cdfs]
            self.material_data.append(comp_reemission_wvl_cdf_gpu)
            comp_reemission_wvl_cdf_gpu = np.uint64(0) if len(comp_reemission_wvl_cdf_gpu) == 0 else make_gpu_struct(8*len(comp_reemission_wvl_cdf_gpu), comp_reemission_wvl_cdf_gpu)
            comp_reemission_time_cdf_gpu = [ga.to_gpu(arr) for arr in comp_time_cdfs]
            self.material_data.append(comp_reemission_time_cdf_gpu)
            comp_reemission_time_cdf_gpu = np.uint64(0) if len(comp_reemission_time_cdf_gpu) == 0 else make_gpu_struct(8*len(comp_reemission_time_cdf_gpu), comp_reemission_time_cdf_gpu)
            comp_absorption_length_gpu = [ga.to_gpu(arr) for arr in comp_abs_lengths]
            self.material_data.append(comp_absorption_length_gpu)
            comp_absorption_length_gpu = np.uint64(0) if len(comp_absorption_length_gpu) == 0 else make_gpu_struct(8*len(comp_absorption_length_gpu), comp_absorption_length_gpu)

            self.material_data.append(refractive_index_gpu)
            self.material_data.append(absorption_length_gpu)
            self.material_data.append(scattering_length_gpu)
            self.material_data.append(comp_reemission_prob_gpu)
            self.material_data.append(comp_reemission_wvl_cdf_gpu)
            self.material_data.append(comp_reemission_time_cdf_gpu)
            self.material_data.append(comp_absorption_length_gpu)

            material_gpu = \
                make_gpu_struct(material_struct_size,
                                [refractive_index_gpu, absorption_length_gpu,
                                 scattering_length_gpu,
                                 comp_reemission_prob_gpu,
                                 comp_reemission_wvl_cdf_gpu,
                                 comp_reemission_time_cdf_gpu,
                                 comp_absorption_length_gpu,
                                 np.uint32(num_comp),
                                 np.uint32(len(wavelengths)),
                                 np.float32(wavelength_step),
                                 np.float32(wavelengths[0]),
                                 np.uint32(len(times)),
                                 np.float32(time_step),
                                 np.float32(times[0])])

            self.material_ptrs.append(material_gpu)

        self.material_pointer_array = \
            make_gpu_struct(8*len(self.material_ptrs), self.material_ptrs)

        self.surface_data = []
        self.surface_ptrs = []

        for i in range(len(geometry.unique_surfaces)):
            surface = geometry.unique_surfaces[i]

            if surface is None:
                # need something to copy to the surface array struct
                # that is the same size as a 64-bit pointer.
                # this pointer will never be used by the simulation.
                self.surface_ptrs.append(np.uint64(0))
                continue

            detect = interp_material_property(wavelengths, surface.detect)
            absorb = interp_material_property(wavelengths, surface.absorb)
            reemit = interp_material_property(wavelengths, surface.reemit)
            reflect_diffuse = interp_material_property(wavelengths, surface.reflect_diffuse)
            reflect_specular = interp_material_property(wavelengths, surface.reflect_specular)
            eta = interp_material_property(wavelengths, surface.eta)
            k = interp_material_property(wavelengths, surface.k)
            reemission_cdf = interp_material_property(wavelengths, surface.reemission_cdf)

            dichroic_reflects = None
            dichroic_transmits = None
            if surface.dichroic_props:
                props = surface.dichroic_props
                dichroic_reflects = [interp_material_property(wavelengths, props.dichroic_reflect[j]) for j in range(len(props.angles))]
                dichroic_transmits = [interp_material_property(wavelengths, props.dichroic_transmit[j]) for j in range(len(props.angles))]

            _validate_surface_tables(surface, detect, absorb, reemit, reflect_diffuse, reflect_specular,
                                     eta, k, reemission_cdf, dichroic_reflects, dichroic_transmits)

            detect_gpu = ga.to_gpu(detect)
            absorb_gpu = ga.to_gpu(absorb)
            reemit_gpu = ga.to_gpu(reemit)
            reflect_diffuse_gpu = ga.to_gpu(reflect_diffuse)
            reflect_specular_gpu = ga.to_gpu(reflect_specular)
            eta_gpu = ga.to_gpu(eta)
            k_gpu = ga.to_gpu(k)
            reemission_cdf_gpu = ga.to_gpu(reemission_cdf)
            
            if surface.dichroic_props:
                props = surface.dichroic_props
                transmit_pointers = []
                reflect_pointers = []
                angles_gpu = ga.to_gpu(np.asarray(props.angles,dtype=np.float32))
                self.surface_data.append(angles_gpu)
                
                for j in range(len(props.angles)):
                    dichroic_reflect_gpu = ga.to_gpu(dichroic_reflects[j])
                    self.surface_data.append(dichroic_reflect_gpu)
                    reflect_pointers.append(dichroic_reflect_gpu)
                    
                    dichroic_transmit_gpu = ga.to_gpu(dichroic_transmits[j])
                    self.surface_data.append(dichroic_transmit_gpu)
                    transmit_pointers.append(dichroic_transmit_gpu)
                
                reflect_arr_gpu = make_gpu_struct(8*len(reflect_pointers),reflect_pointers)
                self.surface_data.append(reflect_arr_gpu)
                transmit_arr_gpu = make_gpu_struct(8*len(transmit_pointers), transmit_pointers)
                self.surface_data.append(transmit_arr_gpu)
                dichroic_props = make_gpu_struct(dichroicprops_struct_size,[angles_gpu,reflect_arr_gpu,transmit_arr_gpu,np.uint32(len(props.angles))])
            else:
                dichroic_props = np.uint64(0) #NULL
            
            

            self.surface_data.append(detect_gpu)
            self.surface_data.append(absorb_gpu)
            self.surface_data.append(reemit_gpu)
            self.surface_data.append(reflect_diffuse_gpu)
            self.surface_data.append(reflect_specular_gpu)
            self.surface_data.append(reemission_cdf_gpu)
            self.surface_data.append(eta_gpu)
            self.surface_data.append(k_gpu)
            self.surface_data.append(dichroic_props)
            
            surface_gpu = \
                make_gpu_struct(surface_struct_size,
                                [detect_gpu, absorb_gpu, reemit_gpu,
                                 reflect_diffuse_gpu,reflect_specular_gpu,
                                 eta_gpu, k_gpu, reemission_cdf_gpu,
                                 dichroic_props,
                                 np.uint32(surface.model),
                                 np.uint32(len(wavelengths)),
                                 np.uint32(surface.transmissive),
                                 np.float32(wavelength_step),
                                 np.float32(wavelengths[0]),
                                 np.float32(surface.thickness)])

            self.surface_ptrs.append(surface_gpu)

        self.surface_pointer_array = \
            make_gpu_struct(8*len(self.surface_ptrs), self.surface_ptrs)

        self.vertices = mapped_empty(shape=len(geometry.mesh.vertices),
                                     dtype=ga.vec.float3,
                                     write_combined=True)
        self.triangles = mapped_empty(shape=len(geometry.mesh.triangles),
                                      dtype=ga.vec.uint3,
                                      write_combined=True)
        self.vertices[:] = to_float3(geometry.mesh.vertices)
        self.triangles[:] = to_uint3(geometry.mesh.triangles)
        
        self.use_sah_bvh = bool(getattr(geometry.bvh, 'is_sah', False))
        self.cuda_options = (
            cuda_options + ('-DCHROMA_SAH_BVH',)
            if self.use_sah_bvh
            else cuda_options
        )

        if len(geometry.unique_materials) > 256:
            raise ValueError('Chroma supports at most 256 unique materials (got %d).' % len(geometry.unique_materials))
        if len(geometry.unique_surfaces) > 255:
            raise ValueError('Chroma supports at most 255 unique surfaces (got %d).' % len(geometry.unique_surfaces))

        m1 = geometry.material1_index.astype(np.uint32) & np.uint32(0xff)
        m2 = geometry.material2_index.astype(np.uint32) & np.uint32(0xff)
        sidx = np.where(geometry.surface_index < 0, np.uint32(0xff), geometry.surface_index.astype(np.uint32) & np.uint32(0xff))
        material_codes = (m1 << np.uint32(24)) | (m2 << np.uint32(16)) | (sidx << np.uint32(8))
        self.material_codes = ga.to_gpu(material_codes)
        colors = geometry.colors.astype(np.uint32)
        self.colors = ga.to_gpu(colors)
        self.solid_id_map = ga.to_gpu(geometry.solid_id.astype(np.uint32))

        if self.use_sah_bvh:
            self.world_origin = ga.vec.make_float3(0.0, 0.0, 0.0)
            self.world_scale = np.float32(0.0)
            self.nodes = None
            self.extra_nodes = None
            nodes_f4 = np.ascontiguousarray(geometry.bvh.nodes, dtype=np.float32).view(ga.vec.float4).reshape(-1)
            self.sah_nodes = ga.to_gpu(nodes_f4)
            self.tri_order = ga.to_gpu(np.ascontiguousarray(geometry.bvh.tri_order, dtype=np.uint32))
            primary_nodes_ptr = np.uint64(0)
            extra_nodes_ptr = np.uint64(0)
            nprimary_nodes = np.int32(0)
            sah_nodes_ptr = self.sah_nodes
            tri_order_ptr = self.tri_order
        else:
            self.world_origin = ga.vec.make_float3(*geometry.bvh.world_coords.world_origin)
            self.world_scale = np.float32(geometry.bvh.world_coords.world_scale)
            self.sah_nodes = None
            self.tri_order = None

            # Limit memory usage by splitting BVH into on and off-GPU parts
            gpu_free, gpu_total = cuda.mem_get_info()

            # Figure out how many elements we can fit on the GPU,
            # but no fewer than 100 elements, and no more than the number of actual nodes
            n_nodes = len(geometry.bvh.nodes)
            split_index = min(
                max(int((gpu_free - min_free_gpu_mem) / geometry.bvh.nodes.itemsize), 100),
                n_nodes,
            )

            self.nodes = ga.to_gpu(geometry.bvh.nodes[:split_index])
            n_extra = max(1, (n_nodes - split_index))  # forbid zero size
            self.extra_nodes = mapped_empty(shape=n_extra,
                                            dtype=geometry.bvh.nodes.dtype,
                                            write_combined=True)
            if split_index < n_nodes:
                logger.info('Splitting BVH between GPU and CPU memory at node %d' % split_index)
                self.extra_nodes[:] = geometry.bvh.nodes[split_index:]

            primary_nodes_ptr = self.nodes
            extra_nodes_ptr = Mapped(self.extra_nodes)
            nprimary_nodes = np.int32(len(self.nodes))
            sah_nodes_ptr = np.uint64(0)
            tri_order_ptr = np.uint64(0)

        # See if there is enough memory to put the triangles/vertices on the GPU
        gpu_free, gpu_total = cuda.mem_get_info()
        if self.triangles.nbytes < (gpu_free - min_free_gpu_mem):
            self.triangles = ga.to_gpu(self.triangles)
            logger.info('Optimization: Sufficient memory to move triangles onto GPU')

        gpu_free, gpu_total = cuda.mem_get_info()
        if self.vertices.nbytes < (gpu_free - min_free_gpu_mem):
            self.vertices = ga.to_gpu(self.vertices)
            logger.info('Optimization: Sufficient memory to move vertices onto GPU')

        tri_normals_arr = getattr(geometry.mesh, 'triangle_normals', None)
        if tri_normals_arr is not None:
            flat_normals = np.ascontiguousarray(tri_normals_arr, dtype=np.float32).reshape(-1, 3)
            self.triangle_normals = ga.to_gpu(to_float3(flat_normals))
            triangle_normals_ptr = self.triangle_normals
        else:
            self.triangle_normals = None
            triangle_normals_ptr = np.uint64(0)

        self.gpudata = make_gpu_struct(geometry_struct_size,
                                       [Mapped(self.vertices), 
                                        Mapped(self.triangles),
                                        self.material_codes,
                                        self.colors,
                                        primary_nodes_ptr,
                                        extra_nodes_ptr,
                                        self.material_pointer_array,
                                        self.surface_pointer_array,
                                        sah_nodes_ptr,
                                        tri_order_ptr,
                                        triangle_normals_ptr,
                                        self.world_origin,
                                        self.world_scale,
                                        nprimary_nodes])

        self.geometry = geometry

        if print_usage:
            self.print_device_usage()
        logger.info(self.device_usage_str())

    def device_usage_str(self):
        '''Returns a formatted string displaying the memory usage.'''
        s = 'device usage:\n'
        s += '-'*10 + '\n'
        if self.use_sah_bvh:
            s += format_array('sah_nodes', self.sah_nodes) + '\n'
            s += format_array('tri_order', self.tri_order) + '\n'
            total_bvh_bytes = self.sah_nodes.nbytes + self.tri_order.nbytes
        else:
            s += format_array('nodes', self.nodes) + '\n'
            total_bvh_bytes = self.nodes.nbytes
        s += '%-15s %6s %6s' % ('total', '', format_size(total_bvh_bytes)) + '\n'
        s += '-'*10 + '\n'
        free, total = cuda.mem_get_info()
        s += '%-15s %6s %6s' % ('device total', '', format_size(total)) + '\n'
        s += '%-15s %6s %6s' % ('device used', '', format_size(total-free)) + '\n'
        s += '%-15s %6s %6s' % ('device free', '', format_size(free)) + '\n'
        return s

    def print_device_usage(self):
        print(self.device_usage_str())
        print() 

    def reset_colors(self):
        self.colors.set_async(self.geometry.colors.astype(np.uint32))

    def color_solids(self, solid_hit, colors, nblocks_per_thread=64,
                     max_blocks=1024):
        solid_hit_gpu = ga.to_gpu(np.array(solid_hit, dtype=bool))
        solid_colors_gpu = ga.to_gpu(np.array(colors, dtype=np.uint32))

        module = get_cu_module('mesh.h', options=self.cuda_options)
        color_solids = module.get_function('color_solids')

        for first_triangle, triangles_this_round, blocks in \
                chunk_iterator(self.triangles.size, nblocks_per_thread,
                               max_blocks):
            color_solids(np.int32(first_triangle),
                         np.int32(triangles_this_round), self.solid_id_map,
                         solid_hit_gpu, solid_colors_gpu, self.gpudata,
                         block=(nblocks_per_thread,1,1), 
                         grid=(blocks,1))

