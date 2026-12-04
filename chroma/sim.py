#!/usr/bin/env python
import time
import os
import numpy as np

from chroma import generator
from chroma import gpu
from chroma import event
from chroma import itertoolset
from chroma.tools import profile_if_possible

import pycuda.driver as cuda

from timeit import default_timer as timer

def pick_seed():
    """Returns a seed for a random number generator selected using
    a mixture of the current time and the current process ID."""
    return (int(time.time()) ^ (os.getpid() << 16)) & (2**32 - 1)

class Simulation(object):
    def __init__(self, detector, seed=None, cuda_device=None, particle_tracking=False, photon_tracking=False,
                 geant4_processes=0, nthreads_per_block=64, max_blocks=1024):
        self.context = None
        self.detector = detector

        self.nthreads_per_block = nthreads_per_block
        self.max_blocks = max_blocks
        self.photon_tracking = photon_tracking

        if seed is None:
            self.seed = pick_seed()
        else:
            self.seed = seed

        # We have three generators to seed: numpy.random, GEANT4, and CURAND.
        # The latter two are done below.
        np.random.seed(self.seed)

        if geant4_processes > 0:
            self.photon_generator = generator.photon.G4ParallelGenerator(geant4_processes, detector.detector_material, base_seed=self.seed, tracking=particle_tracking)
        else:
            self.photon_generator = None

        self.context = gpu.create_cuda_context(cuda_device)

        if hasattr(detector, 'num_channels'):
            self.gpu_geometry = gpu.GPUDetector(detector)
            self.gpu_daq = gpu.GPUDaq(self.gpu_geometry)
            self.gpu_pdf = gpu.GPUPDF()
            self.gpu_pdf_kernel = gpu.GPUKernelPDF()
        else:
            self.gpu_geometry = gpu.GPUGeometry(detector)

        self.rng_states = gpu.get_rng_states(self.nthreads_per_block*self.max_blocks, seed=self.seed)
        self._photon_id_offset = 0

        self.pdf_config = None

    def _prepare_events(self, iterable):
        if isinstance(iterable, event.Photons):
            return (event.Event(photons_beg=x) for x in [iterable])
        try:
            first_element, iterable = itertoolset.peek(iterable)
        except StopIteration:
            return iter(())

        if isinstance(first_element, event.Event):
            if first_element.photons_beg is None:
                if self.photon_generator is None:
                    raise RuntimeError(
                        'Geant4 photon generation is required for Event objects without photons_beg; '
                        'initialize Simulation(..., geant4_processes>0) with Geant4 installed.'
                    )
                iterable = self.photon_generator.generate_events(iterable)
        elif isinstance(first_element, event.Photons):
            iterable = (event.Event(photons_beg=x) for x in iterable)
        elif isinstance(first_element, event.Vertex):
            if self.photon_generator is None:
                raise RuntimeError(
                    'Geant4 photon generation is required for Vertex inputs; '
                    'initialize Simulation(..., geant4_processes>0) with Geant4 installed.'
                )
            iterable = (event.Event(vertices=[vertex]) for vertex in iterable)
            iterable = self.photon_generator.generate_events(iterable)
        return iterable

    def _simulate_batch(self,batch_events,keep_photons_beg=False,keep_photons_end=False,keep_hits=True,keep_flat_hits=True,run_daq=False, max_steps=100, use_weights=False, roulette_threshold=0.0, verbose=False):
        '''Assumes batch_events is a list of Event objects.
           
           Yields the fully formed events. Do not call directly.'''
        
        t_start = timer()
        
        counts = np.array([len(ev.photons_beg) for ev in batch_events], dtype=np.int64)
        batch_bounds = np.concatenate(([0], np.cumsum(counts)))
        batch_photons = event.Photons.join([ev.photons_beg for ev in batch_events])
        batch_photons.evidx = np.repeat(np.arange(len(batch_events), dtype=np.uint32), counts)
        
        #This copy to gpu has a _lot_ of overhead, want 100k photons at least, hence batches
        #Assume triangles, and weights are unimportant to copy to GPU unless weighted mode is enabled
        t_copy_start = timer()
        gpu_photons = gpu.GPUPhotons(batch_photons,copy_triangles=False,copy_weights=use_weights)
        t_copy_end = timer()
        if verbose:
            print('GPU copy took %0.2f s' % (t_copy_end-t_copy_start))
        
        t_prop_start = timer()
        tracking = gpu_photons.propagate(self.gpu_geometry, self.rng_states,
                              nthreads_per_block=self.nthreads_per_block,
                              max_blocks=self.max_blocks,
                              max_steps=max_steps, use_weights=use_weights,
                              track=self.photon_tracking,
                              seed=self.seed, photon_id_offset=self._photon_id_offset,
                              roulette_threshold=roulette_threshold)
        self._photon_id_offset += len(batch_photons)
            
        t_prop_end = timer()
        if verbose:
            print('GPU propagate took %0.2f s' % (t_prop_end-t_prop_start))
                              
        t_end = timer()
        if verbose:
            print('Batch took %0.2f s' % (t_end-t_start))

        if keep_photons_end:
            batch_photons_end = gpu_photons.get()
            
        has_channels = hasattr(self.detector, 'num_channels')
        if has_channels and (keep_hits or keep_flat_hits):
            batch_hits = gpu_photons.get_flat_hits(self.gpu_geometry)
            if len(batch_hits) > 0:
                ev_order = np.argsort(batch_hits.evidx, kind='mergesort')
                batch_hits_sorted = batch_hits[ev_order]
                ev_starts = np.searchsorted(batch_hits_sorted.evidx, np.arange(len(batch_events), dtype=np.uint32), side='left')
                ev_ends = np.searchsorted(batch_hits_sorted.evidx, np.arange(len(batch_events), dtype=np.uint32), side='right')
            else:
                batch_hits_sorted = batch_hits
                ev_starts = np.zeros(len(batch_events), dtype=np.int64)
                ev_ends = np.zeros(len(batch_events), dtype=np.int64)

        if self.photon_tracking:
            step_photon_ids, step_photons_list = tracking
            if len(step_photon_ids) > 0:
                all_ids = np.concatenate(step_photon_ids)
                all_step_photons = event.Photons.join(step_photons_list)
                track_order = np.argsort(all_ids, kind='mergesort')
                sorted_ids = all_ids[track_order]
                sorted_step_photons = all_step_photons[track_order]
            else:
                sorted_ids = np.empty(0, dtype=np.uint32)
                sorted_step_photons = event.Photons()

        for i,(batch_ev,(start_photon,end_photon)) in enumerate(zip(batch_events,zip(batch_bounds[:-1],batch_bounds[1:]))):
                    
            if not keep_photons_beg:
                batch_ev.photons_beg = None
                
            if self.photon_tracking:
                nphotons = int(end_photon - start_photon)
                if len(sorted_ids) > 0 and nphotons > 0:
                    p_ids = np.arange(start_photon, end_photon, dtype=sorted_ids.dtype)
                    t_starts = np.searchsorted(sorted_ids, p_ids, side='left')
                    t_ends = np.searchsorted(sorted_ids, p_ids, side='right')
                    batch_ev.photon_tracks = [
                        sorted_step_photons[s:e] if e > s else event.Photons()
                        for s, e in zip(t_starts, t_ends)
                    ]
                else:
                    batch_ev.photon_tracks = [event.Photons() for _ in range(nphotons)]

            if keep_photons_end:
                batch_ev.photons_end = batch_photons_end[start_photon:end_photon]
                        
            if has_channels and (keep_hits or keep_flat_hits):
                ev_hits = batch_hits_sorted[ev_starts[i]:ev_ends[i]]
                if len(ev_hits) > 0:
                    ev_hits.index = (ev_hits.index - np.int32(start_photon)).astype(np.int32)
                if keep_hits:
                    if len(ev_hits) > 0:
                        ch_order = np.argsort(ev_hits.channel, kind='mergesort')
                        ch_sorted = ev_hits[ch_order]
                        uniq_ch, ch_idx = np.unique(ch_sorted.channel, return_index=True)
                        ch_ends = np.append(ch_idx[1:], len(ch_sorted))
                        batch_ev.hits = {
                            int(chan): ch_sorted[s:e]
                            for chan, s, e in zip(uniq_ch, ch_idx, ch_ends)
                        }
                    else:
                        batch_ev.hits = {}
                if keep_flat_hits:
                    batch_ev.flat_hits = ev_hits
                    
                        
            if hasattr(self, 'gpu_daq') and run_daq:
                #Must run DAQ per event, or design a much more complicated daq algorithm
                self.gpu_daq.begin_acquire()
                self.gpu_daq.acquire(gpu_photons, self.rng_states, 
                                     start_photon=start_photon, 
                                     nphotons=(end_photon-start_photon),
                                     nthreads_per_block=self.nthreads_per_block, 
                                     max_blocks=self.max_blocks)
                gpu_channels = self.gpu_daq.end_acquire()
                batch_ev.channels = gpu_channels.get()
                    
            yield batch_ev

    def simulate(self, iterable, keep_photons_beg=False, keep_photons_end=False,
                 keep_hits=True, keep_flat_hits=True, run_daq=False, max_steps=1000,
                 photons_per_batch=1000000, use_weights=False, roulette_threshold=0.0):
        iterable = self._prepare_events(iterable)

        nphotons = 0
        batch_events = []
        
        for ev in iterable:
            
            ev.nphotons = len(ev.photons_beg)
            
            nphotons += ev.nphotons
            batch_events.append(ev)
            
            #FIXME need an alternate implementation to split an event that is too large
            if nphotons >= photons_per_batch:
                yield from self._simulate_batch(batch_events,
                                                keep_photons_beg=keep_photons_beg,
                                                keep_photons_end=keep_photons_end,
                                                keep_hits=keep_hits,
                                                keep_flat_hits=keep_flat_hits,
                                                run_daq=run_daq, max_steps=max_steps,
                                                use_weights=use_weights,
                                                roulette_threshold=roulette_threshold)
                nphotons = 0
                batch_events = []
                
        if len(batch_events) != 0:
            yield from self._simulate_batch(batch_events,
                                            keep_photons_beg=keep_photons_beg,
                                            keep_photons_end=keep_photons_end,
                                            keep_hits=keep_hits,
                                            keep_flat_hits=keep_flat_hits,
                                            run_daq=run_daq, max_steps=max_steps,
                                            use_weights=use_weights,
                                            roulette_threshold=roulette_threshold)

    def create_pdf(self, iterable, tbins, trange, qbins, qrange, nreps=1):
        """Returns tuple: 1D array of channel hit counts, 3D array of
        (channel, time, charge) pdfs."""
        iterable = self._prepare_events(iterable)

        pdf_config = (tbins, trange, qbins, qrange)
        if pdf_config != self.pdf_config:
            self.pdf_config = pdf_config
            self.gpu_pdf.setup_pdf(self.detector.num_channels(), tbins, trange,
                                   qbins, qrange)
        else:
            self.gpu_pdf.clear_pdf()

        if nreps > 1:
            iterable = itertoolset.repeating_iterator(iterable, nreps)

        for ev in iterable:
            gpu_photons = gpu.GPUPhotons(ev.photons_beg)
            gpu_photons.propagate(self.gpu_geometry, self.rng_states,
                                  nthreads_per_block=self.nthreads_per_block,
                                  max_blocks=self.max_blocks)
            self.gpu_daq.begin_acquire()
            self.gpu_daq.acquire(gpu_photons, self.rng_states, nthreads_per_block=self.nthreads_per_block, max_blocks=self.max_blocks)
            gpu_channels = self.gpu_daq.end_acquire()
            self.gpu_pdf.add_hits_to_pdf(gpu_channels)
        
        return self.gpu_pdf.get_pdfs()

    @profile_if_possible
    def eval_pdf(self, event_channels, iterable, min_twidth, trange, min_qwidth, qrange, min_bin_content=100, nreps=1, ndaq=1, nscatter=1, time_only=True):
        """Returns tuple: 1D array of channel hit counts, 1D array of PDF
        probability densities."""
        ndaq_per_rep = min(64, max(1, ndaq))
        ndaq_reps = max(1, ndaq // ndaq_per_rep)
        gpu_daq = gpu.GPUDaq(self.gpu_geometry, ndaq=ndaq_per_rep)

        self.gpu_pdf.setup_pdf_eval(event_channels.hit,
                                    event_channels.t,
                                    event_channels.q,
                                    min_twidth,
                                    trange,
                                    min_qwidth,
                                    qrange,
                                    min_bin_content=min_bin_content,
                                    time_only=time_only)

        iterable = self._prepare_events(iterable)

        for ev in iterable:
            gpu_photons_no_scatter = gpu.GPUPhotons(ev.photons_beg, ncopies=nreps)
            gpu_photons_scatter = gpu.GPUPhotons(ev.photons_beg, ncopies=nreps*nscatter)
            gpu_photons_no_scatter.propagate(self.gpu_geometry, self.rng_states,
                                             nthreads_per_block=self.nthreads_per_block,
                                             max_blocks=self.max_blocks,
                                             use_weights=True,
                                             scatter_first=-1,
                                             max_steps=10)
            gpu_photons_scatter.propagate(self.gpu_geometry, self.rng_states,
                                          nthreads_per_block=self.nthreads_per_block,
                                          max_blocks=self.max_blocks,
                                          use_weights=True,
                                          scatter_first=1,
                                          max_steps=5)
            nphotons = gpu_photons_no_scatter.true_nphotons # same for scatter
            for i in range(gpu_photons_no_scatter.ncopies):
                start_photon = i * nphotons
                gpu_photon_no_scatter_slice = gpu_photons_no_scatter.select(event.SURFACE_DETECT,
                                                                            start_photon=start_photon,
                                                                            nphotons=nphotons)
                gpu_photon_scatter_slices = [gpu_photons_scatter.select(event.SURFACE_DETECT,
                                                                        start_photon=(nscatter*i+j)*nphotons,
                                                                        nphotons=nphotons)
                                             for j in range(nscatter)]
                
                if len(gpu_photon_no_scatter_slice) == 0:
                    continue

                #weights = gpu_photon_slice.weights.get()
                #print 'weights', weights.min(), weights.max()
                for j in range(ndaq_reps):
                    gpu_daq.begin_acquire()
                    gpu_daq.acquire(gpu_photon_no_scatter_slice, self.rng_states, nthreads_per_block=self.nthreads_per_block, max_blocks=self.max_blocks)
                    for scatter_slice in gpu_photon_scatter_slices:
                        gpu_daq.acquire(scatter_slice, self.rng_states, nthreads_per_block=self.nthreads_per_block, max_blocks=self.max_blocks, weight=1.0/nscatter)
                    gpu_channels = gpu_daq.end_acquire()
                    self.gpu_pdf.accumulate_pdf_eval(gpu_channels, nthreads_per_block=ndaq_per_rep)
        
        return self.gpu_pdf.get_pdf_eval()

    def setup_kernel(self, event_channels, bandwidth_iterable,
                         trange, qrange, 
                         nreps=1, ndaq=1, time_only=True, scale_factor=1.0):
        '''Call this before calling eval_pdf_kernel().  Sets up the
        event information and computes an appropriate kernel bandwidth'''
        nchannels = len(event_channels.hit)
        self.gpu_pdf_kernel.setup_moments(nchannels, trange, qrange,
                                          time_only=time_only)
        # Compute bandwidth
        bandwidth_iterable = self._prepare_events(bandwidth_iterable)
        for ev in bandwidth_iterable:
            gpu_photons = gpu.GPUPhotons(ev.photons_beg, ncopies=nreps)
            gpu_photons.propagate(self.gpu_geometry, self.rng_states,
                                  nthreads_per_block=self.nthreads_per_block,
                                  max_blocks=self.max_blocks)
            for gpu_photon_slice in gpu_photons.iterate_copies():
                for idaq in range(ndaq):
                    self.gpu_daq.begin_acquire()
                    self.gpu_daq.acquire(gpu_photon_slice, self.rng_states, nthreads_per_block=self.nthreads_per_block, max_blocks=self.max_blocks)
                    gpu_channels = self.gpu_daq.end_acquire()
                    self.gpu_pdf_kernel.accumulate_moments(gpu_channels)
            
        self.gpu_pdf_kernel.compute_bandwidth(event_channels.hit,
                                              event_channels.t,
                                              event_channels.q,
                                              scale_factor=scale_factor)

    def eval_kernel(self, event_channels,
                    kernel_iterable,
                    trange, qrange, 
                    nreps=1, ndaq=1, naverage=1, time_only=True):
        """Returns tuple: 1D array of channel hit counts, 1D array of PDF
        probability densities."""

        self.gpu_pdf_kernel.setup_kernel(event_channels.hit,
                                         event_channels.t,
                                         event_channels.q)
        kernel_iterable = self._prepare_events(kernel_iterable)

        # Evaluate likelihood using this bandwidth
        for ev in kernel_iterable:
            gpu_photons = gpu.GPUPhotons(ev.photons_beg, ncopies=nreps)
            gpu_photons.propagate(self.gpu_geometry, self.rng_states,
                                  nthreads_per_block=self.nthreads_per_block,
                                  max_blocks=self.max_blocks)
            for gpu_photon_slice in gpu_photons.iterate_copies():
                for idaq in range(ndaq):
                    self.gpu_daq.begin_acquire()
                    self.gpu_daq.acquire(gpu_photon_slice, self.rng_states, nthreads_per_block=self.nthreads_per_block, max_blocks=self.max_blocks)
                    gpu_channels = self.gpu_daq.end_acquire()
                    self.gpu_pdf_kernel.accumulate_kernel(gpu_channels)
        
        return self.gpu_pdf_kernel.get_kernel_eval()

    def close(self):
        if getattr(self, 'context', None) is not None:
            ctx = self.context
            self.context = None
            try:
                ctx.pop()
            except cuda.LogicError:
                pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def __del__(self):
        self.close()
