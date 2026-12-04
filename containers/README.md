# Chroma Containers (Legacy)

This directory contains historical `Dockerfile`s and Singularity recipes for building Ubuntu-derived container images containing Chroma (with Geant4, ROOT, and older CUDA/NVIDIA driver stacks).

## Container overview

Note that properly linking to `boost_python` and `boost_numpy` is nontrivial on systems with both Python 2 and Python 3.

Containers are great for packaging dependencies, but CUDA throws an additional constraint that the NVIDIA driver version inside the container must match the host NVIDIA driver version that created NVIDIA device nodes. This is because the device nodes created by the host are passed directly to the container. Images will need to be built for each possible driver version, or the `nvidia-docker` project (https://github.com/NVIDIA/nvidia-docker) must be utilized to automatically synchronize the driver version. Singularity also supports NVIDIA GPUs in a very graceful way, and has other nice features.

The images pushed to DockerHub were built from the subdirectories in this directory:
- `chroma3.deps` was used to build the image `benland100/chroma3:deps` by running `docker build -t benland100/chroma3:deps` and contains all dependencies for Chroma except NVIDIA drivers, and can be used to build images for particular versions.
- `chroma3.latest` builds an image using the default version of NVIDIA drivers for Ubuntu 20.04 and is pushed to `benland100/chroma3:latest`.
- The remaining directories create the images `benland100/chroma3:440` and `benland100/chroma3:435` for other common versions of NVIDIA drivers. If you need another version for your host machine, you will have to create an analogous `Dockerfile`.
- `benland100/chroma3:nvidia` is built from `chroma3.nvidia`, which is derived from `nvidia/cudagl:9.2-devel-ubuntu18.04` and features full CUDA and OpenGL support with `nvidia-docker`.

To get a prebuilt image, run `docker pull benland100/chroma3:[tag]` where `tag` identifies the image you want.

## Docker usage

Connecting the container to the GPU requires either the `nvidia-docker` runtime or passing the GPU device nodes manually to the container.

In general, the containers can be run with `docker run -it benland100/chroma3:[tag]`, mounting a host directory containing your analysis code and/or data storage with `-v host_path:container_path`. Consider adding `--net=host` and running `jupyter` within the container.

For running visualizations, allow the container to access your X11 server by adding `--net=host -v $HOME/.Xauthority:/root/.Xauthority:rw -e DISPLAY=$DISPLAY`.

### With nvidia-docker

```bash
nvidia-docker run -it benland100/chroma3:nvidia
```

### Without nvidia-docker

Pass the host's NVIDIA device nodes to the container (this will not enable OpenGL, but is sufficient for CUDA simulation):

```bash
docker run --device /dev/nvidia-modeset:/dev/nvidia-modeset \
  --device /dev/nvidia-uvm:/dev/nvidia-uvm \
  --device /dev/nvidia-uvm-tools:/dev/nvidia-uvm-tools \
  --device /dev/nvidia0:/dev/nvidia0 \
  --device /dev/nvidiactl:/dev/nvidiactl \
  -it benland100/chroma3:440
```

## Singularity usage

A Singularity image may be derived from any Chroma Docker image using `chroma3.nvidia/Singularity`:

```bash
sudo singularity build chroma3.simg chroma3.nvidia/Singularity
singularity run --nv chroma3.simg
```

Visualization with OpenGL and simulation with CUDA will work in this container.

### Test drive

```bash
chroma-cam @chroma.models.lionsolid
```
