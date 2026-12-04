import numpy as np
import struct
from chroma.geometry import Mesh
import bz2


def _open_stl(filename):
    if filename.endswith('.bz2'):
        return bz2.open(filename, 'rb')
    return open(filename, 'rb')


def mesh_from_stl(filename):
    "Returns a `chroma.geometry.Mesh` from an STL file."
    with _open_stl(filename) as f:
        header = f.read(200)
    try:
        text = header.decode('ascii')
        if text.lstrip().startswith('solid') and ('facet' in text or 'endsolid' in text):
            return mesh_from_ascii_stl(filename)
    except UnicodeDecodeError:
        pass
    return mesh_from_binary_stl(filename)


def mesh_from_ascii_stl(filename):
    "Return a mesh from an ascii stl file."
    vertices = []
    triangles = []
    vertex_map = {}

    with _open_stl(filename) as f:
        for raw_line in f:
            line = raw_line.decode('ascii').strip()
            if not line.startswith('vertex'):
                continue

            triangle = [0, 0, 0]
            for i in range(3):
                if i > 0:
                    line = f.readline().decode('ascii').strip()
                vertex = tuple(float(s) for s in line.split()[1:4])
                idx = vertex_map.get(vertex)
                if idx is None:
                    idx = len(vertices)
                    vertices.append(vertex)
                    vertex_map[vertex] = idx
                triangle[i] = idx
            triangles.append(triangle)

    return Mesh(np.array(vertices, dtype=np.float32), np.array(triangles, dtype=np.int32))


_BINARY_STL_DTYPE = np.dtype([
    ('normal', '<f4', (3,)),
    ('v', '<f4', (3, 3)),
    ('attr', '<u2'),
])


def mesh_from_binary_stl(filename):
    "Return a mesh from a binary stl file."
    with _open_stl(filename) as f:
        f.read(80)
        ntriangles = struct.unpack('<I', f.read(4))[0]
        raw = f.read(ntriangles * _BINARY_STL_DTYPE.itemsize)

    records = np.frombuffer(raw, dtype=_BINARY_STL_DTYPE, count=ntriangles)
    vertices = records['v'].reshape(-1, 3).copy()
    triangles = np.arange(ntriangles * 3, dtype=np.int32).reshape(ntriangles, 3)
    return Mesh(vertices, triangles, remove_duplicate_vertices=True)
