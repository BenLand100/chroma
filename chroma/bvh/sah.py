"""Single-copy binned Surface Area Heuristic (SAH) binary BVH.

Each node is stored as two consecutive ``float4`` words (32 bytes total,
16-byte aligned for coalesced ``__ldg`` vector loads):

  word 0..2: lower.x, lower.y, lower.z  (float32, rounded outward)
  word 3:    upper.x                    (float32, rounded outward)
  word 4..5: upper.y, upper.z           (float32, rounded outward)
  word 6:    first                      (int32 bitcast: left child node index
                                         for internal nodes, with right child
                                         at ``first + 1``; or first slot in
                                         ``tri_order`` for leaf nodes)
  word 7:    count                      (int32 bitcast: 0 for internal nodes;
                                         number of triangles in leaf >= 1)

Sibling pairs ``(left, left + 1)`` are always adjacent in memory (one 64-byte
cache line) so CUDA traversal loads and tests both children together, descends
the exact closer child by ``t_near``, and pushes only a single 4-byte far-child
node index onto a compact stack when needed.
"""

import numpy as np


class SAHBVH(object):
    """Single-copy float32 binned-SAH binary BVH."""

    is_sah = True

    def __init__(self, nodes, tri_order, leaf_size=4):
        """
        Parameters
        ----------
        nodes : ndarray, shape (n_nodes, 8), dtype float32
            Packed node records (2 float4s per node, with int32 ``first`` and
            ``count`` bitcast into columns 6 and 7).
        tri_order : ndarray, shape (n_triangles,), dtype uint32
            Maps leaf slot index -> triangle index in ``mesh.triangles``.
        leaf_size : int
            Maximum number of triangles per leaf used when building the tree.
        """
        self.nodes = np.ascontiguousarray(nodes, dtype=np.float32)
        self.tri_order = np.ascontiguousarray(tri_order, dtype=np.uint32)
        self.n_nodes = int(len(self.nodes))
        self.leaf_size = int(leaf_size)

    def __len__(self):
        return self.n_nodes

    @property
    def nbytes(self):
        return self.nodes.nbytes + self.tri_order.nbytes

    def unpack(self):
        """Return ``(lower, upper, first, count)`` arrays for inspection/testing."""
        lower = self.nodes[:, 0:3].copy()
        upper = self.nodes[:, 3:6].copy()
        first = self.nodes[:, 6].view(np.int32).copy()
        count = self.nodes[:, 7].view(np.int32).copy()
        return lower, upper, first, count


def _half_area(lo, hi):
    d = np.maximum(hi - lo, 0.0)
    return d[..., 0] * d[..., 1] + d[..., 1] * d[..., 2] + d[..., 0] * d[..., 2]


def _round_down_f32(value):
    v32 = value.astype(np.float32)
    return np.where(
        v32.astype(np.float64) > value,
        np.nextafter(v32, np.float32(-np.inf)),
        v32,
    ).astype(np.float32)


def _round_up_f32(value):
    v32 = value.astype(np.float32)
    return np.where(
        v32.astype(np.float64) < value,
        np.nextafter(v32, np.float32(np.inf)),
        v32,
    ).astype(np.float32)


def _build_sah_binary_tree(box_lower, box_upper, leaf_size=4, bins=16):
    """Vectorized level-synchronous top-down binned-SAH binary BVH builder.

    Returns ``(lower, upper, left, begin, end, order)`` where internal nodes
    have ``left >= 0`` (and right child at ``left + 1``) and leaves have
    ``left == -1`` with triangle range ``[begin, end)`` in ``order``.
    """
    lo = np.asarray(box_lower, dtype=np.float64)
    hi = np.asarray(box_upper, dtype=np.float64)
    n = len(lo)
    if n == 0:
        raise ValueError('cannot build a BVH over zero triangles')
    if leaf_size < 1:
        raise ValueError('leaf_size must be >= 1')
    if bins < 2:
        raise ValueError('bins must be >= 2')

    cen = 0.5 * (lo + hi)
    order = np.arange(n, dtype=np.int64)

    lv_b, lv_e, lv_lo, lv_hi, lv_split = [], [], [], [], []
    seg_b = np.zeros(1, dtype=np.int64)
    seg_e = np.full(1, n, dtype=np.int64)

    while len(seg_b):
        cnt = seg_e - seg_b
        nseg = len(seg_b)
        seg_of = np.repeat(np.arange(nseg), cnt)
        starts = np.concatenate(([0], np.cumsum(cnt)[:-1]))
        pos = np.repeat(seg_b - starts, cnt) + np.arange(int(cnt.sum()))
        prims = order[pos]
        plo = lo[prims]
        phi = hi[prims]
        nlo = np.minimum.reduceat(plo, starts, axis=0)
        nhi = np.maximum.reduceat(phi, starts, axis=0)

        split = cnt > leaf_size
        lv_b.append(seg_b)
        lv_e.append(seg_e)
        lv_lo.append(nlo)
        lv_hi.append(nhi)
        lv_split.append(split)
        if not split.any():
            break

        sidx = np.flatnonzero(split)
        ns = len(sidx)
        local = np.full(nseg, -1, dtype=np.int64)
        local[sidx] = np.arange(ns)

        pm = split[seg_of]
        sp_seg = local[seg_of[pm]]
        sp_prims = prims[pm]
        c = cen[sp_prims]
        sp_starts = np.concatenate(([0], np.cumsum(cnt[sidx])[:-1]))
        cmin = np.minimum.reduceat(c, sp_starts, axis=0)
        cmax = np.maximum.reduceat(c, sp_starts, axis=0)
        extent = cmax - cmin

        ks = np.empty((3, len(sp_prims)), dtype=np.int64)
        cost = np.full((ns, 3, bins - 1), np.inf, dtype=np.float64)
        slo = lo[sp_prims]
        shi = hi[sp_prims]

        for axis in range(3):
            ok_axis = extent[:, axis] > 0.0
            with np.errstate(divide='ignore', invalid='ignore'):
                scale = bins / extent[:, axis]
                kf = (c[:, axis] - cmin[sp_seg, axis]) * scale[sp_seg]
            kf = np.where(ok_axis[sp_seg], kf, 0.0)
            k = np.clip(kf.astype(np.int64), 0, bins - 1)
            ks[axis] = k
            key = sp_seg * bins + k
            counts = np.bincount(key, minlength=ns * bins).reshape(ns, bins)

            blo = np.empty((ns, bins, 3), dtype=np.float64)
            bhi = np.empty((ns, bins, 3), dtype=np.float64)
            for d in range(3):
                t = np.full(ns * bins, np.inf, dtype=np.float64)
                np.minimum.at(t, key, slo[:, d])
                blo[:, :, d] = t.reshape(ns, bins)
                t = np.full(ns * bins, -np.inf, dtype=np.float64)
                np.maximum.at(t, key, shi[:, d])
                bhi[:, :, d] = t.reshape(ns, bins)

            lcnt = np.cumsum(counts, axis=1)[:, :-1]
            rcnt = np.cumsum(counts[:, ::-1], axis=1)[:, ::-1][:, 1:]
            llo = np.minimum.accumulate(blo, axis=1)[:, :-1]
            lhi = np.maximum.accumulate(bhi, axis=1)[:, :-1]
            rlo = np.minimum.accumulate(blo[:, ::-1], axis=1)[:, ::-1][:, 1:]
            rhi = np.maximum.accumulate(bhi[:, ::-1], axis=1)[:, ::-1][:, 1:]

            with np.errstate(invalid='ignore'):
                cst = np.where(
                    (lcnt > 0) & (rcnt > 0),
                    _half_area(llo, lhi) * lcnt + _half_area(rlo, rhi) * rcnt,
                    np.inf,
                )
            cst[~ok_axis] = np.inf
            cost[:, axis, :] = cst

        flat = cost.reshape(ns, 3 * (bins - 1))
        best = np.argmin(flat, axis=1)
        best_cost = flat[np.arange(ns), best]
        use_sah = best_cost < np.inf
        best_axis = np.where(use_sah, best // (bins - 1), -1)
        best_bin = best % (bins - 1)

        b_s = seg_b[sidx]
        e_s = seg_e[sidx]
        mid = b_s + (e_s - b_s) // 2

        ax_p = best_axis[sp_seg]
        sah_p = ax_p >= 0
        kk = ks[np.maximum(ax_p, 0), np.arange(len(sp_prims))]
        to_left = sah_p & (kk <= best_bin[sp_seg])
        nleft = np.bincount(sp_seg, weights=to_left, minlength=ns).astype(np.int64)
        mid = np.where(use_sah, b_s + nleft, mid)

        cl = np.cumsum(to_left) - to_left
        cr = np.cumsum(~to_left) - (~to_left)
        seg_first = sp_starts[sp_seg]
        rank_l = cl - cl[seg_first] if len(cl) else cl
        rank_r = cr - cr[seg_first] if len(cr) else cr
        dest = np.where(to_left, b_s[sp_seg] + rank_l, mid[sp_seg] + rank_r)
        order[dest[sah_p]] = sp_prims[sah_p]

        seg_b = np.stack((b_s, mid), axis=1).reshape(-1)
        seg_e = np.stack((mid, e_s), axis=1).reshape(-1)

    # Number nodes sequentially by level so sibling pairs (left, left + 1)
    # are always contiguous in memory (one 64-byte cache line).
    n_levels = len(lv_b)
    offsets = np.cumsum([0] + [len(x) for x in lv_b])
    total = int(offsets[-1])

    lower = np.empty((total, 3), dtype=np.float64)
    upper = np.empty((total, 3), dtype=np.float64)
    left = np.full(total, -1, dtype=np.int64)
    begin = np.empty(total, dtype=np.int64)
    end = np.empty(total, dtype=np.int64)

    for d in range(n_levels):
        s0, s1 = int(offsets[d]), int(offsets[d + 1])
        lower[s0:s1] = lv_lo[d]
        upper[s0:s1] = lv_hi[d]
        begin[s0:s1] = lv_b[d]
        end[s0:s1] = lv_e[d]
        if d + 1 < n_levels and lv_split[d].any():
            parent_ids = np.arange(s0, s1, dtype=np.int64)[lv_split[d]]
            c0 = int(offsets[d + 1])
            left[parent_ids] = c0 + 2 * np.arange(len(parent_ids), dtype=np.int64)

    return lower, upper, left, begin, end, order


def make_sah_bvh(mesh, leaf_size=4, bins=16):
    """Build a single-copy binned-SAH binary BVH for ``mesh``.

    Parameters
    ----------
    mesh : chroma.geometry.Mesh
        Triangle mesh to index.
    leaf_size : int, optional
        Maximum triangles per leaf node (default 4).
    bins : int, optional
        Number of SAH histogram bins per axis (default 16).

    Returns
    -------
    SAHBVH
    """
    tris = mesh.vertices[mesh.triangles]  # (N, 3, 3)
    box_lower = np.min(tris, axis=1)
    box_upper = np.max(tris, axis=1)

    lower, upper, left, begin, end, order = _build_sah_binary_tree(
        box_lower, box_upper, leaf_size=leaf_size, bins=bins
    )

    n_nodes = len(left)
    is_leaf = left < 0
    first = np.where(is_leaf, begin, left).astype(np.int32)
    count = np.where(is_leaf, end - begin, 0).astype(np.int32)

    packed = np.empty((n_nodes, 8), dtype=np.float32)
    packed[:, 0:3] = _round_down_f32(lower)
    packed[:, 3:6] = _round_up_f32(upper)
    packed[:, 6] = first.view(np.float32)
    packed[:, 7] = count.view(np.float32)

    return SAHBVH(nodes=packed, tri_order=order.astype(np.uint32), leaf_size=leaf_size)
