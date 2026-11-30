#pragma once
#include "voro++.hh"
#include <cmath>   // std::fmod
#include <cstdint>
#include <limits>
#include <vector>

namespace wndfc_streaming {

inline int compute_volumes_periodic(const double* pts, int N, double L,
                                    double* out_volumes, int n_blocks) {
    using namespace voro;

    container_periodic con(L, 0.0, L, 0.0, 0.0, L,
                           n_blocks, n_blocks, n_blocks, 8);

    // Defensive domain clamp: voro++ requires inputs in [0, L)^3. np.mod
    // can return *exactly* L for tiny-negative inputs (FP rounding); a
    // point at x == L lands in block nx (out of bounds). Clamp here so
    // the helper is robust regardless of caller hygiene.
    for (int i = 0; i < N; ++i) {
        double x = pts[3*i + 0];
        double y = pts[3*i + 1];
        double z = pts[3*i + 2];
        if (!(x >= 0.0)) x = 0.0; else if (x >= L) x = std::fmod(x, L);
        if (!(y >= 0.0)) y = 0.0; else if (y >= L) y = std::fmod(y, L);
        if (!(z >= 0.0)) z = 0.0; else if (z >= L) z = std::fmod(z, L);
        if (x >= L) x = 0.0;
        if (y >= L) y = 0.0;
        if (z >= L) z = 0.0;
        con.put(i, x, y, z);
    }

    voronoicell_neighbor c;
    c_loop_all_periodic vl(con);
    int n_done = 0;

    if (vl.start()) {
        do {
            if (con.compute_cell(c, vl)) {
                int pid = vl.pid();
                if (pid >= 0 && pid < N) {
                    out_volumes[pid] = c.volume();
                    ++n_done;
                }
            }
        } while (vl.inc());
    }
    return n_done;
}

// voro++ requires inputs in [0, L)^3; a coordinate equal to L (FP rounding of
// a tiny negative value under mod) would land outside the block grid.
inline double clamp_coord(double x, double L) {
    if (!(x >= 0.0)) x = 0.0; else if (x >= L) x = std::fmod(x, L);
    if (x >= L) x = 0.0;
    return x;
}

// Full periodic 3D Voronoi tessellation as flat CSR arrays, one record per
// cell in particle-id order:
//
//   volumes[i]                       cell volume
//   verts[3*vert_ptr[i] ...]         vertices of cell i, absolute coordinates
//                                    in the cell's own frame (generator +
//                                    relative vertex; may lie outside the box)
//   face_nbr[face_ptr[i] ...]        neighbour particle id across each face
//   fv[fv_ptr[f] ... fv_ptr[f+1])    cell-local vertex indices of face f, in
//                                    voro++ face-loop order
//
// vert_ptr / face_ptr have N + 1 entries, fv_ptr has n_faces + 1.
// Returns the number of cells computed, or -1 if the ordered loop did not
// visit particles in id order (the caller falls back to another producer).
inline int compute_cells_csr_periodic(const double* pts, int N, double L,
                                      int n_blocks,
                                      std::vector<double>&  volumes,
                                      std::vector<int64_t>& vert_ptr,
                                      std::vector<double>&  verts,
                                      std::vector<int64_t>& face_ptr,
                                      std::vector<int32_t>& face_nbr,
                                      std::vector<int64_t>& fv_ptr,
                                      std::vector<int32_t>& fv) {
    using namespace voro;

    volumes.assign(N, std::numeric_limits<double>::quiet_NaN());
    vert_ptr.assign(N + 1, 0);
    face_ptr.assign(N + 1, 0);
    verts.clear();
    face_nbr.clear();
    fv_ptr.clear();
    fv.clear();
    fv_ptr.push_back(0);
    if (N <= 0) return 0;

    // Poisson 3D Voronoi: ~27.1 vertices, ~15.5 faces, ~5.2 vertices per face.
    verts.reserve(static_cast<size_t>(N) * 3 * 29);
    face_nbr.reserve(static_cast<size_t>(N) * 17);
    fv_ptr.reserve(static_cast<size_t>(N) * 17 + 1);
    fv.reserve(static_cast<size_t>(N) * 90);

    container con(0.0, L, 0.0, L, 0.0, L, n_blocks, n_blocks, n_blocks,
                  true, true, true, 8);
    particle_order po;
    for (int i = 0; i < N; ++i) {
        con.put(po, i, clamp_coord(pts[3*i + 0], L),
                       clamp_coord(pts[3*i + 1], L),
                       clamp_coord(pts[3*i + 2], L));
    }

    voronoicell_neighbor c;
    c_loop_order vl(con, po);
    std::vector<double> v;
    std::vector<int> f;
    std::vector<int> nb;
    int n_done = 0;
    int expect = 0;

    if (vl.start()) {
        do {
            int pid = vl.pid();
            if (pid != expect) return -1;
            ++expect;
            if (con.compute_cell(c, vl)) {
                double x, y, z;
                vl.pos(x, y, z);
                c.vertices(x, y, z, v);
                c.face_vertices(f);
                c.neighbors(nb);
                volumes[pid] = c.volume();

                verts.insert(verts.end(), v.begin(), v.end());
                vert_ptr[pid + 1] = static_cast<int64_t>(v.size() / 3);

                size_t k = 0;
                int nf = 0;
                while (k < f.size()) {
                    int m = f[k];
                    fv.insert(fv.end(), f.begin() + k + 1, f.begin() + k + 1 + m);
                    fv_ptr.push_back(static_cast<int64_t>(fv.size()));
                    face_nbr.push_back(nf < static_cast<int>(nb.size()) ? nb[nf] : -1);
                    ++nf;
                    k += static_cast<size_t>(m) + 1;
                }
                face_ptr[pid + 1] = nf;
                ++n_done;
            }
        } while (vl.inc());
    }
    for (int i = 0; i < N; ++i) {      // counts -> offsets
        vert_ptr[i + 1] += vert_ptr[i];
        face_ptr[i + 1] += face_ptr[i];
    }
    return n_done;
}

}
