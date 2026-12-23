# Blender add-on metadata dictionary. Read by Blender when discovering,
# listing, enabling, and validating compatibility of the add-on.
bl_info = {
    "name": "Quad Pen",
    "author": "McArcher",
    "version": (1, 0, 0),
    "blender": (5, 0, 0),
    "location": "View3D > Edit Mode > Toolbar (T-Panel) > Quad Pen",
    "description": "A pen for drawing simple quad polygons",
    "category": "Mesh",
}

# =====================================================================
# GLOBAL CONFIGURATION & RUNTIME STATE
# =====================================================================

# WorkSpaceTool identifier registered for the left toolbar button.
# Used by MCAQUADTOOLS_TL_quad_pen, MCAQUADTOOLS_GGT_quad_pen.is_tool_active(),
# and draw_global_preview_2d() to verify the active tool.
OPERATOR_IDNAME = "mcaquadtools.quad_pen"
TOOL_IDNAME = "mcaquadtools.quad_pen"

# Default vertex/edge snap radius in screen pixels when the Scene property
# has not been customized. Used by register() and _SnapResolver.resolve().
DEFAULT_SNAP_RADIUS = 10.0

# Default offset (world units) pushed along the hit surface normal to avoid
# z-fighting without creating a visible gap. Used by register() and
# MCAQUADTOOLS_OT_quad_pen.raycast_or_project().
DEFAULT_SURFACE_OFFSET = 0.00002

# Angular sensitivity (radians per pixel) for turntable camera orbit during
# RMB drag. Used exclusively by MCAQUADTOOLS_OT_quad_pen.orbit_viewport().
ORBIT_SPEED = 0.006

# Depth tolerance (world units) subtracted from raycast distance when testing
# whether a candidate snap point is occluded. Used in _SnapResolver.is_point_visible().
OCCLUSION_EPSILON = 0.0005

# Maximum number of vertices projected per NumPy batch to stay CPU-cache-friendly
# on dense meshes. Used in SnapMeshCache._project_coords_chunked().
CHUNK_SIZE = 262144

# Upper bound on edge count for background meshes included in brute-force 2D
# edge projection snapping. Used in _SnapResolver.find_closest_edge().
BG_EDGE_SNAP_MAX_EDGES = 250000

# Normalized edge parameter margin (0..1). Edge hits within this distance of
# an endpoint snap directly to that vertex instead of splitting the edge.
# Used in MCAQUADTOOLS_OT_quad_pen.add_point().
EDGE_END_SNAP_FACTOR = 0.001

# Multiplier applied to a new quad's radius to reject unrelated background
# surfaces when aligning the quad's face normal. Used in
# MCAQUADTOOLS_OT_quad_pen._align_new_face_normal().
FACE_ALIGN_MAX_DIST_FACTOR = 1.0

# Object types eligible for BVHTree surface raycasting and occlusion checks.
# Used by build_scene_caches() and MCAQUADTOOLS_GGT_quad_pen._ensure_background_caches().
BVH_ELIGIBLE_TYPES = {'MESH', 'CURVE', 'SURFACE', 'META', 'FONT'}

# Blender snap elements enforced when activating the tool environment.
# Used by _apply_snap_settings().
TARGET_SNAP_ELEMENTS = {'EDGE', 'FACE', 'FACE_PROJECT'}

# Snap element flags that allow edge snapping to remain active when Blender's
# global snapping toggle is enabled. Used by _SnapResolver.resolve().
EDGE_SNAP_ELEMENTS = {'EDGE', 'EDGE_MIDPOINT', 'EDGE_PERPENDICULAR'}

# Names of custom properties attached to bpy.types.Scene by register() and
# removed cleanly by unregister().
SCENE_PROP_NAMES = (
    "mca_quad_snap_radius",
    "mca_quad_surface_offset",
    "mca_quad_xray",
)

# Cached built-in GPU UNIFORM_COLOR shader instance so it is compiled only once
# per session. Managed and read by _OverlayRenderer.get_shader().
_UNIFORM_SHADER = None

# Cached GPU batch for a unit-radius (outer=1.0) ring drawn via TRI_STRIP.
# Created lazily and drawn by _OverlayRenderer.draw_snap_ring().
_UNIT_RING_BATCH = None

# Cached GPU batch for a unit-radius (radius=1.0) filled circle drawn via TRIS.
# Created lazily and drawn by _OverlayRenderer.draw_cursor_dot().
_UNIT_DOT_BATCH = None

# Cached world-space bounding sphere (center: Vector, radius: float) covering
# the active and visible target objects. Used by get_view_ray() to pull distant
# orthographic ray origins forward for float32 precision; updated by
# update_ray_bounds() and cleared by clear_ray_bounds().
_RAY_BOUNDS = None

# Handle returned by SpaceView3D.draw_handler_add() for draw_global_preview_2d().
# Stored by register() and removed by unregister() to avoid duplicate handlers.
_PREVIEW_HANDLE = None

import bpy
import bmesh
import traceback
import gpu
import math
import time
import numpy as np
from collections import deque
from gpu_extras.batch import batch_for_shader
from bpy.app.handlers import persistent
from bpy_extras import view3d_utils
from mathutils import Vector, Quaternion
from mathutils.bvhtree import BVHTree


# =====================================================================
# 1. SHARED SCENE, MATH & BVH HELPERS
# =====================================================================
def _scene_prop(context, name, default):
    # Read a custom property from context.scene safely with a fallback default.
    scene = getattr(context, "scene", None) if context else None
    return getattr(scene, name, default) if scene else default


def _safe_inverted(mat):
    # Return mat.inverted(), or None when singular (e.g. a zero scale axis).
    try:
        return mat.inverted()
    except ValueError:
        return None


def _matrix_key(mat):
    # Convert a 4x4 matrix into a hashable tuple of row tuples.
    return tuple(tuple(row) for row in mat)


def _resolve_view3d_region(context):
    # Return (window_region, region_view_3d) for the active 3D Viewport context.
    area = getattr(context, "area", None)
    region = getattr(context, "region", None)
    if (not region or region.type != 'WINDOW') and area and area.type == 'VIEW_3D':
        region = next((r for r in area.regions if r.type == 'WINDOW'), None)

    rv3d = getattr(context, "region_data", None)
    if not rv3d:
        space = getattr(context, "space_data", None)
        if not space and area and area.type == 'VIEW_3D':
            space = area.spaces.active
        if space and space.type == 'VIEW_3D':
            rv3d = space.region_3d

    return region, rv3d


def update_ray_bounds(objs):
    # Store a world-space bounding sphere around objs for orthographic ray clamping.
    global _RAY_BOUNDS
    mn = [float('inf')] * 3
    mx = [float('-inf')] * 3
    found = False

    # Accumulate transformed bound-box corners across all valid scene objects.
    for o in objs:
        try:
            mw = o.matrix_world
            for corner in o.bound_box:
                w = mw @ Vector(corner)
                for k in range(3):
                    if w[k] < mn[k]:
                        mn[k] = w[k]
                    if w[k] > mx[k]:
                        mx[k] = w[k]
                found = True
        except Exception:
            continue

    if not found:
        _RAY_BOUNDS = None
        return
    vmin, vmax = Vector(mn), Vector(mx)
    _RAY_BOUNDS = ((vmin + vmax) * 0.5, (vmax - vmin).length * 0.5 * 1.25)


def clear_ray_bounds():
    # Discard cached orthographic ray-clamping bounds.
    global _RAY_BOUNDS
    _RAY_BOUNDS = None


def get_view_ray(region, rv3d, coord):
    # Return (origin, direction) for the view ray through a region pixel.
    # In orthographic views the origin is slid forward toward _RAY_BOUNDS to
    # preserve float32 precision; perspective views are returned untouched.
    direction = view3d_utils.region_2d_to_vector_3d(region, rv3d, coord).normalized()
    origin = view3d_utils.region_2d_to_origin_3d(region, rv3d, coord)
    if not rv3d.is_perspective and _RAY_BOUNDS is not None:
        center, radius = _RAY_BOUNDS
        radius_total = max(radius, (rv3d.view_location - center).length) + 2.0 * rv3d.view_distance + 1e-3
        t = (center - origin).dot(direction) - radius_total
        if t > 0.0:
            origin = origin + direction * t
    return origin, direction


def build_visible_face_bvh(bm):
    # Build a BVHTree containing only non-hidden faces of an edit-mesh BMesh.
    if len(bm.faces) == 0:
        return None
    if not any(f.hide for f in bm.faces):
        return BVHTree.FromBMesh(bm)
    tmp = bm.copy()
    try:
        hidden = [f for f in tmp.faces if f.hide]
        if hidden:
            bmesh.ops.delete(tmp, geom=hidden, context='FACES_ONLY')
        return BVHTree.FromBMesh(tmp) if len(tmp.faces) > 0 else None
    finally:
        tmp.free()


def build_self_bvh_target(obj, bm):
    # Return a single-element BVH target list for obj's visible faces, or [].
    if len(bm.faces) == 0:
        return []
    inv = _safe_inverted(obj.matrix_world)
    if inv is None:
        return []
    try:
        self_bvh = build_visible_face_bvh(bm)
        if self_bvh is not None:
            return [(obj, self_bvh, obj.matrix_world.copy(), inv)]
    except Exception:
        pass
    return []


def build_scene_caches(context, active_obj):
    # Build static BVH target tuples and NumPy SnapMeshCache objects for all
    # visible objects other than active_obj, and update orthographic ray bounds.
    bg_bvh_targets = []
    bg_snap_caches = []
    bound_objs = [active_obj]
    depsgraph = context.evaluated_depsgraph_get()

    # Collect BVH raycast targets and vectorized mesh snap caches in a single pass.
    for obj in context.visible_objects:
        if obj == active_obj:
            continue
        if obj.type in BVH_ELIGIBLE_TYPES:
            inv = _safe_inverted(obj.matrix_world)
            if inv is not None:
                try:
                    bvh = BVHTree.FromObject(obj, depsgraph)
                    bg_bvh_targets.append((obj, bvh, obj.matrix_world.copy(), inv))
                    bound_objs.append(obj)
                except Exception:
                    pass
        if obj.type == 'MESH':
            try:
                bg_snap_caches.append(SnapMeshCache.from_mesh_object(obj, depsgraph))
            except Exception:
                pass

    update_ray_bounds(bound_objs)
    return bg_bvh_targets, bg_snap_caches


def raycast_bvh_targets(
    bvh_targets,
    ray_origin,
    ray_dir,
    stop_on_first=False,
    max_dist=None,
    dist_origin=None,
):
    # Cast a world-space ray against cached (obj, bvh, mat_world, mat_inv) targets.
    # Returns (world_hit, world_normal, dist) for the closest hit within max_dist,
    # or the first matching hit when stop_on_first is True; returns None on miss.
    ref_origin = ray_origin if dist_origin is None else dist_origin
    best_dist = float('inf') if max_dist is None else max_dist
    best_hit = None
    best_norm_local = None
    best_inv = None

    # Transform ray into each target's local space and track the closest hit.
    for _, bvh, mat_world, mat_inv in bvh_targets:
        local_origin = mat_inv @ ray_origin
        local_dir = (mat_inv.to_3x3() @ ray_dir).normalized()
        hit_loc, hit_norm, _, _ = bvh.ray_cast(local_origin, local_dir)
        if hit_loc is None:
            continue

        world_hit = mat_world @ hit_loc
        d = (world_hit - ref_origin).length
        if d < best_dist:
            best_dist = d
            best_hit = world_hit
            best_norm_local = hit_norm
            best_inv = mat_inv
            if stop_on_first:
                break

    if best_hit is None:
        return None
    # Transform the normal by the inverse-transpose so non-uniform scale is accurate.
    world_norm = (best_inv.to_3x3().transposed() @ best_norm_local).normalized()
    return best_hit, world_norm, best_dist


def apply_xray_state(context, enabled):
    # Apply the X-Ray display boolean to the active 3D Viewport.
    if not context:
        return
    space = getattr(context, "space_data", None)
    if (not space or space.type != 'VIEW_3D') and getattr(context, "area", None) and context.area.type == 'VIEW_3D':
        space = context.area.spaces.active
    if space and space.type == 'VIEW_3D':
        shading = space.shading
        attr = "show_xray_wireframe" if shading.type == 'WIREFRAME' else "show_xray"
        if getattr(shading, attr) != enabled:
            setattr(shading, attr, enabled)


def on_xray_setting_update(self, context):
    # Scene property callback invoked when the user toggles X_Ray.
    apply_xray_state(context, self.mca_quad_xray)
    MCAQUADTOOLS_GGT_quad_pen.invalidate_hover_cache()


def _apply_snap_settings(scene):
    # Enable Edge/Face/Face Project snapping on the given scene.
    if not scene or not getattr(scene, "tool_settings", None):
        return
    ts = scene.tool_settings
    if not ts.use_snap:
        ts.use_snap = True
    if ts.snap_elements != TARGET_SNAP_ELEMENTS:
        try:
            ts.snap_elements = set(TARGET_SNAP_ELEMENTS)
        except TypeError:
            ts.snap_elements = {'EDGE', 'FACE'}


def _deferred_snap_setup():
    # Module-level timer callback so bpy.app.timers.is_registered() de-duplicates it.
    try:
        _apply_snap_settings(getattr(bpy.context, "scene", None))
    except (AttributeError, RuntimeError):
        pass
    return None


# =====================================================================
# 2. VECTORIZED NUMPY GEOMETRY & PROJECTION CACHE
# =====================================================================
class SnapMeshCache:
    # Stores local-space NumPy vertex coordinates and edge index pairs for a mesh,
    # caching chunked 2D screen projections until the view or object matrix changes.
    def __init__(self, obj, coords_3d, vert_hidden, edge_indices, edge_hidden, bm_verts=None, bm_edges=None):
        self.obj = obj
        self.mat_world = obj.matrix_world.copy()
        self.coords_3d = np.ascontiguousarray(coords_3d, dtype=np.float32)
        self.vert_hidden = np.ascontiguousarray(vert_hidden, dtype=bool)
        self.edge_indices = np.ascontiguousarray(edge_indices, dtype=np.int32)
        self.edge_hidden = np.ascontiguousarray(edge_hidden, dtype=bool)
        self.bm_verts = bm_verts
        self.bm_edges = bm_edges
        self._cached_view_key = None
        self.screen_2d = None
        self.valid_mask = None
        self._mvp = None

    @staticmethod
    def _empty_edges():
        # Return empty edge-index and edge-visibility arrays.
        return np.empty((0, 2), dtype=np.int32), np.empty((0,), dtype=bool)

    @staticmethod
    def _empty_verts():
        # Return empty vertex-coordinate and vertex-visibility arrays.
        return np.empty((0, 3), dtype=np.float32), np.empty((0,), dtype=bool)

    @staticmethod
    def _project_coords_chunked(coords_3d, mvp, width, height):
        # Project (N, 3) local points to 2D region pixel coordinates in chunks.
        n = len(coords_3d)
        screen_2d = np.empty((n, 2), dtype=np.float32)
        valid = np.zeros((n,), dtype=bool)
        if n == 0:
            return screen_2d, valid

        rot_t = mvp[:, :3].T
        trans = mvp[:, 3]
        half_w, half_h = 0.5 * width, 0.5 * height

        # Process vertices in cache-sized slices to limit temporary array allocations.
        for start in range(0, n, CHUNK_SIZE):
            end = min(start + CHUNK_SIZE, n)
            clip = coords_3d[start:end] @ rot_t + trans
            z, w = clip[:, 2], clip[:, 3]
            v_mask = (w > 1e-6) & (z >= -w) & (z <= w)
            w_safe = np.where(v_mask, w, 1.0)
            screen_2d[start:end, 0] = (clip[:, 0] / w_safe + 1.0) * half_w
            screen_2d[start:end, 1] = (clip[:, 1] / w_safe + 1.0) * half_h
            valid[start:end] = v_mask

        return screen_2d, valid

    @classmethod
    def from_bmesh(cls, obj, bm, skip_edges=False):
        # Build a SnapMeshCache from an active edit-mode BMesh.
        num_v = len(bm.verts)
        if num_v > 0:
            bm.verts.ensure_lookup_table()
            verts = list(bm.verts)
            coords_3d = np.empty((num_v, 3), dtype=np.float32)
            vert_hidden = np.empty(num_v, dtype=bool)
            for idx, v in enumerate(verts):
                v.index = idx
                co = v.co
                coords_3d[idx, 0] = co.x
                coords_3d[idx, 1] = co.y
                coords_3d[idx, 2] = co.z
                vert_hidden[idx] = v.hide
        else:
            verts = []
            coords_3d, vert_hidden = cls._empty_verts()

        if skip_edges or len(bm.edges) == 0:
            edge_indices, edge_hidden = cls._empty_edges()
            return cls(obj, coords_3d, vert_hidden, edge_indices, edge_hidden, bm_verts=verts, bm_edges=[])

        # Copy valid BMesh edge endpoint indices into contiguous NumPy buffers.
        bm.edges.ensure_lookup_table()
        edges = list(bm.edges)
        num_e = len(edges)
        edge_indices = np.empty((num_e, 2), dtype=np.int32)
        edge_hidden = np.empty(num_e, dtype=bool)
        valid_edges = []
        e_count = 0
        for e in edges:
            i1, i2 = e.verts[0].index, e.verts[1].index
            if 0 <= i1 < num_v and 0 <= i2 < num_v:
                edge_indices[e_count, 0] = i1
                edge_indices[e_count, 1] = i2
                edge_hidden[e_count] = e.hide
                valid_edges.append(e)
                e_count += 1

        if e_count != num_e:
            edge_indices = edge_indices[:e_count]
            edge_hidden = edge_hidden[:e_count]

        return cls(obj, coords_3d, vert_hidden, edge_indices, edge_hidden, bm_verts=verts, bm_edges=valid_edges)

    @classmethod
    def from_mesh_object(cls, obj, depsgraph, skip_edges=False):
        # Build a SnapMeshCache from an evaluated background mesh object.
        eval_obj = obj.evaluated_get(depsgraph)
        mesh = eval_obj.to_mesh()
        if not mesh:
            coords_3d, vert_hidden = cls._empty_verts()
            edge_indices, edge_hidden = cls._empty_edges()
            return cls(obj, coords_3d, vert_hidden, edge_indices, edge_hidden)

        # Bulk-extract vertex and edge attributes via foreach_get for high-poly speed.
        try:
            num_v = len(mesh.vertices)
            if num_v > 0:
                coords_3d = np.empty(num_v * 3, dtype=np.float32)
                mesh.vertices.foreach_get("co", coords_3d)
                coords_3d = coords_3d.reshape((num_v, 3))
                vert_hidden = np.empty(num_v, dtype=bool)
                mesh.vertices.foreach_get("hide", vert_hidden)
            else:
                coords_3d, vert_hidden = cls._empty_verts()

            num_e = 0 if skip_edges else len(mesh.edges)
            if num_e > 0:
                edge_indices = np.empty(num_e * 2, dtype=np.int32)
                mesh.edges.foreach_get("vertices", edge_indices)
                edge_indices = edge_indices.reshape((num_e, 2))
                edge_hidden = np.empty(num_e, dtype=bool)
                mesh.edges.foreach_get("hide", edge_hidden)
            else:
                edge_indices, edge_hidden = cls._empty_edges()

            return cls(obj, coords_3d, vert_hidden, edge_indices, edge_hidden)
        finally:
            eval_obj.to_mesh_clear()

    def get_projected_2d(self, region, rv3d):
        # Return cached (screen_2d, valid_mask) or recompute when the view changes.
        if len(self.coords_3d) == 0:
            return np.empty((0, 2), dtype=np.float32), np.empty((0,), dtype=bool)

        mat_world = self.obj.matrix_world
        pm = rv3d.perspective_matrix
        view_key = (region.width, region.height, _matrix_key(pm), _matrix_key(mat_world))

        if self._cached_view_key == view_key and self.screen_2d is not None:
            return self.screen_2d, self.valid_mask

        self.mat_world = mat_world.copy()
        mvp_f64 = np.asarray(pm @ mat_world, dtype=np.float64)
        self._mvp = mvp_f64
        self.screen_2d, self.valid_mask = self._project_coords_chunked(
            self.coords_3d, mvp_f64.astype(np.float32), region.width, region.height
        )
        self._cached_view_key = view_key
        return self.screen_2d, self.valid_mask

    def is_bmesh_valid(self):
        # Verify cached BMesh vertex/edge references have not been freed/replaced.
        if self.bm_verts and (not self.bm_verts[0].is_valid or not self.bm_verts[-1].is_valid):
            return False
        if self.bm_edges and (not self.bm_edges[0].is_valid or not self.bm_edges[-1].is_valid):
            return False
        return True

    def project_clipped_edges(self, edge_indices, width, height):
        # Clip straddling edges in homogeneous clip space so edges crossing
        # behind the camera or near/far planes remain snappable.
        # Returns (keep_mask, p1_2d, p2_2d, unclipped_0, unclipped_1).
        m = len(edge_indices)
        if m == 0 or self._mvp is None:
            empty_pts = np.empty((0, 2), dtype=np.float64)
            empty_bool = np.empty((0,), dtype=bool)
            return np.zeros((m,), dtype=bool), empty_pts, empty_pts, empty_bool, empty_bool

        mvp = self._mvp
        rot_t = mvp[:, :3].T
        trans = mvp[:, 3]
        c1 = self.coords_3d[edge_indices[:, 0]].astype(np.float64) @ rot_t + trans
        c2 = self.coords_3d[edge_indices[:, 1]].astype(np.float64) @ rot_t + trans

        s0 = np.zeros(m, dtype=np.float64)
        s1 = np.ones(m, dtype=np.float64)
        keep = np.ones(m, dtype=bool)

        # Clip against w >= 1e-6, near (z + w >= 0), and far (w - z >= 0).
        planes = (
            (c1[:, 3] - 1e-6, c2[:, 3] - 1e-6),
            (c1[:, 2] + c1[:, 3], c2[:, 2] + c2[:, 3]),
            (c1[:, 3] - c1[:, 2], c2[:, 3] - c2[:, 2]),
        )
        for d1, d2 in planes:
            out1 = d1 < 0.0
            out2 = d2 < 0.0
            keep &= ~(out1 & out2)
            entering = keep & out1 & ~out2
            if np.any(entering):
                t = d1[entering] / (d1[entering] - d2[entering])
                s0[entering] = np.maximum(s0[entering], t)
            exiting = keep & ~out1 & out2
            if np.any(exiting):
                t = d1[exiting] / (d1[exiting] - d2[exiting])
                s1[exiting] = np.minimum(s1[exiting], t)
            keep &= s0 <= s1

        if not np.any(keep):
            empty_pts = np.empty((0, 2), dtype=np.float64)
            empty_bool = np.empty((0,), dtype=bool)
            return keep, empty_pts, empty_pts, empty_bool, empty_bool

        c1_k = c1[keep]
        dc_k = c2[keep] - c1_k
        s0_k = s0[keep]
        s1_k = s1[keep]
        p1_clip = c1_k + dc_k * s0_k[:, None]
        p2_clip = c1_k + dc_k * s1_k[:, None]

        half_w, half_h = 0.5 * width, 0.5 * height
        w1_safe = np.maximum(p1_clip[:, 3], 1e-6)
        w2_safe = np.maximum(p2_clip[:, 3], 1e-6)
        p1_2d = np.empty((len(c1_k), 2), dtype=np.float64)
        p2_2d = np.empty((len(c1_k), 2), dtype=np.float64)
        p1_2d[:, 0] = (p1_clip[:, 0] / w1_safe + 1.0) * half_w
        p1_2d[:, 1] = (p1_clip[:, 1] / w1_safe + 1.0) * half_h
        p2_2d[:, 0] = (p2_clip[:, 0] / w2_safe + 1.0) * half_w
        p2_2d[:, 1] = (p2_clip[:, 1] / w2_safe + 1.0) * half_h

        return keep, p1_2d, p2_2d, (s0_k == 0.0), (s1_k == 1.0)

# =====================================================================
# 3. OVERLAY RENDERER & VECTORIZED SNAP RESOLVER
# =====================================================================
class _OverlayRenderer:
    # Caches unit-geometry GPU batches and draws 2D preview/snap indicators.

    @staticmethod
    def get_shader():
        # Compile and cache the built-in UNIFORM_COLOR shader.
        global _UNIFORM_SHADER
        if _UNIFORM_SHADER is None:
            _UNIFORM_SHADER = gpu.shader.from_builtin('UNIFORM_COLOR')
        return _UNIFORM_SHADER

    @classmethod
    def _build_batch(cls, mode, verts):
        # Create a GPU batch for the given primitive mode and 2D vertex array.
        return batch_for_shader(cls.get_shader(), mode, {"pos": verts})

    @classmethod
    def _draw_unit_shape(cls, batch, pos_2d, scale, color):
        # Draw a precomputed unit-size batch translated and scaled in 2D.
        shader = cls.get_shader()
        shader.bind()
        shader.uniform_float("color", color)
        gpu.matrix.push()
        gpu.matrix.translate((float(pos_2d[0]), float(pos_2d[1]), 0.0))
        gpu.matrix.scale((float(scale), float(scale), 1.0))
        batch.draw(shader)
        gpu.matrix.pop()

    @classmethod
    def draw_snap_ring(cls, center_2d, color=(1.0, 0.85, 0.0, 1.0), radius=9.0):
        # Draw a 2D snap indicator ring centered at center_2d.
        global _UNIT_RING_BATCH
        if _UNIT_RING_BATCH is None:
            segments, inner_r = 24, 0.72
            angles = np.linspace(0.0, 2.0 * math.pi, segments + 1, dtype=np.float32)
            cos_a, sin_a = np.cos(angles), np.sin(angles)
            verts = np.empty(((segments + 1) * 2, 2), dtype=np.float32)
            verts[0::2, 0] = cos_a * inner_r
            verts[0::2, 1] = sin_a * inner_r
            verts[1::2, 0] = cos_a
            verts[1::2, 1] = sin_a
            _UNIT_RING_BATCH = cls._build_batch('TRI_STRIP', verts)
        cls._draw_unit_shape(_UNIT_RING_BATCH, center_2d, radius, color)

    @classmethod
    def draw_cursor_dot(cls, pos_2d, is_on_surface):
        # Draw a filled cursor dot (green on surface, blue in open space).
        global _UNIT_DOT_BATCH
        if _UNIT_DOT_BATCH is None:
            segments = 16
            verts = []
            for i in range(segments):
                a1 = 2.0 * math.pi * i / segments
                a2 = 2.0 * math.pi * (i + 1) / segments
                verts.extend(((0.0, 0.0), (math.cos(a1), math.sin(a1)), (math.cos(a2), math.sin(a2))))
            _UNIT_DOT_BATCH = cls._build_batch('TRIS', np.asarray(verts, dtype=np.float32))
        radius = 4.5 if is_on_surface else 4.0
        color = (0.2, 1.0, 0.4, 1.0) if is_on_surface else (0.2, 0.7, 1.0, 1.0)
        cls._draw_unit_shape(_UNIT_DOT_BATCH, pos_2d, radius, color)

    @classmethod
    def draw_preview_line(cls, p1_2d, p2_2d, color=(0.0, 1.0, 1.0, 0.9), thickness=2.0):
        # Draw a 2D preview edge segment between p1_2d and p2_2d using triangles.
        x1, y1 = float(p1_2d[0]), float(p1_2d[1])
        x2, y2 = float(p2_2d[0]), float(p2_2d[1])
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length < 1e-4:
            return

        half_t = thickness * 0.5
        nx, ny = -dy / length * half_t, dx / length * half_t
        verts = np.array([
            (x1 + nx, y1 + ny),
            (x1 - nx, y1 - ny),
            (x2 - nx, y2 - ny),
            (x1 + nx, y1 + ny),
            (x2 - nx, y2 - ny),
            (x2 + nx, y2 + ny),
        ], dtype=np.float32)

        shader = cls.get_shader()
        batch = cls._build_batch('TRIS', verts)
        shader.bind()
        shader.uniform_float("color", color)
        batch.draw(shader)


class _SnapResolver:
    # Vectorized vertex/edge snap lookup with optional occlusion culling.

    @staticmethod
    def is_point_visible(context, region, rv3d, world_pos, screen_2d=None, bvh_targets=None):
        # Return True if world_pos is not occluded from the current view.
        if screen_2d is None:
            sc = view3d_utils.location_3d_to_region_2d(region, rv3d, world_pos)
            if not sc:
                return False
            screen_2d = (sc.x, sc.y)

        ray_origin, view_vec = get_view_ray(region, rv3d, screen_2d)
        target_dist = (world_pos - ray_origin).dot(view_vec)
        eps = max(OCCLUSION_EPSILON, abs(target_dist) * 1e-5)
        if target_dist <= eps:
            return True

        cutoff = target_dist - eps
        if bvh_targets is not None:
            return raycast_bvh_targets(
                bvh_targets, ray_origin, view_vec, stop_on_first=True, max_dist=cutoff
            ) is None

        depsgraph = context.evaluated_depsgraph_get()
        hit, hit_loc, _, _, _, _ = context.scene.ray_cast(depsgraph, ray_origin, view_vec)
        return not (hit and (hit_loc - ray_origin).dot(view_vec) < cutoff)

    @staticmethod
    def project_screen_to_3d_segment(region, rv3d, mouse_2d, w1, w2):
        # Return (t, world_point) for the closest point on 3D segment w1-w2 to the view ray.
        ray_origin, ray_dir = get_view_ray(region, rv3d, mouse_2d)
        u, v, w = w2 - w1, ray_dir, w1 - ray_origin
        a, b, c = u.dot(u), u.dot(v), v.dot(v)
        d, e = u.dot(w), v.dot(w)
        denom = a * c - b * b
        t = 0.0 if abs(denom) <= max(a * c * 1e-12, 1e-18) else max(0.0, min(1.0, (b * e - c * d) / denom))
        return t, w1.lerp(w2, t)

    @classmethod
    def find_closest_vertex(
        cls,
        context,
        active_cache,
        region,
        rv3d,
        mouse_2d,
        snap_radius,
        ignore_vert=None,
        xray_enabled=True,
        bvh_targets=None,
    ):
        # Find the nearest visible active-mesh vertex within snap_radius pixels.
        if not active_cache or len(active_cache.coords_3d) == 0:
            return None, None, None

        screen_2d, valid = active_cache.get_projected_2d(region, rv3d)
        if not np.any(valid):
            return None, None, None

        # Pre-filter candidates using a 2D square window before computing radial distances.
        mx, my = float(mouse_2d[0]), float(mouse_2d[1])
        sx, sy = screen_2d[:, 0], screen_2d[:, 1]
        mask = (
            valid
            & (sx >= mx - snap_radius)
            & (sx <= mx + snap_radius)
            & (sy >= my - snap_radius)
            & (sy <= my + snap_radius)
        )
        if not xray_enabled:
            mask &= ~active_cache.vert_hidden

        cand_indices = np.flatnonzero(mask)
        if len(cand_indices) == 0:
            return None, None, None

        dx, dy = sx[cand_indices] - mx, sy[cand_indices] - my
        dist_sq = dx * dx + dy * dy
        within = dist_sq < snap_radius * snap_radius
        if not np.any(within):
            return None, None, None

        cand_indices = cand_indices[within]
        order = np.argsort(dist_sq[within])
        mat_world, bm_verts = active_cache.mat_world, active_cache.bm_verts

        # Return the closest valid (and unoccluded when X-Ray is off) vertex.
        for k in order:
            idx = int(cand_indices[k])
            v = bm_verts[idx]
            if not v.is_valid or (ignore_vert is not None and v == ignore_vert):
                continue

            world_co = mat_world @ v.co
            sc_2d = (float(sx[idx]), float(sy[idx]))
            if not xray_enabled and not cls.is_point_visible(context, region, rv3d, world_co, sc_2d, bvh_targets):
                continue

            exact_2d = view3d_utils.location_3d_to_region_2d(region, rv3d, world_co)
            return v, world_co, ((exact_2d.x, exact_2d.y) if exact_2d else sc_2d)

        return None, None, None

    @classmethod
    def find_closest_edge(
        cls,
        context,
        active_cache,
        bg_caches,
        region,
        rv3d,
        mouse_2d,
        snap_radius,
        ignore_verts=None,
        xray_enabled=True,
        bvh_targets=None,
    ):
        # Find the nearest visible edge across active and cached background meshes.
        best_bm_edge = None
        best_world_3d = None
        best_screen_2d = None
        best_factor = 0.5
        min_dist_sq = snap_radius * snap_radius
        mx, my = float(mouse_2d[0]), float(mouse_2d[1])
        ignore_set = set(ignore_verts) if ignore_verts else set()

        all_caches = []
        if active_cache is not None and len(active_cache.edge_indices) > 0:
            all_caches.append((True, active_cache))
        for bg in bg_caches:
            if 0 < len(bg.edge_indices) <= BG_EDGE_SNAP_MAX_EDGES:
                all_caches.append((False, bg))

        # Test each cache using vectorized 2D segment AABB culling and closest-point math.
        for is_active, cache in all_caches:
            screen_2d, valid = cache.get_projected_2d(region, rv3d)
            if len(screen_2d) == 0:
                continue

            i1, i2 = cache.edge_indices[:, 0], cache.edge_indices[:, 1]
            safe_2d = (
                valid
                & (np.abs(screen_2d[:, 0]) < 1e5)
                & (np.abs(screen_2d[:, 1]) < 1e5)
            )
            both_safe = safe_2d[i1] & safe_2d[i2]
            if not xray_enabled and (is_active or cache.obj.mode == 'EDIT'):
                fast_edges = np.flatnonzero(~cache.edge_hidden & both_safe)
                straddle_edges = np.flatnonzero(~cache.edge_hidden & ~both_safe)
            else:
                fast_edges = np.flatnonzero(both_safe)
                straddle_edges = np.flatnonzero(~both_safe)

            cand_parts = []

            # Fast path: both endpoints validly projected within float32-safe pixel bounds.
            if len(fast_edges) > 0:
                fp1 = screen_2d[i1[fast_edges]]
                fp2 = screen_2d[i2[fast_edges]]
                aabb_mask = (
                    (np.maximum(fp1[:, 0], fp2[:, 0]) >= mx - snap_radius)
                    & (np.minimum(fp1[:, 0], fp2[:, 0]) <= mx + snap_radius)
                    & (np.maximum(fp1[:, 1], fp2[:, 1]) >= my - snap_radius)
                    & (np.minimum(fp1[:, 1], fp2[:, 1]) <= my + snap_radius)
                )
                if np.any(aabb_mask):
                    fe = fast_edges[aabb_mask]
                    ones = np.ones(len(fe), dtype=bool)
                    cand_parts.append((
                        fe,
                        fp1[aabb_mask].astype(np.float64),
                        fp2[aabb_mask].astype(np.float64),
                        ones,
                        ones,
                    ))

            # Clipped path: edges straddling near/far planes, behind the camera,
            # or projecting far outside float32-safe pixel bounds.
            if len(straddle_edges) > 0:
                keep, cp1, cp2, u0, u1 = cache.project_clipped_edges(
                    cache.edge_indices[straddle_edges],
                    region.width,
                    region.height
                )
                if len(cp1) > 0:
                    se = straddle_edges[keep]
                    aabb_mask = (
                        (np.maximum(cp1[:, 0], cp2[:, 0]) >= mx - snap_radius)
                        & (np.minimum(cp1[:, 0], cp2[:, 0]) <= mx + snap_radius)
                        & (np.maximum(cp1[:, 1], cp2[:, 1]) >= my - snap_radius)
                        & (np.minimum(cp1[:, 1], cp2[:, 1]) <= my + snap_radius)
                    )
                    if np.any(aabb_mask):
                        cand_parts.append((
                            se[aabb_mask],
                            cp1[aabb_mask],
                            cp2[aabb_mask],
                            u0[aabb_mask],
                            u1[aabb_mask],
                        ))

            if not cand_parts:
                continue

            if len(cand_parts) == 1:
                cand_edges, p1, p2, unclip_0, unclip_1 = cand_parts[0]
            else:
                cand_edges = np.concatenate([p[0] for p in cand_parts])
                p1 = np.concatenate([p[1] for p in cand_parts])
                p2 = np.concatenate([p[2] for p in cand_parts])
                unclip_0 = np.concatenate([p[3] for p in cand_parts])
                unclip_1 = np.concatenate([p[4] for p in cand_parts])

            seg = p2 - p1
            seg_len_sq = seg[:, 0] * seg[:, 0] + seg[:, 1] * seg[:, 1]
            valid_len = seg_len_sq >= 1e-6
            if not np.any(valid_len):
                continue

            cand_edges = cand_edges[valid_len]
            p1, p2, seg, seg_len_sq = p1[valid_len], p2[valid_len], seg[valid_len], seg_len_sq[valid_len]
            unclip_0, unclip_1 = unclip_0[valid_len], unclip_1[valid_len]
            t_2d = np.clip(((mx - p1[:, 0]) * seg[:, 0] + (my - p1[:, 1]) * seg[:, 1]) / seg_len_sq, 0.0, 1.0)
            cx = p1[:, 0] + seg[:, 0] * t_2d
            cy = p1[:, 1] + seg[:, 1] * t_2d
            dist_sq = (mx - cx) ** 2 + (my - cy) ** 2

            near_mask = dist_sq < min_dist_sq
            if not np.any(near_mask):
                continue

            near_indices = np.flatnonzero(near_mask)
            near_indices = near_indices[np.argsort(dist_sq[near_indices])]
            mat_world = cache.mat_world

            # Inspect sorted nearby edges; stop at the first valid visible hit in this cache.
            for local_idx in near_indices:
                d_sq = float(dist_sq[local_idx])
                if d_sq >= min_dist_sq:
                    break

                e_idx = int(cand_edges[local_idx])
                clamped_2d = (float(cx[local_idx]), float(cy[local_idx]))

                if is_active:
                    bm_e = cache.bm_edges[e_idx]
                    if not bm_e.is_valid:
                        continue
                    v1, v2 = bm_e.verts[0], bm_e.verts[1]
                    if ignore_set:
                        if (
                                v1 in ignore_set
                                and unclip_0[local_idx]
                                and math.hypot(clamped_2d[0] - p1[local_idx, 0], clamped_2d[1] - p1[local_idx, 1]) < snap_radius
                        ):
                            continue
                        if (
                                v2 in ignore_set
                                and unclip_1[local_idx]
                                and math.hypot(clamped_2d[0] - p2[local_idx, 0],clamped_2d[1] - p2[local_idx, 1]) < snap_radius
                        ):
                            continue
                    w1, w2 = mat_world @ v1.co, mat_world @ v2.co
                else:
                    bm_e = None
                    vi1, vi2 = cache.edge_indices[e_idx]
                    w1 = mat_world @ Vector(cache.coords_3d[vi1])
                    w2 = mat_world @ Vector(cache.coords_3d[vi2])

                t_3d, world_3d = cls.project_screen_to_3d_segment(region, rv3d, clamped_2d, w1, w2)
                exact_2d = view3d_utils.location_3d_to_region_2d(region, rv3d, world_3d)
                cand_screen_2d = (exact_2d.x, exact_2d.y) if exact_2d else clamped_2d

                if not xray_enabled and not cls.is_point_visible(context, region, rv3d, world_3d, cand_screen_2d, bvh_targets):
                    continue

                min_dist_sq = d_sq
                best_bm_edge = bm_e
                best_factor = t_3d
                best_world_3d = world_3d
                best_screen_2d = cand_screen_2d
                break

        return best_bm_edge, best_world_3d, best_screen_2d, best_factor

    @classmethod
    def resolve(
        cls,
        context,
        active_cache,
        bg_caches,
        region,
        rv3d,
        mouse_2d,
        ignore_vert=None,
        bvh_targets=None,
    ):
        # Evaluate snap priorities (vertex first, then edge) and return:
        # (snap_type, snapped_vert, snapped_edge, edge_factor, world_3d, screen_2d).
        snap_radius = _scene_prop(context, "mca_quad_snap_radius", DEFAULT_SNAP_RADIUS)
        xray_enabled = _scene_prop(context, "mca_quad_xray", True)

        vert, v_world_3d, v_screen_2d = cls.find_closest_vertex(
            context, active_cache, region, rv3d, mouse_2d, snap_radius,
            ignore_vert=ignore_vert, xray_enabled=xray_enabled, bvh_targets=bvh_targets,
        )
        if vert is not None:
            return 'VERT', vert, None, 0.5, v_world_3d, v_screen_2d

        ts = context.scene.tool_settings
        edge_snap_enabled = (not ts.use_snap) or bool(ts.snap_elements & EDGE_SNAP_ELEMENTS)
        if edge_snap_enabled:
            ignore_set = {ignore_vert} if ignore_vert is not None else None
            edge, e_world_3d, e_screen_2d, factor = cls.find_closest_edge(
                context, active_cache, bg_caches, region, rv3d, mouse_2d, snap_radius,
                ignore_verts=ignore_set, xray_enabled=xray_enabled, bvh_targets=bvh_targets,
            )
            if e_world_3d is not None:
                return 'EDGE', None, edge, factor, e_world_3d, e_screen_2d

        return None, None, None, 0.5, None, None


# =====================================================================
# 4. MAIN MODAL OPERATOR
# =====================================================================
class MCAQUADTOOLS_OT_quad_pen(bpy.types.Operator):
    # Continuous retopology drawing with automatic quad closing.
    bl_idname = OPERATOR_IDNAME
    bl_label = "Quad Pen"
    bl_options = {'REGISTER', 'UNDO'}

    @staticmethod
    def _draw_modal_status(header, context):
        # Draw modal shortcut hints in Blender's bottom status bar.
        row = header.layout.row(align=True)
        row.label(text="Confirm", icon='EVENT_RETURN')
        row.separator(factor=2.0)
        row.label(text="Undo Step", icon='EVENT_BACKSPACE')
        row.separator(factor=2.0)
        row.label(text="Exit", icon='EVENT_ESC')

    @staticmethod
    def _normal_matrix_from_world(mat_world):
        # Return the inverse-transpose 3x3 matrix for transforming normals.
        rot = mat_world.to_3x3()
        try:
            return rot.inverted().transposed()
        except ValueError:
            return rot

    @classmethod
    def poll(cls, context):
        area, obj = context.area, context.edit_object
        return (
            area is not None
            and area.type == 'VIEW_3D'
            and context.mode == 'EDIT_MESH'
            and obj is not None
            and obj.type == 'MESH'
        )

    def _tag_redraw(self):
        region = getattr(self, "win_region", None)
        if region:
            try:
                region.tag_redraw()
            except Exception:
                pass

    def invoke(self, context, event):
        if not self.poll(context):
            self.report({'WARNING'}, "Run the tool inside a 3D View in Edit Mode")
            return {'CANCELLED'}

        obj = context.edit_object
        if _safe_inverted(obj.matrix_world) is None:
            self.report({'WARNING'}, "The active object has a zero scale axis; fix its scale first")
            return {'CANCELLED'}

        region, rv3d = _resolve_view3d_region(context)
        if region is None or rv3d is None:
            self.report({'WARNING'}, "No usable 3D View region found")
            return {'CANCELLED'}

        # Initialize runtime flags before setup so cleanup() stays safe on exception.
        self._running = True
        self._nav_watch = False
        self._nav_timer_registered = False
        self._nav_last_pm = None
        self._last_mouse = (event.mouse_x, event.mouse_y)
        MCAQUADTOOLS_GGT_quad_pen.is_operator_running = True

        try:
            self.win_region = region
            self.rv3d = rv3d
            self.obj = obj
            context.workspace.status_text_set(self._draw_modal_status)

            self.bm = bmesh.from_edit_mesh(obj.data)
            self.bm.verts.ensure_lookup_table()
            self.bm.edges.ensure_lookup_table()
            self.bm.faces.ensure_lookup_table()
            self._last_face_count = len(self.bm.faces)
            self._self_bvh_targets = []

            self.current_chain = []
            self.history = []
            self.snapped_vert = None
            self.snapped_edge = None
            self.snapped_edge_factor = 0.5
            self.is_on_surface = False
            self.mouse_pos_3d = None
            self.mouse_pos_2d = None
            self.is_orbiting = False
            self.last_orbit_mouse = (0, 0)
            self.initial_depth = context.scene.cursor.location.copy()
            self.depth_location = self.initial_depth.copy()

            self.bg_bvh_targets, self.bg_snap_caches = build_scene_caches(context, obj)
            self.rebuild_active_mesh_cache(force_bvh=True)
            context.window.cursor_set('CROSSHAIR')

            if event.type == 'LEFTMOUSE' and event.value == 'PRESS':
                self.add_point(context, event)
            context.window_manager.modal_handler_add(self)
        except Exception as ex:
            traceback.print_exc()
            self.cleanup(context)
            self.report({'ERROR'}, "Quad Pen failed to start: %s" % ex)
            return {'CANCELLED'}

        return {'RUNNING_MODAL'}

    def rebuild_active_mesh_cache(self, force_bvh=False):
        # Rebuild active NumPy snap cache and refresh self BVH when face count changes.
        self.active_snap_cache = SnapMeshCache.from_bmesh(self.obj, self.bm)
        face_count = len(self.bm.faces)
        if force_bvh or face_count != self._last_face_count or not self._self_bvh_targets:
            self._last_face_count = face_count
            self._self_bvh_targets = build_self_bvh_target(self.obj, self.bm)
        self.bvh_targets = self._self_bvh_targets + self.bg_bvh_targets

    def modal(self, context, event):
        try:
            return self._modal_impl(context, event)
        except Exception:
            traceback.print_exc()
            self.cleanup(context)
            return {'CANCELLED'}

    def _modal_impl(self, context, event):
        # Dispatch modal events for drawing, orbiting, undoing, confirming, and canceling.
        if context.mode != 'EDIT_MESH' or not self.bm.is_valid:
            self.cleanup(context)
            return {'CANCELLED'}

        etype, value = event.type, event.value
        if etype == 'WINDOW_DEACTIVATE':
            # Alt-Tab can swallow RMB RELEASE; clear any lingering orbit state.
            self._end_orbit(context)
            return {'RUNNING_MODAL'}

        if etype == 'ESC' and value == 'PRESS':
            self._undo_all()
            self.cleanup(context)
            return {'CANCELLED'}

        if etype in {'RET', 'NUMPAD_ENTER'} and value == 'PRESS':
            self.cleanup(context)
            return {'FINISHED'}

        if etype == 'RIGHTMOUSE':
            if value == 'PRESS':
                self.is_orbiting = True
                self.last_orbit_mouse = (event.mouse_x, event.mouse_y)
                MCAQUADTOOLS_GGT_quad_pen.reset_overlay()
                context.window.cursor_set('HAND')
            elif value == 'RELEASE':
                self._end_orbit(context)
                self._last_mouse = (event.mouse_x, event.mouse_y)
                self._update_cursor_target_xy(context, event.mouse_x, event.mouse_y)
            self._tag_redraw()
            return {'RUNNING_MODAL'}

        if etype == 'MOUSEMOVE':
            self._last_mouse = (event.mouse_x, event.mouse_y)
            self._nav_watch = False
            if self.is_orbiting:
                self.orbit_viewport(event)
            else:
                self._update_cursor_target_xy(context, event.mouse_x, event.mouse_y)
            self._tag_redraw()
            return {'RUNNING_MODAL'}

        if self.is_orbiting:
            if etype == 'LEFTMOUSE' and value == 'PRESS':
                self._end_orbit(context)
            else:
                return {'RUNNING_MODAL'}

        if etype in {'MIDDLEMOUSE', 'WHEELUPMOUSE', 'WHEELDOWNMOUSE'}:
            self._start_nav_watch()
            return {'PASS_THROUGH'}

        if etype == 'BACK_SPACE' and value == 'PRESS':
            if self._undo_one_step():
                self._commit_edit()
            self._update_cursor_target_xy(context, event.mouse_x, event.mouse_y)
            self._tag_redraw()
            return {'RUNNING_MODAL'}

        if etype == 'LEFTMOUSE' and value == 'PRESS':
            self._last_mouse = (event.mouse_x, event.mouse_y)
            self.add_point(context, event)
            self._tag_redraw()
            return {'RUNNING_MODAL'}

        return {'RUNNING_MODAL'}

    def _end_orbit(self, context):
        # Exit RMB orbit mode and restore the crosshair cursor.
        if not self.is_orbiting:
            return
        self.is_orbiting = False
        if context.window:
            context.window.cursor_set('CROSSHAIR')
        self._tag_redraw()

    def _start_nav_watch(self):
        # Poll perspective_matrix briefly so the overlay tracks MMB/wheel navigation.
        self._nav_watch = True
        self._nav_last_pm = None
        if not self._nav_timer_registered:
            self._nav_timer_registered = True
            bpy.app.timers.register(self._nav_watch_tick, first_interval=0.02)

    def _nav_watch_tick(self):
        # Refresh overlay coordinates whenever the view matrix changes after navigation.
        if not getattr(self, "_running", False) or not self._nav_watch:
            self._nav_timer_registered = False
            return None
        try:
            pm = _matrix_key(self.rv3d.perspective_matrix)
            if pm != self._nav_last_pm:
                self._nav_last_pm = pm
                self._update_cursor_target_xy(bpy.context, self._last_mouse[0], self._last_mouse[1])
                self._tag_redraw()
        except Exception:
            self._nav_timer_registered = False
            self._nav_watch = False
            return None
        return 0.05

    def add_point(self, context, event):
        # Place a vertex, optionally split an edge, connect chain edges, and close quads.
        self._update_cursor_target_xy(context, event.mouse_x, event.mouse_y)
        if self.mouse_pos_3d is None:
            return

        mat_world_inv = _safe_inverted(self.obj.matrix_world)
        if mat_world_inv is None:
            self.report({'WARNING'}, "The active object has a zero scale axis; cannot place points")
            return

        if any(not v.is_valid for v in self.current_chain):
            self.current_chain = []

        prev_chain_snapshot = list(self.current_chain)
        is_closing_loop = False
        quad_verts = None
        new_vert = new_edge = new_face = None
        was_edge_split = False

        # Snap near-endpoint edge hits directly to the vertex to prevent degenerate splits.
        snap_vert = self.snapped_vert
        snap_edge = None
        if snap_vert is None and self.snapped_edge is not None and self.snapped_edge.is_valid:
            snap_edge = self.snapped_edge
            fac = self.snapped_edge_factor
            if fac <= EDGE_END_SNAP_FACTOR:
                snap_vert, snap_edge = snap_edge.verts[0], None
            elif fac >= 1.0 - EDGE_END_SNAP_FACTOR:
                snap_vert, snap_edge = snap_edge.verts[1], None

        # Resolve target vertex: reuse existing, split edge, or create a new vertex.
        if snap_vert is not None:
            target_vert = snap_vert
            chain = self.current_chain
            if target_vert in chain:
                if len(chain) > 2 and target_vert == chain[0]:
                    is_closing_loop = True
                    if len(chain) == 4:
                        quad_verts = list(chain)
                else:
                    return
            elif len(chain) >= 2:
                existing_path = self.find_existing_path(chain[0], target_vert, set(chain[1:]), max_steps=3)
                if existing_path:
                    full_loop = chain + existing_path[:-1]
                    if len(full_loop) == 4:
                        is_closing_loop = True
                        quad_verts = full_loop
        elif snap_edge is not None:
            _, target_vert = bmesh.utils.edge_split(snap_edge, snap_edge.verts[0], self.snapped_edge_factor)
            target_vert.co = mat_world_inv @ self.mouse_pos_3d
            new_vert, was_edge_split = target_vert, True
        else:
            target_vert = self.bm.verts.new(mat_world_inv @ self.mouse_pos_3d)
            new_vert = target_vert

        # Connect previous chain vertex and build the quad face when a 4-vert loop closes.
        if self.current_chain:
            prev_vert = self.current_chain[-1]
            if prev_vert.is_valid and prev_vert != target_vert and self.bm.edges.get((prev_vert, target_vert)) is None:
                new_edge = self.bm.edges.new((prev_vert, target_vert))

        if quad_verts and len(quad_verts) == 4:
            try:
                new_face = self.bm.faces.new(quad_verts)
                self._align_new_face_normal(new_face, quad_verts)
            except ValueError:
                new_face = None

        self.current_chain = [] if is_closing_loop else self.current_chain + [target_vert]
        self.history.append({
            'created_vert': new_vert,
            'was_edge_split': was_edge_split,
            'created_edge': new_edge,
            'created_edge_verts': (new_edge.verts[0], new_edge.verts[1]) if new_edge is not None else None,
            'created_face': new_face,
            'prev_chain': prev_chain_snapshot,
        })
        self.depth_location = self.mouse_pos_3d.copy()
        self._commit_edit()

    def _commit_edit(self):
        # Push BMesh edits to Blender, rebuild caches, and redraw the viewport.
        bmesh.update_edit_mesh(self.obj.data)
        self.rebuild_active_mesh_cache()
        self.update_preview_chain_start()
        self._tag_redraw()

    def _align_new_face_normal(self, new_face, quad_verts):
        # Orient new_face using reference BVH normal, neighboring faces, or view direction.
        new_face.normal_update()
        mat_world = self.obj.matrix_world
        normal_mat = self._normal_matrix_from_world(mat_world)
        world_normal = (normal_mat @ new_face.normal).normalized()

        region, rv3d = self.win_region, self.rv3d
        center_world = mat_world @ (sum((v.co for v in quad_verts), Vector((0.0, 0.0, 0.0))) / len(quad_verts))

        # 1. Prefer the nearest reference surface normal within the quad's radius.
        if region and rv3d and self.bvh_targets:
            sc = view3d_utils.location_3d_to_region_2d(region, rv3d, center_world)
            if sc:
                ray_origin, view_vec = get_view_ray(region, rv3d, (sc.x, sc.y))
                quad_radius = max((mat_world @ v.co - center_world).length for v in quad_verts)
                max_dist = max(quad_radius * FACE_ALIGN_MAX_DIST_FACTOR, 1e-6)
                hit = raycast_bvh_targets(
                    self.bvh_targets, ray_origin, view_vec, max_dist=max_dist, dist_origin=center_world
                )
                if hit is not None and hit[1].length > 1e-6:
                    if world_normal.dot(hit[1]) < 0.0:
                        new_face.normal_flip()
                    return

        # 2. Fall back to majority orientation vote among connected faces.
        neighbor_faces = {f for v in quad_verts for f in v.link_faces if f != new_face and f.is_valid}
        if neighbor_faces:
            vote = sum(world_normal.dot((normal_mat @ nf.normal).normalized()) for nf in neighbor_faces)
            if vote < 0.0:
                new_face.normal_flip()
            return

        # 3. Otherwise face toward the camera.
        if region and rv3d and self.mouse_pos_2d:
            view_vec = view3d_utils.region_2d_to_vector_3d(region, rv3d, self.mouse_pos_2d).normalized()
            if world_normal.dot(view_vec) > 0.0:
                new_face.normal_flip()

    def cleanup(self, context):
        # Release caches, reset cursor/status bar, and restore hover preview mode.
        self._running = False
        self._nav_watch = False
        MCAQUADTOOLS_GGT_quad_pen.is_operator_running = False
        MCAQUADTOOLS_GGT_quad_pen.prev_vert_2d = None
        MCAQUADTOOLS_GGT_quad_pen.invalidate_active_hover_cache()
        try:
            context.workspace.status_text_set(None)
        except Exception:
            pass
        for name in ('bvh_targets', 'bg_bvh_targets', 'self_bvh_targets', 'bg_snap_caches'):
            lst = getattr(self, name, None)
            if lst is not None:
                lst.clear()
        self._self_bvh_targets = []
        self.active_snap_cache = None
        try:
            if context.window:
                context.window.cursor_set('DEFAULT')
        except Exception:
            pass
        self._tag_redraw()

    def orbit_viewport(self, event):
        # Apply smooth turntable rotation while RMB is held down.
        rv3d = self.rv3d
        if not rv3d:
            return
        dx = event.mouse_x - self.last_orbit_mouse[0]
        dy = event.mouse_y - self.last_orbit_mouse[1]
        self.last_orbit_mouse = (event.mouse_x, event.mouse_y)
        if dx == 0 and dy == 0:
            return
        yaw = Quaternion(Vector((0.0, 0.0, 1.0)), -dx * ORBIT_SPEED)
        right_axis = rv3d.view_rotation @ Vector((1.0, 0.0, 0.0))
        pitch = Quaternion(right_axis, dy * ORBIT_SPEED)
        rv3d.view_rotation = (yaw @ pitch @ rv3d.view_rotation).normalized()
        rv3d.update()

    def raycast_or_project(self, context, mouse_2d):
        # Raycast cached BVH targets or project onto the current depth plane.
        region, rv3d = self.win_region, self.rv3d
        ray_origin, view_vector = get_view_ray(region, rv3d, mouse_2d)
        hit = raycast_bvh_targets(self.bvh_targets, ray_origin, view_vector)
        if hit is not None:
            self.is_on_surface = True
            return hit[0] + hit[1] * _scene_prop(context, "mca_quad_surface_offset", DEFAULT_SURFACE_OFFSET)
        self.is_on_surface = False
        return view3d_utils.region_2d_to_location_3d(region, rv3d, mouse_2d, self.depth_location)

    def update_preview_chain_start(self):
        # Project the last active chain vertex for drawing the cyan preview edge.
        if self.current_chain and self.current_chain[-1].is_valid and self.win_region and self.rv3d:
            last_world = self.obj.matrix_world @ self.current_chain[-1].co
            screen_co = view3d_utils.location_3d_to_region_2d(self.win_region, self.rv3d, last_world)
            MCAQUADTOOLS_GGT_quad_pen.prev_vert_2d = (screen_co.x, screen_co.y) if screen_co else None
        else:
            MCAQUADTOOLS_GGT_quad_pen.prev_vert_2d = None

    def _update_cursor_target_xy(self, context, mouse_x, mouse_y):
        # Compute snapped vertex/edge or surface/depth target and sync overlay state.
        self.snapped_vert = None
        self.snapped_edge = None
        self.snapped_edge_factor = 0.5
        region, rv3d = self.win_region, self.rv3d
        if not region or not rv3d:
            return

        self.update_preview_chain_start()
        mouse_2d = (mouse_x - region.x, mouse_y - region.y)
        ignore_last = self.current_chain[-1] if self.current_chain and self.current_chain[-1].is_valid else None

        snap_type, vert, edge, factor, world_3d, screen_2d = _SnapResolver.resolve(
            context, self.active_snap_cache, self.bg_snap_caches,
            region, rv3d, mouse_2d, ignore_vert=ignore_last, bvh_targets=self.bvh_targets,
        )
        if snap_type is not None:
            self.snapped_vert = vert
            self.snapped_edge = edge
            self.snapped_edge_factor = factor
            self.is_on_surface = True
            self.mouse_pos_3d = world_3d
            self.mouse_pos_2d = screen_2d
            MCAQUADTOOLS_GGT_quad_pen.set_overlay_state(region, screen_2d, screen_2d, snap_type, True)
            return

        self.mouse_pos_3d = self.raycast_or_project(context, mouse_2d)
        self.mouse_pos_2d = mouse_2d
        MCAQUADTOOLS_GGT_quad_pen.set_overlay_state(region, mouse_2d, None, None, self.is_on_surface)

    def _undo_one_step(self):
        # Revert the most recent history entry without touching pre-existing geometry.
        if not self.history:
            return False

        last_action = self.history.pop()
        prev_chain = last_action['prev_chain']
        self.current_chain = list(prev_chain) if all(v.is_valid for v in prev_chain) else []

        # Delete created face first, then edge (preserving endpoint verts), then vertex.
        created_face = last_action['created_face']
        if created_face is not None and created_face.is_valid:
            bmesh.ops.delete(self.bm, geom=[created_face], context='FACES_ONLY')

        created_edge = last_action['created_edge']
        if created_edge is not None and not created_edge.is_valid:
            ev = last_action.get('created_edge_verts')
            if ev and all(v.is_valid for v in ev):
                created_edge = self.bm.edges.get(ev)
        if created_edge is not None and created_edge.is_valid:
            self.bm.edges.remove(created_edge)

        created_vert = last_action['created_vert']
        if created_vert is not None and created_vert.is_valid:
            if last_action.get('was_edge_split'):
                bmesh.utils.vert_dissolve(created_vert)
            else:
                self.bm.verts.remove(created_vert)

        if self.current_chain and self.current_chain[-1].is_valid:
            self.depth_location = self.obj.matrix_world @ self.current_chain[-1].co
        else:
            self.depth_location = self.initial_depth.copy()
        return True

    def _undo_all(self):
        # Revert every step recorded in this modal session with a single mesh update.
        changed = False
        while self.history:
            self._undo_one_step()
            changed = True
        if changed and self.bm.is_valid:
            bmesh.update_edit_mesh(self.obj.data)

    def find_existing_path(self, start_vert, end_vert, forbidden_verts, max_steps=3):
        # Breadth-first search for a short edge path between end_vert and start_vert.
        queue = deque([(end_vert, [end_vert])])
        visited = set(forbidden_verts) | {end_vert}
        while queue:
            curr, path = queue.popleft()
            if len(path) - 1 >= max_steps:
                continue
            for edge in curr.link_edges:
                other = edge.other_vert(curr)
                if other == start_vert:
                    return path + [start_vert]
                if other not in visited:
                    visited.add(other)
                    queue.append((other, path + [other]))
        return None


# =====================================================================
# 5. PRE-CLICK PREVIEW (GIZMO + UNIFIED 2D DRAW HANDLER)
# =====================================================================
class MCAQUADTOOLS_GT_quad_pen_preview(bpy.types.Gizmo):
    # Invisible gizmo whose test_select tracks the cursor prior to clicking.
    bl_idname = "MCAQUADTOOLS_GT_quad_pen_preview"

    def test_select(self, context, location):
        MCAQUADTOOLS_GGT_quad_pen.update_hover(context, location)
        return -1

    def draw(self, context):
        pass


class MCAQUADTOOLS_GGT_quad_pen(bpy.types.GizmoGroup):
    # Persistent gizmo group owning hover caches and shared 2D overlay state.
    bl_idname = "MCAQUADTOOLS_GGT_quad_pen"
    bl_label = "Quad Pen"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'WINDOW'
    bl_options = {'3D', 'PERSISTENT'}

    is_operator_running = False
    mouse_2d = None
    prev_vert_2d = None
    snapped_co_2d = None
    snap_type = None
    is_on_surface = False
    draw_region_ptr = None
    _last_hover_pos = None

    _bg_cache_signature = None
    _bg_cache_time = 0.0
    _cached_bg_snap_caches = []
    _cached_bg_bvh_targets = []
    _bg_obj_names = set()
    _bg_data_names = set()

    _hover_active_key = None
    _hover_active_cache = None
    _hover_self_bvh_target = []
    _hover_dirty = True

    @staticmethod
    def is_tool_active(context):
        # Return True when Quad Pen is the active Edit Mode 3D View tool.
        tool = context.workspace.tools.from_space_view3d_mode('EDIT_MESH', create=False)
        return tool is not None and tool.idname == TOOL_IDNAME

    @staticmethod
    def activate_tool_environment(context):
        # Restore saved X-Ray state and enable Edge/Face/Face Project snapping.
        if not context:
            return
        scene = getattr(context, "scene", None)
        apply_xray_state(context, _scene_prop(context, "mca_quad_xray", True))
        try:
            _apply_snap_settings(scene)
        except AttributeError:
            if not bpy.app.timers.is_registered(_deferred_snap_setup):
                bpy.app.timers.register(_deferred_snap_setup, first_interval=0.0)

    @classmethod
    def set_overlay_state(cls, region, mouse_2d, snapped_co_2d, snap_type, is_on_surface):
        # Update shared 2D overlay drawing state for the given window region.
        cls.draw_region_ptr = region.as_pointer()
        cls.mouse_2d = mouse_2d
        cls.snapped_co_2d = snapped_co_2d
        cls.snap_type = snap_type
        cls.is_on_surface = is_on_surface

    @classmethod
    def reset_overlay(cls, clear_region=False):
        # Clear overlay drawing fields; optionally drop the active region pointer.
        cls.mouse_2d = None
        cls.prev_vert_2d = None
        cls.snapped_co_2d = None
        cls.snap_type = None
        cls.is_on_surface = False
        cls._last_hover_pos = None
        if clear_region:
            cls.draw_region_ptr = None

    @classmethod
    def invalidate_active_hover_cache(cls):
        # Drop only the active edit-mesh hover cache while keeping background caches.
        cls._hover_active_key = None
        cls._hover_active_cache = None
        cls._hover_self_bvh_target = []
        cls._hover_dirty = True
        cls._last_hover_pos = None

    @classmethod
    def invalidate_hover_cache(cls):
        # Drop all cached BVH trees and NumPy geometry arrays.
        cls._bg_cache_signature = None
        cls._bg_cache_time = 0.0
        cls._cached_bg_snap_caches = []
        cls._cached_bg_bvh_targets = []
        cls._bg_obj_names = set()
        cls._bg_data_names = set()
        cls.invalidate_active_hover_cache()

    @classmethod
    def reset_all(cls):
        # Fully reset caches, overlay state, and running flag (unload/unregister).
        cls.invalidate_hover_cache()
        cls.reset_overlay(clear_region=True)
        cls.is_operator_running = False
        clear_ray_bounds()

    @classmethod
    def _hide_hover_visuals(cls, region):
        # Hide hover visuals and redraw once if anything was previously visible.
        had_visuals = cls.mouse_2d is not None or cls.snapped_co_2d is not None
        cls.reset_overlay()
        if had_visuals and region:
            try:
                region.tag_redraw()
            except Exception:
                pass

    @classmethod
    def _ensure_background_caches(cls, context, active_obj):
        # Rebuild cached background BVH and NumPy snap data when scene visibility changes.
        now = time.monotonic()
        bg_objs = [o for o in context.visible_objects if o != active_obj and o.type in BVH_ELIGIBLE_TYPES]
        vis_items = tuple((o.name, _matrix_key(o.matrix_world)) for o in bg_objs)
        sig = (active_obj.name, vis_items)
        if cls._bg_cache_signature == sig and (now - cls._bg_cache_time) < 5.0:
            return

        cls._cached_bg_bvh_targets, cls._cached_bg_snap_caches = build_scene_caches(context, active_obj)
        cls._bg_obj_names = {o.name for o in bg_objs}
        cls._bg_data_names = {o.data.name for o in bg_objs if getattr(o, "data", None) is not None}
        cls._bg_cache_signature = sig
        cls._bg_cache_time = now

    @classmethod
    def _ensure_active_hover_cache(cls, obj, bm):
        # Rebuild active edit-mesh hover cache when dirty or when geometry/transform changes.
        num_v = len(bm.verts)
        sample = ()
        if num_v > 0:
            bm.verts.ensure_lookup_table()
            sample = tuple(tuple(round(c, 6) for c in bm.verts[i].co) for i in (0, num_v // 2, num_v - 1))

        state_key = (obj.name, num_v, len(bm.edges), len(bm.faces), sample, _matrix_key(obj.matrix_world))
        if (
                not cls._hover_dirty
                and cls._hover_active_key == state_key
                and cls._hover_active_cache is not None
                and cls._hover_active_cache.is_bmesh_valid()
        ):
            return

        cls._hover_active_cache = SnapMeshCache.from_bmesh(obj, bm)
        cls._hover_self_bvh_target = build_self_bvh_target(obj, bm)
        cls._hover_active_key = state_key
        cls._hover_dirty = False

    @classmethod
    def poll(cls, context):
        return context.mode == 'EDIT_MESH' and not cls.is_operator_running and cls.is_tool_active(context)

    @classmethod
    def update_hover(cls, context, location):
        # Update pre-click snap/surface hover indicator for the given region pixel.
        region, rv3d = _resolve_view3d_region(context)
        obj = getattr(context, "edit_object", None)
        if not obj or obj.type != 'MESH' or not region or not rv3d or not location:
            cls._hide_hover_visuals(region)
            return

        mx, my = float(location[0]), float(location[1])
        if mx < 0.0 or mx > region.width or my < 0.0 or my > region.height:
            cls._hide_hover_visuals(region)
            return

        prev_visual = (cls.snapped_co_2d, cls.snap_type, cls.is_on_surface)
        cls.prev_vert_2d = None

        # Validate BMesh access and refresh background/active hover caches.
        try:
            bm = bmesh.from_edit_mesh(obj.data)
            cls._ensure_background_caches(context, obj)
            cls._ensure_active_hover_cache(obj, bm)
        except Exception:
            traceback.print_exc()
            cls.invalidate_hover_cache()
            return

        all_bvh_targets = cls._hover_self_bvh_target + cls._cached_bg_bvh_targets
        snap_type, _, _, _, _, screen_2d = _SnapResolver.resolve(
            context, cls._hover_active_cache, cls._cached_bg_snap_caches,
            region, rv3d, (mx, my), bvh_targets=all_bvh_targets,
        )

        if snap_type is not None:
            cls.set_overlay_state(region, (mx, my), screen_2d, snap_type, False)
        else:
            ray_orig, view_vec = get_view_ray(region, rv3d, (mx, my))
            hit_any = raycast_bvh_targets(all_bvh_targets, ray_orig, view_vec, stop_on_first=True) is not None
            cls.set_overlay_state(region, (mx, my), None, None, hit_any)

        new_visual = (cls.snapped_co_2d, cls.snap_type, cls.is_on_surface)
        if new_visual != prev_visual or cls._last_hover_pos != (mx, my):
            cls._last_hover_pos = (mx, my)
            region.tag_redraw()

    def setup(self, context):
        self.invalidate_hover_cache()
        self.activate_tool_environment(context)
        self.gizmos.new(MCAQUADTOOLS_GT_quad_pen_preview.bl_idname)


def draw_global_preview_2d():
    # Unified POST_PIXEL draw handler active both before clicking and during drawing.
    context = bpy.context
    cls = MCAQUADTOOLS_GGT_quad_pen
    region = context.region
    if (
        not cls.mouse_2d
        or context.mode != 'EDIT_MESH'
        or not context.area
        or context.area.type != 'VIEW_3D'
        or region is None
        or cls.draw_region_ptr is None
        or region.as_pointer() != cls.draw_region_ptr
        or not cls.is_tool_active(context)
    ):
        return

    # Render optional preview segment plus the active snap ring or cursor dot.
    gpu.state.blend_set('ALPHA')
    if cls.prev_vert_2d is not None:
        target_2d = cls.snapped_co_2d if cls.snapped_co_2d is not None else cls.mouse_2d
        _OverlayRenderer.draw_preview_line(cls.prev_vert_2d, target_2d, color=(0.0, 1.0, 1.0, 0.95), thickness=2.0)

    if cls.snapped_co_2d is not None:
        ring_color = (1.0, 0.2, 0.2, 1.0) if cls.snap_type == 'EDGE' else (1.0, 0.85, 0.0, 1.0)
        _OverlayRenderer.draw_snap_ring(cls.snapped_co_2d, color=ring_color)
    else:
        _OverlayRenderer.draw_cursor_dot(cls.mouse_2d, cls.is_on_surface)
    gpu.state.blend_set('NONE')


@persistent
def _on_depsgraph_update_post(scene, depsgraph=None):
    # Flag hover caches dirty whenever geometry or transforms update.
    cls = MCAQUADTOOLS_GGT_quad_pen
    try:
        if depsgraph is None:
            depsgraph = bpy.context.evaluated_depsgraph_get()
        for update in depsgraph.updates:
            if not (update.is_updated_geometry or update.is_updated_transform):
                continue
            cls._hover_dirty = True
            if cls._bg_obj_names or cls._bg_data_names:
                orig = getattr(update.id, "original", update.id)
                if isinstance(orig, bpy.types.Object):
                    if orig.name in cls._bg_obj_names:
                        cls._bg_cache_signature = None
                        break
                elif getattr(orig, "name", None) in cls._bg_data_names:
                    cls._bg_cache_signature = None
                    break
            else:
                break
    except Exception:
        cls._hover_dirty = True
        cls._bg_cache_signature = None


@persistent
def _on_load_pre(*_args):
    # Release all cached Object/BMesh references before loading another .blend file.
    MCAQUADTOOLS_GGT_quad_pen.reset_all()


# =====================================================================
# 6. LEFT TOOLBAR TOOL & REGISTRATION
# =====================================================================
class MCAQUADTOOLS_TL_quad_pen(bpy.types.WorkSpaceTool):
    # Edit Mode toolbar entry exposing snap radius, surface offset, and X-Ray settings.
    bl_space_type = 'VIEW_3D'
    bl_context_mode = 'EDIT_MESH'
    bl_idname = TOOL_IDNAME
    bl_label = "Quad Pen"
    bl_description = "A pen for drawing simple quad polygons"
    bl_widget = "MCAQUADTOOLS_GGT_quad_pen"
    bl_icon = "ops.curve.pen"
    bl_keymap = (
        ("mcaquadtools.quad_pen", {"type": 'LEFTMOUSE', "value": 'PRESS'}, None),
    )

    def draw_settings(context, layout, tool):
        layout.prop(context.scene, "mca_quad_snap_radius", text="Snap Radius")
        layout.prop(context.scene, "mca_quad_surface_offset", text="Surface Offset")
        layout.prop(context.scene, "mca_quad_xray", text="X_Ray")


def _get_classes():
    return (
        MCAQUADTOOLS_OT_quad_pen,
        MCAQUADTOOLS_GT_quad_pen_preview,
        MCAQUADTOOLS_GGT_quad_pen,
    )


def _get_tools():
    return (MCAQUADTOOLS_TL_quad_pen,)


def register():
    # Register Scene properties, classes, toolbar tool, draw handler, and app handlers.
    global _PREVIEW_HANDLE
    bpy.types.Scene.mca_quad_snap_radius = bpy.props.FloatProperty(
        name="Snap Radius",
        description="Vertex and edge snap radius in pixels",
        default=DEFAULT_SNAP_RADIUS,
        min=1.0,
        max=100.0,
        subtype='PIXEL',
    )
    bpy.types.Scene.mca_quad_surface_offset = bpy.props.FloatProperty(
        name="Surface Offset",
        description="Offset along surface normal for raycast points (world units)",
        default=DEFAULT_SURFACE_OFFSET,
        min=0.0,
        max=0.05,
        step=0.01,
        precision=5,
    )
    bpy.types.Scene.mca_quad_xray = bpy.props.BoolProperty(
        name="X_Ray",
        description="Enable X-Ray mode when using Quad Pen",
        default=True,
        update=on_xray_setting_update,
    )

    for c in _get_classes():
        bpy.utils.register_class(c)
    for idx, t in enumerate(_get_tools()):
        bpy.utils.register_tool(t, separator=(idx == 0), group=(idx == 0))
    if _PREVIEW_HANDLE is None:
        _PREVIEW_HANDLE = bpy.types.SpaceView3D.draw_handler_add(
            draw_global_preview_2d, (), 'WINDOW', 'POST_PIXEL'
        )
    for handler_list, func in (
        (bpy.app.handlers.load_pre, _on_load_pre),
        (bpy.app.handlers.depsgraph_update_post, _on_depsgraph_update_post),
    ):
        if func not in handler_list:
            handler_list.append(func)


def unregister():
    # Remove handlers, tool, classes, cached references, and Scene properties.
    global _PREVIEW_HANDLE
    for handler_list, func in (
        (bpy.app.handlers.depsgraph_update_post, _on_depsgraph_update_post),
        (bpy.app.handlers.load_pre, _on_load_pre),
    ):
        if func in handler_list:
            handler_list.remove(func)
    if _PREVIEW_HANDLE is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_PREVIEW_HANDLE, 'WINDOW')
        _PREVIEW_HANDLE = None
    for t in reversed(_get_tools()):
        bpy.utils.unregister_tool(t)
    for c in reversed(_get_classes()):
        bpy.utils.unregister_class(c)
    MCAQUADTOOLS_GGT_quad_pen.reset_all()
    for prop_name in SCENE_PROP_NAMES:
        if hasattr(bpy.types.Scene, prop_name):
            delattr(bpy.types.Scene, prop_name)

#if __name__ == "__main__":
#    register()
