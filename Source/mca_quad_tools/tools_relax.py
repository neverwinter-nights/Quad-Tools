from bisect import bisect_right
import math
import bmesh
import bpy
from bpy.props import EnumProperty, FloatProperty, IntProperty, PointerProperty
from bpy.types import Operator, PropertyGroup, WorkSpaceTool
from bpy_extras import view3d_utils
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from . import (
    tool_slide_relax
)

bl_info = {
    "name": "Tangential Relaxation & Projection-based Smoothing",
    "author": "McArcher",
    "version": (1, 0, 0),
    "blender": (5, 0, 0),
    "location": "View3D > Edit Mode > Toolbar (T-Panel) > Tangential Relaxation, Projection-based Smoothing",
    "description": (
        "Brushes for tangential relaxation and laplacian smoothing"
    ),
    "category": "Mesh",
}

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TOOL_RELAX_ID = "mcaquadtools.tangential_relax"
TOOL_SMOOTH_ID = "mcaquadtools.projection_smooth"

OP_RELAX_ID = "mcaquadtools.tangential_relax_stroke"
OP_SMOOTH_ID = "mcaquadtools.projection_smooth_stroke"

CIRCLE_SEGMENTS = 64
_CIRCLE_RING = tuple(
    (
        math.cos(2.0 * math.pi * i / CIRCLE_SEGMENTS),
        math.sin(2.0 * math.pi * i / CIRCLE_SEGMENTS),
    )
    for i in range(CIRCLE_SEGMENTS)
)
UNIT_CIRCLE = _CIRCLE_RING + (_CIRCLE_RING[0],)

RELAX_HOVER_COLOR = (0.75, 0.92, 1.0, 0.85)
RELAX_STROKE_COLOR = (0.25, 0.82, 1.0, 0.95)
SMOOTH_HOVER_COLOR = (0.78, 1.0, 0.82, 0.85)
SMOOTH_STROKE_COLOR = (0.30, 0.95, 0.55, 0.95)

EPS_SQ = 1e-12
MOD_EPS_SQ = 1e-14


# ---------------------------------------------------------------------------
# Shared Runtime State & GPU Overlay
# ---------------------------------------------------------------------------

class _BrushDrawState:
    # Tracks active modal stroke state for the 2D GPU brush cursor overlay.

    __slots__ = ("is_stroking", "tool_id", "mouse_region_xy", "active_region_ptr")

    def __init__(self):
        self.reset()

    def reset(self):
        self.is_stroking = False
        self.tool_id = None
        self.mouse_region_xy = None
        self.active_region_ptr = None


_draw_state = _BrushDrawState()
_draw_handler = None
_polyline_shader = None


def _get_polyline_shader():
    # Lazily create and cache the built-in POLYLINE_UNIFORM_COLOR shader.
    global _polyline_shader
    if _polyline_shader is None:
        _polyline_shader = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
    return _polyline_shader


def _tag_redraw_all_view3d(context):
    # Request a redraw for all 3D Viewport areas.
    wm = context.window_manager
    if wm is None:
        return
    for window in wm.windows:
        screen = window.screen
        if screen is None:
            continue
        for area in screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def _draw_circle_2d_gpu(center_xy, radius, color, line_width=1.5):
    # Draw a smooth anti-aliased 2D circle compatible with OpenGL, Metal, and Vulkan.
    if bpy.app.background or radius <= 0.0:
        return

    shader = _get_polyline_shader()
    if shader is None:
        return

    vp = gpu.state.viewport_get()
    if vp[2] <= 0 or vp[3] <= 0:
        return
    viewport_size = (float(vp[2]), float(vp[3]))

    cx = float(center_xy[0])
    cy = float(center_xy[1])
    r = float(radius)
    coords = [(cx + r * ux, cy + r * uy, 0.0) for ux, uy in UNIT_CIRCLE]
    batch = batch_for_shader(shader, 'LINE_STRIP', {"pos": coords})

    prev_blend = gpu.state.blend_get()
    prev_depth = gpu.state.depth_test_get()
    try:
        gpu.state.blend_set('ALPHA')
        gpu.state.depth_test_set('NONE')
        shader.bind()
        shader.uniform_float("viewportSize", viewport_size)

        # Subtle dark halo keeps the ring legible over light matcaps and bright themes.
        shader.uniform_float("lineWidth", float(line_width + 1.5))
        shader.uniform_float("color", (0.0, 0.0, 0.0, color[3] * 0.45))
        batch.draw(shader)

        shader.uniform_float("lineWidth", float(line_width))
        shader.uniform_float("color", color)
        batch.draw(shader)
    finally:
        gpu.state.depth_test_set(prev_depth)
        gpu.state.blend_set(prev_blend)


def _draw_brush_overlay():
    # SpaceView3D POST_PIXEL draw handler rendered while a modal stroke is active.
    if bpy.app.background or not _draw_state.is_stroking:
        return

    context = bpy.context
    if context.mode != 'EDIT_MESH':
        return

    region = context.region
    if region is None or region.as_pointer() != _draw_state.active_region_ptr:
        return

    xy = _draw_state.mouse_region_xy
    if xy is None:
        return

    props = getattr(context.scene, "mcaquadtools_smooth_settings", None)
    if props is None:
        return

    color = (
        RELAX_STROKE_COLOR
        if _draw_state.tool_id == TOOL_RELAX_ID
        else SMOOTH_STROKE_COLOR
    )
    _draw_circle_2d_gpu(xy, props.brush_diameter * 0.5, color, line_width=2.0)


def _draw_tool_cursor(context, xy, color):
    # WorkSpaceTool cursor callback rendered while hovering in the viewport.
    if bpy.app.background or _draw_state.is_stroking:
        return
    if context.mode != 'EDIT_MESH':
        return

    props = getattr(context.scene, "mcaquadtools_smooth_settings", None)
    if props is None:
        return

    _draw_circle_2d_gpu(xy, props.brush_diameter * 0.5, color, line_width=1.5)


def _on_brush_diameter_update(_self, context):
    # Refresh 3D viewports immediately when the diameter slider changes.
    if context is not None:
        _tag_redraw_all_view3d(context)


# ---------------------------------------------------------------------------
# Properties
# ---------------------------------------------------------------------------

class MCAQUADTOOLS_PG_settings(PropertyGroup):
    # Persistent scene settings shared across the two interactive mesh brushes.

    # Tangential Relaxation parameters
    relax_factor: FloatProperty(
        name="Factor (λ)",
        description="Linear interpolation factor toward the tangential relaxation target",
        default=0.5,
        min=0.0,
        max=1.0,
        subtype='FACTOR',
        options=set(),
    )
    relax_iterations: IntProperty(
        name="Iterations",
        description="Number of tangential relaxation passes per stroke update step",
        default=2,
        min=1,
        max=10,
        step=1,
        options=set(),
    )

    # Projection-based Smoothing parameters
    smooth_factor: FloatProperty(
        name="Factor",
        description="Strength of the preliminary Laplacian smoothing step",
        default=0.5,
        min=0.0,
        max=1.0,
        subtype='FACTOR',
        options=set(),
    )
    smooth_influence: FloatProperty(
        name="Influence",
        description=(
            "Blend factor between the smoothed vertex position (0.0) and its "
            "projection onto the original cached surface (1.0)"
        ),
        default=1.0,
        min=0.0,
        max=1.0,
        subtype='FACTOR',
        options=set(),
    )

    # Shared parameters
    brush_diameter: IntProperty(
        name="Brush Diameter",
        description="Diameter of the circular brush in screen pixels",
        default=100,
        min=4,
        max=1000,
        soft_min=10,
        soft_max=400,
        step=1,
        subtype='PIXEL',
        update=_on_brush_diameter_update,
        options=set(),
    )
    boundary_mode: EnumProperty(
        name="Boundary Mode",
        description=(
            "How vertices belonging to Sharp (not edge.smooth) or Seam "
            "(edge.seam) edges are handled"
        ),
        items=(
            (
                'PIN',
                "Pinning",
                "Freeze every vertex incident to at least one Sharp or Seam edge",
            ),
            (
                'SLIDE',
                "Edge Slide (1D)",
                (
                    "Relax/smooth vertices with exactly 2 Sharp/Seam edges strictly "
                    "along those edges; automatically pin endpoints (1) and corners "
                    "or junctions (3+)"
                ),
            ),
        ),
        default='PIN',
        options=set(),
    )


# ---------------------------------------------------------------------------
# Geometry, Boundary Chain & BVH Helpers
# ---------------------------------------------------------------------------

def _is_boundary_edge(edge):
    # Return True if an edge is marked Sharp (not smooth) or UV Seam.
    return (not edge.smooth) or edge.seam


class _BoundaryChain:
    # Immutable original polyline of Sharp/Seam edges cached for a brush stroke.

    __slots__ = ("points", "cum_len", "total_len", "closed")

    def __init__(self, points, closed):
        self.points = tuple(p.copy() for p in points)
        self.closed = closed

        cum = [0.0]
        total = 0.0
        n = len(self.points)
        seg_count = n if closed else n - 1
        for i in range(seg_count):
            p0 = self.points[i]
            p1 = self.points[(i + 1) % n] if closed else self.points[i + 1]
            total += (p1 - p0).length
            cum.append(total)

        self.cum_len = tuple(cum)
        self.total_len = total

    def eval_at(self, s):
        # Evaluate exact 3D position at arc-length distance s along the polyline.
        if self.total_len <= 1e-12:
            return self.points[0].copy()

        if self.closed:
            s = s % self.total_len
        else:
            if s <= 0.0:
                return self.points[0].copy()
            if s >= self.total_len:
                return self.points[-1].copy()

        num_segs = len(self.cum_len) - 1
        seg_idx = bisect_right(self.cum_len, s) - 1
        if seg_idx < 0:
            seg_idx = 0
        elif seg_idx >= num_segs:
            seg_idx = num_segs - 1

        s0 = self.cum_len[seg_idx]
        s1 = self.cum_len[seg_idx + 1]
        seg_len = s1 - s0

        p0 = self.points[seg_idx]
        p1 = (
            self.points[(seg_idx + 1) % len(self.points)]
            if self.closed
            else self.points[seg_idx + 1]
        )
        if seg_len <= 1e-12:
            return p0.copy()
        return p0.lerp(p1, (s - s0) / seg_len)


def _build_boundary_chains(bm):
    # Extract maximal connected Sharp/Seam polylines for exact 1D edge sliding.
    #
    # Returns:
    #    vert_info: dict mapping vert.index ->
    #        (chain, prev_idx_or_none, next_idx_or_none, fixed_prev_s, fixed_next_s)
    #    cur_s: dict mapping vert.index -> current arc-length parameter on its chain
    adj = {}
    for edge in bm.edges:
        if not _is_boundary_edge(edge):
            continue
        v0, v1 = edge.verts
        adj.setdefault(v0, []).append((edge, v1))
        adj.setdefault(v1, []).append((edge, v0))

    if not adj:
        return {}, {}

    visited_edges = set()
    vert_info = {}
    cur_s = {}

    def _register_open_chain(verts):
        if len(verts) < 3:
            return
        chain = _BoundaryChain([v.co for v in verts], closed=False)
        if chain.total_len <= 1e-12:
            return
        last_i = len(verts) - 1
        for i in range(1, last_i):
            v_idx = verts[i].index
            cur_s[v_idx] = chain.cum_len[i]
            prev_idx = None if i == 1 else verts[i - 1].index
            next_idx = None if i == last_i - 1 else verts[i + 1].index
            fixed_prev_s = 0.0
            fixed_next_s = chain.total_len if next_idx is None else 0.0
            vert_info[v_idx] = (chain, prev_idx, next_idx, fixed_prev_s, fixed_next_s)

    def _register_closed_chain(verts):
        m = len(verts)
        if m < 3:
            return
        chain = _BoundaryChain([v.co for v in verts], closed=True)
        if chain.total_len <= 1e-12:
            return
        for i, vert in enumerate(verts):
            v_idx = vert.index
            cur_s[v_idx] = chain.cum_len[i]
            prev_idx = verts[(i - 1) % m].index
            next_idx = verts[(i + 1) % m].index
            vert_info[v_idx] = (chain, prev_idx, next_idx, 0.0, 0.0)

    # Phase 1: open chains (including self-loops) anchored at deg == 1 or deg >= 3.
    for start_vert, inc in adj.items():
        if len(inc) == 2:
            continue
        for edge, nxt in inc:
            if edge in visited_edges:
                continue
            visited_edges.add(edge)
            verts = [start_vert, nxt]
            curr = nxt
            while len(adj[curr]) == 2:
                found_next = False
                for next_edge, other in adj[curr]:
                    if next_edge in visited_edges:
                        continue
                    visited_edges.add(next_edge)
                    verts.append(other)
                    curr = other
                    found_next = True
                    break
                if not found_next:
                    break
            _register_open_chain(verts)

    # Phase 2: closed loops consisting solely of degree-2 boundary vertices.
    for start_vert, inc in adj.items():
        if len(inc) != 2:
            continue
        for edge, nxt in inc:
            if edge in visited_edges:
                continue
            visited_edges.add(edge)
            verts = [start_vert]
            curr = nxt
            while curr != start_vert and len(adj[curr]) == 2:
                verts.append(curr)
                found_next = False
                for next_edge, other in adj[curr]:
                    if next_edge in visited_edges:
                        continue
                    visited_edges.add(next_edge)
                    curr = other
                    found_next = True
                    break
                if not found_next:
                    break
            if curr == start_vert:
                _register_closed_chain(verts)

    return vert_info, cur_s


def _compute_max_inv_scale(mw, mw_inv):
    # Compute a conservative upper bound mapping world radius to object-local space.
    m3 = mw.to_3x3()
    c0 = m3.col[0]
    c1 = m3.col[1]
    c2 = m3.col[2]
    l0 = c0.length
    l1 = c1.length
    l2 = c2.length

    min_len = min(l0, l1, l2)
    if min_len < 1e-9:
        return 1.0

    # Fast exact bound when axes are orthogonal (no shear).
    d01 = abs(c0.dot(c1)) / (l0 * l1)
    d02 = abs(c0.dot(c2)) / (l0 * l2)
    d12 = abs(c1.dot(c2)) / (l1 * l2)
    if d01 < 1e-4 and d02 < 1e-4 and d12 < 1e-4:
        return 1.0 / min_len

    # General fallback using Frobenius norm for sheared transforms.
    inv3 = mw_inv.to_3x3()
    frob_sq = (
        inv3.row[0].length_squared
        + inv3.row[1].length_squared
        + inv3.row[2].length_squared
    )
    return math.sqrt(frob_sq)


def _raycast_surface(bvh, bm, mw, mw_inv, region, rv3d, mouse_xy, max_hidden_skips=32):
    # Raycast from screen coordinates into object-local BVHTree, skipping hidden faces.
    origin_w = view3d_utils.region_2d_to_origin_3d(region, rv3d, mouse_xy)
    dir_w = view3d_utils.region_2d_to_vector_3d(region, rv3d, mouse_xy)
    if dir_w.length_squared < EPS_SQ:
        return None, None
    dir_w.normalize()

    origin_l = mw_inv @ origin_w
    dir_l = mw_inv.to_3x3() @ dir_w
    if dir_l.length_squared < EPS_SQ:
        return None, None
    dir_l.normalize()

    face_count = len(bm.faces)
    for _ in range(max_hidden_skips + 1):
        hit_loc_l, _hit_norm_l, hit_idx, hit_dist_l = bvh.ray_cast(origin_l, dir_l)
        if hit_idx is None:
            return None, None

        if 0 <= hit_idx < face_count and bm.faces[hit_idx].hide:
            # Advance slightly past the hidden face and continue tracing.
            step = max(1e-5, hit_dist_l * 1e-5)
            origin_l = hit_loc_l + dir_l * step
            continue

        hit_loc_w = mw @ hit_loc_l
        return hit_loc_l, hit_loc_w

    return None, None


def _compute_world_radius(region, rv3d, mouse_xy, hit_loc_w, brush_diameter):
    # Convert screen-space brush diameter in pixels to world radius at hit depth.
    screen_radius = brush_diameter * 0.5
    mx, my = mouse_xy

    p_center = view3d_utils.region_2d_to_location_3d(region, rv3d, (mx, my), hit_loc_w)
    p_right = view3d_utils.region_2d_to_location_3d(
        region, rv3d, (mx + screen_radius, my), hit_loc_w
    )
    p_up = view3d_utils.region_2d_to_location_3d(
        region, rv3d, (mx, my + screen_radius), hit_loc_w
    )
    return 0.5 * ((p_right - p_center).length + (p_up - p_center).length)


def _collect_brush_entries(
    bvh, bm, mw, mw_inv, hit_loc_l, hit_loc_w, radius_w, boundary_mode
):
    # Gather affected vertices inside the brush sphere with falloff and boundary info.
    #
    # Returns a list of tuples:
    #    (vert, falloff_weight, is_1d_slide, neighbor_verts)
    if radius_w <= 1e-9:
        return []

    query_radius_l = radius_w * _compute_max_inv_scale(mw, mw_inv)
    nearby = bvh.find_nearest_range(hit_loc_l, query_radius_l)
    if not nearby:
        return []

    faces = bm.faces
    face_count = len(faces)
    candidates = set()

    for _loc, _norm, face_idx, _dist in nearby:
        if face_idx is None or face_idx < 0 or face_idx >= face_count:
            continue
        face = faces[face_idx]
        if face.hide:
            continue
        for vert in face.verts:
            if not vert.hide:
                candidates.add(vert)

    if not candidates:
        return []

    entries = []
    inv_radius = 1.0 / radius_w
    pin_mode = (boundary_mode == 'PIN')

    for vert in candidates:
        dist_w = (mw @ vert.co - hit_loc_w).length
        if dist_w >= radius_w:
            continue

        # Smoothstep falloff: 1.0 at center, 0.0 at brush boundary.
        t = 1.0 - min(max(dist_w * inv_radius, 0.0), 1.0)
        falloff = t * t * (3.0 - 2.0 * t)
        if falloff <= 0.0:
            continue

        all_neighbors = []
        boundary_neighbors = []
        for edge in vert.link_edges:
            other = edge.other_vert(vert)
            all_neighbors.append(other)
            if _is_boundary_edge(edge):
                boundary_neighbors.append(other)

        num_boundary = len(boundary_neighbors)

        if pin_mode:
            if num_boundary > 0:
                continue
            if all_neighbors:
                entries.append((vert, falloff, False, all_neighbors))
        else:
            if num_boundary == 0:
                if all_neighbors:
                    entries.append((vert, falloff, False, all_neighbors))
            elif num_boundary == 2:
                entries.append((vert, falloff, True, boundary_neighbors))
            # num_boundary == 1 (open seam/sharp end) or >= 3 (corner/T-junction):
            # automatically pinned to preserve topology endpoints and corners.

    return entries


def _update_local_normals(verts):
    # Recompute face and vertex normals only for the affected local patch.
    incident_faces = set()
    for vert in verts:
        for face in vert.link_faces:
            incident_faces.add(face)

    for face in incident_faces:
        face.normal_update()
    for vert in verts:
        vert.normal_update()


# ---------------------------------------------------------------------------
# Base Modal Brush Operator
# ---------------------------------------------------------------------------

class _MCAQUADTOOLS_OT_base_stroke(Operator):
    # Shared modal stroke lifecycle for both Edit Mesh brush operators.

    bl_options = {'REGISTER'}
    _tool_id = None

    @classmethod
    def poll(cls, context):
        return (
            context.area is not None
            and context.area.type == 'VIEW_3D'
            and context.mode == 'EDIT_MESH'
            and context.edit_object is not None
            and context.edit_object.type == 'MESH'
        )

    def _init_stroke_data(self, bm):
        # Build stroke caches (override in subclasses if needed).
        self._bvh = BVHTree.FromBMesh(bm)
        return self._bvh is not None

    def _apply_deform(self, bm, entries, props):
        # Apply tool-specific vertex deformation. Return True if any vertex moved.
        raise NotImplementedError

    def _record_orig_coord(self, vert):
        # Snapshot a vertex's pre-stroke position once for ESC/RMB cancellation.
        idx = vert.index
        if idx >= 0 and idx not in self._orig_coords:
            self._orig_coords[idx] = vert.co.copy()

    def _apply_brush_at_mouse(self, context, region, rv3d, mouse_xy):
        # Raycast under the cursor and update vertices within the local brush radius.
        obj = self._obj
        if obj is None or obj.mode != 'EDIT' or self._bvh is None:
            return

        bm = bmesh.from_edit_mesh(obj.data)
        if len(bm.faces) == 0 or len(bm.faces) != self._face_count:
            return
        bm.faces.ensure_lookup_table()

        mw = obj.matrix_world
        try:
            mw_inv = mw.inverted()
        except ValueError:
            return

        hit_loc_l, hit_loc_w = _raycast_surface(
            self._bvh, bm, mw, mw_inv, region, rv3d, mouse_xy
        )
        if hit_loc_l is None:
            return

        props = context.scene.mcaquadtools_smooth_settings
        radius_w = _compute_world_radius(
            region, rv3d, mouse_xy, hit_loc_w, props.brush_diameter
        )
        entries = _collect_brush_entries(
            self._bvh,
            bm,
            mw,
            mw_inv,
            hit_loc_l,
            hit_loc_w,
            radius_w,
            props.boundary_mode,
        )
        if not entries:
            return

        if self._apply_deform(bm, entries, props):
            self._did_modify = True
            bmesh.update_edit_mesh(obj.data, loop_triangles=True, destructive=False)

    def _restore_orig_coords(self):
        # Revert all vertices touched during the current stroke.
        if not self._orig_coords or self._obj is None or self._obj.mode != 'EDIT':
            return
        bm = bmesh.from_edit_mesh(self._obj.data)
        bm.verts.ensure_lookup_table()
        vert_count = len(bm.verts)
        for idx, orig_co in self._orig_coords.items():
            if 0 <= idx < vert_count:
                bm.verts[idx].co = orig_co
        local_verts = [
            bm.verts[idx] for idx in self._orig_coords if 0 <= idx < vert_count
        ]
        if local_verts:
            _update_local_normals(local_verts)
        bmesh.update_edit_mesh(self._obj.data, loop_triangles=True, destructive=False)

    def _cleanup(self, context):
        # Clear cached BVH data and reset brush overlay state.
        self._obj = None
        self._bvh = None
        self._orig_coords = {}
        self._face_count = 0
        self._did_modify = False
        _draw_state.reset()
        _tag_redraw_all_view3d(context)

    def invoke(self, context, event):
        region = context.region
        rv3d = context.region_data
        obj = context.edit_object
        if (
            region is None
            or region.type != 'WINDOW'
            or rv3d is None
            or obj is None
            or obj.type != 'MESH'
            or obj.mode != 'EDIT'
        ):
            return {'CANCELLED'}

        bm = bmesh.from_edit_mesh(obj.data)
        if len(bm.faces) == 0:
            return {'CANCELLED'}

        bm.verts.ensure_lookup_table()
        bm.verts.index_update()
        bm.faces.ensure_lookup_table()

        self._obj = obj
        self._bvh = None
        self._orig_coords = {}
        self._face_count = len(bm.faces)
        self._did_modify = False

        if not self._init_stroke_data(bm):
            self._cleanup(context)
            return {'CANCELLED'}

        mouse_xy = (float(event.mouse_region_x), float(event.mouse_region_y))
        _draw_state.is_stroking = True
        _draw_state.tool_id = self._tool_id
        _draw_state.mouse_region_xy = mouse_xy
        _draw_state.active_region_ptr = region.as_pointer()

        # Apply an immediate dab on click.
        self._apply_brush_at_mouse(context, region, rv3d, mouse_xy)
        context.area.tag_redraw()

        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if (
            self._obj is None
            or context.edit_object != self._obj
            or self._obj.mode != 'EDIT'
        ):
            self._cleanup(context)
            return {'CANCELLED'}

        if event.type == 'MOUSEMOVE':
            region = context.region
            rv3d = context.region_data
            if region is not None and rv3d is not None:
                mouse_xy = (float(event.mouse_region_x), float(event.mouse_region_y))
                _draw_state.mouse_region_xy = mouse_xy
                self._apply_brush_at_mouse(context, region, rv3d, mouse_xy)
                if context.area is not None:
                    context.area.tag_redraw()
            return {'RUNNING_MODAL'}

        if event.type == 'LEFTMOUSE' and event.value == 'RELEASE':
            did_modify = self._did_modify
            label = self.bl_label
            self._cleanup(context)
            # Push a single undo step for the entire stroke on mouse release.
            if did_modify:
                bpy.ops.ed.undo_push(message=label)
            return {'FINISHED'}

        if event.type in {'RIGHTMOUSE', 'ESC'} and event.value == 'PRESS':
            self._restore_orig_coords()
            self._cleanup(context)
            return {'CANCELLED'}

        return {'RUNNING_MODAL'}


# ---------------------------------------------------------------------------
# Tool 1 Operator: Tangential Relaxation
# ---------------------------------------------------------------------------

class MCAQUADTOOLS_OT_tangential_relax(_MCAQUADTOOLS_OT_base_stroke):
    # Smooth vertex spacing along the surface tangent plane to preserve volume

    bl_idname = OP_RELAX_ID
    bl_label = "Tangential Relaxation"
    _tool_id = TOOL_RELAX_ID

    def _apply_deform(self, _bm, entries, props):
        factor = props.relax_factor
        if factor <= 0.0:
            return False

        iterations = props.relax_iterations
        active_verts = [entry[0] for entry in entries]
        modified = False

        for _ in range(iterations):
            _update_local_normals(active_verts)
            new_positions = []

            for vert, falloff, is_1d_slide, neighbors in entries:
                weight = factor * falloff
                if weight <= 0.0:
                    continue

                if is_1d_slide:
                    v0, v1 = neighbors
                    line_vec = v1.co - v0.co
                    line_len_sq = line_vec.length_squared
                    if line_len_sq < EPS_SQ:
                        continue
                    line_dir = line_vec / math.sqrt(line_len_sq)
                    avg_co = (v0.co + v1.co) * 0.5
                    disp = avg_co - vert.co
                    disp_1d = line_dir * disp.dot(line_dir)
                    target_co = vert.co + disp_1d
                else:
                    avg_co = Vector((0.0, 0.0, 0.0))
                    for nbr in neighbors:
                        avg_co += nbr.co
                    avg_co /= len(neighbors)

                    disp = avg_co - vert.co
                    normal = vert.normal
                    if normal.length_squared > EPS_SQ:
                        n_unit = normal.normalized()
                        disp_tan = disp - n_unit * disp.dot(n_unit)
                    else:
                        disp_tan = disp
                    target_co = vert.co + disp_tan

                new_co = vert.co.lerp(target_co, weight)
                if (new_co - vert.co).length_squared > MOD_EPS_SQ:
                    new_positions.append((vert, new_co))

            if not new_positions:
                break

            # Jacobi synchronous update avoids vertex-order bias.
            for vert, new_co in new_positions:
                self._record_orig_coord(vert)
                vert.co = new_co
            modified = True

        if modified:
            _update_local_normals(active_verts)

        return modified


# ---------------------------------------------------------------------------
# Tool 2 Operator: Projection-based Smoothing
# ---------------------------------------------------------------------------

class MCAQUADTOOLS_OT_projection_smooth(_MCAQUADTOOLS_OT_base_stroke):
    # Apply Laplacian smoothing and re-project vertices onto the original surface

    bl_idname = OP_SMOOTH_ID
    bl_label = "Projection-based Smoothing"
    _tool_id = TOOL_SMOOTH_ID

    def _init_stroke_data(self, bm):
        # Cache both the original surface BVHTree and the original Sharp/Seam
        # boundary polylines once on LEFTMOUSE PRESS so every stroke update
        # projects interior vertices onto the original surface and slides
        # degree-2 boundary vertices strictly along their original edges.
        self._bvh = BVHTree.FromBMesh(bm)
        if self._bvh is None:
            return False
        self._boundary_vert_info, self._boundary_cur_s = _build_boundary_chains(bm)
        return True

    def _cleanup(self, context):
        self._boundary_vert_info = {}
        self._boundary_cur_s = {}
        super()._cleanup(context)

    def _apply_deform(self, _bm, entries, props):
        factor = props.smooth_factor
        if factor <= 0.0:
            return False

        influence = props.smooth_influence
        orig_bvh = self._bvh
        boundary_info = self._boundary_vert_info
        boundary_cur_s = self._boundary_cur_s

        new_positions = []
        new_chain_s = []

        for vert, falloff, is_1d_slide, neighbors in entries:
            weight = factor * falloff
            if weight <= 0.0:
                continue

            if is_1d_slide:
                # 1D arc-length relaxation strictly along the cached original
                # Sharp/Seam polyline prevents edges from drifting or shrinking.
                info = boundary_info.get(vert.index)
                if info is None:
                    continue
                chain, prev_idx, next_idx, fixed_prev_s, fixed_next_s = info
                s_curr = boundary_cur_s[vert.index]
                s_prev = fixed_prev_s if prev_idx is None else boundary_cur_s[prev_idx]
                s_next = fixed_next_s if next_idx is None else boundary_cur_s[next_idx]

                if chain.closed:
                    total_len = chain.total_len
                    d_prev = (s_curr - s_prev) % total_len
                    d_next = (s_next - s_curr) % total_len
                    delta_s = 0.5 * (d_next - d_prev) * weight
                    new_s = (s_curr + delta_s) % total_len
                    if new_s >= total_len:
                        new_s = 0.0
                else:
                    target_s = 0.5 * (s_prev + s_next)
                    delta_s = (target_s - s_curr) * weight
                    new_s = s_curr + delta_s

                final_co = chain.eval_at(new_s)
                if (
                    abs(delta_s) > 1e-9
                    or (final_co - vert.co).length_squared > MOD_EPS_SQ
                ):
                    new_positions.append((vert, final_co))
                    new_chain_s.append((vert.index, new_s))
                continue

            # Interior vertex:
            # Step 1: Classic Laplacian smoothing.
            avg_co = Vector((0.0, 0.0, 0.0))
            for nbr in neighbors:
                avg_co += nbr.co
            avg_co /= len(neighbors)
            smoothed_co = vert.co.lerp(avg_co, weight)

            # Step 2: Project back onto the original cached BVHTree surface.
            if influence > 0.0:
                proj_loc, _proj_norm, _proj_idx, _proj_dist = orig_bvh.find_nearest(
                    smoothed_co
                )
                if proj_loc is not None:
                    final_co = smoothed_co.lerp(proj_loc, influence)
                else:
                    final_co = smoothed_co
            else:
                final_co = smoothed_co

            if (final_co - vert.co).length_squared > MOD_EPS_SQ:
                new_positions.append((vert, final_co))

        if not new_positions:
            return False

        # Jacobi synchronous update for both coordinates and arc-length parameters.
        for vert, final_co in new_positions:
            self._record_orig_coord(vert)
            vert.co = final_co
        for v_idx, new_s in new_chain_s:
            boundary_cur_s[v_idx] = new_s

        _update_local_normals([vert for vert, _co in new_positions])
        return True


# ---------------------------------------------------------------------------
# WorkSpaceTools (T-Panel)
# ---------------------------------------------------------------------------

def _draw_common_settings(layout, props, is_header):
    # Draw parameters shared by both brush tools.
    if is_header:
        layout.prop(props, "brush_diameter", text="Diameter")
        layout.prop(props, "boundary_mode", text="Boundary")
    else:
        layout.separator()
        layout.prop(props, "brush_diameter", text="Brush Diameter")
        layout.prop(props, "boundary_mode", text="Boundary Mode")


class MCAQUADTOOLS_WT_tangential_relax(WorkSpaceTool):
    bl_space_type = 'VIEW_3D'
    bl_context_mode = 'EDIT_MESH'
    bl_idname = TOOL_RELAX_ID
    bl_label = "Tangential Relaxation"
    bl_description = (
        "Relax vertices strictly within the surface tangent plane "
        "to preserve volume and silhouette"
    )
    bl_icon = "brush.uv_sculpt.relax"
    bl_cursor = 'DOT'
    bl_widget = None
    bl_keymap = (
        (
            OP_RELAX_ID,
            {"type": 'LEFTMOUSE', "value": 'PRESS'},
            None,
        ),
    )

    def draw_settings(context, layout, _tool):
        props = getattr(context.scene, "mcaquadtools_smooth_settings", None)
        if props is None:
            return

        is_header = context.region is not None and context.region.type == 'TOOL_HEADER'
        if is_header:
            layout.prop(props, "relax_factor", text="Factor")
            layout.prop(props, "relax_iterations", text="Iterations")
            _draw_common_settings(layout, props, True)
        else:
            layout.use_property_split = True
            layout.use_property_decorate = False
            col = layout.column(align=False)
            col.prop(props, "relax_factor")
            col.prop(props, "relax_iterations")
            _draw_common_settings(col, props, False)

    def draw_cursor(context, _tool, xy):
        _draw_tool_cursor(context, xy, RELAX_HOVER_COLOR)


class MCAQUADTOOLS_WT_projection_smooth(WorkSpaceTool):
    bl_space_type = 'VIEW_3D'
    bl_context_mode = 'EDIT_MESH'
    bl_idname = TOOL_SMOOTH_ID
    bl_label = "Projection-based Smoothing"
    bl_description = (
        "Apply Laplacian smoothing and project vertices back onto "
        "the original cached surface"
    )
    bl_icon = "brush.uv_sculpt.relax"
    bl_cursor = 'DOT'
    bl_widget = None
    bl_keymap = (
        (
            OP_SMOOTH_ID,
            {"type": 'LEFTMOUSE', "value": 'PRESS'},
            None,
        ),
    )

    def draw_settings(context, layout, _tool):
        props = getattr(context.scene, "mcaquadtools_smooth_settings", None)
        if props is None:
            return

        is_header = context.region is not None and context.region.type == 'TOOL_HEADER'
        if is_header:
            layout.prop(props, "smooth_factor", text="Factor")
            layout.prop(props, "smooth_influence", text="Influence")
            _draw_common_settings(layout, props, True)
        else:
            layout.use_property_split = True
            layout.use_property_decorate = False
            col = layout.column(align=False)
            col.prop(props, "smooth_factor")
            col.prop(props, "smooth_influence")
            _draw_common_settings(col, props, False)

    def draw_cursor(context, _tool, xy):
        _draw_tool_cursor(context, xy, SMOOTH_HOVER_COLOR)


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

CLASSES = (
    MCAQUADTOOLS_PG_settings,
    MCAQUADTOOLS_OT_tangential_relax,
    MCAQUADTOOLS_OT_projection_smooth,
)


def register():
    global _draw_handler

    for cls in CLASSES:
        bpy.utils.register_class(cls)

    bpy.types.Scene.mcaquadtools_smooth_settings = PointerProperty(type=MCAQUADTOOLS_PG_settings)

    bpy.utils.register_tool(
        MCAQUADTOOLS_WT_tangential_relax,
        after=tool_slide_relax.TOOL_IDNAME,
        separator=False,
        group=False,
    )
    bpy.utils.register_tool(
        MCAQUADTOOLS_WT_projection_smooth,
        after=TOOL_RELAX_ID,
        separator=False,
        group=False,
    )

    if _draw_handler is None and not bpy.app.background:
        _draw_handler = bpy.types.SpaceView3D.draw_handler_add(
            _draw_brush_overlay, (), 'WINDOW', 'POST_PIXEL'
        )


def unregister():
    global _draw_handler, _polyline_shader

    if _draw_handler is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_draw_handler, 'WINDOW')
        _draw_handler = None

    _draw_state.reset()
    _polyline_shader = None

    for tool_cls in (MCAQUADTOOLS_WT_projection_smooth, MCAQUADTOOLS_WT_tangential_relax):
        try:
            bpy.utils.unregister_tool(tool_cls)
        except Exception:
            pass

    if hasattr(bpy.types.Scene, "mcaquadtools_smooth_settings"):
        del bpy.types.Scene.mcaquadtools_smooth_settings

    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)


#if __name__ == "__main__":
#    register()
