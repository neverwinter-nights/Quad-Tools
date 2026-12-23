import atexit
import importlib.util
import math
import time
import bpy
import bmesh
import gpu
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from gpu_extras.batch import batch_for_shader
from . import (
    tool_quad_pen
)

# =============================================================================
# Add-on metadata & global variables / configuration
# =============================================================================

# Blender add-on descriptor read by Blender on installation and in Preferences.
bl_info = {
    "name": "Grid Fill",
    "author": "McArcher",
    "version": (1, 0, 0),
    "blender": (5, 0, 0),
    "location": "View3D > Edit Mode > Toolbar (T-Panel) > Grid Fill",
    "description": "A tool creating grid between two chains of edges",
    "category": "Mesh",
}

OPERATOR_IDNAME = "mcaquadtools.grid_fill"
TOOL_IDNAME = "mcaquadtools.grid_fill"

# Single source of truth for fill-mode enum items (id, UI label, tooltip).
# Used in register() to build Scene.grid_fill_fill_mode (omitting GMSH_BLOSSOM when gmsh
# is not installed) and to derive _FILL_MODE_LABELS for status/report messages.
_FILL_MODE_ITEMS = (
    ('GRID', "Grid Fill", "Create an M x N quad grid between the two sides"),
    ('FACE', "Single Face", "Create a single face around the outer boundary"),
    ('BRIDGE', "Bridge", "Bridge faces across the two sides"),
    ('ARC_LENGTH', "Arc-Length Parameterization", "Align by normalized arc length with monotonic interpolation"),
    ('COONS', "Transfinite / Coons Patch", "Blend boundary curves via transfinite interpolation"),
    ('ADVANCING_FRONT', "Advancing-Front Stitching", "March a monotonic front across uneven or non-matching spans"),
    ('LAPLACIAN', "Boundary-Pinned Laplacian", "Relax interior vertices with boundary-pinned Laplacian smoothing"),
    ('GMSH_BLOSSOM', "Gmsh-Blossom", "Generate a quad-recombined mesh via Gmsh Blossom"),
)

# Mapping from fill-mode identifier to its human-readable label.
# Derived from _FILL_MODE_ITEMS and used in MCAQUADTOOLS_OT_grid_fill._report_step3_surface_result().
_FILL_MODE_LABELS = {mode_id: label for mode_id, label, _desc in _FILL_MODE_ITEMS}

# Gmsh numeric option names modified during Blossom quad-meshing.
# Saved before meshing and restored in _SurfaceBuilder._restore_gmsh_state() so an existing
# Gmsh session owned by another script/add-on is left unmodified.
_GMSH_OPTION_NAMES = (
    "General.Verbosity",
    "General.Terminal",
    "General.NumThreads",
    "Mesh.MeshSizeMin",
    "Mesh.MeshSizeMax",
    "Mesh.Algorithm",
    "Mesh.RecombinationAlgorithm",
    "Mesh.RecombineAll",
    "Mesh.SubdivisionAlgorithm",
)

# Key under bpy.app.driver_namespace storing this module's unregister() function.
# Used by _unregister_previous_run() and register()/unregister() to clean up handlers,
# timers, and tools when the script is re-run directly from Blender's Text Editor.
_REGISTRY_KEY = "grid_fill_select_unregister"

# Default decimal precision used for coordinate hashing and rounding on unit-sized meshes.
# Baseline for _configure_tolerances() and _reset_tolerances().
COORD_DECIMALS = 5

# Default Euclidean distance tolerance corresponding to COORD_DECIMALS on unit-sized meshes.
# Baseline for _VERT_TOL and _AREA_TOL inside _configure_tolerances().
COORD_TOL = 1e-5

# Active decimal precision for _coord_key() and _BVHCache.signature().
# Rescaled to the edited mesh's local bounding-box diagonal in _configure_tolerances()
# and restored to COORD_DECIMALS when the modal operator finishes or cancels.
_KEY_DECIMALS = COORD_DECIMALS

# Active vertex-merge/matching distance tolerance in object space.
# Updated by _configure_tolerances() and used by _SurfaceBuilder for coincident vertex lookup,
# duplicate face checks, seam welding, and degenerate arc-length guards.
_VERT_TOL = COORD_TOL

# Active minimum valid face area threshold (square of _VERT_TOL).
# Updated by _configure_tolerances() and used in _SurfaceBuilder._safe_new_face() to reject
# zero-area or sliver faces.
_AREA_TOL = COORD_TOL ** 2

# Active decimal precision for rounding vertex coordinates during duplicate-face matching.
# Always equals (_KEY_DECIMALS - 1); updated by _configure_tolerances() and read by
# _SurfaceBuilder._is_duplicate_face().
_FACE_DECIMALS = COORD_DECIMALS - 1

# Cell edge length for the 3D spatial hash grid inside _VertexSpatialIndex.
# Updated by _configure_tolerances() so it stays >= every lookup radius (including
# _FACE_MATCH_RADIUS and _VERT_TOL).
_SPATIAL_CELL = 2.0e-4

# Neighborhood search radius used by _SurfaceBuilder._is_duplicate_face() when querying
# _VertexSpatialIndex for faces sharing a vertex whose rounded coordinates match verts[0].
# Updated by _configure_tolerances().
_FACE_MATCH_RADIUS = 1.8e-4

# Maximum vertex/face count for element-by-element hashing in _BVHCache.signature().
# Meshes larger than this limit are sampled by stride to keep signature computation fast.
_SIG_EXACT_LIMIT = 8192

# Target number of elements sampled when a mesh exceeds _SIG_EXACT_LIMIT in _BVHCache.signature().
_SIG_SAMPLES = 2048

# Unique sentinel object distinguishing "key absent from _BVH_CACHE" from "key cached as None"
# (which represents a mesh where all faces are hidden). Used in _BVHCache.get().
_MISSING = object()

# Minimum allowed screen-space brush radius in pixels. Enforced in _adjust_brush_radius().
_BRUSH_MIN_RADIUS_PX = 4.0

# Maximum allowed screen-space brush radius in pixels. Enforced in _adjust_brush_radius().
_BRUSH_MAX_RADIUS_PX = 150.0

# Brush radius increment/decrement in pixels per '[' or ']' keypress in modal().
_BRUSH_STEP_PX = 4.0

# Number of line segments used to approximate the circular brush cursor in _draw_brush_circle_callback().
_BRUSH_SEGMENTS = 48

# Upper bound on how many edges can be added to the selected chain during a single brush event.
# Prevents a huge brush dab from selecting an unexpectedly long chain in one frame; used in _paint_under_cursor().
_MAX_PAINT_EDGES_PER_EVENT = 32

# List of world-space (Vector, Vector) edge endpoint pairs rendered as thick green lines in POST_VIEW.
# Written by MCAQUADTOOLS_OT_grid_fill._set_overlay_segments() and _clear_overlay(); read by _draw_green_edges_callback().
_OVERLAY_SEGMENTS = []

# Handle returned by SpaceView3D.draw_handler_add() for the POST_VIEW green edge overlay callback.
# Managed by register() and unregister().
_VIEW_DRAW_HANDLER = None

# Handle returned by SpaceView3D.draw_handler_add() for the POST_PIXEL brush circle callback.
# Managed by register() and unregister().
_PIXEL_DRAW_HANDLER = None

# Boolean flag recording whether MCAQUADTOOLS_TL_grid_fill has been registered with Blender
# (bpy.utils.register_tool() returns None). Managed by register() and unregister().
_TOOL_REGISTRATION_INFO = None

# Boolean flag tracking whether _tool_watcher_timer is currently registered in bpy.app.timers.
# Managed by register() and unregister().
_TIMER_REGISTERED = False

# Lazily created built-in GPU shader ('POLYLINE_UNIFORM_COLOR') reused by both viewport draw callbacks.
# Initialized in _get_polyline_shader() and cleared in unregister().
_POLYLINE_SHADER = None

# Global guard indicating whether an instance of MCAQUADTOOLS_OT_grid_fill is actively running modally.
# Prevents duplicate invokes, enables status bar hints, and coordinates tool-switch detection in
# _tool_watcher_timer(), invoke(), _cleanup(), and unregister().
_MODAL_RUNNING = False

# Signal set by _tool_watcher_timer() or unregister() instructing the running modal operator to abort
# and clean up on its next event. Read and reset by MCAQUADTOOLS_OT_grid_fill.modal() and _cleanup().
_FORCE_EXIT_MODAL = False

# Identifier of the last active 3D Viewport toolbar tool observed by _tool_watcher_timer() or invoke().
# Used to detect when the user switches away from MCAQUADTOOLS_TL_grid_fill while the modal is active.
_LAST_SEEN_TOOL_ID = None

# Current workflow step (0 = inactive, 1 = Side A, 2 = Side B, 3 = Building surface).
# Updated by _update_step_prompts() and _cleanup()/unregister(); read by _draw_statusbar_hints().
_ACTIVE_STEP = 0

# Whether the yellow brush cursor circle should be drawn in the 3D Viewport.
# Updated by _update_brush_cursor() and _clear_overlay(); read by _draw_brush_circle_callback().
_BRUSH_ACTIVE = False

# Current 2D region-space center (Vector) of the brush circle, or None when hidden outside the active region.
# Updated by _update_brush_cursor() and _clear_overlay(); read by _draw_brush_circle_callback().
_BRUSH_CENTER_2D = None

# Pointer integer (area.as_pointer()) of the 3D Viewport area owning the brush cursor.
# Restricts drawing to the active viewport; updated by _update_brush_cursor() and _clear_overlay().
_BRUSH_AREA_POINTER = None

# Pointer integer (region.as_pointer()) of the WINDOW region owning the brush cursor.
# Ensures Quad View draws the cursor only inside the active pane; updated by _update_brush_cursor() and _clear_overlay().
_BRUSH_REGION_POINTER = None

# Current screen-space brush radius in pixels.
# Modified by _adjust_brush_radius(); read by _draw_brush_circle_callback(), _draw_statusbar_hints(),
# and MCAQUADTOOLS_OT_grid_fill._paint_under_cursor().
_BRUSH_RADIUS_PX = 24.0

# Dictionary caching BVHTree instances keyed by _BVHCache.signature(bm) for occlusion ray-casting.
# Managed by _BVHCache.get() and _BVHCache.clear(); consumed by _BrushPicker.collect_brush_edges().
_BVH_CACHE = {}

# True if this add-on called gmsh.initialize() itself and therefore owns the Gmsh session lifecycle.
# Checked by _SurfaceBuilder._cleanup_gmsh_atexit() so external Gmsh sessions are never finalized.
_GMSH_SESSION_OWNED = False

# Guard ensuring _SurfaceBuilder._cleanup_gmsh_atexit() is registered with atexit at most once.
# Updated in _SurfaceBuilder._build_gmsh_blossom_faces().
_GMSH_ATEXIT_REGISTERED = False


# =============================================================================
# Shared utilities (tolerances, coordinate keys, environment, viewport drawing)
# =============================================================================

def _coord_key(vert):
    # Quantize a vertex's local coordinates to an integer tuple at _KEY_DECIMALS precision.
    co = vert.co
    scale = 10 ** _KEY_DECIMALS
    return (
        int(round(co.x * scale)),
        int(round(co.y * scale)),
        int(round(co.z * scale)),
    )


def _configure_tolerances(diag):
    # Rescale coordinate-key, vertex-merge, area, and spatial-hash tolerances to the mesh size.
    # Meshes of roughly unit size keep the historic defaults (5 decimals / 1e-5); very small or
    # very large meshes receive proportionally finer or coarser tolerances.
    global _KEY_DECIMALS, _VERT_TOL, _AREA_TOL, _FACE_DECIMALS, _FACE_MATCH_RADIUS, _SPATIAL_CELL
    decimals = COORD_DECIMALS
    if diag and math.isfinite(diag) and diag > 0.0:
        decimals = max(3, min(12, int(math.ceil(5.0 - math.log10(diag)))))
    _KEY_DECIMALS = decimals
    _VERT_TOL = 10.0 ** -decimals
    _AREA_TOL = _VERT_TOL ** 2
    _FACE_DECIMALS = decimals - 1
    _FACE_MATCH_RADIUS = 1.8 * 10.0 ** -(decimals - 1)
    _SPATIAL_CELL = 2.0 * 10.0 ** -(decimals - 1)


def _reset_tolerances():
    # Restore all active tolerances back to their unit-scale defaults.
    _configure_tolerances(0.0)


def _local_bbox_diag(obj):
    # Return the diagonal length of obj's local-space bounding box, or 0.0 if unavailable.
    try:
        corners = [Vector(c) for c in obj.bound_box]
        lo = Vector((min(c.x for c in corners), min(c.y for c in corners), min(c.z for c in corners)))
        hi = Vector((max(c.x for c in corners), max(c.y for c in corners), max(c.z for c in corners)))
        return (hi - lo).length
    except Exception:
        return 0.0


def _is_gmsh_available():
    # Return True if the optional 'gmsh' Python package can be found.
    return importlib.util.find_spec("gmsh") is not None


def _get_polyline_shader():
    # Lazily obtain Blender's built-in POLYLINE_UNIFORM_COLOR shader.
    global _POLYLINE_SHADER
    if _POLYLINE_SHADER is None:
        _POLYLINE_SHADER = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
    return _POLYLINE_SHADER


def _get_viewport_size(use_region_for_pixel=False):
    # Return the active (width, height) dimensions required by polyline shaders.
    if use_region_for_pixel:
        region = bpy.context.region
        if region is not None and region.width > 0 and region.height > 0:
            return (float(region.width), float(region.height))
    viewport = gpu.state.viewport_get()
    viewport_size = (float(viewport[2]), float(viewport[3]))
    if viewport_size[0] <= 0.0 or viewport_size[1] <= 0.0:
        region = bpy.context.region
        if region is not None:
            viewport_size = (float(region.width), float(region.height))
    return viewport_size


def _draw_polyline_lines(coords, color, line_width, use_region=False, depth_test=False):
    # Render a flat list of line-segment endpoints with the shared polyline shader.
    viewport_size = _get_viewport_size(use_region_for_pixel=use_region)
    shader = _get_polyline_shader()
    batch = batch_for_shader(shader, 'LINES', {"pos": coords})
    if depth_test:
        gpu.state.depth_test_set('LESS_EQUAL')
    gpu.state.blend_set('ALPHA')
    shader.bind()
    shader.uniform_float("viewportSize", viewport_size)
    shader.uniform_float("lineWidth", line_width)
    shader.uniform_float("color", color)
    batch.draw(shader)
    gpu.state.blend_set('NONE')
    if depth_test:
        gpu.state.depth_test_set('NONE')


def _draw_green_edges_callback():
    # POST_VIEW callback drawing confirmed Side A / Side B edges in bright green.
    if not _OVERLAY_SEGMENTS:
        return
    coords = [pt for seg in _OVERLAY_SEGMENTS for pt in seg]
    _draw_polyline_lines(coords, (0.05, 1.0, 0.25, 1.0), 4.0, use_region=False, depth_test=True)


def _draw_brush_circle_callback():
    # POST_PIXEL callback drawing the brush circle strictly in the active viewport region.
    if not _BRUSH_ACTIVE or _BRUSH_CENTER_2D is None:
        return
    area = getattr(bpy.context, "area", None)
    if _BRUSH_AREA_POINTER is not None and (area is None or area.as_pointer() != _BRUSH_AREA_POINTER):
        return
    # In Quad View a single area contains multiple WINDOW regions; draw only in the tracked pane.
    region = getattr(bpy.context, "region", None)
    if _BRUSH_REGION_POINTER is not None and (region is None or region.as_pointer() != _BRUSH_REGION_POINTER):
        return

    cx, cy = _BRUSH_CENTER_2D.x, _BRUSH_CENTER_2D.y
    ring_coords = []
    for i in range(_BRUSH_SEGMENTS):
        a0 = (2.0 * math.pi * i) / _BRUSH_SEGMENTS
        a1 = (2.0 * math.pi * (i + 1)) / _BRUSH_SEGMENTS
        ring_coords.append((cx + math.cos(a0) * _BRUSH_RADIUS_PX, cy + math.sin(a0) * _BRUSH_RADIUS_PX))
        ring_coords.append((cx + math.cos(a1) * _BRUSH_RADIUS_PX, cy + math.sin(a1) * _BRUSH_RADIUS_PX))
    _draw_polyline_lines(ring_coords, (1.0, 0.85, 0.15, 0.9), 2.0, use_region=True, depth_test=False)


def _clear_overlay():
    # Clear all viewport overlay segments and brush cursor state.
    global _OVERLAY_SEGMENTS, _BRUSH_ACTIVE, _BRUSH_CENTER_2D, _BRUSH_AREA_POINTER, _BRUSH_REGION_POINTER
    _OVERLAY_SEGMENTS = []
    _BRUSH_ACTIVE = False
    _BRUSH_CENTER_2D = None
    _BRUSH_AREA_POINTER = None
    _BRUSH_REGION_POINTER = None


def _reset_cursor_and_status(windows=None):
    # Restore modal cursors on the given windows (or all windows) and clear workspace status text.
    if windows is None:
        try:
            windows = bpy.context.window_manager.windows
        except Exception:
            windows = ()
    for window in windows:
        try:
            window.cursor_modal_restore()
        except Exception:
            pass
    for ws in bpy.data.workspaces:
        try:
            ws.status_text_set(None)
        except Exception:
            pass


def _tag_redraw_view3d_and_status():
    # Schedule redraws for all 3D Viewport and Status Bar areas across open windows.
    try:
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.type in {'VIEW_3D', 'STATUSBAR'}:
                    area.tag_redraw()
    except Exception:
        pass


def _release_modal_visuals():
    # Immediately drop overlay, brush cursor, modal cursor, and status bar hints.
    _clear_overlay()
    _reset_cursor_and_status()
    _tag_redraw_view3d_and_status()


def _get_active_view3d_tool_id(context):
    # Return the active 3D Viewport toolbar tool idname for context.mode, or None.
    ws = getattr(context, "workspace", None)
    if ws is None:
        return None
    try:
        tool = ws.tools.from_space_view3d_mode(context.mode, create=False)
    except Exception:
        return None
    return getattr(tool, "idname", None)


def _tool_watcher_timer():
    # Monitor toolbar tool switches so the running modal exits cleanly when another tool is chosen.
    global _LAST_SEEN_TOOL_ID, _FORCE_EXIT_MODAL
    context = bpy.context
    obj = getattr(context, "active_object", None)
    in_edit_mesh = getattr(context, "mode", None) == 'EDIT_MESH' and obj is not None and obj.type == 'MESH'
    active_tool_id = _get_active_view3d_tool_id(context) if in_edit_mesh else None
    target_tool_id = MCAQUADTOOLS_TL_grid_fill.bl_idname

    if _MODAL_RUNNING and _LAST_SEEN_TOOL_ID == target_tool_id and active_tool_id != target_tool_id:
        if not _FORCE_EXIT_MODAL:
            _FORCE_EXIT_MODAL = True
            # Full cleanup (selection, select mode) waits for modal()'s next event; release visuals now.
            _release_modal_visuals()

    _LAST_SEEN_TOOL_ID = active_tool_id
    return 0.15


# =============================================================================
# Occlusion BVH cache
# =============================================================================

class _BVHCache:
    # Topology-, coordinate-, and hide-state-aware cache of visible-face BVHTree instances.

    @staticmethod
    def signature(bm):
        # Compute a lightweight hash signature invalidating on BMesh identity, topology, coords, or face hiding.
        v_count = len(bm.verts)
        e_count = len(bm.edges)
        f_count = len(bm.faces)
        mask = 0xFFFFFFFF
        acc = (v_count * 2654435761 ^ e_count * 2246822519 ^ f_count * 3266489917) & mask

        # Hash vertex coordinates (all elements up to _SIG_EXACT_LIMIT, strided samples beyond that).
        if v_count > 0:
            bm.verts.ensure_lookup_table()
            step = 1 if v_count <= _SIG_EXACT_LIMIT else max(1, v_count // _SIG_SAMPLES)
            scale = 10 ** _KEY_DECIMALS
            for idx in range(0, v_count, step):
                v = bm.verts[idx]
                if not v.is_valid:
                    continue
                co = v.co
                qx = int(round(co.x * scale))
                qy = int(round(co.y * scale))
                qz = int(round(co.z * scale))
                acc = ((acc ^ (idx + 1)) * 16777619) & mask
                acc = ((acc ^ qx) * 16777619 + qy * 3 + qz * 7) & mask

        # Hidden faces are excluded from the occlusion BVH, so their hide state must affect the signature.
        if f_count > 0:
            bm.faces.ensure_lookup_table()
            step = 1 if f_count <= _SIG_EXACT_LIMIT else max(1, f_count // _SIG_SAMPLES)
            hidden = 0
            for idx in range(0, f_count, step):
                f = bm.faces[idx]
                if f.is_valid and f.hide:
                    hidden += 1
                    acc = ((acc ^ (idx + 1)) * 2246822519) & mask
            acc = (acc ^ (hidden * 2654435761)) & mask
        return (id(bm), v_count, e_count, f_count, acc)

    @staticmethod
    def build_visible_bvh(bm):
        # Build a BVHTree containing only unhidden faces (BVHTree.FromBMesh includes hidden faces).
        if not any(f.hide for f in bm.faces):
            return BVHTree.FromBMesh(bm)
        bm.verts.index_update()
        coords = [v.co.copy() for v in bm.verts]
        tris = [
            (t[0].vert.index, t[1].vert.index, t[2].vert.index)
            for t in bm.calc_loop_triangles()
            if not t[0].face.hide
        ]
        return BVHTree.FromPolygons(coords, tris, all_triangles=True) if tris else None

    @classmethod
    def get(cls, bm):
        # Return a cached BVHTree for bm, rebuilding only when its signature changes.
        if len(bm.faces) == 0:
            return None
        key = cls.signature(bm)
        bvh = _BVH_CACHE.get(key, _MISSING)  # A mesh with all faces hidden validly caches None.
        if bvh is _MISSING:
            if len(_BVH_CACHE) > 8:
                _BVH_CACHE.clear()
            bm.verts.ensure_lookup_table()
            bm.faces.ensure_lookup_table()
            bvh = cls.build_visible_bvh(bm)
            _BVH_CACHE[key] = bvh
        return bvh

    @staticmethod
    def clear():
        # Drop all cached BVHTree entries.
        _BVH_CACHE.clear()


# =============================================================================
# Brush picking & occlusion ray-casting
# =============================================================================

class _BrushPicker:
    # Screen-space edge picking and occlusion visibility helpers used by the paint brush.

    @staticmethod
    def is_xray_enabled(context):
        # Return True if X-Ray shading is active in the current 3D Viewport.
        space = context.space_data
        if space is None or space.type != 'VIEW_3D':
            return False
        shading = space.shading
        return bool(
            getattr(shading, "show_xray", False)
            or (shading.type == 'WIREFRAME' and getattr(shading, "show_xray_wireframe", False))
        )

    @staticmethod
    def is_point_occluded_local(bvh, point_local, ray_origin_local, eps):
        # Cast a local-space occlusion ray toward point_local and return True if blocked before eps.
        if bvh is None:
            return False
        to_point = point_local - ray_origin_local
        target_dist = to_point.length
        if target_dist <= eps:
            return False
        hit_loc, _hit_normal, _hit_index, hit_dist = bvh.ray_cast(
            ray_origin_local, to_point / target_dist, target_dist - eps
        )
        return hit_loc is not None and hit_dist < (target_dist - eps)

    @staticmethod
    def ortho_ray_distance_world(obj, rv3d):
        # Compute a safe back-offset distance for parallel orthographic occlusion rays.
        diag = 0.0
        if obj is not None and hasattr(obj, "bound_box") and len(obj.bound_box) == 8:
            mw = obj.matrix_world
            pts = [mw @ Vector(co) for co in obj.bound_box]
            mins = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
            maxs = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
            diag = (maxs - mins).length
        view_dist = float(getattr(rv3d, "view_distance", 0.0) or 0.0)
        return max(1000.0, view_dist * 2.0 + diag * 2.0)

    @staticmethod
    def local_occlusion_eps(obj):
        # Occlusion offset in object space: 0.1% of the local bounding-box diagonal.
        diag = _local_bbox_diag(obj) if obj is not None else 0.0
        return max(diag * 1e-3, 1e-7) if diag > 0.0 else 2e-3

    @classmethod
    def is_edge_visible(cls, edge, mw, inv_mw, rv3d, bvh, obj, eps):
        # Return True if the midpoint or either endpoint of edge is unoccluded from the camera.
        if bvh is None:
            return True
        v0_local, v1_local = edge.verts[0].co, edge.verts[1].co
        mid_local = (v0_local + v1_local) * 0.5
        view_inv = rv3d.view_matrix.inverted()
        if rv3d.is_perspective:
            eye_local = inv_mw @ view_inv.translation
            origin_for = lambda _pt: eye_local
        else:
            # Orthographic rays are parallel, so each sample point needs its own offset origin.
            view_dir_world = (view_inv.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
            ray_dist = cls.ortho_ray_distance_world(obj, rv3d)
            origin_for = lambda pt: inv_mw @ ((mw @ pt) - view_dir_world * ray_dist)
        return any(
            not cls.is_point_occluded_local(bvh, pt, origin_for(pt), eps)
            for pt in (mid_local, v0_local, v1_local)
        )

    @staticmethod
    def projection_near_w(context, rv3d):
        # Return the minimum clip-space w for perspective clipping, or None for orthographic views.
        if not rv3d.is_perspective:
            return None
        space = context.space_data
        clip = float(getattr(space, "clip_start", 0.0) or 0.0) if (space and space.type == 'VIEW_3D') else 0.0
        return max(clip, 1e-4)

    @staticmethod
    def project_edge_to_region(region, rv3d, mw, edge, near_w):
        # Project an edge into 2D region space while clipping against the camera near plane.
        # Unlike location_3d_to_region_2d(), clipping in homogeneous coordinates keeps edges crossing
        # the camera plane pickable instead of returning None.
        persp = rv3d.perspective_matrix
        h0 = persp @ (mw @ edge.verts[0].co).to_4d()
        h1 = persp @ (mw @ edge.verts[1].co).to_4d()
        floor = 1e-9 if near_w is None else near_w
        in0, in1 = h0.w >= floor, h1.w >= floor
        if not in0 and not in1:
            return None
        if not (in0 and in1):
            clipped = h0.lerp(h1, (floor - h0.w) / (h1.w - h0.w))
            if in0:
                h1 = clipped
            else:
                h0 = clipped
        half_w, half_h = region.width * 0.5, region.height * 0.5
        return (
            Vector((half_w + half_w * h0.x / h0.w, half_h + half_h * h0.y / h0.w)),
            Vector((half_w + half_w * h1.x / h1.w, half_h + half_h * h1.y / h1.w)),
        )

    @classmethod
    def edge_2d_distance(cls, region, rv3d, mw, edge, mouse_2d, near_w):
        # Return shortest distance in pixels from mouse_2d to the projected edge segment, or None.
        projected = cls.project_edge_to_region(region, rv3d, mw, edge, near_w)
        if projected is None:
            return None
        p1_2d, p2_2d = projected
        ab = p2_2d - p1_2d
        len_sq = ab.length_squared
        if len_sq == 0.0:
            return (mouse_2d - p1_2d).length
        t = max(0.0, min(1.0, (mouse_2d - p1_2d).dot(ab) / len_sq))
        return (mouse_2d - (p1_2d + ab * t)).length

    @classmethod
    def collect_brush_edges(cls, context, event, obj, bm, radius_px, erase, excluded_edges=frozenset()):
        # Scan mesh edges once for a brush dab and return (selected_edges, sorted_candidates).
        # candidates is a list of (distance_px, edge) pairs sorted nearest-first containing visible
        # selected edges when erasing, or visible unselected non-hidden non-excluded edges when painting.
        region, rv3d = context.region, context.region_data
        if region is None or rv3d is None:
            return [], []
        mouse_2d = Vector((event.mouse_region_x, event.mouse_region_y))
        mw = obj.matrix_world
        inv_mw = mw.inverted_safe()  # Avoids ValueError on zero-scaled objects.
        near_w = cls.projection_near_w(context, rv3d)
        check_occlusion = not cls.is_xray_enabled(context)
        bvh = _BVHCache.get(bm) if check_occlusion else None
        eps = cls.local_occlusion_eps(obj) if check_occlusion else None

        # Single pass collects currently selected edges and filters visible brush candidates.
        selected_edges = []
        candidates = []
        for edge in bm.edges:
            if not edge.is_valid:
                continue
            is_selected = edge.select
            if is_selected:
                selected_edges.append(edge)
            if is_selected != erase:
                continue
            if not erase and (edge.hide or edge in excluded_edges):
                continue
            dist = cls.edge_2d_distance(region, rv3d, mw, edge, mouse_2d, near_w)
            if dist is None or dist > radius_px:
                continue
            if check_occlusion and not cls.is_edge_visible(edge, mw, inv_mw, rv3d, bvh, obj, eps):
                continue
            candidates.append((dist, edge))
        candidates.sort(key=lambda item: item[0])
        return selected_edges, candidates


# =============================================================================
# Chain graph validation & smooth painting growth
# =============================================================================

class _ChainGraph:
    # Union-find graph tracking vertex degrees, open tips, and connected components of selected edges.

    def __init__(self, edges=()):
        self._edges_at = {}
        self._ids = {}
        self._parent = []
        for e in edges:
            self.add(e)

    @property
    def is_empty(self):
        return not self._edges_at

    def _node(self, v):
        n = self._ids.get(v)
        if n is None:
            n = len(self._parent)
            self._ids[v] = n
            self._parent.append(n)
        return n

    def _find(self, n):
        parent = self._parent
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    def add(self, edge):
        a, b = edge.verts
        self._edges_at.setdefault(a, []).append(edge)
        self._edges_at.setdefault(b, []).append(edge)
        ra, rb = self._find(self._node(a)), self._find(self._node(b))
        if ra != rb:
            self._parent[ra] = rb

    def degree(self, v):
        return len(self._edges_at.get(v, ()))

    def component(self, v):
        return self._find(self._ids[v])

    def tip_edge(self, v):
        return self._edges_at[v][0]

    @staticmethod
    def bend_angle_deg(mw, chain_edge, cand_edge, shared_vert):
        # Compute the world-space turn angle in degrees when continuing from chain_edge to cand_edge.
        other_chain = chain_edge.other_vert(shared_vert)
        other_cand = cand_edge.other_vert(shared_vert)
        if other_chain is None or other_cand is None:
            return 180.0
        incoming = (mw @ shared_vert.co) - (mw @ other_chain.co)
        outgoing = (mw @ other_cand.co) - (mw @ shared_vert.co)
        if incoming.length < 1e-8 or outgoing.length < 1e-8:
            return 180.0
        dot_val = max(-1.0, min(1.0, incoming.normalized().dot(outgoing.normalized())))
        return math.degrees(math.acos(dot_val))

    def can_extend(self, edge, mw, max_bend_deg):
        # Return True if edge extends an open tip without creating loops, forks, or sharp bends.
        # Allows bridging a gap between two distinct open segments (different union-find components)
        # if both corner bend angles stay within max_bend_deg.
        if self.is_empty:
            return True
        for tip_vert in edge.verts:
            if self.degree(tip_vert) != 1:
                continue
            far_vert = edge.other_vert(tip_vert)
            far_degree = self.degree(far_vert)
            if far_degree == 1:
                if self.component(far_vert) == self.component(tip_vert):
                    continue
            elif far_degree != 0:
                continue
            if self.bend_angle_deg(mw, self.tip_edge(tip_vert), edge, tip_vert) > max_bend_deg:
                continue
            if far_degree == 1 and self.bend_angle_deg(mw, self.tip_edge(far_vert), edge, far_vert) > max_bend_deg:
                continue
            return True
        return False

    def find_next_smooth_edge(self, candidates, mw, max_bend_deg):
        # Return the index of the nearest candidate edge allowed to extend this graph, or None.
        for pos, (_dist, edge) in enumerate(candidates):
            if edge.is_valid and self.can_extend(edge, mw, max_bend_deg):
                return pos
        return None


# =============================================================================
# Vertex spatial hash & surface construction engine
# =============================================================================

class _VertexSpatialIndex:
    # Incremental 3D hash grid supporting vertex insertions while a surface is being built.

    def __init__(self, bm):
        self.bm = bm
        self._cells = None  # Built lazily on first lookup so pre-build welds never invalidate entries.
        self._count = 0
        self.created = []   # Vertices created during this build for orphan cleanup.

    @staticmethod
    def _key(co):
        return (
            math.floor(co.x / _SPATIAL_CELL),
            math.floor(co.y / _SPATIAL_CELL),
            math.floor(co.z / _SPATIAL_CELL),
        )

    def _ensure(self):
        if self._cells is None:
            self._cells = {}
            self._count = 0
            for v in self.bm.verts:
                self._cells.setdefault(self._key(v.co), []).append((self._count, v))
                self._count += 1

    def add(self, vert):
        self._ensure()
        self._cells.setdefault(self._key(vert.co), []).append((self._count, vert))
        self._count += 1
        self.created.append(vert)

    def discard_unused_vertices(self):
        # Remove newly created vertices that ended up detached because all incident faces were rejected.
        for v in self.created:
            if v.is_valid and not v.link_edges:
                self.bm.verts.remove(v)

    def query(self, co, radius):
        # Return valid vertices within radius (<= _SPATIAL_CELL) of co as (insert_order, vert) pairs.
        self._ensure()
        kx, ky, kz = self._key(co)
        found = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for entry in self._cells.get((kx + dx, ky + dy, kz + dz), ()):
                        v = entry[1]
                        if v.is_valid and (v.co - co).length <= radius:
                            found.append(entry)
        return found


class _SurfaceBuilder:
    # Constructs surface patches between two validated open edge chains across all fill modes.

    def __init__(self, bm):
        self.bm = bm
        self._index = _VertexSpatialIndex(bm)

    # --- Gmsh lifecycle helpers ---

    @staticmethod
    def cleanup_gmsh_atexit():
        # Finalize Gmsh at process exit only if this add-on initialized the session.
        global _GMSH_SESSION_OWNED
        if not _GMSH_SESSION_OWNED:
            return
        try:
            import gmsh
            if gmsh.isInitialized():
                gmsh.finalize()
        except Exception:
            pass
        finally:
            _GMSH_SESSION_OWNED = False

    @staticmethod
    def _restore_gmsh_state(gmsh, our_model, prev_model, prev_options):
        # Remove our temporary Gmsh model, restore the prior active model, and reset modified options.
        try:
            if our_model is not None:
                try:
                    if gmsh.model.getCurrent() != our_model:
                        gmsh.model.setCurrent(our_model)
                    gmsh.model.remove()
                except Exception:
                    pass
            if prev_model:
                try:
                    if prev_model in gmsh.model.list():
                        gmsh.model.setCurrent(prev_model)
                except Exception:
                    pass
            for name, value in prev_options.items():
                try:
                    gmsh.option.setNumber(name, value)
                except Exception:
                    pass
        except Exception:
            pass

    # --- Chain ordering & curve sampling helpers ---

    @staticmethod
    def _order_chain_from_vert(edges, start_vert):
        # Walk an edge chain starting from start_vert and return the ordered list of vertices.
        edge_set = {e for e in edges if e.is_valid}
        if not edge_set or start_vert is None or not start_vert.is_valid:
            return []

        vert_to_edges = {}
        for e in edge_set:
            for v in e.verts:
                vert_to_edges.setdefault(v, []).append(e)

        ordered_verts = [start_vert]
        used_edges = set()
        curr_vert = start_vert
        while len(used_edges) < len(edge_set):
            next_edge = next((e for e in vert_to_edges.get(curr_vert, ()) if e not in used_edges), None)
            if next_edge is None:
                break
            used_edges.add(next_edge)
            nxt_vert = next_edge.other_vert(curr_vert)
            if nxt_vert is None:
                break
            ordered_verts.append(nxt_vert)
            curr_vert = nxt_vert
        return ordered_verts

    @classmethod
    def _order_chain_from_key(cls, edges, start_key):
        # Find the chain vertex matching start_key and return vertices ordered from that end.
        edge_set = {e for e in edges if e.is_valid}
        start_vert = next(
            (v for e in edge_set for v in e.verts if _coord_key(v) == start_key),
            None,
        )
        return cls._order_chain_from_vert(edge_set, start_vert) if start_vert is not None else []

    @staticmethod
    def _get_chain_endpoints(edges):
        # Return degree-1 endpoint vertices of edges (or an arbitrary vertex if closed).
        edge_set = {e for e in edges if e.is_valid}
        if not edge_set:
            return []
        vert_degree = {}
        for e in edge_set:
            for v in e.verts:
                vert_degree[v] = vert_degree.get(v, 0) + 1
        endpoints = [v for v, deg in vert_degree.items() if deg == 1]
        return endpoints if endpoints else list(vert_degree.keys())[:1]

    @staticmethod
    def _cumulative_arc_lengths(points):
        # Return normalized cumulative arc-length parameters in [0, 1] along a polyline.
        if len(points) <= 1:
            return [0.0] * len(points)
        cum = [0.0]
        total = 0.0
        for idx in range(1, len(points)):
            total += (points[idx] - points[idx - 1]).length
            cum.append(total)
        if total <= _VERT_TOL * 1e-3:
            return [i / (len(points) - 1) for i in range(len(points))]
        return [dist / total for dist in cum]

    @staticmethod
    def _sample_polyline_at_s(points, arc_params, s):
        # Linearly interpolate a point on polyline points at normalized arc-length parameter s.
        if not points:
            return Vector((0.0, 0.0, 0.0))
        if len(points) == 1 or s <= arc_params[0]:
            return points[0].copy()
        if s >= arc_params[-1]:
            return points[-1].copy()
        for idx in range(len(arc_params) - 1):
            s0, s1 = arc_params[idx], arc_params[idx + 1]
            if s0 <= s <= s1:
                span = s1 - s0
                alpha = 0.0 if span <= 1e-8 else (s - s0) / span
                return points[idx].lerp(points[idx + 1], alpha)
        return points[-1].copy()

    @staticmethod
    def _sample_chain_at_frac(coords, frac):
        # Linearly interpolate along coords using uniform vertex-index fraction frac in [0, 1].
        if not coords:
            return Vector((0.0, 0.0, 0.0))
        if len(coords) == 1 or frac <= 0.0:
            return coords[0].copy()
        if frac >= 1.0:
            return coords[-1].copy()
        scaled = frac * (len(coords) - 1)
        idx0 = min(int(math.floor(scaled)), len(coords) - 2)
        return coords[idx0].lerp(coords[idx0 + 1], max(0.0, min(1.0, scaled - idx0)))

    @classmethod
    def _order_chains_by_closest_endpoints(cls, side_a_edges, side_b_edges):
        # Order Side A and choose the best matching orientation for Side B to avoid twists.
        endpoints_a = cls._get_chain_endpoints(side_a_edges)
        endpoints_b = cls._get_chain_endpoints(side_b_edges)
        if not endpoints_a or not endpoints_b:
            return [], []

        ordered_a = cls._order_chain_from_vert(side_a_edges, endpoints_a[0])
        if len(ordered_a) < 2:
            return ordered_a, []

        candidates = []
        for b_start in endpoints_b:
            seq_b = cls._order_chain_from_vert(side_b_edges, b_start)
            if len(seq_b) >= 2:
                candidates.append(seq_b)
                rev_b = list(reversed(seq_b))
                if rev_b != seq_b:
                    candidates.append(rev_b)
        if not candidates:
            return ordered_a, []

        # Score each candidate orientation by endpoint distance, sampled profile distance, and chord alignment.
        pts_a = [v.co for v in ordered_a]
        s_a = cls._cumulative_arc_lengths(pts_a)
        chord_a = pts_a[-1] - pts_a[0]
        dir_a = chord_a.normalized() if chord_a.length > 1e-8 else Vector((0.0, 0.0, 0.0))

        best_seq_b = candidates[0]
        best_score = None
        for seq_b in candidates:
            pts_b = [v.co for v in seq_b]
            s_b = cls._cumulative_arc_lengths(pts_b)
            endpoint_cost = (pts_a[0] - pts_b[0]).length + (pts_a[-1] - pts_b[-1]).length
            profile_cost = sum(
                (cls._sample_polyline_at_s(pts_a, s_a, k / 4.0) - cls._sample_polyline_at_s(pts_b, s_b, k / 4.0)).length
                for k in range(5)
            )
            chord_b = pts_b[-1] - pts_b[0]
            dir_b = chord_b.normalized() if chord_b.length > 1e-8 else Vector((0.0, 0.0, 0.0))
            # Penalize anti-parallel chord orientation when endpoints tie (e.g. closed loops).
            tangent_penalty = (1.0 - dir_a.dot(dir_b)) * chord_a.length if (dir_a.length > 0.0 and dir_b.length > 0.0) else 0.0
            score = endpoint_cost * 2.0 + profile_cost + tangent_penalty
            if best_score is None or score < best_score:
                best_score = score
                best_seq_b = seq_b
        return ordered_a, best_seq_b

    # --- Geometry creation, deduplication, and welding helpers ---

    def _find_existing_vert(self, co):
        # Return the earliest valid vertex within _VERT_TOL of co, or None.
        if _VERT_TOL <= _SPATIAL_CELL:
            matches = self._index.query(co, _VERT_TOL)
            return min(matches, key=lambda entry: entry[0])[1] if matches else None
        return next((v for v in self.bm.verts if v.is_valid and (v.co - co).length <= _VERT_TOL), None)

    def _get_or_create_vert(self, co):
        # Reuse an existing vertex within _VERT_TOL of co, or create and index a new one.
        existing = self._find_existing_vert(co)
        if existing is not None:
            return existing
        vert = self.bm.verts.new(co)
        self._index.add(vert)
        return vert

    def _is_duplicate_face(self, verts):
        # Return True if an identical or coordinate-overlapping face already exists in the mesh.
        if self.bm.faces.get(verts) is not None or len(verts) < 3:
            return True
        center = sum((v.co for v in verts), Vector((0.0, 0.0, 0.0))) / len(verts)
        dec = _FACE_DECIMALS
        target_coords = sorted((round(v.co.x, dec), round(v.co.y, dec), round(v.co.z, dec)) for v in verts)
        # Any matching face shares a vertex near verts[0], limiting candidate checks locally.
        near = self._index.query(verts[0].co, _FACE_MATCH_RADIUS)
        candidates = {f for _, v in near for f in v.link_faces}
        for f in candidates:
            if not f.is_valid or len(f.verts) != len(verts):
                continue
            if (f.calc_center_median() - center).length <= _VERT_TOL:
                f_coords = sorted((round(v.co.x, dec), round(v.co.y, dec), round(v.co.z, dec)) for v in f.verts)
                if f_coords == target_coords:
                    return True
        return False

    def _safe_new_face(self, verts):
        # Create a face from unique valid vertices, rejecting duplicates and degenerate sliver faces.
        unique_verts = list(dict.fromkeys(v for v in verts if v is not None and v.is_valid))
        if len(unique_verts) < 3 or self._is_duplicate_face(unique_verts):
            return None
        # Remember edges that faces.new() will implicitly create so we can remove them on rejection.
        count = len(unique_verts)
        new_edge_pairs = [
            (unique_verts[i], unique_verts[(i + 1) % count])
            for i in range(count)
            if self.bm.edges.get((unique_verts[i], unique_verts[(i + 1) % count])) is None
        ]
        try:
            face = self.bm.faces.new(unique_verts)
            if face.calc_area() <= _AREA_TOL:
                self.bm.faces.remove(face)
                for a, b in new_edge_pairs:
                    edge = self.bm.edges.get((a, b))
                    if edge is not None and edge.is_valid and not edge.link_faces:
                        self.bm.edges.remove(edge)
                return None
            return face
        except ValueError:
            return None

    def _weld_coincident_chain_ends(self, verts_a, verts_b, has_shared_corner, closed_loop):
        # Weld coincident but topologically separate end vertices of Side B onto Side A.
        # Must run before any spatial-index query so removed vertices are never indexed.
        if has_shared_corner:
            pairs = [(0, 0)]
        elif closed_loop:
            pairs = [(0, 0), (-1, -1)]
        else:
            return
        targetmap = {}
        welded = []
        for ib, ia in pairs:
            src, dst = verts_b[ib], verts_a[ia]
            if not (src.is_valid and dst.is_valid) or src == dst or src in targetmap:
                continue
            if (src.co - dst.co).length > 2.0 * _VERT_TOL:
                continue
            targetmap[src] = dst
            welded.append((ib, ia))
        if not targetmap:
            return
        try:
            bmesh.ops.weld_verts(self.bm, targetmap=targetmap)
        except Exception:
            return
        for ib, ia in welded:
            verts_b[ib] = verts_a[ia]

    @staticmethod
    def _count_face_types(faces):
        # Count (quads, tris, n-gons) among valid faces.
        quads = tris = ngons = 0
        for f in faces:
            if not f.is_valid:
                continue
            n = len(f.verts)
            if n == 4:
                quads += 1
            elif n == 3:
                tris += 1
            elif n > 4:
                ngons += 1
        return quads, tris, ngons

    @staticmethod
    def _deselect_all(bm):
        # Clear selection on all faces, edges, vertices, and selection history.
        for f in bm.faces:
            f.select = False
        for e in bm.edges:
            e.select = False
        for v in bm.verts:
            v.select = False
        bm.select_history.clear()

    # --- Coons interpolation & grid construction ---

    @staticmethod
    def _coons_point(u, v, curve_a_fn, curve_b_fn, origin_co):
        # Evaluate a shared-corner transfinite Coons patch point at (u, v).
        a_u, b_v = curve_a_fn(u), curve_b_fn(v)
        a_1, b_1 = curve_a_fn(1.0), curve_b_fn(1.0)
        ruled_u = (1.0 - v) * a_u + v * (a_u + (b_1 - origin_co))
        ruled_v = (1.0 - u) * b_v + u * (b_v + (a_1 - origin_co))
        bilinear = (
            (1.0 - u) * (1.0 - v) * origin_co
            + u * (1.0 - v) * a_1
            + (1.0 - u) * v * b_1
            + u * v * (a_1 + b_1 - origin_co)
        )
        return ruled_u + ruled_v - bilinear

    @staticmethod
    def _separate_coons_point(u, v, curve_a_fn, curve_b_fn):
        # Evaluate a two-opposite-curves Coons patch point at (u, v).
        a_u, b_u = curve_a_fn(u), curve_b_fn(u)
        a0, a1 = curve_a_fn(0.0), curve_a_fn(1.0)
        b0, b1 = curve_b_fn(0.0), curve_b_fn(1.0)
        ruled_v = a_u.lerp(b_u, v)
        ruled_u = a0.lerp(b0, v).lerp(a1.lerp(b1, v), u)
        bilinear = (
            (1.0 - u) * (1.0 - v) * a0
            + u * (1.0 - v) * a1
            + (1.0 - u) * v * b0
            + u * v * b1
        )
        return ruled_v + ruled_u - bilinear

    def _stitch_uneven_boundary_row(self, lower_row, target_verts, lower_params=None, upper_params=None):
        # Stitch lower_row onto target_verts with quads and tris until both sequences are exhausted.
        created = []
        n_low, n_up = len(lower_row) - 1, len(target_verts) - 1
        if n_low < 1 or n_up < 1:
            return created
        if lower_params is None or len(lower_params) != n_low + 1:
            lower_params = [k / n_low for k in range(n_low + 1)]
        if upper_params is None or len(upper_params) != n_up + 1:
            upper_params = [k / n_up for k in range(n_up + 1)]

        # Advance monotonically along the smaller next parameter, emitting quads on ties.
        i = j = 0
        while i < n_low or j < n_up:
            if j >= n_up:
                face = self._safe_new_face([lower_row[i], lower_row[i + 1], target_verts[j]])
                i += 1
            elif i >= n_low:
                face = self._safe_new_face([lower_row[i], target_verts[j + 1], target_verts[j]])
                j += 1
            else:
                t_low_next, t_up_next = lower_params[i + 1], upper_params[j + 1]
                # Tie tolerance scales with local spacing so dense chains do not leave trailing edges open.
                tol = min(1e-4, 0.25 * min(t_low_next - lower_params[i], t_up_next - upper_params[j]))
                if abs(t_low_next - t_up_next) <= tol:
                    face = self._safe_new_face([lower_row[i], lower_row[i + 1], target_verts[j + 1], target_verts[j]])
                    i += 1
                    j += 1
                elif t_low_next < t_up_next:
                    face = self._safe_new_face([lower_row[i], lower_row[i + 1], target_verts[j]])
                    i += 1
                else:
                    face = self._safe_new_face([lower_row[i], target_verts[j + 1], target_verts[j]])
                    j += 1
            if face is not None:
                created.append(face)
        return created

    def _emit_grid_faces(self, grid, stitch_target=None, lower_params=None, upper_params=None):
        # Create quad faces across grid and optionally stitch its last column onto stitch_target.
        created = []
        col_count = len(grid) - 1
        row_count = len(grid[0]) - 1
        for i in range(col_count):
            for j in range(row_count):
                face = self._safe_new_face([grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1]])
                if face is not None:
                    created.append(face)
        if stitch_target is not None:
            last_row = [row[-1] for row in grid]
            created.extend(self._stitch_uneven_boundary_row(last_row, stitch_target, lower_params, upper_params))
        return created

    def _build_grid_matrix(self, verts_a, verts_b, coords_a, coords_b, m_steps, n_steps, origin_co, has_shared_corner):
        # Build the vertex matrix for uniform Grid, Laplacian, and Bridge fallback modes.
        if has_shared_corner:
            s_a = self._cumulative_arc_lengths(coords_a)
            s_b = self._cumulative_arc_lengths(coords_b)
            curve_a = lambda x: self._sample_polyline_at_s(coords_a, s_a, x)
            curve_b = lambda y: self._sample_polyline_at_s(coords_b, s_b, y)
            grid = [[None for _ in range(n_steps + 1)] for _ in range(m_steps + 1)]
            for i in range(m_steps + 1):
                u = i / m_steps
                for j in range(n_steps + 1):
                    v = j / n_steps
                    if i == 0 and j == 0:
                        grid[i][j] = verts_a[0]
                    elif j == 0:
                        grid[i][j] = verts_a[i]
                    elif i == 0:
                        grid[i][j] = verts_b[j]
                    elif m_steps == n_steps:
                        grid[i][j] = self._get_or_create_vert(coords_a[i] + coords_b[j] - origin_co)
                    else:
                        # Blend Coons and parallelogram offsets to preserve curvature on uneven adjacent spans.
                        coons_co = self._coons_point(u, v, curve_a, curve_b, origin_co)
                        para_co = self._sample_chain_at_frac(coords_a, u) + self._sample_chain_at_frac(coords_b, v) - origin_co
                        grid[i][j] = self._get_or_create_vert(coons_co.lerp(para_co, 0.25))
            return grid

        if m_steps == n_steps:
            grid = [[None for _ in range(n_steps + 1)] for _ in range(m_steps + 1)]
            for i in range(m_steps + 1):
                for j in range(n_steps + 1):
                    if j == 0:
                        grid[i][j] = verts_a[i]
                    elif j == n_steps:
                        grid[i][j] = verts_b[i]
                    else:
                        grid[i][j] = self._get_or_create_vert(coords_a[i].lerp(coords_b[i], j / n_steps))
            return grid

        # Uneven opposite sides: stop strictly before Side B so the final band stitches onto real verts_b.
        rows = max(1, min(m_steps, n_steps))
        uneven_grid = [[None for _ in range(rows)] for _ in range(m_steps + 1)]
        for i in range(m_steps + 1):
            pt_a = coords_a[i]
            pt_b = self._sample_chain_at_frac(coords_b, i / m_steps)
            for j in range(rows):
                uneven_grid[i][j] = verts_a[i] if j == 0 else self._get_or_create_vert(pt_a.lerp(pt_b, j / rows))
        return uneven_grid

    def _build_param_grid_faces(self, verts_a, verts_b, coords_a, coords_b, has_shared_corner, equal_fn, uneven_fn):
        # Generic arc-length-parameterized patch builder shared by ARC_LENGTH, COONS, and ADVANCING_FRONT.
        m_steps, n_steps = len(verts_a) - 1, len(verts_b) - 1
        s_a = self._cumulative_arc_lengths(coords_a)
        s_b = self._cumulative_arc_lengths(coords_b)
        origin_co = coords_a[0]
        curve_a = lambda x: self._sample_polyline_at_s(coords_a, s_a, x)
        curve_b = lambda y: self._sample_polyline_at_s(coords_b, s_b, y)

        if has_shared_corner:
            grid = [[None for _ in range(n_steps + 1)] for _ in range(m_steps + 1)]
            for i in range(m_steps + 1):
                for j in range(n_steps + 1):
                    if i == 0 and j == 0:
                        grid[i][j] = verts_a[0]
                    elif j == 0:
                        grid[i][j] = verts_a[i]
                    elif i == 0:
                        grid[i][j] = verts_b[j]
                    else:
                        grid[i][j] = self._get_or_create_vert(self._coons_point(s_a[i], s_b[j], curve_a, curve_b, origin_co))
            return self._emit_grid_faces(grid)

        if m_steps == n_steps:
            grid = [[None for _ in range(n_steps + 1)] for _ in range(m_steps + 1)]
            for i in range(m_steps + 1):
                for j in range(n_steps + 1):
                    if j == 0:
                        grid[i][j] = verts_a[i]
                    elif j == n_steps:
                        grid[i][j] = verts_b[i]
                    else:
                        grid[i][j] = self._get_or_create_vert(equal_fn(i, j / n_steps, s_a, s_b, curve_a, curve_b))
            return self._emit_grid_faces(grid)

        # Uneven opposite sides: stop strictly before Side B and stitch with arc-length parameters.
        rows = max(1, min(m_steps, n_steps))
        grid = [[None for _ in range(rows)] for _ in range(m_steps + 1)]
        for i in range(m_steps + 1):
            for j in range(rows):
                grid[i][j] = (
                    verts_a[i] if j == 0
                    else self._get_or_create_vert(uneven_fn(i, j / rows, s_a, curve_a, curve_b))
                )
        return self._emit_grid_faces(grid, stitch_target=verts_b, lower_params=s_a, upper_params=s_b)

    # --- Specialized builders (smoothing, bridge, Gmsh Blossom) ---

    @staticmethod
    def _relax_interior_vertices_laplacian(created_faces, pinned_verts, iterations=8, lamb=0.5):
        # Smooth interior patch vertices while keeping input sides, free borders, and shared mesh verts fixed.
        if not created_faces or iterations <= 0:
            return

        # Vertices on edges belonging to only one patch face form free borders and must stay pinned.
        edge_use = {}
        created_set = {f for f in created_faces if f.is_valid}
        for f in created_set:
            fv = list(f.verts)
            for idx, v in enumerate(fv):
                key = frozenset((v, fv[(idx + 1) % len(fv)]))
                edge_use[key] = edge_use.get(key, 0) + 1
        border_verts = {v for key, count in edge_use.items() if count == 1 for v in key}

        def _owned_by_patch(v):
            # Reused pre-existing vertices attached to old faces or wire edges must never move.
            return all(f in created_set for f in v.link_faces) and all(e.link_faces for e in v.link_edges)

        interior_verts = {
            v for f in created_set for v in f.verts
            if v.is_valid and v not in pinned_verts and v not in border_verts and _owned_by_patch(v)
        }
        if not interior_verts:
            return

        for _ in range(iterations):
            adj = {v: set() for v in interior_verts}
            for f in created_set:
                if not f.is_valid:
                    continue
                fverts = [v for v in f.verts if v.is_valid]
                count = len(fverts)
                for idx, v in enumerate(fverts):
                    if v in adj:
                        adj[v].add(fverts[(idx - 1) % count])
                        adj[v].add(fverts[(idx + 1) % count])
            next_positions = {
                v: v.co.lerp(sum((nb.co for nb in nbs), Vector((0.0, 0.0, 0.0))) / len(nbs), lamb)
                for v, nbs in adj.items() if nbs
            }
            for v, co in next_positions.items():
                v.co = co

    def _build_bridge_faces(self, verts_a, verts_b, coords_a, coords_b, m_steps, n_steps,
                            origin_co, has_shared_corner, closed_loop=False):
        # Bridge two separate equal-length chains via bmesh.ops.bridge_loops, falling back to grid fill.
        before_faces = set(self.bm.faces)
        edges_a = [e for i in range(m_steps) if (e := self.bm.edges.get((verts_a[i], verts_a[i + 1]))) and e.is_valid]
        edges_b = [e for j in range(n_steps) if (e := self.bm.edges.get((verts_b[j], verts_b[j + 1]))) and e.is_valid]

        # bridge_loops requires two disjoint loops; closed_loop forms a single ring instead.
        if (not has_shared_corner and not closed_loop and len(edges_a) == m_steps
                and len(edges_b) == n_steps and m_steps == n_steps):
            try:
                res = bmesh.ops.bridge_loops(self.bm, edges=edges_a + edges_b)
                bridged = [f for f in res.get("faces", []) if f.is_valid]
                if bridged:
                    return bridged
            except Exception:
                pass

        grid = self._build_grid_matrix(verts_a, verts_b, coords_a, coords_b, m_steps, n_steps, origin_co, has_shared_corner)
        stitch_target = None if (has_shared_corner or m_steps == n_steps) else verts_b
        created = self._emit_grid_faces(grid, stitch_target=stitch_target)
        return created or [f for f in self.bm.faces if f not in before_faces and f.is_valid]

    @staticmethod
    def _map_boundary_nodes_ordered(node_uv, verts_orig, u_targets, v_target, used_tags, v_tol=1e-5):
        # Match boundary vertices in ascending u to Gmsh nodes, prioritizing exact v_target hits.
        # Pre-computing pool ranks before popping prevents rank drift when nodes are claimed.
        node_map = {}
        strict_pool = [(tag, uv) for tag, uv in node_uv.items() if tag not in used_tags and abs(uv[1] - v_target) < v_tol]
        fallback_pool = [(tag, uv) for tag, uv in node_uv.items() if tag not in used_tags and abs(uv[1] - v_target) >= v_tol]
        strict_pool.sort(key=lambda item: item[1][0])
        fallback_pool.sort(key=lambda item: (abs(item[1][1] - v_target), item[1][0]))
        remaining = [(rank, tag, uv) for rank, (tag, uv) in enumerate(strict_pool + fallback_pool)]

        for idx, (v_orig, u_target) in enumerate(zip(verts_orig, u_targets)):
            if not remaining:
                break
            best_pos = min(
                range(len(remaining)),
                key=lambda k: (
                    0 if abs(remaining[k][2][1] - v_target) < v_tol else 1,
                    (remaining[k][2][0] - u_target) ** 2 + (remaining[k][2][1] - v_target) ** 2,
                    abs(remaining[k][0] - idx),
                ),
            )
            _rank, best_tag, _uv = remaining.pop(best_pos)
            used_tags.add(best_tag)
            node_map[best_tag] = v_orig
        return node_map

    def _build_gmsh_blossom_faces(self, verts_a, verts_b, coords_a, coords_b, m_steps, n_steps,
                                  has_shared_corner=False, closed_loop=False):
        # Generate a quad-recombined UV patch via Gmsh Blossom and map it back to 3D via Coons interpolation.
        global _GMSH_SESSION_OWNED, _GMSH_ATEXIT_REGISTERED
        try:
            import gmsh
        except ImportError as exc:
            return [], f"gmsh module not available: {exc}"

        s_a = self._cumulative_arc_lengths(coords_a)
        s_b = self._cumulative_arc_lengths(coords_b)
        curve_a_3d = lambda x: self._sample_polyline_at_s(coords_a, s_a, max(0.0, min(1.0, x)))
        curve_b_3d = lambda y: self._sample_polyline_at_s(coords_b, s_b, max(0.0, min(1.0, y)))
        origin_co = coords_a[0].copy()

        # Determine parametric subdivision density for the free left/right boundaries.
        len_a = sum((coords_a[i + 1] - coords_a[i]).length for i in range(m_steps))
        len_b = sum((coords_b[j + 1] - coords_b[j]).length for j in range(n_steps))
        avg_span = 0.5 * ((coords_a[0] - coords_b[0]).length + (coords_a[-1] - coords_b[-1]).length)
        avg_seg_u = (0.5 * (len_a + len_b)) / max(0.5 * (m_steps + n_steps), 1.0)
        if closed_loop:
            # Ring poles collapse u=0 and u=1 onto single vertices, so keep one segment on each seam.
            side_steps = 1
        else:
            side_steps = max(3, int(round(avg_span / max(avg_seg_u, 1e-5))))
        side_steps_left = side_steps
        side_steps_right = side_steps + (1 if (m_steps + n_steps) % 2 != 0 else 0)
        param_mesh_size = (
            1.0 / max(m_steps, n_steps, 1) if has_shared_corner
            else min(1.0 / max(m_steps, n_steps, 1), 1.0 / max(side_steps_left, side_steps_right, 1))
        )

        # Run Gmsh inside a private model while preserving any pre-existing external session state.
        corner_tags = []
        model_name = f"grid_fill_blossom_uv_{time.time_ns()}"
        model_added = False
        prev_model = None
        prev_options = {}
        try:
            if not gmsh.isInitialized():
                gmsh.initialize(interruptible=False)
                _GMSH_SESSION_OWNED = True
                if not _GMSH_ATEXIT_REGISTERED:
                    atexit.register(self.cleanup_gmsh_atexit)
                    _GMSH_ATEXIT_REGISTERED = True
            else:
                try:
                    prev_model = gmsh.model.getCurrent()
                except Exception:
                    prev_model = None
            for opt_name in _GMSH_OPTION_NAMES:
                try:
                    prev_options[opt_name] = gmsh.option.getNumber(opt_name)
                except Exception:
                    pass

            gmsh.model.add(model_name)
            model_added = True
            gmsh.option.setNumber("General.Verbosity", 0)
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.option.setNumber("General.NumThreads", 1)
            gmsh.option.setNumber("Mesh.MeshSizeMin", param_mesh_size * 0.8)
            gmsh.option.setNumber("Mesh.MeshSizeMax", param_mesh_size * 1.2)
            gmsh.option.setNumber("Mesh.Algorithm", 6)
            gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 1)
            gmsh.option.setNumber("Mesh.RecombineAll", 1)
            gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 0)

            s_b_rev = list(reversed(s_b))
            if has_shared_corner:
                # Shared corner: A on bottom (v=0), B on left (u=0); top and right mirror their subdivisions.
                add_pt = lambda u, v: gmsh.model.geo.addPoint(u, v, 0.0, param_mesh_size)
                pts_bottom = [add_pt(u, 0.0) for u in s_a]
                pts_left = [pts_bottom[0]] + [add_pt(0.0, v) for v in s_b[1:]]
                pts_right = [pts_bottom[-1]] + [add_pt(1.0, v) for v in s_b[1:]]
                pts_top = [pts_left[-1]] + [add_pt(u, 1.0) for u in s_a[1:-1]] + [pts_right[-1]]
                corner_tags = [pts_bottom[0], pts_bottom[-1], pts_left[-1]]

                line = gmsh.model.geo.addLine
                loop_curves = (
                    [line(pts_bottom[i], pts_bottom[i + 1]) for i in range(m_steps)]
                    + [line(pts_right[j], pts_right[j + 1]) for j in range(n_steps)]
                    + [line(pts_top[i + 1], pts_top[i]) for i in reversed(range(m_steps))]
                    + [line(pts_left[j + 1], pts_left[j]) for j in reversed(range(n_steps))]
                )
                for tag in loop_curves:
                    gmsh.model.geo.mesh.setTransfiniteCurve(tag, 2)
            else:
                # Opposite sides: A on bottom (v=0), B reversed on top (v=1), connected by transfinite sides.
                gmsh_pts_a = [gmsh.model.geo.addPoint(u, 0.0, 0.0, param_mesh_size) for u in s_a]
                gmsh_pts_b_rev = [gmsh.model.geo.addPoint(u, 1.0, 0.0, param_mesh_size) for u in s_b_rev]
                corner_tags = [gmsh_pts_a[0], gmsh_pts_a[-1], gmsh_pts_b_rev[0], gmsh_pts_b_rev[-1]]

                curve_a_tags = [gmsh.model.geo.addLine(gmsh_pts_a[i], gmsh_pts_a[i + 1]) for i in range(m_steps)]
                c_right = gmsh.model.geo.addLine(gmsh_pts_a[-1], gmsh_pts_b_rev[0])
                curve_b_tags = [gmsh.model.geo.addLine(gmsh_pts_b_rev[j], gmsh_pts_b_rev[j + 1]) for j in range(n_steps)]
                c_left = gmsh.model.geo.addLine(gmsh_pts_b_rev[-1], gmsh_pts_a[0])

                for tag in curve_a_tags + curve_b_tags:
                    gmsh.model.geo.mesh.setTransfiniteCurve(tag, 2)
                gmsh.model.geo.mesh.setTransfiniteCurve(c_right, side_steps_right + 1)
                gmsh.model.geo.mesh.setTransfiniteCurve(c_left, side_steps_left + 1)
                loop_curves = curve_a_tags + [c_right] + curve_b_tags + [c_left]

            loop_tag = gmsh.model.geo.addCurveLoop(loop_curves)
            surf_tag = gmsh.model.geo.addPlaneSurface([loop_tag])
            gmsh.model.geo.synchronize()
            gmsh.model.mesh.generate(2)

            raw_types, _, _ = gmsh.model.mesh.getElements(dim=2, tag=surf_tag)
            if 3 not in {int(t) for t in raw_types}:
                gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 3)
                gmsh.model.mesh.recombine()

            raw_node_tags, raw_node_coords, _ = gmsh.model.mesh.getNodes(dim=2, tag=surf_tag, includeBoundary=True)
            raw_elem_types, _raw_elem_tags, raw_elem_node_tags = gmsh.model.mesh.getElements(dim=2, tag=surf_tag)

            # Pin corner point nodes directly to their exact BMesh endpoint vertices.
            corner_node_map = {}
            corner_verts = [verts_a[0], verts_a[-1], verts_b[-1], verts_b[0]]
            for c_tag, c_vert in zip(corner_tags, corner_verts):
                try:
                    c_nodes, _, _ = gmsh.model.mesh.getNodes(dim=0, tag=c_tag)
                    if len(c_nodes) > 0:
                        corner_node_map[int(c_nodes[0])] = c_vert
                except Exception:
                    pass

            node_tags = [int(t) for t in raw_node_tags]
            node_coords = [float(c) for c in raw_node_coords]
            elem_types = [int(et) for et in raw_elem_types]
            elem_node_tags = [[int(n) for n in arr] for arr in raw_elem_node_tags]
        except Exception as exc:
            return [], f"Gmsh execution failed: {exc}"
        finally:
            self._restore_gmsh_state(gmsh, model_name if model_added else None, prev_model, prev_options)

        # Map corner nodes, interior boundary nodes, and finally lift interior UV nodes back into 3D.
        node_uv = {
            tag: (max(0.0, min(1.0, node_coords[3 * idx])), max(0.0, min(1.0, node_coords[3 * idx + 1])))
            for idx, tag in enumerate(node_tags)
        }
        used_tags = set()
        node_map = {}
        for c_tag, c_vert in corner_node_map.items():
            if c_tag in node_uv:
                node_map[c_tag] = c_vert
                used_tags.add(c_tag)

        node_map.update(self._map_boundary_nodes_ordered(node_uv, verts_a[1:-1], s_a[1:-1], 0.0, used_tags))
        if has_shared_corner:
            # Side B lies along u=0; swapping (u, v) reuses the same boundary mapper.
            node_vu = {tag: (uv[1], uv[0]) for tag, uv in node_uv.items()}
            node_map.update(self._map_boundary_nodes_ordered(node_vu, verts_b[1:-1], s_b[1:-1], 0.0, used_tags))
        else:
            node_map.update(self._map_boundary_nodes_ordered(node_uv, verts_b[1:-1], s_b[1:-1], 1.0, used_tags))

        for tag, (u, v) in node_uv.items():
            if tag not in node_map:
                co_3d = (
                    self._coons_point(u, v, curve_a_3d, curve_b_3d, origin_co) if has_shared_corner
                    else self._separate_coons_point(u, v, curve_a_3d, curve_b_3d)
                )
                node_map[tag] = self._get_or_create_vert(co_3d)

        # Emit quads (type 3) and triangles (type 2), then gently relax interior vertices.
        created_faces = []
        for etype, enodes in zip(elem_types, elem_node_tags):
            step = 4 if etype == 3 else (3 if etype == 2 else 0)
            if step == 0 or not enodes:
                continue
            for k in range(0, len(enodes) - (len(enodes) % step), step):
                face_verts = [node_map.get(enodes[k + r]) for r in range(step)]
                if all(fv is not None and fv.is_valid for fv in face_verts):
                    face = self._safe_new_face(face_verts)
                    if face is not None:
                        created_faces.append(face)

        self._relax_interior_vertices_laplacian(created_faces, set(verts_a) | set(verts_b), iterations=6, lamb=0.4)
        return [f for f in created_faces if f.is_valid], None

    # --- Public entry point ---

    def build(self, side_a_edges, side_b_edges, common_key=None, fill_mode='GRID', closed_loop=False):
        # Build the requested surface patch between side_a_edges and side_b_edges.
        # Returns (face_count, error_message, quad_count, tri_count, ngon_count).
        try:
            has_shared_corner = common_key is not None and not closed_loop
            if has_shared_corner:
                verts_a = self._order_chain_from_key(side_a_edges, common_key)
                verts_b = self._order_chain_from_key(side_b_edges, common_key)
            else:
                verts_a, verts_b = self._order_chains_by_closest_endpoints(side_a_edges, side_b_edges)

            m_steps, n_steps = len(verts_a) - 1, len(verts_b) - 1
            if m_steps < 1 or n_steps < 1:
                return 0, "Can not fill the grid", 0, 0, 0

            # Weld coincident ends before any vertex lookup touches the lazy spatial index.
            self._weld_coincident_chain_ends(verts_a, verts_b, has_shared_corner, closed_loop)
            coords_a = [v.co.copy() for v in verts_a]
            coords_b = [v.co.copy() for v in verts_b]
            origin_co = coords_a[0].copy()
            pinned_verts = set(verts_a) | set(verts_b)
            created_faces = []

            if fill_mode == 'GMSH_BLOSSOM':
                created_faces, gmsh_err = self._build_gmsh_blossom_faces(
                    verts_a, verts_b, coords_a, coords_b, m_steps, n_steps,
                    has_shared_corner=has_shared_corner, closed_loop=closed_loop,
                )
                if gmsh_err is not None:
                    return 0, gmsh_err, 0, 0, 0

            elif fill_mode == 'FACE':
                if has_shared_corner:
                    perimeter = list(verts_a) + list(reversed(verts_b[1:]))
                else:
                    same_ends = verts_a[0] == verts_b[0] and verts_a[-1] == verts_b[-1]
                    perimeter = (
                        list(verts_a) + list(reversed(verts_b[1:-1]))
                        if (same_ends and len(verts_b) > 2)
                        else list(verts_a) + list(reversed(verts_b))
                    )
                face = self._safe_new_face(perimeter)
                if face is not None:
                    created_faces.append(face)

            elif fill_mode == 'BRIDGE':
                created_faces = self._build_bridge_faces(
                    verts_a, verts_b, coords_a, coords_b, m_steps, n_steps,
                    origin_co, has_shared_corner, closed_loop=closed_loop,
                )

            elif fill_mode == 'ARC_LENGTH':
                # Blend arc-length parameter from A toward B across rows so the final row meets verts_b smoothly.
                created_faces = self._build_param_grid_faces(
                    verts_a, verts_b, coords_a, coords_b, has_shared_corner,
                    equal_fn=lambda i, vf, s_a, s_b, _ca, cb: coords_a[i].lerp(cb(s_a[i] + (s_b[i] - s_a[i]) * vf), vf),
                    uneven_fn=lambda i, vf, s_a, _ca, cb: coords_a[i].lerp(cb(s_a[i]), vf),
                )

            elif fill_mode == 'COONS':
                created_faces = self._build_param_grid_faces(
                    verts_a, verts_b, coords_a, coords_b, has_shared_corner,
                    equal_fn=lambda i, vf, s_a, s_b, ca, cb: self._separate_coons_point(s_a[i] + (s_b[i] - s_a[i]) * vf, vf, ca, cb),
                    uneven_fn=lambda i, vf, s_a, ca, cb: self._separate_coons_point(s_a[i], vf, ca, cb),
                )

            elif fill_mode == 'ADVANCING_FRONT':
                created_faces = self._build_param_grid_faces(
                    verts_a, verts_b, coords_a, coords_b, has_shared_corner,
                    equal_fn=lambda i, vf, _s_a, _s_b, _ca, _cb: coords_a[i].lerp(coords_b[i], vf),
                    uneven_fn=lambda i, vf, s_a, _ca, cb: coords_a[i].lerp(cb(s_a[i]), vf),
                )

            else:
                # Handles both GRID and LAPLACIAN; LAPLACIAN runs interior smoothing after grid emission.
                grid = self._build_grid_matrix(
                    verts_a, verts_b, coords_a, coords_b, m_steps, n_steps, origin_co, has_shared_corner
                )
                stitch_target = None if (has_shared_corner or m_steps == n_steps) else verts_b
                created_faces = self._emit_grid_faces(grid, stitch_target=stitch_target)
                if fill_mode == 'LAPLACIAN':
                    self._relax_interior_vertices_laplacian(created_faces, pinned_verts, iterations=8, lamb=0.5)

            valid_faces = [f for f in created_faces if f.is_valid]
            if valid_faces:
                self.bm.normal_update()
                try:
                    bmesh.ops.recalc_face_normals(self.bm, faces=valid_faces)
                except Exception:
                    pass
                # Leave only the newly created faces selected in Face mode.
                self._deselect_all(self.bm)
                self.bm.select_mode = {'FACE'}
                for f in valid_faces:
                    if f.is_valid:
                        f.select = True
                self.bm.select_flush_mode()

            final_faces = [f for f in valid_faces if f.is_valid]
            quads, tris, ngons = self._count_face_types(final_faces)
            return len(final_faces), None, quads, tris, ngons
        finally:
            self._index.discard_unused_vertices()


# =============================================================================
# Modal operator & workspace tool
# =============================================================================

class MCAQUADTOOLS_OT_grid_fill(bpy.types.Operator):
    # Select two single edge chains and build a surface between them.
    bl_idname = OPERATOR_IDNAME
    bl_label = "Grid Fill"
    bl_options = {'REGISTER', 'UNDO'}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._reset_instance_state()

    def _reset_instance_state(self):
        self._step = 1
        self._side_a_count = 0
        self._side_b_count = 0
        self._side_a_coord_keys = []
        self._side_b_coord_keys = []
        self._side_a_edge_indices = []
        self._side_b_edge_indices = []
        self._side_a_segments = []
        self._side_b_segments = []
        self._side_a_endpoint_coords = set()
        self._side_b_endpoint_coords = set()
        self._initial_selected_keys = []
        self._initial_selected_indices = []
        self._prev_select_mode = None
        self._target_obj = None
        self._is_painting = False
        self._started_from_tool = False
        self._pointer_inside = False

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return context.mode == 'EDIT_MESH' and obj is not None and obj.type == 'MESH'

    # --- Operator-private static helpers ---

    @staticmethod
    def _object_exists(obj):
        # Return True if obj is still alive in bpy.data.objects.
        if obj is None:
            return False
        try:
            return obj.name in bpy.data.objects
        except ReferenceError:
            return False

    @staticmethod
    def _try_set_select_mode(context, mode_tuple):
        # Safely update tool_settings.mesh_select_mode.
        try:
            context.tool_settings.mesh_select_mode = mode_tuple
        except Exception:
            pass

    @staticmethod
    def _set_edge_selection(bm, edges=()):
        # Switch BMesh selection mode to EDGE, clear all edges, select edges, and flush.
        bm.select_mode = {'EDGE'}
        for e in bm.edges:
            if e.is_valid:
                e.select = False
        for e in edges:
            if e.is_valid:
                e.select = True
        bm.select_flush_mode()

    @staticmethod
    def _edge_coord_pair_key(edge):
        # Return a canonical sorted tuple of quantized endpoint keys for edge.
        k0, k1 = _coord_key(edge.verts[0]), _coord_key(edge.verts[1])
        return (k0, k1) if k0 <= k1 else (k1, k0)

    @classmethod
    def _extract_edge_coord_keys(cls, edges):
        return [cls._edge_coord_pair_key(e) for e in edges if e.is_valid]

    @staticmethod
    def _extract_edge_indices(bm, edges):
        bm.edges.index_update()
        return [e.index for e in edges if e.is_valid]

    @staticmethod
    def _extract_edge_world_segments(obj, edges):
        mw = obj.matrix_world
        return [(mw @ e.verts[0].co.copy(), mw @ e.verts[1].co.copy()) for e in edges if e.is_valid]

    @staticmethod
    def _extract_chain_endpoint_keys(edges):
        vert_degree = {}
        for e in edges:
            if not e.is_valid:
                continue
            for v in e.verts:
                vert_degree[v] = vert_degree.get(v, 0) + 1
        return {_coord_key(v) for v, deg in vert_degree.items() if deg == 1}

    @classmethod
    def _capture_side_data(cls, bm, obj, edges):
        # Snapshot count, coordinate keys, indices, world segments, and endpoint keys for a confirmed side.
        return (
            len(edges),
            cls._extract_edge_coord_keys(edges),
            cls._extract_edge_indices(bm, edges),
            cls._extract_edge_world_segments(obj, edges),
            cls._extract_chain_endpoint_keys(edges),
        )

    @classmethod
    def _group_edges_by_coord_key(cls, bm):
        groups = {}
        for e in bm.edges:
            if e.is_valid:
                groups.setdefault(cls._edge_coord_pair_key(e), []).append(e)
        return groups

    @classmethod
    def _match_edges_by_coord_keys(cls, bm, coord_keys, fallback_edges=None, require_all=False,
                                    edge_indices=None, prefer_selected=True):
        # Re-identify previously recorded edges across BMesh edits and coincident split seams.
        # Uses recorded edge_indices first when the key still agrees; otherwise breaks ties among
        # coincident edges by prefer_selected.
        bm.edges.ensure_lookup_table()
        n_edges = len(bm.edges)
        groups = None
        matched = []
        seen = set()
        missing = False
        for pos, key in enumerate(coord_keys):
            edge = None
            if edge_indices is not None and pos < len(edge_indices):
                idx = edge_indices[pos]
                if 0 <= idx < n_edges:
                    cand = bm.edges[idx]
                    if cand.is_valid and cand not in seen and cls._edge_coord_pair_key(cand) == key:
                        edge = cand
            if edge is None:
                if groups is None:
                    groups = cls._group_edges_by_coord_key(bm)
                free = [c for c in groups.get(key, ()) if c not in seen]
                if not free:
                    if not groups.get(key):
                        missing = True
                    continue
                edge = next((c for c in free if c.select == prefer_selected), free[0])
            seen.add(edge)
            matched.append(edge)

        if matched and not (require_all and missing):
            return matched
        return [e for e in fallback_edges if e.is_valid] if fallback_edges else []

    @staticmethod
    def _validate_single_chain(edges):
        # Return True iff edges form one connected open chain without branches, loops, or self-loops.
        if not edges:
            return False
        adj = {}
        for e in edges:
            if not e.is_valid or e.verts[0] == e.verts[1]:
                return False
            adj.setdefault(e.verts[0], set()).add(e.verts[1])
            adj.setdefault(e.verts[1], set()).add(e.verts[0])
        if any(len(neighbors) > 2 for neighbors in adj.values()):
            return False
        endpoints = [v for v, neighbors in adj.items() if len(neighbors) == 1]
        if not (len(endpoints) == 2 and len(adj) == len(edges) + 1):
            return False
        # Verify single connectivity via DFS from one endpoint.
        visited = {endpoints[0]}
        stack = [endpoints[0]]
        while stack:
            curr = stack.pop()
            for nxt in adj.get(curr, ()):
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        return len(visited) == len(adj)

    @staticmethod
    def _get_sharp_corner_tolerance_deg(context):
        scene = context.scene
        if scene is not None and hasattr(scene, "grid_fill_sharp_corner_angle"):
            return math.degrees(float(scene.grid_fill_sharp_corner_angle))
        return 45.0

    @staticmethod
    def _get_fill_mode(context):
        scene = context.scene
        if scene is not None and hasattr(scene, "grid_fill_fill_mode"):
            mode = scene.grid_fill_fill_mode
            return 'GRID' if (mode == 'GMSH_BLOSSOM' and not _is_gmsh_available()) else mode
        return 'GRID'

    @staticmethod
    def _is_inside_region(context, event):
        region = context.region
        return region is not None and 0 <= event.mouse_region_x <= region.width and 0 <= event.mouse_region_y <= region.height

    @staticmethod
    def _region_center_2d(context):
        region = context.region
        return Vector((region.width * 0.5, region.height * 0.5)) if region else Vector((0.0, 0.0))

    @staticmethod
    def _set_overlay_segments(segment_lists):
        global _OVERLAY_SEGMENTS
        _OVERLAY_SEGMENTS = [(p1.copy(), p2.copy()) for segs in segment_lists for p1, p2 in segs]

    @staticmethod
    def _draw_statusbar_hints(header, _context):
        # Render step status, hotkeys, and brush size in the Blender status bar while active.
        if not _MODAL_RUNNING:
            return
        row = header.layout.row(align=True)
        step_txt = "Side A (1/3)" if _ACTIVE_STEP == 1 else ("Side B (2/3)" if _ACTIVE_STEP == 2 else "Results (3/3)")
        items = (
            (step_txt, 'NONE', 1.0),
            ("Exit", 'EVENT_ESC', 1.0),
            ("Confirm", 'EVENT_RETURN', 2.0),
            ("Select", 'MOUSE_LMB', 1.0),
            ("", 'EVENT_ALT', 1.0),
            ("De-Select", 'MOUSE_LMB', 1.0),
            ("Rotate / Zoom", 'MOUSE_MMB', 1.0),
            ("[ / ] Brush Size", 'EVENT_LEFTBRACKET', 1.0),
            (f"Current Size: {int(round(_BRUSH_RADIUS_PX))} px", 'NONE', 0.0),
        )
        for text, icon, sep in items:
            row.label(text=text, icon=icon)
            if sep:
                row.separator(factor=sep)

    def _report_step3_surface_result(self, fill_mode, face_count, quad_count, tri_count, m_count, n_count, ngons_count):
        # Report created face statistics to Blender's info/warning bar.
        mode_label = _FILL_MODE_LABELS.get(fill_mode, fill_mode)
        base_msg = (
            f"{face_count} faces were created. Quads: {quad_count}, Tris: {tri_count}, "
            f"N-gons: {ngons_count}. Mode: {mode_label}, M={m_count}, N={n_count}."
        )
        if tri_count == 0 and ngons_count == 0:
            self.report({'INFO'}, base_msg)
        else:
            warnings = []
            if tri_count > 0:
                warnings.append("Triangular faces were created !")
            if ngons_count > 0:
                warnings.append("N-gon faces were created !")
            self.report({'WARNING'}, f"{base_msg} {' '.join(warnings)}")

    # --- Modal state management ---

    def _update_step_prompts(self, context, announce=True):
        global _ACTIVE_STEP
        _ACTIVE_STEP = self._step
        msg = "Select the first side" if self._step == 1 else ("Select the second side" if self._step == 2 else "Building surface...")

        for ws in bpy.data.workspaces:
            try:
                ws.status_text_set(self._draw_statusbar_hints)
            except Exception:
                pass
        window = getattr(context, "window", None)
        screen = getattr(window, "screen", None) if window is not None else None
        if screen is not None:
            for area in screen.areas:
                if area.type in {'VIEW_3D', 'STATUSBAR'}:
                    for region in area.regions:
                        if region.type in {'HEADER', 'WINDOW'}:
                            region.tag_redraw()
        if announce:
            self.report({'INFO'}, msg)

    def _adjust_brush_radius(self, context, delta_px):
        global _BRUSH_RADIUS_PX
        new_radius = max(_BRUSH_MIN_RADIUS_PX, min(_BRUSH_MAX_RADIUS_PX, _BRUSH_RADIUS_PX + delta_px))
        if new_radius != _BRUSH_RADIUS_PX:
            _BRUSH_RADIUS_PX = new_radius
            # Update status bar readout silently without spamming info reports.
            self._update_step_prompts(context, announce=False)
            if getattr(context, "area", None):
                context.area.tag_redraw()

    def _update_brush_cursor(self, context, event, force_show=False):
        global _BRUSH_ACTIVE, _BRUSH_CENTER_2D, _BRUSH_AREA_POINTER, _BRUSH_REGION_POINTER
        area = getattr(context, "area", None)
        region = getattr(context, "region", None)
        if self._step in (1, 2):
            _BRUSH_ACTIVE = True
            _BRUSH_AREA_POINTER = area.as_pointer() if area is not None else None
            _BRUSH_REGION_POINTER = region.as_pointer() if region is not None else None
            if event is not None and self._is_inside_region(context, event):
                _BRUSH_CENTER_2D = Vector((event.mouse_region_x, event.mouse_region_y))
            elif force_show or (event is None and _BRUSH_CENTER_2D is None):
                _BRUSH_CENTER_2D = self._region_center_2d(context)
            elif event is not None:
                # Hide circle while pointer hovers over another region or Quad View pane.
                _BRUSH_CENTER_2D = None
        else:
            _BRUSH_ACTIVE = False
            _BRUSH_CENTER_2D = None
            _BRUSH_AREA_POINTER = None
            _BRUSH_REGION_POINTER = None
        if area is not None:
            area.tag_redraw()

    def _enter_step(self, context, step_num, event=None, force_show=False):
        self._step = step_num
        self._is_painting = False
        if getattr(context, "mode", None) == 'EDIT_MESH' and getattr(context, "tool_settings", None):
            self._try_set_select_mode(context, (False, True, False))
        window = getattr(context, "window", None)
        if window is not None:
            try:
                window.cursor_modal_set('PAINT_BRUSH')
            except Exception:
                pass
        self._update_step_prompts(context)
        self._update_brush_cursor(context, event, force_show=force_show)

    def _resolve_side_a_edges(self, bm):
        # Return exact Side A BMEdges pinned by index so coincident seam edges stay distinct.
        return frozenset(
            self._match_edges_by_coord_keys(
                bm, self._side_a_coord_keys, edge_indices=self._side_a_edge_indices, prefer_selected=False
            )
        )

    def _paint_under_cursor(self, context, event, obj, bm, deselect=False):
        # Add smooth chain-extending edges or erase selected edges inside the current brush circle.
        if not self._is_inside_region(context, event):
            return False

        excluded_edges = self._resolve_side_a_edges(bm) if (not deselect and self._step == 2) else frozenset()
        selected_edges, candidates = _BrushPicker.collect_brush_edges(
            context, event, obj, bm, _BRUSH_RADIUS_PX, erase=deselect, excluded_edges=excluded_edges
        )

        changed = False
        if deselect:
            for _dist, edge in candidates:
                edge.select = False
                changed = True
        elif candidates:
            mw = obj.matrix_world
            max_bend_deg = self._get_sharp_corner_tolerance_deg(context)
            graph = _ChainGraph(selected_edges)
            for _ in range(_MAX_PAINT_EDGES_PER_EVENT):
                pos = graph.find_next_smooth_edge(candidates, mw, max_bend_deg)
                if pos is None:
                    break
                _dist, next_edge = candidates.pop(pos)
                next_edge.select = True
                graph.add(next_edge)
                changed = True

        if changed:
            bm.select_mode = {'EDGE'}
            bm.select_flush_mode()
            bmesh.update_edit_mesh(obj.data)
            if getattr(context, "area", None):
                context.area.tag_redraw()
        return changed

    def _restore_initial_selection(self, context):
        # Restore the edge selection that existed before the operator was invoked.
        obj = self._target_obj
        if not self._object_exists(obj):
            return
        if getattr(context, "mode", None) != 'EDIT_MESH' or getattr(obj, "mode", None) != 'EDIT':
            return
        me = obj.data
        if me is None or not me.is_editmode:
            return
        bm = bmesh.from_edit_mesh(me)
        restored = (
            self._match_edges_by_coord_keys(
                bm, self._initial_selected_keys,
                edge_indices=self._initial_selected_indices, prefer_selected=False,
            )
            if self._initial_selected_keys else ()
        )
        self._set_edge_selection(bm, restored)
        bmesh.update_edit_mesh(me)

    def _cleanup(self, context, restore_mode=True, cancelled=False):
        # Reset global flags, overlay, caches, cursor, status bar, and optionally restore selection/mode.
        global _MODAL_RUNNING, _FORCE_EXIT_MODAL, _ACTIVE_STEP
        _MODAL_RUNNING = False
        _FORCE_EXIT_MODAL = False
        _ACTIVE_STEP = 0
        if cancelled:
            try:
                self._restore_initial_selection(context)
            except Exception:
                pass
        _reset_tolerances()  # After selection restore, which still needs this mesh's scale.
        self._is_painting = False
        _clear_overlay()
        _BVHCache.clear()
        window = getattr(context, "window", None)
        _reset_cursor_and_status(windows=(window,) if window is not None else ())
        if restore_mode and self._prev_select_mode is not None and getattr(context, "mode", None) == 'EDIT_MESH':
            self._try_set_select_mode(context, self._prev_select_mode)
        if getattr(context, "area", None):
            context.area.tag_redraw()

    def cancel(self, context):
        # Called when Blender removes a running modal externally (e.g. file load or window close).
        self._cleanup(context, cancelled=True)

    # --- Operator execution entry points ---

    def invoke(self, context, event):
        global _MODAL_RUNNING, _FORCE_EXIT_MODAL, _LAST_SEEN_TOOL_ID
        if _MODAL_RUNNING:
            return {'CANCELLED'}
        if context.space_data is None or context.space_data.type != 'VIEW_3D':
            self.report({'WARNING'}, "Run this tool from a 3D Viewport")
            return {'CANCELLED'}
        obj = context.active_object
        if context.mode != 'EDIT_MESH' or obj is None or obj.type != 'MESH':
            self.report({'WARNING'}, "Switch to Mesh Edit Mode first")
            return {'CANCELLED'}

        self._reset_instance_state()
        _MODAL_RUNNING = True
        _FORCE_EXIT_MODAL = False
        try:
            _LAST_SEEN_TOOL_ID = _get_active_view3d_tool_id(context)
            self._started_from_tool = _LAST_SEEN_TOOL_ID == MCAQUADTOOLS_TL_grid_fill.bl_idname
            _BVHCache.clear()
            self._target_obj = obj
            self._prev_select_mode = tuple(context.tool_settings.mesh_select_mode)
            _configure_tolerances(_local_bbox_diag(obj))

            me = obj.data
            bm = bmesh.from_edit_mesh(me)
            prev_selected = [e for e in bm.edges if e.is_valid and e.select]
            self._initial_selected_keys = self._extract_edge_coord_keys(prev_selected)
            self._initial_selected_indices = self._extract_edge_indices(bm, prev_selected)

            self._set_edge_selection(bm)
            bmesh.update_edit_mesh(me)
            _clear_overlay()
            self._enter_step(context, 1, event=event, force_show=True)

            # Begin painting immediately only when triggered from the toolbar tool's LMB-press keymap.
            if (
                self._started_from_tool
                and event is not None
                and event.type == 'LEFTMOUSE'
                and event.value == 'PRESS'
                and self._is_inside_region(context, event)
            ):
                bm = bmesh.from_edit_mesh(me)
                self._is_painting = True
                self._paint_under_cursor(context, event, obj, bm, deselect=bool(event.alt))

            context.window_manager.modal_handler_add(self)
        except Exception as exc:
            # Always clean up on setup failure so _MODAL_RUNNING does not lock the tool permanently.
            self._cleanup(context, cancelled=True)
            self.report({'ERROR'}, f"Could not start Two Sides tool: {exc}")
            return {'CANCELLED'}
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        try:
            if _FORCE_EXIT_MODAL:
                self._cleanup(context, cancelled=True)
                return {'CANCELLED', 'PASS_THROUGH'}

            obj = self._target_obj
            if not self._object_exists(obj) or getattr(context, "mode", None) != 'EDIT_MESH':
                self._cleanup(context, cancelled=True)
                return {'CANCELLED'}

            # Immediately hand LMB clicks to a newly selected toolbar tool without waiting for the timer.
            if event.type == 'LEFTMOUSE' and event.value == 'PRESS' and self._started_from_tool:
                active_tool = _get_active_view3d_tool_id(context)
                if active_tool is not None and active_tool != MCAQUADTOOLS_TL_grid_fill.bl_idname:
                    self._cleanup(context, cancelled=True)
                    return {'CANCELLED', 'PASS_THROUGH'}

            if event.type in {'RIGHTMOUSE', 'MIDDLEMOUSE', 'WHEELUPMOUSE', 'WHEELDOWNMOUSE', 'TRACKPADPAN', 'TRACKPADZOOM', 'NDOF_MOTION'}:
                if event.type == 'RIGHTMOUSE':
                    self._is_painting = False
                return {'PASS_THROUGH'}

            if event.type == 'ESC' and event.value == 'PRESS':
                self._cleanup(context, cancelled=True)
                self.report({'INFO'}, "Exited Two Sides tool")
                return {'CANCELLED'}

            # Exit cleanly on Undo/Redo so mesh history never diverges from tracked Side A / overlay state.
            if event.type in {'Z', 'Y'} and event.value == 'PRESS' and (event.ctrl or event.oskey):
                self._cleanup(context, cancelled=False)
                return {'CANCELLED', 'PASS_THROUGH'}

            if self._step in (1, 2):
                if event.type == 'LEFT_BRACKET' and event.value == 'PRESS':
                    self._adjust_brush_radius(context, -_BRUSH_STEP_PX)
                    return {'RUNNING_MODAL'}
                if event.type == 'RIGHT_BRACKET' and event.value == 'PRESS':
                    self._adjust_brush_radius(context, _BRUSH_STEP_PX)
                    return {'RUNNING_MODAL'}

                if event.type == 'MOUSEMOVE':
                    inside = self._is_inside_region(context, event)
                    if inside and not self._pointer_inside:
                        # Mesh may have changed while the cursor visited menus, popups, or other editors.
                        _BVHCache.clear()
                    self._pointer_inside = inside
                    self._update_brush_cursor(context, event)
                    if self._is_painting:
                        bm = bmesh.from_edit_mesh(obj.data)
                        self._paint_under_cursor(context, event, obj, bm, deselect=bool(event.alt))
                        return {'RUNNING_MODAL'}
                    return {'PASS_THROUGH'}

                if event.type == 'LEFTMOUSE':
                    self._update_brush_cursor(context, event)
                    if event.value == 'PRESS' and self._is_inside_region(context, event):
                        bm = bmesh.from_edit_mesh(obj.data)
                        self._is_painting = True
                        self._paint_under_cursor(context, event, obj, bm, deselect=bool(event.alt))
                        return {'RUNNING_MODAL'}
                    if event.value == 'RELEASE' and self._is_painting:
                        self._is_painting = False
                        return {'RUNNING_MODAL'}

            # Confirm current step on Enter: Step 1 stores Side A, Step 2 validates Side B and builds surface.
            if event.type in {'RET', 'NUMPAD_ENTER'} and event.value == 'PRESS':
                self._is_painting = False
                me = obj.data
                bm = bmesh.from_edit_mesh(me)
                selected_edges = [e for e in bm.edges if e.is_valid and e.select]

                if self._step == 1:
                    if not self._validate_single_chain(selected_edges):
                        self.report({'WARNING'}, "Edges must be a single open chain. Fix the selection and press Enter again")
                        return {'RUNNING_MODAL'}

                    (
                        self._side_a_count,
                        self._side_a_coord_keys,
                        self._side_a_edge_indices,
                        self._side_a_segments,
                        self._side_a_endpoint_coords,
                    ) = self._capture_side_data(bm, obj, selected_edges)
                    self._set_overlay_segments([self._side_a_segments])
                    self._set_edge_selection(bm)
                    bmesh.update_edit_mesh(me)
                    self._enter_step(context, 2, event=event, force_show=True)
                    return {'RUNNING_MODAL'}

                if self._step == 2:
                    # Exclude exact Side A edges by identity while keeping coincident edges across unwelded seams.
                    side_a_edge_set = self._resolve_side_a_edges(bm)
                    selected_edges = [e for e in selected_edges if e not in side_a_edge_set]
                    if not self._validate_single_chain(selected_edges):
                        self.report({'WARNING'}, "Edges must be a single open chain. Fix the selection and press Enter again")
                        return {'RUNNING_MODAL'}

                    (
                        self._side_b_count,
                        self._side_b_coord_keys,
                        self._side_b_edge_indices,
                        self._side_b_segments,
                        self._side_b_endpoint_coords,
                    ) = self._capture_side_data(bm, obj, selected_edges)
                    self._set_overlay_segments([self._side_a_segments, self._side_b_segments])
                    self._enter_step(context, 3, event=event)

                    common_endpoints = self._side_a_endpoint_coords & self._side_b_endpoint_coords
                    closed_loop = len(common_endpoints) >= 2
                    common_key = next(iter(common_endpoints)) if len(common_endpoints) == 1 else None

                    side_a_edges = self._match_edges_by_coord_keys(
                        bm, self._side_a_coord_keys, require_all=True,
                        edge_indices=self._side_a_edge_indices, prefer_selected=False,
                    )
                    side_b_edges = self._match_edges_by_coord_keys(
                        bm, self._side_b_coord_keys, fallback_edges=selected_edges, require_all=True,
                        edge_indices=self._side_b_edge_indices, prefer_selected=True,
                    )
                    if not side_a_edges or not side_b_edges:
                        self._cleanup(context, cancelled=True)
                        self.report({'ERROR'}, "Side A or Side B no longer matches the mesh, start again")
                        return {'CANCELLED'}

                    fill_mode = self._get_fill_mode(context)
                    face_count, err_msg, quad_count, tri_count, ngons_count = _SurfaceBuilder(bm).build(
                        side_a_edges, side_b_edges, common_key, fill_mode=fill_mode, closed_loop=closed_loop
                    )
                    if err_msg is not None:
                        bmesh.update_edit_mesh(me)
                        self._cleanup(context, cancelled=True)
                        self.report({'ERROR'}, err_msg)
                        return {'CANCELLED'}

                    bm.verts.index_update()
                    bm.edges.index_update()
                    bm.faces.index_update()

                    if face_count == 0:
                        bmesh.update_edit_mesh(me)
                        self._cleanup(context, cancelled=True)
                        self.report({'WARNING'}, "No faces were created: the area between the two sides is already filled or the faces would be degenerate")
                        return {'CANCELLED'}

                    # Sync tool settings to Face mode so they match the selected newly built faces.
                    self._try_set_select_mode(context, (False, False, True))
                    bmesh.update_edit_mesh(me)
                    m_count, n_count = self._side_a_count, self._side_b_count
                    self._cleanup(context, restore_mode=False, cancelled=False)
                    self._report_step3_surface_result(fill_mode, face_count, quad_count, tri_count, m_count, n_count, ngons_count)
                    return {'FINISHED'}

            if event.value == 'PRESS':
                _BVHCache.clear()  # Shortcuts like H (hide) can change occlusion visibility.
            return {'PASS_THROUGH'}
        except Exception as exc:
            self._cleanup(context, cancelled=True)
            self.report({'ERROR'}, f"Two Sides tool aborted: {exc}")
            return {'CANCELLED'}


class MCAQUADTOOLS_TL_grid_fill(bpy.types.WorkSpaceTool):
    bl_space_type = 'VIEW_3D'
    bl_context_mode = 'EDIT_MESH'
    bl_idname = TOOL_IDNAME
    bl_label = "Grid Fill"
    bl_description = "A tool creating grid between two chains of edges"
    bl_widget = None
    bl_icon = "ops.curve.pen"
    bl_keymap = (
        ("mcaquadtools.grid_fill", {"type": 'LEFTMOUSE', "value": 'PRESS'}, None),
    )

    @staticmethod
    def draw_settings(context, layout, tool):
        if context.scene is not None:
            if hasattr(context.scene, "grid_fill_fill_mode"):
                layout.prop(context.scene, "grid_fill_fill_mode", text="Fill Mode")
            if hasattr(context.scene, "grid_fill_sharp_corner_angle"):
                layout.prop(context.scene, "grid_fill_sharp_corner_angle", text="Corner Tolerance")


# =============================================================================
# Registration & Text Editor reload support
# =============================================================================

def _unregister_previous_run():
    # Invoke unregister() from an earlier Text Editor execution so handlers and timers do not stack.
    try:
        previous = bpy.app.driver_namespace.get(_REGISTRY_KEY)
        if previous is not None and previous is not unregister:
            previous()
    except Exception:
        pass


def register():
    # Register scene properties, operator, toolbar tool, draw handlers, and tool-watcher timer.
    global _VIEW_DRAW_HANDLER, _PIXEL_DRAW_HANDLER, _TOOL_REGISTRATION_INFO, _TIMER_REGISTERED
    _unregister_previous_run()
    unregister()

    fill_mode_items = list(_FILL_MODE_ITEMS if _is_gmsh_available() else _FILL_MODE_ITEMS[:-1])
    bpy.types.Scene.grid_fill_fill_mode = bpy.props.EnumProperty(
        name="Fill Mode",
        description="How to construct geometry between Side A and Side B",
        items=fill_mode_items,
        default='GRID',
    )
    bpy.types.Scene.grid_fill_sharp_corner_angle = bpy.props.FloatProperty(
        name="Corner Tolerance",
        description="Maximum corner bend angle allowed from continuing straight before treating as a sharp corner",
        default=math.radians(45.0),
        min=0.0,
        max=math.radians(179.0),
        unit='ROTATION',
    )

    bpy.utils.register_class(MCAQUADTOOLS_OT_grid_fill)
    bpy.utils.register_tool(MCAQUADTOOLS_TL_grid_fill, after=tool_quad_pen.TOOL_IDNAME, separator=False, group=False)
    _TOOL_REGISTRATION_INFO = True

    if _VIEW_DRAW_HANDLER is None:
        _VIEW_DRAW_HANDLER = bpy.types.SpaceView3D.draw_handler_add(_draw_green_edges_callback, (), 'WINDOW', 'POST_VIEW')
    if _PIXEL_DRAW_HANDLER is None:
        _PIXEL_DRAW_HANDLER = bpy.types.SpaceView3D.draw_handler_add(_draw_brush_circle_callback, (), 'WINDOW', 'POST_PIXEL')
    if not _TIMER_REGISTERED and not bpy.app.timers.is_registered(_tool_watcher_timer):
        bpy.app.timers.register(_tool_watcher_timer, persistent=True)
        _TIMER_REGISTERED = True
    bpy.app.driver_namespace[_REGISTRY_KEY] = unregister


def unregister():
    # Unregister all timers, tools, draw handlers, classes, properties, and reset module state.
    global _VIEW_DRAW_HANDLER, _PIXEL_DRAW_HANDLER, _TOOL_REGISTRATION_INFO, _TIMER_REGISTERED
    global _MODAL_RUNNING, _FORCE_EXIT_MODAL, _LAST_SEEN_TOOL_ID, _ACTIVE_STEP, _POLYLINE_SHADER

    if _MODAL_RUNNING:
        # Running modals are dropped with their operator class and never call _cleanup().
        _reset_cursor_and_status()

    _FORCE_EXIT_MODAL = True
    _MODAL_RUNNING = False
    _ACTIVE_STEP = 0
    _LAST_SEEN_TOOL_ID = None
    _POLYLINE_SHADER = None
    _BVHCache.clear()
    _reset_tolerances()

    if _TIMER_REGISTERED or bpy.app.timers.is_registered(_tool_watcher_timer):
        try:
            bpy.app.timers.unregister(_tool_watcher_timer)
        except Exception:
            pass
        _TIMER_REGISTERED = False

    if _TOOL_REGISTRATION_INFO is not None:
        try:
            bpy.utils.unregister_tool(MCAQUADTOOLS_TL_grid_fill)
        except Exception:
            pass
        _TOOL_REGISTRATION_INFO = None

    for attr_name in ("_PIXEL_DRAW_HANDLER", "_VIEW_DRAW_HANDLER"):
        handler = globals()[attr_name]
        if handler is not None:
            try:
                bpy.types.SpaceView3D.draw_handler_remove(handler, 'WINDOW')
            except ValueError:
                pass
            globals()[attr_name] = None

    _clear_overlay()

    if hasattr(bpy.types, MCAQUADTOOLS_OT_grid_fill.__name__):
        try:
            bpy.utils.unregister_class(MCAQUADTOOLS_OT_grid_fill)
        except RuntimeError:
            pass

    if hasattr(bpy.types, "Scene"):
        for prop_name in ("grid_fill_sharp_corner_angle", "grid_fill_fill_mode"):
            if hasattr(bpy.types.Scene, prop_name):
                try:
                    delattr(bpy.types.Scene, prop_name)
                except AttributeError:
                    pass

    try:
        if bpy.app.driver_namespace.get(_REGISTRY_KEY) is unregister:
            del bpy.app.driver_namespace[_REGISTRY_KEY]
    except Exception:
        pass

#if __name__ == "__main__":
#    register()
