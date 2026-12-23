import math
import bpy
import bmesh
import gpu
from gpu_extras.batch import batch_for_shader
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree
from bpy_extras import view3d_utils
from . import (
    tool_edge_chain_selector
)

# Mesh Slide Relax add-on for Blender 5.0+
# Interactive Edit Mode brush tool integrated into the left T-panel (WorkSpaceTool).
# Mode: Smooth / Relax. Sharp Edges: Pin / Slide.
# Preserves surface volume with a primary surface BVHTree and preserves feature
# edges (Sharp, Seam, Boundary) with an auxiliary edge-segment BVHTree verified
# against exact analytical point-to-segment projection.

bl_info = {
    "name": "Slide Relax",
    "author": "McArcher",
    "version": (1, 0, 0),
    "blender": (5, 0, 0),
    "location": "View3D > Edit Mode > Toolbar (T-Panel) > Slide Relax",
    "description": "Smooth & Relax brush tool preserving volume and feature edges",
    "category": "Mesh",
}

# Set to True to print per-stroke feature-edge diagnostics to the System Console
DEBUG_LOG = False

# Shared identifier constants for tool registration and state checks
TOOL_IDNAME = "mcaquadtools.slide_relax_tool"
OPERATOR_IDNAME = "mcaquadtools.slide_relax_stroke"
GIZMO_IDNAME = "MCAQUADTOOLS_GT_mesh_slide_relax_cursor"
GIZMO_GROUP_IDNAME = "MCAQUADTOOLS_GGT_mesh_slide_relax"

# Visual settings for the 2D brush cursor circle
CIRCLE_SEGMENTS = 64
CIRCLE_LINE_WIDTH = 2.0
SMOOTH_CIRCLE_COLOR = (1.0, 1.0, 1.0, 0.9)
RELAX_CIRCLE_COLOR = (0.35, 0.82, 1.0, 0.9)

# Feature edge classification bitmask flags
FLAG_SHARP = 1
FLAG_SEAM = 2
FLAG_BOUNDARY = 4

# Geometric tolerances in object-local units
MIRROR_TOLERANCE = 1e-4
EPSILON = 1e-6
EPSILON_SQ = 1e-12


# Check whether the active tool in the 3D Viewport is our Slide Relax tool
def _is_slide_relax_tool_active(context):
    if context is None or context.mode != 'EDIT_MESH':
        return False
    workspace = context.workspace
    if workspace is None:
        return False
    try:
        active_tool = workspace.tools.from_space_view3d_mode('EDIT_MESH', create=False)
        return active_tool is not None and active_tool.idname == TOOL_IDNAME
    except (ReferenceError, AttributeError, RuntimeError):
        return False


# Safely tag a stored area for redraw without raising on stale UI pointers
def _safe_tag_redraw(area):
    if area is None:
        return
    try:
        area.tag_redraw()
    except (ReferenceError, RuntimeError):
        pass


# Compute the feature bitmask for a BMesh edge (0 if it is a regular interior edge)
def _edge_feature_mask(edge):
    mask = 0
    if not edge.smooth:
        mask |= FLAG_SHARP
    if edge.seam:
        mask |= FLAG_SEAM
    if edge.is_boundary:
        mask |= FLAG_BOUNDARY
    return mask


# Exact closest point on line segment AB for point P
def _closest_point_on_segment(p, a, b):
    ab = b - a
    ab_len_sq = ab.length_squared
    if ab_len_sq <= EPSILON_SQ:
        return a.copy()
    t = (p - a).dot(ab) / ab_len_sq
    if t <= 0.0:
        return a.copy()
    if t >= 1.0:
        return b.copy()
    return a + ab * t


# Centralized controller for the GPU draw handler and cursor tracking state
class _BrushDrawState:
    def __init__(self):
        self.handler = None
        self.shader = None
        self.mouse_xy = None
        self.active_region_ptr = 0
        self.active_area = None
        self.is_relax = False
        self.is_stroking = False
        self._removal_scheduled = False

    # Lazily create the built-in polyline shader (Vulkan, Metal, and OpenGL safe)
    def get_shader(self):
        if self.shader is None:
            self.shader = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
        return self.shader

    # Register the POST_PIXEL draw callback if it is not already attached
    def ensure_handler(self):
        if bpy.app.background:
            return
        if self.handler is None:
            self.handler = bpy.types.SpaceView3D.draw_handler_add(
                _draw_brush_circle_callback,
                (),
                'WINDOW',
                'POST_PIXEL',
            )

    # Remove the draw callback immediately and clear cached UI references
    def remove_handler(self):
        if self.handler is not None:
            try:
                bpy.types.SpaceView3D.draw_handler_remove(self.handler, 'WINDOW')
            except (ValueError, ReferenceError, RuntimeError):
                pass
            self.handler = None

        old_area = self.active_area
        self.mouse_xy = None
        self.active_region_ptr = 0
        self.active_area = None
        self.is_relax = False
        self.is_stroking = False
        self._removal_scheduled = False
        _safe_tag_redraw(old_area)

    # Defer handler removal to the main timer tick so we never mutate handlers during draw
    def schedule_remove(self):
        if self._removal_scheduled or self.handler is None:
            return
        self._removal_scheduled = True
        bpy.app.timers.register(_deferred_remove_timer, first_interval=0.0)

    # Clear shader reference on add-on unregister
    def reset_resources(self):
        self.remove_handler()
        self.shader = None


_draw_state = _BrushDrawState()


# Timer callback executed outside the draw pass to detach the GPU handler cleanly
def _deferred_remove_timer():
    _draw_state._removal_scheduled = False
    if not _is_slide_relax_tool_active(bpy.context):
        _draw_state.remove_handler()
    return None


# File-load handler to ensure no stale UI references survive scene replacement
def _on_load_pre(_filepath):
    _draw_state.remove_handler()


# POST_PIXEL callback that renders the 2D brush radius circle around the mouse cursor
def _draw_brush_circle_callback():
    context = bpy.context
    if context is None or bpy.app.background:
        return

    # If the tool is no longer active or we left Edit Mode, stop drawing and schedule cleanup
    if not _is_slide_relax_tool_active(context):
        _draw_state.schedule_remove()
        return

    region = context.region
    if region is None or region.type != 'WINDOW':
        return

    # Only draw in the specific 3D viewport region currently under the cursor
    if region.as_pointer() != _draw_state.active_region_ptr:
        return

    if _draw_state.mouse_xy is None:
        return

    cx, cy = _draw_state.mouse_xy
    if cx < 0.0 or cy < 0.0 or cx > region.width or cy > region.height:
        return

    scene = context.scene
    if scene is None or not hasattr(scene, "mesh_slide_relax"):
        return

    settings = scene.mesh_slide_relax
    radius = float(settings.radius)

    # Reflect Relax mode visually when dragging with Shift or when Mode is set to Relax
    show_relax = _draw_state.is_relax if _draw_state.is_stroking else (settings.mode == 'RELAX')
    color = RELAX_CIRCLE_COLOR if show_relax else SMOOTH_CIRCLE_COLOR

    # Build a closed LINE_STRIP loop using 3D positions for POLYLINE_UNIFORM_COLOR
    tau = math.tau
    coords = [
        (
            cx + math.cos(tau * i / CIRCLE_SEGMENTS) * radius,
            cy + math.sin(tau * i / CIRCLE_SEGMENTS) * radius,
            0.0,
        )
        for i in range(CIRCLE_SEGMENTS + 1)
    ]

    try:
        shader = _draw_state.get_shader()
        batch = batch_for_shader(shader, 'LINE_STRIP', {"pos": coords})

        gpu.state.blend_set('ALPHA')
        shader.bind()
        shader.uniform_float("viewportSize", (float(region.width), float(region.height)))
        shader.uniform_float("lineWidth", CIRCLE_LINE_WIDTH)
        shader.uniform_float("color", color)
        batch.draw(shader)
    except (ReferenceError, RuntimeError):
        pass
    finally:
        # Always restore GPU state defaults after drawing
        gpu.state.blend_set('NONE')


# Tool settings stored on the Scene and displayed in the Tool Header and N-Panel Tool tab
class MCAQUADTOOLS_Slide_Relax_Settings(bpy.types.PropertyGroup):
    radius: bpy.props.IntProperty(
        name="Radius",
        description="Brush radius in viewport pixels",
        default=120,
        min=30,
        max=480,
        subtype='PIXEL',
    )
    strength: bpy.props.FloatProperty(
        name="Strength",
        description="Brush influence strength per stroke step",
        default=0.66,
        min=0.01,
        max=1.0,
        subtype='FACTOR',
    )
    mode: bpy.props.EnumProperty(
        name="Mode",
        description="Default brush deformation mode (holding Shift always activates Relax)",
        items=[
            ('SMOOTH', "Smooth", "Drag vertices in screen space and project onto the original surface"),
            ('RELAX', "Relax", "Smooth vertex spacing via Laplacian averaging while keeping contour shape intact"),
        ],
        default='SMOOTH',
    )
    sharp_edges: bpy.props.EnumProperty(
        name="Sharp Edges",
        description="Behaviour for vertices on feature edges (Sharp, Seam, and Boundary)",
        items=[
            ('PIN', "Pin", "Keep all vertices on Sharp, Seam, and Boundary edges completely locked"),
            ('SLIDE', "Slide", "Slide contour vertices along Sharp, Seam, and Boundary edges in both Smooth and Relax modes; intersections and endpoints are always pinned"),
        ],
        default='SLIDE',
    )


# Invisible gizmo that tracks mouse hover coordinates over the 3D Viewport while the tool is active
class MCAQUADTOOLS_GT_mesh_slide_relax_cursor(bpy.types.Gizmo):
    bl_idname = GIZMO_IDNAME

    # Required no-op draw method; the actual 2D circle is rendered in the POST_PIXEL callback
    def draw(self, context):
        pass

    # Called by Blender on mouse movement while hovering over the viewport
    def test_select(self, context, location):
        if not _is_slide_relax_tool_active(context):
            _draw_state.schedule_remove()
            return -1

        region = context.region
        area = context.area
        if region is None or area is None:
            return -1

        _draw_state.ensure_handler()

        new_xy = (float(location[0]), float(location[1]))
        new_ptr = region.as_pointer()
        changed = (
            _draw_state.mouse_xy != new_xy
            or _draw_state.active_region_ptr != new_ptr
        )

        # Redraw previous viewport if the cursor moved into another 3D View
        if _draw_state.active_area is not None and _draw_state.active_area != area:
            _safe_tag_redraw(_draw_state.active_area)

        _draw_state.mouse_xy = new_xy
        _draw_state.active_region_ptr = new_ptr
        _draw_state.active_area = area

        if changed:
            region.tag_redraw()

        # Always return -1 so clicks pass straight through to the WorkSpaceTool keymap
        return -1


# GizmoGroup bound to the Slide Relax WorkSpaceTool for automatic activation and teardown
class MCAQUADTOOLS_GGT_mesh_slide_relax(bpy.types.GizmoGroup):
    bl_idname = GIZMO_GROUP_IDNAME
    bl_label = "Mesh Slide Relax Cursor"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'WINDOW'
    bl_options = {'PERSISTENT'}

    @classmethod
    def poll(cls, context):
        return _is_slide_relax_tool_active(context)

    def setup(self, context):
        gz = self.gizmos.new(GIZMO_IDNAME)
        gz.hide = False
        gz.hide_select = False
        gz.use_draw_modal = False
        _draw_state.ensure_handler()

    def refresh(self, context):
        if _is_slide_relax_tool_active(context):
            _draw_state.ensure_handler()
        else:
            _draw_state.schedule_remove()

    def draw_prepare(self, context):
        if _is_slide_relax_tool_active(context):
            _draw_state.ensure_handler()
        else:
            _draw_state.schedule_remove()


# Modal operator executing a single Smooth or Relax brush stroke
class MCAQUADTOOLS_OT_slide_relax_stroke(bpy.types.Operator):
    bl_idname = OPERATOR_IDNAME
    bl_label = "Mesh Slide Relax Stroke"
    bl_description = "Smooth-slide or relax vertices along the original mesh surface and feature edge snapshots"
    # Undo is pushed manually on LMB release so cancelled strokes do not pollute history
    bl_options = {'REGISTER', 'BLOCKING'}

    @classmethod
    def poll(cls, context):
        obj = context.edit_object
        return (
            context.mode == 'EDIT_MESH'
            and obj is not None
            and obj.type == 'MESH'
            and context.area is not None
            and context.area.type == 'VIEW_3D'
            and context.region is not None
            and context.region_data is not None
        )

    # Smoothstep falloff mapping normalized distance in [0, 1] to weight in [1, 0]
    @staticmethod
    def _smooth_falloff(distance, radius):
        if distance >= radius or radius <= 0.0:
            return 0.0
        t = distance / radius
        return 1.0 - (t * t * (3.0 - 2.0 * t))

    # Project a world-space point to 2D region pixel coordinates (returns None if clipped)
    @staticmethod
    def _project_to_2d(world_co, perspective_matrix, reg_w, reg_h, is_perspective):
        prj = perspective_matrix @ world_co.to_4d()
        if prj.w <= EPSILON:
            return None
        if is_perspective and prj.z < -prj.w:
            return None
        ndc_x = prj.x / prj.w
        ndc_y = prj.y / prj.w
        return Vector(((ndc_x * 0.5 + 0.5) * reg_w, (ndc_y * 0.5 + 0.5) * reg_h))

    # Classify feature edges (Sharp, Seam, Boundary), intersections, and build edge BVHTree
    def _build_feature_edge_data(self, bm):
        self._edge_bvh = None
        self._edge_masks = []
        self._edge_segments = []
        self._contour_verts = {}
        self._contour_masks = {}
        self._pinned_verts = set()

        # Map each vertex to list of (neighbor_vert, feature_mask) tuples
        vert_feature_links = {}
        edge_vert_map = {}
        edge_verts = []
        edge_polys = []

        for e in bm.edges:
            mask = _edge_feature_mask(e)
            if mask == 0:
                continue

            v0, v1 = e.verts[0], e.verts[1]
            if v0 is v1:
                continue

            vert_feature_links.setdefault(v0, []).append((v1, mask))
            vert_feature_links.setdefault(v1, []).append((v0, mask))

            # Skip zero-length segments when constructing BVHTree and segment snapshot
            if (v1.co - v0.co).length_squared <= EPSILON_SQ:
                continue

            i0 = edge_vert_map.get(v0)
            if i0 is None:
                i0 = len(edge_verts)
                edge_vert_map[v0] = i0
                edge_verts.append(v0.co.copy())

            i1 = edge_vert_map.get(v1)
            if i1 is None:
                i1 = len(edge_verts)
                edge_vert_map[v1] = i1
                edge_verts.append(v1.co.copy())

            # Store edge segment and mask aligned with edge_polys indices
            edge_polys.append((i0, i1, i0))
            self._edge_masks.append(mask)
            self._edge_segments.append((v0.co.copy(), v1.co.copy(), mask))

        # Classify each feature vertex:
        # 1 incident feature edge -> open endpoint (always pinned)
        # 3+ incident feature edges -> intersection or T-junction (always pinned)
        # 2 incident feature edges with no shared feature flag -> feature junction (always pinned)
        # 2 incident feature edges sharing a feature flag -> continuous contour vertex
        for v, links in vert_feature_links.items():
            count = len(links)
            if count == 2:
                (n0, m0), (n1, m1) = links[0], links[1]
                shared_mask = m0 & m1
                if shared_mask == 0:
                    self._pinned_verts.add(v)
                else:
                    self._contour_verts[v] = (n0, n1)
                    self._contour_masks[v] = shared_mask
            elif count == 1 or count >= 3:
                self._pinned_verts.add(v)

        if not edge_polys:
            return

        try:
            self._edge_bvh = BVHTree.FromPolygons(edge_verts, edge_polys, all_triangles=True)
        except (RuntimeError, ValueError) as exc:
            self._edge_bvh = None
            self.report({'WARNING'}, f"Could not create feature-edge BVHTree: {exc}")

    # Build vertex mirror map and centerline set using a local-space KDTree
    def _build_mirror_data(self, bm):
        self._mirror_map = {}
        self._center_verts = set()

        vert_count = len(bm.verts)
        if vert_count == 0:
            return

        kd = KDTree(vert_count)
        verts = list(bm.verts)
        for idx, v in enumerate(verts):
            kd.insert(v.co, idx)
        kd.balance()

        for v in verts:
            if abs(v.co.x) <= MIRROR_TOLERANCE:
                self._center_verts.add(v)
                continue
            mirrored_target = Vector((-v.co.x, v.co.y, v.co.z))
            _co, idx, dist = kd.find(mirrored_target)
            if idx is not None and dist <= MIRROR_TOLERANCE:
                partner = verts[idx]
                if partner is not v and not partner.hide:
                    self._mirror_map[v] = partner

    # Check whether a vertex is permitted to move under the current Sharp Edges setting
    def _is_vertex_movable(self, v, sharp_mode):
        # Endpoints, 3+ edge intersections, and disjoint-type junctions are ALWAYS locked
        if v in self._pinned_verts:
            return False
        if v in self._contour_verts and sharp_mode == 'PIN':
            return False
        return True

    # Project candidate_co onto the vertex's matching feature-edge curve.
    # Compares the auxiliary BVHTree hit against exact point-to-segment projection so
    # any degenerate-triangle quirk in BVHTree can never freeze a vertex at its old position.
    def _project_to_edge_curve(self, v, candidate_co, max_snap_dist=None, active_segment=None):
        target_mask = self._contour_masks.get(v)
        best_loc = None
        best_dist_sq = float("inf")

        # Query the auxiliary edge BVHTree first
        if self._edge_bvh is not None:
            if max_snap_dist is not None:
                bvh_loc, _no, idx, _dist = self._edge_bvh.find_nearest(candidate_co, max_snap_dist)
            else:
                bvh_loc, _no, idx, _dist = self._edge_bvh.find_nearest(candidate_co)

            if bvh_loc is not None and idx is not None:
                edge_mask = self._edge_masks[idx]
                if target_mask is None or (edge_mask & target_mask) == target_mask:
                    best_loc = bvh_loc
                    best_dist_sq = (bvh_loc - candidate_co).length_squared

        # Fast analytical check against the active edge branch when known
        if active_segment is not None and best_dist_sq > EPSILON_SQ:
            seg_pt = _closest_point_on_segment(candidate_co, active_segment[0], active_segment[1])
            seg_dist_sq = (seg_pt - candidate_co).length_squared
            if seg_dist_sq < best_dist_sq:
                best_dist_sq = seg_dist_sq
                best_loc = seg_pt

        # Full analytical verification against all original segments matching the feature mask
        if best_dist_sq > EPSILON_SQ and self._edge_segments:
            for a, b, seg_mask in self._edge_segments:
                if target_mask is not None and (seg_mask & target_mask) != target_mask:
                    continue
                pt = _closest_point_on_segment(candidate_co, a, b)
                d_sq = (pt - candidate_co).length_squared
                if d_sq < best_dist_sq:
                    best_dist_sq = d_sq
                    best_loc = pt

        return best_loc

    # Project a local-space coordinate onto the appropriate snapshot for the given vertex
    def _project_for_vertex(self, v, target_co):
        if v in self._contour_verts:
            return self._project_to_edge_curve(v, target_co)
        loc, _no, _idx, _dist = self._surface_bvh.find_nearest(target_co)
        return loc

    # Collect movable vertices affected by the brush at the given 2D cursor position
    def _gather_affected_vertices(self, context, mouse_2d, radius, sharp_mode):
        region = context.region
        rv3d = context.region_data
        reg_w = float(region.width)
        reg_h = float(region.height)
        persp_mat = rv3d.perspective_matrix
        is_persp = rv3d.is_perspective

        world_mat = self._world_mat
        normal_mat = self._normal_mat

        # Precompute camera view position or direction in world space for backface culling
        if is_persp:
            cam_pos = rv3d.view_matrix.inverted().translation
            ortho_to_cam = None
        else:
            cam_pos = None
            ortho_to_cam = (rv3d.view_rotation @ Vector((0.0, 0.0, 1.0))).normalized()

        affected = []
        radius_sq = radius * radius

        for v in self._candidate_verts:
            if not v.is_valid or v.hide:
                continue
            if not self._is_vertex_movable(v, sharp_mode):
                continue

            world_co = world_mat @ v.co

            # Apply backface culling only when operating without an explicit selection
            if not self._has_selection:
                world_no = (normal_mat @ self._initial_normals[v]).normalized()
                to_cam = (cam_pos - world_co).normalized() if is_persp else ortho_to_cam
                if world_no.dot(to_cam) <= 0.0:
                    continue

            co_2d = self._project_to_2d(world_co, persp_mat, reg_w, reg_h, is_persp)
            if co_2d is None:
                continue

            diff = co_2d - mouse_2d
            dist_sq = diff.length_squared
            if dist_sq >= radius_sq:
                continue

            dist = math.sqrt(dist_sq)
            falloff = self._smooth_falloff(dist, radius)
            if falloff > 0.0:
                affected.append((v, world_co, falloff))

        return affected

    # Apply X-mirror symmetry and centerline locking using each vertex's matching snapshot
    def _apply_updates_with_symmetry(self, updates, weights, sharp_mode):
        if not self._use_mirror_x:
            for v, new_co in updates.items():
                if v.is_valid and self._is_vertex_movable(v, sharp_mode):
                    v.co = new_co
            return

        final_positions = {}
        final_weights = {}

        for v, new_co in updates.items():
            if not v.is_valid or not self._is_vertex_movable(v, sharp_mode):
                continue

            co = new_co.copy()
            w = weights.get(v, 0.0)

            # Lock centerline vertices to X=0 and re-project onto their respective snapshot
            if v in self._center_verts:
                co.x = 0.0
                loc = self._project_for_vertex(v, co)
                if loc is not None:
                    co = loc
                    co.x = 0.0

            prev_w = final_weights.get(v, -1.0)
            if w >= prev_w:
                final_positions[v] = co
                final_weights[v] = w

            # Mirror deformation to the opposite vertex if it is movable and not driven harder directly
            partner = self._mirror_map.get(v)
            if (
                partner is not None
                and partner.is_valid
                and self._is_vertex_movable(partner, sharp_mode)
            ):
                partner_direct_w = weights.get(partner, -1.0)
                if w > partner_direct_w and w >= final_weights.get(partner, -1.0):
                    mirrored_co = Vector((-co.x, co.y, co.z))
                    loc = self._project_for_vertex(partner, mirrored_co)
                    final_positions[partner] = loc if loc is not None else mirrored_co
                    final_weights[partner] = w

        for v, final_co in final_positions.items():
            v.co = final_co

    # Compute and apply one Smooth step (surface slide or two-branch contour edge slide)
    def _apply_smooth_step(self, context, prev_mouse_2d, curr_mouse_2d):
        if (curr_mouse_2d - prev_mouse_2d).length_squared < EPSILON:
            return False

        settings = context.scene.mesh_slide_relax
        radius = float(settings.radius)
        strength = float(settings.strength)
        sharp_mode = settings.sharp_edges

        affected = self._gather_affected_vertices(context, prev_mouse_2d, radius, sharp_mode)
        if not affected:
            return False

        region = context.region
        rv3d = context.region_data
        world_mat_inv = self._world_mat_inv
        surface_bvh = self._surface_bvh

        updates = {}
        weights = {}

        for v, world_co, falloff in affected:
            weight = falloff * strength
            p_prev = view3d_utils.region_2d_to_location_3d(region, rv3d, prev_mouse_2d, world_co)
            p_curr = view3d_utils.region_2d_to_location_3d(region, rv3d, curr_mouse_2d, world_co)
            delta_world = (p_curr - p_prev) * weight
            new_local_co = world_mat_inv @ (world_co + delta_world)

            # Contour vertex with Edges=Slide: pick the best-aligned incident feature edge branch
            # and slide strictly along the matching feature-edge curve
            contour_pair = self._contour_verts.get(v)
            if contour_pair is not None and sharp_mode == 'SLIDE':
                n0, n1 = contour_pair
                if not n0.is_valid or not n1.is_valid:
                    continue

                delta_local = new_local_co - v.co
                if delta_local.length_squared <= EPSILON_SQ:
                    continue

                vec0 = n0.co - v.co
                vec1 = n1.co - v.co
                len0 = vec0.length
                len1 = vec1.length

                best_dir = None
                best_proj = 0.0
                best_neighbor = None
                best_branch_len = 0.0

                if len0 > EPSILON:
                    dir0 = vec0 / len0
                    proj0 = delta_local.dot(dir0)
                    if proj0 > best_proj:
                        best_proj = proj0
                        best_dir = dir0
                        best_neighbor = n0
                        best_branch_len = len0

                if len1 > EPSILON:
                    dir1 = vec1 / len1
                    proj1 = delta_local.dot(dir1)
                    if proj1 > best_proj:
                        best_proj = proj1
                        best_dir = dir1
                        best_neighbor = n1
                        best_branch_len = len1

                if best_dir is None or best_proj <= EPSILON:
                    continue

                # Prevent sliding past a pinned intersection or endpoint vertex
                step_len = best_proj
                if best_neighbor in self._pinned_verts:
                    step_len = min(step_len, max(0.0, best_branch_len - 1e-4))
                if step_len <= EPSILON:
                    continue

                candidate_co = v.co + best_dir * step_len
                max_snap_dist = step_len * 1.1 + 1e-3
                active_seg = (v.co.copy(), best_neighbor.co.copy())
                loc = self._project_to_edge_curve(v, candidate_co, max_snap_dist, active_seg)
                if loc is not None:
                    updates[v] = loc
                    weights[v] = weight
                    if DEBUG_LOG:
                        step_d = (loc - v.co).length
                        if step_d > EPSILON:
                            self._debug_contour_moved += 1
                            self._debug_contour_path += step_d
                            if step_d > self._debug_contour_max_step:
                                self._debug_contour_max_step = step_d
                continue

            # Regular surface vertex: move in screen space and project onto primary surface BVHTree
            loc, _no, _idx, _dist = surface_bvh.find_nearest(new_local_co)
            if loc is not None:
                updates[v] = loc
                weights[v] = weight

        if not updates:
            return False

        self._apply_updates_with_symmetry(updates, weights, sharp_mode)
        return True

    # Compute and apply one Laplacian Relax step.
    # On contour vertices with Edges=Slide, equalizes arc-length spacing strictly along the
    # incident edge segments so the contour trajectory never drifts or shrinks inward.
    def _apply_relax_step(self, context, mouse_2d):
        settings = context.scene.mesh_slide_relax
        radius = float(settings.radius)
        strength = float(settings.strength)
        sharp_mode = settings.sharp_edges

        affected = self._gather_affected_vertices(context, mouse_2d, radius, sharp_mode)
        if not affected:
            return False

        surface_bvh = self._surface_bvh
        updates = {}
        weights = {}

        # Compute all target coordinates before mutating vertices (Jacobi-style update)
        for v, _world_co, falloff in affected:
            weight = min(1.0, falloff * strength)

            contour_pair = self._contour_verts.get(v)
            if contour_pair is not None and sharp_mode == 'SLIDE':
                n0, n1 = contour_pair
                if not n0.is_valid or not n1.is_valid:
                    continue

                d0_vec = n0.co - v.co
                d1_vec = n1.co - v.co
                len0 = d0_vec.length
                len1 = d1_vec.length
                diff = len1 - len0

                # Already equidistant (even on a curved loop): keep exact position
                if abs(diff) <= EPSILON:
                    continue

                if diff > 0.0:
                    if len1 <= EPSILON:
                        continue
                    step_len = 0.5 * diff * weight
                    candidate_co = v.co + (d1_vec / len1) * step_len
                    active_seg = (v.co.copy(), n1.co.copy())
                else:
                    if len0 <= EPSILON:
                        continue
                    step_len = 0.5 * (-diff) * weight
                    candidate_co = v.co + (d0_vec / len0) * step_len
                    active_seg = (v.co.copy(), n0.co.copy())

                max_snap_dist = step_len * 1.1 + 1e-3
                loc = self._project_to_edge_curve(v, candidate_co, max_snap_dist, active_seg)
                if loc is not None:
                    updates[v] = loc
                    weights[v] = weight
                    if DEBUG_LOG:
                        step_d = (loc - v.co).length
                        if step_d > EPSILON:
                            self._debug_contour_moved += 1
                            self._debug_contour_path += step_d
                            if step_d > self._debug_contour_max_step:
                                self._debug_contour_max_step = step_d
                continue

            # Regular surface vertex: average all linked neighbors and project onto surface BVHTree
            avg_co = Vector((0.0, 0.0, 0.0))
            valid_count = 0
            for e in v.link_edges:
                nv = e.other_vert(v)
                if nv.is_valid:
                    avg_co += nv.co
                    valid_count += 1

            if valid_count == 0:
                continue

            avg_co /= float(valid_count)
            smoothed_co = v.co.lerp(avg_co, weight)
            loc, _no, _idx, _dist = surface_bvh.find_nearest(smoothed_co)
            if loc is not None:
                updates[v] = loc
                weights[v] = weight

        if not updates:
            return False

        self._apply_updates_with_symmetry(updates, weights, sharp_mode)
        return True

    # Restore vertex coordinates captured at stroke start when cancelling via RMB or ESC
    def _restore_initial_coords(self):
        for v, orig_co in self._initial_coords.items():
            if v.is_valid:
                v.co = orig_co

    # Reset modal drawing flags and release temporary references
    def _cleanup(self, context):
        if DEBUG_LOG:
            max_c_net = 0.0
            max_r_net = 0.0
            for vv, co0 in self._initial_coords.items():
                if not vv.is_valid:
                    continue
                d = (vv.co - co0).length
                if vv in self._contour_verts:
                    if d > max_c_net:
                        max_c_net = d
                elif vv not in self._pinned_verts:
                    if d > max_r_net:
                        max_r_net = d
            print(
                f"[SlideRelax v1.7.0] stroke done | contour={len(self._contour_verts)} "
                f"pinned={len(self._pinned_verts)} moved_steps={self._debug_contour_moved} "
                f"c_net={max_c_net:.5f} r_net={max_r_net:.5f} "
                f"c_path={self._debug_contour_path:.5f} c_max_step={self._debug_contour_max_step:.5f}"
            )

        _draw_state.is_stroking = False
        if context is not None and context.scene is not None and hasattr(context.scene, "mesh_slide_relax"):
            _draw_state.is_relax = (context.scene.mesh_slide_relax.mode == 'RELAX')
        else:
            _draw_state.is_relax = False
        _safe_tag_redraw(context.area if context is not None else None)

        self._surface_bvh = None
        self._edge_bvh = None
        self._edge_masks = []
        self._edge_segments = []
        self._bm = None
        self._obj = None
        self._candidate_verts = []
        self._initial_coords = {}
        self._initial_normals = {}
        self._contour_verts = {}
        self._contour_masks = {}
        self._pinned_verts = set()
        self._mirror_map = {}
        self._center_verts = set()

    def invoke(self, context, event):
        obj = context.edit_object
        if obj is None or obj.type != 'MESH' or obj.mode != 'EDIT':
            return {'CANCELLED'}

        try:
            bm = bmesh.from_edit_mesh(obj.data)
        except RuntimeError as exc:
            self.report({'WARNING'}, f"Failed to access Edit Mode mesh: {exc}")
            return {'CANCELLED'}

        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()

        if len(bm.verts) == 0:
            self.report({'WARNING'}, "Mesh has no vertices.")
            return {'CANCELLED'}

        if len(bm.faces) == 0:
            self.report({'WARNING'}, "Mesh has no polygons to build a surface BVHTree snapshot.")
            return {'CANCELLED'}

        bm.normal_update()

        try:
            surface_bvh = BVHTree.FromBMesh(bm)
        except (RuntimeError, ValueError) as exc:
            self.report({'WARNING'}, f"Could not create surface BVHTree snapshot: {exc}")
            return {'CANCELLED'}

        # Store primary snapshot and object transforms
        self._obj = obj
        self._bm = bm
        self._surface_bvh = surface_bvh
        self._world_mat = obj.matrix_world.copy()
        self._world_mat_inv = self._world_mat.inverted_safe()
        self._normal_mat = self._world_mat.to_3x3().inverted_safe().transposed()
        self._use_mirror_x = bool(obj.data.use_mirror_x)
        self._modified = False

        self._debug_contour_moved = 0
        self._debug_contour_path = 0.0
        self._debug_contour_max_step = 0.0

        self._initial_coords = {v: v.co.copy() for v in bm.verts}
        self._initial_normals = {v: v.normal.copy() for v in bm.verts}

        # Build feature-edge topology classification and auxiliary edge-segment BVHTree
        self._build_feature_edge_data(bm)

        selected_verts = [v for v in bm.verts if v.select and not v.hide]
        if selected_verts:
            self._has_selection = True
            self._candidate_verts = selected_verts
        else:
            self._has_selection = False
            self._candidate_verts = [v for v in bm.verts if not v.hide]

        if self._use_mirror_x:
            self._build_mirror_data(bm)
        else:
            self._mirror_map = {}
            self._center_verts = set()

        self._prev_mouse_2d = Vector((float(event.mouse_region_x), float(event.mouse_region_y)))

        settings = context.scene.mesh_slide_relax
        is_relax = bool(event.shift) or (settings.mode == 'RELAX')

        if DEBUG_LOG:
            print(
                f"[SlideRelax v1.7.0] invoke | mode={settings.mode} edges={settings.sharp_edges} "
                f"is_relax={is_relax} shift={event.shift} sel={self._has_selection} "
                f"mirror_x={self._use_mirror_x} contour={len(self._contour_verts)} "
                f"pinned={len(self._pinned_verts)}"
            )

        _draw_state.ensure_handler()
        _draw_state.is_stroking = True
        _draw_state.is_relax = is_relax
        _draw_state.mouse_xy = (self._prev_mouse_2d.x, self._prev_mouse_2d.y)
        _draw_state.active_region_ptr = context.region.as_pointer()
        _draw_state.active_area = context.area

        # Apply an immediate relax pulse on press so quick taps also smooth gently
        if is_relax:
            if self._apply_relax_step(context, self._prev_mouse_2d):
                self._modified = True
                bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)

        context.area.tag_redraw()
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if self._obj is None or self._bm is None or self._obj.mode != 'EDIT':
            self._cleanup(context)
            return {'CANCELLED'}

        # Cancel stroke and restore initial vertex positions
        if event.type in {'RIGHTMOUSE', 'ESC'} and event.value == 'PRESS':
            if self._modified:
                self._restore_initial_coords()
                bmesh.update_edit_mesh(self._obj.data, loop_triangles=True, destructive=False)
            self._cleanup(context)
            return {'CANCELLED'}

        curr_mouse_2d = Vector((float(event.mouse_region_x), float(event.mouse_region_y)))
        settings = context.scene.mesh_slide_relax
        is_relax = bool(event.shift) or (settings.mode == 'RELAX')

        _draw_state.mouse_xy = (curr_mouse_2d.x, curr_mouse_2d.y)
        _draw_state.is_relax = is_relax

        # Commit stroke and push a single Undo step on left mouse release
        if event.type == 'LEFTMOUSE' and event.value == 'RELEASE':
            if self._modified:
                self._bm.normal_update()
                bmesh.update_edit_mesh(self._obj.data, loop_triangles=True, destructive=False)
                bpy.ops.ed.undo_push(message="Mesh Slide Relax")
            self._cleanup(context)
            return {'FINISHED'}

        if event.type == 'MOUSEMOVE':
            if is_relax:
                changed = self._apply_relax_step(context, curr_mouse_2d)
            else:
                changed = self._apply_smooth_step(context, self._prev_mouse_2d, curr_mouse_2d)

            if changed:
                self._modified = True
                bmesh.update_edit_mesh(self._obj.data, loop_triangles=False, destructive=False)

            self._prev_mouse_2d = curr_mouse_2d
            if context.area is not None:
                context.area.tag_redraw()
            return {'RUNNING_MODAL'}

        # Redraw cursor circle when Shift modifier is toggled mid-stroke
        if event.type in {'LEFT_SHIFT', 'RIGHT_SHIFT'}:
            if context.area is not None:
                context.area.tag_redraw()
            return {'RUNNING_MODAL'}

        return {'RUNNING_MODAL'}


# Native T-panel WorkSpaceTool for Mesh Edit Mode
class MCAQUADTOOLS_TL_slide_relax(bpy.types.WorkSpaceTool):
    bl_space_type = 'VIEW_3D'
    bl_context_mode = 'EDIT_MESH'
    bl_idname = TOOL_IDNAME
    bl_label = "Slide Relax"
    bl_description = "Smooth-slide or relax mesh vertices while preserving volume and feature edges (hold Shift to Relax)"
    bl_icon = "brush.uv_sculpt.relax"
    bl_widget = GIZMO_GROUP_IDNAME
    bl_keymap = (
        (
            OPERATOR_IDNAME,
            {"type": 'LEFTMOUSE', "value": 'PRESS'},
            {"properties": []},
        ),
        (
            OPERATOR_IDNAME,
            {"type": 'LEFTMOUSE', "value": 'PRESS', "shift": True},
            {"properties": []},
        ),
    )

    def draw_settings(context, layout, tool):
        settings = context.scene.mesh_slide_relax
        if context.region.type == 'TOOL_HEADER':
            row = layout.row(align=True)
            row.prop(settings, "mode", text="Mode")
            row.separator(factor=1.0)
            row.prop(settings, "sharp_edges", text="Edges")
            row.separator(factor=1.0)
            row.prop(settings, "radius", text="Radius")
            row.separator(factor=1.0)
            row.prop(settings, "strength", text="Strength", slider=True)
        else:
            col = layout.column(align=True)
            col.prop(settings, "mode", text="Mode", expand=True)
            col.separator()
            col.label(text="Sharp Edges:")
            col.prop(settings, "sharp_edges", expand=True)
            col.separator()
            col.prop(settings, "radius", text="Radius")
            col.prop(settings, "strength", text="Strength", slider=True)


_CLASSES = (
    MCAQUADTOOLS_Slide_Relax_Settings,
    MCAQUADTOOLS_GT_mesh_slide_relax_cursor,
    MCAQUADTOOLS_GGT_mesh_slide_relax,
    MCAQUADTOOLS_OT_slide_relax_stroke,
)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)

    bpy.types.Scene.mesh_slide_relax = bpy.props.PointerProperty(type=MCAQUADTOOLS_Slide_Relax_Settings)
    bpy.utils.register_tool(
        MCAQUADTOOLS_TL_slide_relax,
        after=tool_edge_chain_selector.TOOL_IDNAME,
        separator=False,
        group=True,
    )

    if _on_load_pre not in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.append(_on_load_pre)


def unregister():
    if _on_load_pre in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(_on_load_pre)

    # Cancel any queued deferred removal timer before tearing down GPU resources
    if bpy.app.timers.is_registered(_deferred_remove_timer):
        bpy.app.timers.unregister(_deferred_remove_timer)

    _draw_state.reset_resources()

    try:
        bpy.utils.unregister_tool(MCAQUADTOOLS_TL_slide_relax)
    except (ValueError, RuntimeError):
        pass

    if hasattr(bpy.types.Scene, "mesh_slide_relax"):
        del bpy.types.Scene.mesh_slide_relax

    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)


# if __name__ == "__main__":
#     register()
