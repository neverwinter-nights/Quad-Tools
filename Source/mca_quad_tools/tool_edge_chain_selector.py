import math
from collections import deque
from types import SimpleNamespace

import bpy
import bmesh
import gpu
from gpu_extras.batch import batch_for_shader
from bpy.props import IntProperty, FloatProperty, BoolProperty, PointerProperty
from bpy.types import (
    PropertyGroup,
    Operator,
    Gizmo,
    GizmoGroup,
    WorkSpaceTool,
)
from bpy_extras import view3d_utils
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from . import (
    tool_grid_fill
)

bl_info = {
    "name": "Edge Chain Selector",
    "author": "McArcher",
    "version": (1, 0, 0),
    "blender": (5, 0, 0),
    "location": "View3D > Edit Mode > Toolbar (T-Panel) > Edge Chain Selector",
    "description": "A tool for selecting a single chain of edges in mesh edit mode",
    "category": "Mesh",
}

# Global constants and runtime state
TOOL_IDNAME = "mcaquadtools.chain_brush_select_tool"
OPERATOR_1_IDNAME = "mcaquadtools.chain_brush_select"
OPERATOR_2_IDNAME = "mcaquadtools.chain_brush_cursor_track"
DEFAULT_BRUSH_RADIUS = 25
DEFAULT_TOLERANCE_ANGLE = math.radians(45.0)
CIRCLE_SEGMENTS = 64

_UNIT_CIRCLE = [
    (
        math.cos(2.0 * math.pi * i / CIRCLE_SEGMENTS),
        math.sin(2.0 * math.pi * i / CIRCLE_SEGMENTS),
    )
    for i in range(CIRCLE_SEGMENTS + 1)
]

_ALT_EVENTS = {'LEFT_ALT', 'RIGHT_ALT'}
_PASSTHROUGH_NAV_EVENTS = {
    'MIDDLEMOUSE',
    'RIGHTMOUSE',
    'WHEELUPMOUSE',
    'WHEELDOWNMOUSE',
    'WHEELINMOUSE',
    'WHEELOUTMOUSE',
    'TRACKPADPAN',
    'TRACKPADZOOM',
    'MOUSEROTATE',
    'MOUSEPAN',
    'MOUSEZOOM',
}

_overlay = SimpleNamespace(
    handler=None,
    shader=None,
    mouse_x=0.0,
    mouse_y=0.0,
    region_ptr=0,
    area_ptr=0,
    is_alt=False,
    is_modal=False,
    visible=False,
    cleanup_scheduled=False,
)


# ---------------------------------------------------------------------------
# Cursor overlay state and GPU rendering
# ---------------------------------------------------------------------------

class _CursorOverlay:
    @staticmethod
    def is_tool_active(context):
        if context is None or context.mode != 'EDIT_MESH' or context.workspace is None:
            return False
        active_tool = context.workspace.tools.from_space_view3d_mode(context.mode, create=False)
        return active_tool is not None and active_tool.idname == TOOL_IDNAME

    @staticmethod
    def resolve_alt(event):
        if event.type in _ALT_EVENTS:
            if event.value in {'PRESS', 'RELEASE'}:
                return event.value == 'PRESS'
            return _overlay.is_alt
        return bool(event.alt)

    @staticmethod
    def remove_handler():
        _overlay.cleanup_scheduled = False
        if _overlay.handler is not None:
            try:
                bpy.types.SpaceView3D.draw_handler_remove(_overlay.handler, 'WINDOW')
            except (ValueError, RuntimeError):
                pass
            _overlay.handler = None
        _overlay.shader = None
        _overlay.visible = False
        return None

    @classmethod
    def _schedule_cleanup(cls):
        if not _overlay.cleanup_scheduled and _overlay.handler is not None:
            _overlay.cleanup_scheduled = True
            bpy.app.timers.register(cls.remove_handler, first_interval=0.0)

    @classmethod
    def ensure_handler(cls):
        if _overlay.handler is None:
            _overlay.handler = bpy.types.SpaceView3D.draw_handler_add(
                cls._draw_callback, (), 'WINDOW', 'POST_PIXEL'
            )
            _overlay.cleanup_scheduled = False

    @classmethod
    def update(cls, context, x, y, is_alt=None, ensure_handler=False, force_redraw=False):
        region = context.region
        area = context.area
        if (
            region is None
            or area is None
            or area.type != 'VIEW_3D'
            or region.type != 'WINDOW'
        ):
            return False

        if ensure_handler:
            cls.ensure_handler()

        new_x = float(x)
        new_y = float(y)
        new_region_ptr = region.as_pointer()
        new_area_ptr = area.as_pointer()
        new_alt = _overlay.is_alt if is_alt is None else bool(is_alt)

        changed = (
            not _overlay.visible
            or _overlay.mouse_x != new_x
            or _overlay.mouse_y != new_y
            or _overlay.is_alt != new_alt
            or _overlay.region_ptr != new_region_ptr
        )

        _overlay.mouse_x = new_x
        _overlay.mouse_y = new_y
        _overlay.is_alt = new_alt
        _overlay.region_ptr = new_region_ptr
        _overlay.area_ptr = new_area_ptr
        _overlay.visible = True

        if changed or force_redraw:
            area.tag_redraw()
        return True

    @classmethod
    def _draw_callback(cls):
        context = bpy.context
        if not cls.is_tool_active(context):
            _overlay.visible = False
            cls._schedule_cleanup()
            return

        if not _overlay.visible:
            return

        region = context.region
        if region is None or region.as_pointer() != _overlay.region_ptr:
            return

        mx = _overlay.mouse_x
        my = _overlay.mouse_y
        if mx < 0.0 or my < 0.0 or mx > region.width or my > region.height:
            return

        scene = context.scene
        if scene is None or not hasattr(scene, "chain_brush_select"):
            return

        radius = float(scene.chain_brush_select.brush_radius)
        if radius <= 0.0:
            return

        # Lazy shader initialization for OpenGL / Vulkan / Metal compatibility
        if _overlay.shader is None:
            _overlay.shader = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')

        shader = _overlay.shader
        verts = [(mx + ux * radius, my + uy * radius) for ux, uy in _UNIT_CIRCLE]
        batch = batch_for_shader(shader, 'LINE_STRIP', {"pos": verts})

        viewport = gpu.state.viewport_get()
        vp_size = (float(viewport[2]), float(viewport[3]))
        main_color = (1.0, 0.35, 0.25, 0.95) if _overlay.is_alt else (0.95, 0.95, 0.95, 0.92)

        gpu.state.blend_set('ALPHA')
        shader.bind()
        shader.uniform_float("viewportSize", vp_size)

        # Dark outline underneath for contrast on bright backgrounds
        shader.uniform_float("lineWidth", 3.0)
        shader.uniform_float("color", (0.0, 0.0, 0.0, 0.45))
        batch.draw(shader)

        # Main brush circle
        shader.uniform_float("lineWidth", 1.5)
        shader.uniform_float("color", main_color)
        batch.draw(shader)

        gpu.state.blend_set('NONE')


# ---------------------------------------------------------------------------
# Tool settings (Topbar / Tool Settings)
# ---------------------------------------------------------------------------

class ChainBrushSelectSettings(PropertyGroup):
    brush_radius: IntProperty(
        name="Brush Radius",
        description="Radius of selection brush in screen pixels",
        default=DEFAULT_BRUSH_RADIUS,
        min=5,
        max=500,
        subtype='PIXEL',
    )
    tolerance_angle: FloatProperty(
        name="Tolerance Angle",
        description="Maximal deflection angle of the new edge from the direction of the chain",
        default=DEFAULT_TOLERANCE_ANGLE,
        min=0.0,
        max=math.pi,
        subtype='ANGLE',
        precision=1,
    )


# ---------------------------------------------------------------------------
# Passive cursor tracking (including Alt modifier press/release)
# ---------------------------------------------------------------------------

# Updates brush circle position and color on mouse move and Alt events
class MCAQUADTOOLS_OT_chain_brush_cursor_track(Operator):
    bl_idname = OPERATOR_2_IDNAME
    bl_label = "Track Chain Brush Cursor"
    bl_options = {'INTERNAL'}

    @classmethod
    def poll(cls, context):
        return _CursorOverlay.is_tool_active(context)

    def invoke(self, context, event):
        _CursorOverlay.update(
            context,
            event.mouse_region_x,
            event.mouse_region_y,
            is_alt=_CursorOverlay.resolve_alt(event),
            ensure_handler=True,
        )
        return {'PASS_THROUGH'}


# ---------------------------------------------------------------------------
# Modal chain brush select operator
# ---------------------------------------------------------------------------

# Selects or deselects a continuous edge chain under the brush
class MCAQUADTOOLS_OT_chain_brush_select(Operator):
    bl_idname = OPERATOR_1_IDNAME
    bl_label = "Chain Brush Select"
    bl_options = {'REGISTER', 'UNDO'}

    deselect: BoolProperty(
        name="Deselect",
        description="Mode for removing the end edges of a chain",
        default=False,
        options={'SKIP_SAVE'},
    )

    @classmethod
    def poll(cls, context):
        obj = context.edit_object
        return obj is not None and obj.type == 'MESH' and context.mode == 'EDIT_MESH'

    @staticmethod
    def _is_xray_enabled(space_data):
        shading = space_data.shading
        return shading.show_xray_wireframe if shading.type == 'WIREFRAME' else shading.show_xray

    # Builds a BVHTree from visible faces only in object local space
    @staticmethod
    def _build_visible_bvh(bm):
        bvh_faces = [f for f in bm.faces if not f.hide]
        if not bvh_faces:
            return None, None

        vert_map = {}
        coords = []
        polygons = []

        for face in bvh_faces:
            poly = []
            for v in face.verts:
                idx = vert_map.get(v)
                if idx is None:
                    idx = len(coords)
                    vert_map[v] = idx
                    coords.append(v.co.copy())
                poly.append(idx)
            polygons.append(poly)

        return BVHTree.FromPolygons(coords, polygons, all_triangles=False, epsilon=0.0), bvh_faces

    # Projects a 3D edge into 2D screen space with near-plane clipping
    @staticmethod
    def _project_edge_2d(v0_world, v1_world, region, rv3d, view_mat, clip_start):
        if rv3d.is_perspective:
            v0_cam = view_mat @ v0_world
            v1_cam = view_mat @ v1_world
            near_z = -max(clip_start, 1e-4)
            in0 = v0_cam.z <= near_z
            in1 = v1_cam.z <= near_z
            if not in0 and not in1:
                return None
            if in0 != in1:
                dz = v1_cam.z - v0_cam.z
                if abs(dz) < 1e-9:
                    return None
                t = max(0.0, min(1.0, (near_z - v0_cam.z) / dz))
                v_clip = v0_world.lerp(v1_world, t)
                if not in0:
                    v0_world = v_clip
                else:
                    v1_world = v_clip

        p0 = view3d_utils.location_3d_to_region_2d(region, rv3d, v0_world)
        p1 = view3d_utils.location_3d_to_region_2d(region, rv3d, v1_world)
        if p0 is None or p1 is None:
            return None
        return p0, p1, v0_world, v1_world

    # Shortest 2D distance from a point to a segment and clamping parameter t in [0, 1]
    @staticmethod
    def _point_to_segment_dist_2d(point, a, b):
        ab = b - a
        ab_len_sq = ab.length_squared
        if ab_len_sq < 1e-12:
            return (point - a).length, 0.5
        t = max(0.0, min(1.0, (point - a).dot(ab) / ab_len_sq))
        return (point - (a + ab * t)).length, t

    # Checks visibility of a 3D point on an edge via BVHTree raycast from the camera
    @staticmethod
    def _is_point_visible(pt_world, pt_2d, edge, bvh, bvh_faces, region, rv3d, mat_world_inv):
        orig_l = mat_world_inv @ view3d_utils.region_2d_to_origin_3d(region, rv3d, pt_2d)
        vec_l = (mat_world_inv @ pt_world) - orig_l
        target_dist = vec_l.length
        if target_dist < 1e-6:
            return True

        dir_l = vec_l / target_dist
        link_faces = set(edge.link_faces)
        eps = max(1e-3, target_dist * 1e-3)
        cur_orig = orig_l
        remaining = target_dist

        for _ in range(4):
            hit_loc, _hit_norm, hit_idx, hit_dist = bvh.ray_cast(cur_orig, dir_l, remaining)
            if hit_loc is None or hit_dist >= remaining - eps:
                return True
            if hit_idx is not None and bvh_faces[hit_idx] in link_faces:
                step = hit_dist + eps
                cur_orig = cur_orig + dir_l * step
                remaining -= step
                if remaining <= eps:
                    return True
                continue
            return False

        return False

    # Treats an edge as visible if its closest point or any sample point is unoccluded
    @classmethod
    def _is_edge_visible(cls, edge, closest_t, p0, p1, v0_w, v1_w, bvh, bvh_faces, region, rv3d, mat_world_inv):
        if bvh is None:
            return True
        return any(
            cls._is_point_visible(
                v0_w.lerp(v1_w, t), p0.lerp(p1, t),
                edge, bvh, bvh_faces, region, rv3d, mat_world_inv,
            )
            for t in (closest_t, 0.5, 0.15, 0.85)
        )

    # Removes deselected or invalid entries from select_history to prevent white ghost highlights
    @staticmethod
    def _clean_select_history(bm):
        bm.select_history.validate()
        try:
            if any((not el.is_valid or not el.select) for el in bm.select_history):
                valid = [el for el in bm.select_history if el.is_valid and el.select]
                bm.select_history.clear()
                for el in valid:
                    bm.select_history.add(el)
        except Exception:
            bm.select_history.clear()

    @classmethod
    def _update_select_history(cls, bm, edge, add=False):
        bm.select_history.discard(edge)
        if add:
            bm.select_history.add(edge)
        cls._clean_select_history(bm)

    @staticmethod
    def _ensure_selected(edges):
        for e in edges:
            if not e.select:
                e.select = True
            for v in e.verts:
                if not v.select:
                    v.select = True

    @staticmethod
    def _deselect_all(bm):
        for seq in (bm.faces, bm.edges, bm.verts):
            for elem in seq:
                if elem.select:
                    elem.select = False
        bm.select_history.clear()

    @staticmethod
    def _find_endpoint_edge(v_end, selected_set):
        return next((e for e in v_end.link_edges if e in selected_set), None)

    # Analyzes current edge selection topology: returns (state, selected_set, degree_map, endpoints)
    # state is one of {'EMPTY', 'CHAIN', 'LOOP', 'INVALID'}
    @staticmethod
    def _analyze_selection(bm):
        selected_edges = [e for e in bm.edges if e.select]
        if not selected_edges:
            return 'EMPTY', set(), {}, []

        selected_set = set(selected_edges)
        degree = {}
        for e in selected_edges:
            for v in e.verts:
                degree[v] = degree.get(v, 0) + 1

        # Branching (vertex degree > 2) invalidates the chain
        if any(deg > 2 for deg in degree.values()):
            return 'INVALID', selected_set, degree, []

        # Connectivity check via BFS
        start_edge = selected_edges[0]
        visited = {start_edge}
        queue = deque([start_edge])
        while queue:
            curr = queue.popleft()
            for v in curr.verts:
                for ne in v.link_edges:
                    if ne in selected_set and ne not in visited:
                        visited.add(ne)
                        queue.append(ne)

        if len(visited) != len(selected_set):
            return 'INVALID', selected_set, degree, []

        endpoints = [v for v, deg in degree.items() if deg == 1]
        if not endpoints:
            return 'LOOP', selected_set, degree, []
        if len(endpoints) == 2:
            return 'CHAIN', selected_set, degree, endpoints
        return 'INVALID', selected_set, degree, []

    # Atomically adds an edge to the chain, rolling back if topology becomes invalid
    @classmethod
    def _try_select_edge(cls, bm, edge, allowed_states):
        prev_vert_sel = [(v, v.select) for v in edge.verts]
        cls._ensure_selected((edge,))

        if cls._analyze_selection(bm)[0] not in allowed_states:
            edge.select = False
            for v, sel in prev_vert_sel:
                v.select = sel
            return False

        cls._update_select_history(bm, edge, add=True)
        return True

    # Atomically deselects a single edge without dropping neighboring selected edges of shared faces
    @classmethod
    def _try_deselect_edge(cls, bm, edge, allowed_states):
        selected_faces = [f for f in edge.link_faces if f.select]
        keep_edges = {e for f in selected_faces for e in f.edges if e.select and e != edge}
        prev_vert_sel = [(v, v.select) for v in edge.verts]

        # Clear only selected faces because bmesh cascades face deselection to all its edges
        for f in selected_faces:
            f.select = False
        edge.select = False
        cls._ensure_selected(keep_edges)

        for v in edge.verts:
            v.select = any(ne.select for ne in v.link_edges)

        if cls._analyze_selection(bm)[0] not in allowed_states:
            edge.select = True
            for v, sel in prev_vert_sel:
                v.select = sel
            cls._ensure_selected(keep_edges)
            for f in selected_faces:
                f.select = True
            return False

        cls._update_select_history(bm, edge, add=False)
        return True

    def _edge_screen_hit(self, edge, mouse_2d, brush_radius, ctx_data):
        (
            region, rv3d, view_mat, clip_start,
            mat_world, mat_world_inv, bvh, bvh_faces, use_occlusion,
        ) = ctx_data

        proj = self._project_edge_2d(
            mat_world @ edge.verts[0].co,
            mat_world @ edge.verts[1].co,
            region, rv3d, view_mat, clip_start,
        )
        if proj is None:
            return None

        p0, p1, v0_clip, v1_clip = proj
        dist, closest_t = self._point_to_segment_dist_2d(mouse_2d, p0, p1)
        if dist > brush_radius:
            return None

        if use_occlusion and not self._is_edge_visible(
            edge, closest_t, p0, p1, v0_clip, v1_clip,
            bvh, bvh_faces, region, rv3d, mat_world_inv,
        ):
            return None

        return dist

    def _apply_to_closest_edge(self, edges, mouse_2d, brush_radius, ctx_data, action):
        hits = [
            (dist, edge)
            for edge in edges
            if not edge.hide
            and (dist := self._edge_screen_hit(edge, mouse_2d, brush_radius, ctx_data)) is not None
        ]
        hits.sort(key=lambda item: item[0])
        return any(action(edge) for _, edge in hits)

    def _build_view_context(self, context, bm, obj):
        space = context.space_data
        use_occlusion = not self._is_xray_enabled(space)
        if use_occlusion:
            if self._bvh is None:
                self._bvh, self._bvh_faces = self._build_visible_bvh(bm)
            bvh, bvh_faces = self._bvh, self._bvh_faces
        else:
            bvh, bvh_faces = None, None

        mat_world = obj.matrix_world
        return (
            context.region,
            context.region_data,
            context.region_data.view_matrix,
            space.clip_start,
            mat_world,
            mat_world.inverted_safe(),
            bvh,
            bvh_faces,
            use_occlusion,
        )

    def _iter_chain_candidates(self, endpoints, selected_set, degree, mat_world, tol_angle):
        tol_eps = tol_angle + 1e-6
        for v_end in endpoints:
            e_end = self._find_endpoint_edge(v_end, selected_set)
            if e_end is None:
                continue
            v_end_w = mat_world @ v_end.co
            dir_chain = v_end_w - (mat_world @ e_end.other_vert(v_end).co)
            if dir_chain.length_squared < 1e-12:
                continue

            for cand in v_end.link_edges:
                if cand.hide or cand.select or cand == e_end:
                    continue
                v_new = cand.other_vert(v_end)
                # Disallow branching into interior vertices; degree 1 endpoints may close a loop
                if degree.get(v_new, 0) >= 2:
                    continue
                dir_new = (mat_world @ v_new.co) - v_end_w
                if dir_new.length_squared < 1e-12 or dir_chain.angle(dir_new) > tol_eps:
                    continue
                yield cand

    def _step_select(self, bm, mouse_2d, brush_radius, tol_angle, ctx_data, is_press):
        state, selected_set, degree, endpoints = self._analyze_selection(bm)
        changed = False

        if state == 'INVALID':
            # Disconnected pieces or branching: reset on press and start a new chain
            if not is_press:
                return False
            self._deselect_all(bm)
            state = 'EMPTY'
            changed = True

        if state == 'LOOP':
            return changed

        if state == 'EMPTY':
            self._clean_select_history(bm)
            return self._apply_to_closest_edge(
                bm.edges, mouse_2d, brush_radius, ctx_data,
                lambda e: self._try_select_edge(bm, e, {'CHAIN'}),
            ) or changed

        # state == 'CHAIN': extend only from the chain endpoints
        candidates = self._iter_chain_candidates(endpoints, selected_set, degree, ctx_data[4], tol_angle)
        return self._apply_to_closest_edge(
            candidates, mouse_2d, brush_radius, ctx_data,
            lambda e: self._try_select_edge(bm, e, {'CHAIN', 'LOOP'}),
        ) or changed

    def _step_deselect(self, bm, mouse_2d, brush_radius, ctx_data):
        # Stop removing further edges during the same stroke after opening a closed loop
        if self._opened_loop_in_stroke:
            return False

        state, selected_set, _degree, endpoints = self._analyze_selection(bm)
        if state in ('EMPTY', 'INVALID'):
            return False

        if state == 'LOOP':
            # Remove a single edge under the cursor to turn the loop into an open chain
            opened = self._apply_to_closest_edge(
                selected_set, mouse_2d, brush_radius, ctx_data,
                lambda e: self._try_deselect_edge(bm, e, {'CHAIN'}),
            )
            if opened:
                self._opened_loop_in_stroke = True
            return opened

        # state == 'CHAIN': only endpoint edges can be deselected
        end_edges = {
            e_end for v_end in endpoints
            if (e_end := self._find_endpoint_edge(v_end, selected_set)) is not None
        }
        return self._apply_to_closest_edge(
            end_edges, mouse_2d, brush_radius, ctx_data,
            lambda e: self._try_deselect_edge(bm, e, {'CHAIN', 'EMPTY'}),
        )

    def _apply_brush(self, context, event, is_press):
        obj = context.edit_object
        if obj is None or obj.type != 'MESH' or context.region_data is None:
            return

        bm = bmesh.from_edit_mesh(obj.data)
        settings = context.scene.chain_brush_select
        brush_radius = float(settings.brush_radius)
        tol_angle = float(settings.tolerance_angle)
        mouse_2d = Vector((float(event.mouse_region_x), float(event.mouse_region_y)))
        is_deselect = (self.deselect or bool(event.alt)) if is_press else bool(event.alt)

        _CursorOverlay.update(
            context, event.mouse_region_x, event.mouse_region_y,
            is_alt=is_deselect, force_redraw=True,
        )

        ctx_data = self._build_view_context(context, bm, obj)
        if is_deselect:
            changed = self._step_deselect(bm, mouse_2d, brush_radius, ctx_data)
        else:
            changed = self._step_select(bm, mouse_2d, brush_radius, tol_angle, ctx_data, is_press)

        if changed:
            self._modified = True
            bmesh.update_edit_mesh(obj.data, loop_triangles=False, destructive=False)
            if context.area is not None:
                context.area.tag_redraw()

    def _finish(self, context, event=None):
        _overlay.is_modal = False
        _overlay.is_alt = bool(event.alt) if event is not None else False
        self._bvh = None
        self._bvh_faces = None
        self._opened_loop_in_stroke = False
        if context.area is not None:
            context.area.tag_redraw()

    def invoke(self, context, event):
        if context.area is None or context.area.type != 'VIEW_3D' or context.region_data is None:
            return {'CANCELLED'}

        # Switch to edge select mode so selected chains display properly
        msm = context.tool_settings.mesh_select_mode
        if tuple(msm) != (False, True, False):
            context.tool_settings.mesh_select_mode = (False, True, False)

        self._bvh = None
        self._bvh_faces = None
        self._modified = False
        self._opened_loop_in_stroke = False

        _CursorOverlay.ensure_handler()
        _overlay.is_modal = True
        self._apply_brush(context, event, is_press=True)

        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        # Allow viewport navigation without exiting the tool
        if event.type in _PASSTHROUGH_NAV_EVENTS:
            return {'PASS_THROUGH'}

        if event.type in _ALT_EVENTS:
            if event.value in {'PRESS', 'RELEASE'}:
                _overlay.is_alt = _CursorOverlay.resolve_alt(event)
                if context.area is not None:
                    context.area.tag_redraw()
            return {'RUNNING_MODAL'}

        if event.type == 'MOUSEMOVE':
            self._apply_brush(context, event, is_press=False)
            return {'RUNNING_MODAL'}

        if (event.type == 'LEFTMOUSE' and event.value == 'RELEASE') or event.type == 'ESC':
            result = {'FINISHED'} if self._modified else {'CANCELLED'}
            self._finish(context, event)
            return result

        return {'PASS_THROUGH'}

    def cancel(self, context):
        self._finish(context, None)


# ---------------------------------------------------------------------------
# Fallback gizmo for initial cursor positioning when entering the viewport
# ---------------------------------------------------------------------------

class MCAQUADTOOLS_GT_chain_brush_cursor(Gizmo):
    bl_idname = "VIEW3D_GT_chain_brush_cursor"

    def setup(self):
        self.use_draw_modal = False
        self.use_draw_hover = False
        self.use_select_background = False
        self.use_tooltip = False
        self.hide_select = False

    def draw(self, context):
        pass

    def test_select(self, context, location):
        if not _CursorOverlay.is_tool_active(context):
            return -1
        if _overlay.is_modal:
            _CursorOverlay.ensure_handler()
            return -1
        _CursorOverlay.update(context, location[0], location[1], ensure_handler=True)
        return -1

    def invoke(self, context, event):
        return {'PASS_THROUGH'}

    def modal(self, context, event, tweak):
        return {'PASS_THROUGH'}


class MCAQUADTOOLS_GGT_chain_brush_cursor(GizmoGroup):
    bl_idname = "VIEW3D_GGT_chain_brush_cursor"
    bl_label = "Chain Brush Cursor"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'WINDOW'
    bl_options = {'PERSISTENT'}

    @classmethod
    def poll(cls, context):
        return _CursorOverlay.is_tool_active(context)

    def setup(self, context):
        self.gizmos.new(MCAQUADTOOLS_GT_chain_brush_cursor.bl_idname)
        _CursorOverlay.ensure_handler()

    def draw_prepare(self, context):
        if _CursorOverlay.is_tool_active(context):
            _CursorOverlay.ensure_handler()


# ---------------------------------------------------------------------------
# Toolbar tool (WorkSpaceTool)
# ---------------------------------------------------------------------------

class MCAQUADTOOLS_TL_chain_brush_select(WorkSpaceTool):
    bl_space_type = 'VIEW_3D'
    bl_context_mode = 'EDIT_MESH'
    bl_idname = TOOL_IDNAME
    bl_label = "Egde Chain Selector"
    bl_description = (
        "A tool for selecting a single chain of edges in mesh edit mode.\n"
        "LMB — select an edge; Alt+LMB — de-select an edge."
    )
    bl_icon = "ops.generic.select_circle"
    bl_widget = None
    bl_keymap = (
        (
            OPERATOR_1_IDNAME,
            {"type": 'LEFTMOUSE', "value": 'PRESS', "alt": True},
            {"properties": [("deselect", True)]},
        ),
        (
            OPERATOR_1_IDNAME,
            {"type": 'LEFTMOUSE', "value": 'PRESS'},
            {"properties": [("deselect", False)]},
        ),
        (
            OPERATOR_2_IDNAME,
            {"type": 'MOUSEMOVE', "value": 'ANY', "any": True},
            None,
        ),
        (
            OPERATOR_2_IDNAME,
            {"type": 'LEFT_ALT', "value": 'ANY', "any": True},
            None,
        ),
        (
            OPERATOR_2_IDNAME,
            {"type": 'RIGHT_ALT', "value": 'ANY', "any": True},
            None,
        ),
    )

    def draw_settings(context, layout, tool):
        settings = context.scene.chain_brush_select
        layout.prop(settings, "brush_radius", text="Radius")
        layout.prop(settings, "tolerance_angle", text="Tolerance Angle")


# ---------------------------------------------------------------------------
# Add-on registration / unregistration
# ---------------------------------------------------------------------------

def _addon_classes():
    return (
        ChainBrushSelectSettings,
        MCAQUADTOOLS_OT_chain_brush_cursor_track,
        MCAQUADTOOLS_OT_chain_brush_select,
        MCAQUADTOOLS_GT_chain_brush_cursor,
        MCAQUADTOOLS_GGT_chain_brush_cursor,
    )


def register():
    for cls in _addon_classes():
        bpy.utils.register_class(cls)

    bpy.types.Scene.chain_brush_select = PointerProperty(type=ChainBrushSelectSettings)

    bpy.utils.register_tool(
        MCAQUADTOOLS_TL_chain_brush_select,
        after=tool_grid_fill.TOOL_IDNAME,
        separator=False,
        group=True,
    )


def unregister():
    _CursorOverlay.remove_handler()

    try:
        bpy.utils.unregister_tool(MCAQUADTOOLS_TL_chain_brush_select)
    except Exception:
        pass

    if hasattr(bpy.types.Scene, "chain_brush_select"):
        del bpy.types.Scene.chain_brush_select

    for cls in reversed(_addon_classes()):
        bpy.utils.unregister_class(cls)


# if __name__ == "__main__":
#     register()
