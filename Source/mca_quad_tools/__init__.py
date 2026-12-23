import importlib
from . import (
    tool_quad_pen,
    tool_grid_fill,
    tool_edge_chain_selector,
    tool_slide_relax,
    tools_relax,
)

modules = (
    tool_quad_pen,
    tool_grid_fill,
    tool_edge_chain_selector,
    tool_slide_relax,
    tools_relax,
)

# Support Blender's "Reload Scripts" operator during development.
if "bpy" in locals():
    for m in modules:
        importlib.reload(m)

import bpy

def register():
    for m in modules:
        m.register()

def unregister():
    # Unregister in reverse order to avoid dependency errors.
    for m in reversed(modules):
        m.unregister()
