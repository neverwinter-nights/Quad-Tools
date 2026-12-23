# Quad Tools

An add-on for `Blender` 3D editor containing a collection of tools for drawing 
simple quad polygons.

## Tools

List of included tools is following.

| Tool | Functionality |
| :--- | :--- |
| Quad Pen | Creates vertices, automatically connects them with edges and makes quad polygons over them. |
| Grid Fill | An interactive tool to fill gaps between chains of edges with polygons of various types.|
| Edge Chain Selector | A tool for selecting a single chain of connected edges.|
| Slide Relax | A tool for moving (sliding) and relaxing a grid of quad polygons.|
| Relaxation & Smoothing | Brushes for tangential relaxation and laplacian smoothing.|

### Notes

1. The `Quad Pen` tool changes cursor type depending on the snapping target, 
i.e. when snapping to a vertex, it shows a yellow circle; when snapping to an 
edge is possible, it shows a red circle; otherwise it shows a big green or cyan 
dot depending on the underlying  surface. The tool supports big meshes with up 
to 1 million polygons in them; greater sizes are not guaranteed to work well.

2. The `Grid Fill` tool works in two steps: select the first chain of edges,
   then press `Enter`, then do the same with a second chain of edges. The tool has
   a fill mode named `Gmsh-Blossom`; it is only available when `gmsh` library is
   installed into the `Blender` editor. Instructions about installation of `gmsh` 
library into `Blender` 5 editor is available on 
[this page](How%20to%20install%20Gmsh%20in%20Blender%205.md). The tool is able to work
   without third-party libraries.

3. Edge selection is done with a left mouse button (LMB) click. De-selection 
is made with an Alt+LMB click and is only possible on chain's ends.

4. Slide and Relax actions are wise enough to ignore edges marked as Sharp, 
Seam and those edges which are at located at the mesh's end (edge). 

5. Relaxation & Smoothing are very basic tools for simple cases.

6. This add-on was created mostly with an artificial idiot (A.I.) as a coder, 
thus, be ready to see some strange `Python` code inside. The source code should 
not contain major bugs, but some minor mistakes can be found. If you find any 
of them, let us know in the `Issues` section of this *GitHub* repository.

## Requirements

* The add-on requires `Blender` editor of version 5.0 or later.
* To use `Grid Fill` tool in `Gmsh-Blossom` mode, `gmsh` library is required.
