# Interactive localization gallery

Download the repository and open `index.html` in a browser with WebGL support. No model checkpoint or Python environment is required to view these recorded results.

Alternatively, start a local server from the repository root:

```bash
python -m http.server 8000
```

Open <http://localhost:8000>.

Choose one of six datasets and use the numbered buttons, navigation arrows, or keyboard arrow keys to switch between five test examples. Each example contains the UAV image, reference map, and camera pose in 3D. Drag the 3D view to orbit, scroll to zoom, and use **Reset view** to restore the initial viewpoint.

- **Gold:** ground-truth UAV footprint on the reference map.
- **Green:** ground-truth camera position and orientation.
- **Coral:** R²Loc camera position and orientation.

Position and rotation errors are measured values for the displayed image pair. Map area ratio and footprint overlap are shown as ρ and o. The 2D and 3D panels use the same reference texture. Camera heights are shared for visualization only because R²Loc predicts horizontal position and orientation rather than altitude.

The README animation arranges the six datasets in three rows and two columns. Each image pair remains still for three seconds, followed by a three-second orbit of its 3D view. The five image pairs form a 30-second loop. The camera orbit changes only the viewer, not the measured camera poses.

Dataset images remain subject to their [source terms](credits.md).
