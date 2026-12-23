# Inputs and coordinate conventions

## Image preparation

The public interface accepts filenames, Pillow RGB images, or RGB `uint8` NumPy arrays. Array shape is `[height, width, 3]`. OpenCV BGR arrays must be converted to RGB first.

The query must already be undistorted. Its 3×3 `K` uses pixel coordinates in the supplied image, with positive focal lengths and zero skew. The reference must have orthogonal raster axes and a known 2×2 pixel-to-metric Jacobian `map_J`. Sheared maps should be rectified before inference.

Both full images are resized to 512×384 without cropping, padding, or yaw alignment. If `Aq` and `Am` denote the query and map image-coordinate scale transforms, the implementation uses `K_processed = Aq @ K` and `J_processed = map_J @ inv(Am)`. RGB values are divided by 255. There is no ImageNet normalization.

## Position

The model predicts offsets along the reference raster's right/down axes. Its origin is `(W/2, H/2)`, matching the trained checkpoint. Positive scales are the norms of the two columns of the processed `map_J`. Geographic heading is not supplied to the raster geometry embedding.

The location in processed reference pixels is computed as:

```python
uv = [W / 2, H / 2] + xy_raster_m / column_norms(J_processed)
```

The API also returns the corresponding coordinates in the original reference image. If the known metric reference center is supplied, the projected metric position is:

```python
xy_map_m = map_center_xy + J_processed @ (uv - [W / 2, H / 2])
```

Predictions are not restricted to the reference bounds. A query camera center can lie outside the candidate map while the observed ground region overlaps it.

## Rotation

The included AnyVisLoc example uses `rotation_convention="anyvisloc"`. This setting decodes the checkpoint's rotation output into a physical East/North/Up-to-camera rotation without using the query's ground-truth position or angles.

`R_map_to_camera` is world-to-camera. Its transpose maps OpenCV camera vectors to East/North/Up. OpenCV camera axes are right, down, and forward.

The position's raster right/down axes are distinct from the rotation's East/North/Up basis. Use `map_J` to convert raster displacements to projected map coordinates. Use the decoded rotation rather than `raw_rotation_label` when visualizing camera orientation.

## Output fields

| Field | Meaning |
| --- | --- |
| `xy_raster_m` | Two raster-local horizontal offsets in meters |
| `R_map_to_camera` | Decoded 3×3 map-to-camera proper rotation |
| `raw_rotation_label` | Original network rotation matrix before dataset decoding |
| `reference_uv` | Location in the original reference image |
| `processed_reference_uv` | Location in the 512×384 processed reference |
| `xy_map_m` | Projected metric XY, returned when `map_center_xy` is supplied |
| `processed_K`, `processed_map_J` | Calibration after resizing |

The network does not predict altitude. A complete 3D camera center requires an independent height estimate.
