<div align="center">

# R²Loc
### Raster-and-Ray Geometry for Feed-Forward UAV-to-Map Localization

**A UAV image + a georeferenced map → metric position and camera orientation**

[![Paper](https://img.shields.io/badge/arXiv-2612.36846-B31B1B?logo=arxiv)](https://arxiv.org/abs/2612.36846)
[![Online demo](https://img.shields.io/badge/🤗%20Hugging%20Face-Online%20Demo-FFD21E)](https://huggingface.co/spaces/xswl123/R2Loc-Demo)
[![Model weights](https://img.shields.io/badge/🤗%20Hugging%20Face-Model%20Weights-FFD21E)](https://huggingface.co/xswl123/R2Loc)

If you find this repository helpful, please consider giving it a ⭐!

</div>

R²Loc localizes a calibrated UAV image in a candidate georeferenced map in a single forward pass. It combines visual features with **metric raster coordinates** for the map and **camera-ray encodings** for the UAV image. Visual-conditioned gates integrate these geometric features before cross-view decoding. The model predicts horizontal position in meters and full camera orientation, giving a **5-DoF pose** without requiring a DSM at inference.

![Overview of R2Loc from the paper](assets/overview_readme.png)

This release provides the trained model, inference code, and a calibrated single-pair example.

## Contents

- [Qualitative results](#qualitative-results)
- [Online demo](#online-demo)
- [Installation](#installation)
- [Model weights](#model-weights)
- [Quick start](#quick-start)
- [Python API](#python-api)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)

## Qualitative results

![R2Loc test-set localization results across six datasets](assets/localization_results.gif)

Test-set localization examples on **OrthoLoC, AEM-Ortho, AnyVisLoc, AirZoo-Real, GeoRVLF, and UAVD4L**. Each dataset cycles through five image pairs, showing the UAV image, reference map, and camera pose in 3D.

**[Download the video](assets/localization_results.mp4)** · **[Interactive gallery](docs/gallery.html)** · [Gallery instructions](docs/README.md)

To use the interactive controls, download the repository and open `index.html`, or follow the local-server instructions in the gallery README.

## Online demo

Try the [Hugging Face demo](https://huggingface.co/spaces/xswl123/R2Loc-Demo) with the included [DJI UAV image](examples/hf_demo/DJI_20260709154106_0017_D.JPG) and [georeferenced TIFF map](examples/hf_demo/test_ref.tif). Download and upload both original files, select **Auto metadata** and **Aircraft yaw**, then click **Localize**. If you have your own DJI imagery and are unsure how to use it, start with this example as a guide to the upload workflow.

## Installation

Python 3.10 or newer is required. CUDA inference has been checked on an NVIDIA RTX 4090 with PyTorch 2.5.1 and CUDA 12.1. The package includes a PyTorch implementation of 2D RoPE, so no custom CUDA extension is required.

```bash
conda create -n r2loc python=3.10 -y
conda activate r2loc

# Choose the PyTorch build that matches your CUDA environment.
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -e .
```

CPU inference is available with `--device cpu`. A CUDA GPU is recommended.

## Model weights

The trained checkpoint is available on [Hugging Face](https://huggingface.co/xswl123/R2Loc). [Download r2loc.pt directly](https://huggingface.co/xswl123/R2Loc/resolve/main/r2loc.pt?download=true), or download it with Python:

```python
from huggingface_hub import hf_hub_download

checkpoint_path = hf_hub_download(
    repo_id="xswl123/R2Loc",
    filename="r2loc.pt",
    local_dir="weights",
)
print(checkpoint_path)
```

## Quick start

Run the included AnyVisLoc pair:

```bash
python -m r2loc.demo \
  --checkpoint weights/r2loc.pt \
  --query examples/anyvisloc_pair/query.png \
  --reference examples/anyvisloc_pair/reference.png \
  --metadata examples/anyvisloc_pair/metadata.json \
  --output outputs/first_pair \
  --device cuda
```

The command saves `prediction.json` with the metric position and decoded rotation, and `localization.png` with the UAV image and a predicted-position marker on the reference map. Use a new output directory for each run. Add `--amp` for optional CUDA FP16 inference.

### Your own image pair

Supply an RGB UAV image, an RGB orthographic or satellite reference, and a JSON calibration file. Images must already be undistorted and correctly oriented. `K` belongs to the supplied UAV image. `map_J` maps reference-image pixel displacements to metric map XY.

```json
{
  "K": [[600.0, 0.0, 512.0], [0.0, 600.0, 384.0], [0.0, 0.0, 1.0]],
  "map_J": [[0.20, 0.0], [0.0, -0.20]],
  "rotation_convention": "anyvisloc"
}
```

This example calibration describes a 1024×768 query and a north-up map at 0.20 m/pixel. Replace it with your own values. Both full images are resized to 512×384 with calibration updated internally. Inference uses neither a ground-truth query pose nor yaw alignment.

The included example uses `rotation_convention="anyvisloc"`, which decodes the predicted orientation into an East/North/Up-to-camera rotation. See [input and coordinate conventions](docs/coordinates.md) for calibration and output definitions.

## Python API

```python
import json
from r2loc import R2LocPredictor

with open("examples/anyvisloc_pair/metadata.json") as stream:
    calibration = json.load(stream)

predictor = R2LocPredictor.from_checkpoint("weights/r2loc.pt", device="cuda")
prediction = predictor.predict(
    reference="examples/anyvisloc_pair/reference.png",
    query="examples/anyvisloc_pair/query.png",
    K=calibration["K"],
    map_J=calibration["map_J"],
    rotation_convention=calibration["rotation_convention"],
)

print(prediction["xy_raster_m"])
print(prediction["R_map_to_camera"])
```

`xy_raster_m` contains horizontal offsets from the reference center in meters, positive toward raster right and down. `R_map_to_camera` maps the declared metric frame to OpenCV camera axes: right, down, forward. These position and rotation conventions are distinct. Use the decoded rotation for visualization.

To obtain projected map coordinates, provide `map_center_xy=[x, y]` in the known map frame. The returned `xy_map_m` uses `map_J` to convert the predicted raster displacement. Geographic longitude and latitude additionally require the map projection.

## Citation

If you find this work useful, please cite:

```bibtex
@article{ye2026r2loc,
  title   = {R2Loc: Raster-and-Ray Geometry for Feed-Forward UAV-to-Map Localization},
  author  = {Ye, Yibin and Teng, Xichao and Chen, Shuo and Song, Xiaokai and Yu, Qifeng and Li, Zhang},
  journal = {arXiv preprint arXiv:2612.36846},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.36846}
}
```

## Acknowledgements

Our backbone builds on [reloc3r](https://github.com/ffrivera0/reloc3r) and [CroCo](https://github.com/naver/croco). Camera-ray encodings and residual pose-head components acknowledge [MaRePo](https://github.com/nianticlabs/marepo).

We thank the creators of [AnyVisLoc](https://github.com/UAV-AVL/Benchmark), [OrthoLoC](https://github.com/deepscenario/OrthoLoC), [AerialExtreMatch](https://github.com/Xecades/AerialExtreMatch), [AirZoo](https://github.com/nudt-sawlab/AirZoo), [GeoRVLF](https://github.com/anbily/GeoRVLF_Dataset), and [UAVD4L](https://github.com/RingoWRW/UAVD4L) for sharing their datasets. AEM-Ortho is constructed from AerialExtreMatch reference data.

Code is provided under CC BY-NC-SA 4.0. Source images retain their dataset terms. See [attribution and terms](docs/credits.md).
