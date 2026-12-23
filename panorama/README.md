# Capture360 panorama generation

Capture360 accepts drone and phone photos. The Python AI path trains one photo-to-panorama model. The classical stitcher and calibrated-session tools are also available.

## Project layout

| Directory | Purpose |
| --- | --- |
| `pano_classical/` | OpenCV/Hugin stitching, calibrated spherical composition and classical corrections |
| `pano_ai/` | AI models, data preparation, training, inference and learned corrections |
| `stitching/` | Shared configuration, camera-data contract and engine dispatch |

## Photo-to-panorama pipeline

Pass overlapping original pinhole photos to `python -m panorama.stitching.interface ai --images`. One jointly trained camera, seam and color model renders a 12000 × 6000 equirectangular panorama. Native source pixels are sampled directly. Its training job uses final panorama references and optional camera labels. An alpha channel records source coverage.

Use the [training and inference guide](pano_ai/README.md) and [interactive model architecture](pano_ai/model_architecture.html). Calibrated session checkpoints and the classical pipeline have separate entry points documented in that guide.
