# Capture360

Capture360 has two independently developed components:

- **`app/`** — Android guided 360 capture application.
- **`panorama/`** — Python panorama generation, separated into `pano_ai/`, `pano_classical/`, and the configuration-driven `stitching/` dispatcher.

## Android stitching architecture

The app uses a shared capture/stitch/persist shell behind `PanoramaStitcher`. The user can switch between **OpenCV** and **AI** stitching. Captured frames retain their sensor-fusion poses; the AI path consumes those poses instead of inferring ordering from file timestamps.

Both paths pass through a shared, ordered `PanoramaCorrection` chain. The stages are independently toggleable: equirectangular finish, nadir/zenith cleanup, glare removal, dot removal, color correction, and sharpening. They are disabled/no-op by default because the available dataset contains only raw->final labels. Training correction stages requires synthetic per-step supervision and is deferred.

## Learned stitcher

The Python photo entry point uses one joint camera, seam and color model. It accepts overlapping original photos in portrait or landscape orientation and exports a 12000 × 6000 panorama. Train once on paired scenes and use the same checkpoint for photo inference. The calibrated session and classical tools remain available for existing projects. [Training guide](panorama/pano_ai/README.md) · [Interactive model architecture](panorama/pano_ai/model_architecture.html)

## Build

From the repository root:

```bash
./gradlew assembleDebug
```

or on Windows PowerShell:

```powershell
./gradlew.bat assembleDebug
```

The Docker build uses the root `Dockerfile`.

## AI model deployment

The joint photo model runs in PyTorch. Android deployment needs a compatible
runtime for the camera estimator and native renderer. The existing export
command describes the older calibrated tiled runtime:

```bash
python -m panorama.pano_ai.export --output panorama/pano_ai/artifacts/tiled_runtime_contract.json
```

This JSON is not a trained model artifact. Android integration needs a compatible
deployment implementation; the repository does not supply a fake/untrained ONNX model.

## Smoke test

Run synthetic AI regression checks from the repository root:

```bash
python -B -m unittest panorama.pano_ai.tests.test_native_detail
python -B -m unittest discover -s panorama/pano_ai/tests
```

These verify model/data contracts, actual gradient updates, checkpoint reload,
and detail rendering on the 12K coordinate lattice. They do not establish real
capture quality or full-12K GPU memory/latency.
