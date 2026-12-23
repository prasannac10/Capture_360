"""Authoritative native-resolution tiled AI inference entry point."""

from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import torch
import yaml
from PIL import Image
from panorama.stitching.profiles import validate_frame_set
from .data.tile_dataset import VariableTilePanoramaDataset, iter_tile_batches
from .highres_correction import HighResolutionCorrectionPipeline, validate_mask
from .models.panorama_model import PanoramaModel
from .models.tile_spherical import panorama_contract
from .data.native_rgb import native_source
from .data.exposure import stitcher_exposure


def run_tiled_inference(
    scene, config_path, output_dir=None, checkpoint=None, profile="auto", harmonize_overlaps=None,
):
    config_path = Path(config_path).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    mode = config.get('ai_pipeline', {}).get('mode', 'tiled_neural')
    if mode == 'joint_photos':
        mode = config['ai_pipeline']['calibrated_mode']
    detail = config.get('model', {}).get('detail', {})
    detail_mode = detail.get('mode', 'features')
    if harmonize_overlaps is None:
        harmonize_overlaps = config.get('inference', {}).get('harmonize_overlaps', False)
    if not isinstance(harmonize_overlaps, bool):
        raise ValueError('inference.harmonize_overlaps must be a boolean')
    if detail_mode == 'learned_fusion' and harmonize_overlaps:
        raise ValueError('The learned_fusion model estimates per-photo color and overlap weights internally; disable harmonize_overlaps')
    if mode == 'source_preserving':
        if harmonize_overlaps:
            raise ValueError('Overlap harmonization requires tiled_neural mode')
        if checkpoint is not None:
            raise ValueError('A panorama checkpoint is for tiled_neural mode; source_preserving uses per-task checkpoints')
        from .source_inference import run_source_inference
        return run_source_inference(scene, config, config_path, output_dir, profile)
    if mode != 'tiled_neural':
        raise ValueError('Unknown ai_pipeline mode')
    model_cfg, inference_cfg = config["model"], config["inference"]
    checkpoint_path = Path(checkpoint) if checkpoint else config_path.parent / inference_cfg['checkpoint']
    device, scene = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        Path(scene).resolve(),
    )
    correction_pipeline = HighResolutionCorrectionPipeline(config, config_path, device)
    if detail_mode == 'learned_fusion':
        if any(enabled for stage, enabled in correction_pipeline.toggles.items() if stage != 'combined'):
            raise ValueError('Use the combined correction network for learned_fusion')
        finisher = correction_pipeline.models.get('combined')
        if finisher is not None and not getattr(finisher, 'inference_halo', 0):
            raise ValueError('Learned fusion requires a v2 combined correction checkpoint for float inference')
    shape = (model_cfg['output_height'], model_cfg['output_width'])
    from panorama.stitching.defects import load_defect_masks, union_masks, save_defect_masks
    defects = load_defect_masks(scene, shape)
    correction_mask = union_masks(defects, ('missing_coverage', 'photographer', 'other'))
    auxiliary = {'ghost_mask': defects.get('moving_objects')}
    dataset = VariableTilePanoramaDataset(
        scene.parent,
        False,
        model_cfg["tile_size"],
        model_cfg["tile_overlap"],
        config["input"]["min_frames"],
        config["input"]["max_frames"],
        input_config=config['input'], profile=profile,
        exposure_config=stitcher_exposure(config['input'], detail_mode),
        match_white_balance=harmonize_overlaps,
    )
    sample = dataset[
        next(
            index
            for index, path in enumerate(dataset.scenes)
            if path.resolve() == scene
        )
    ]
    profile_name, _ = validate_frame_set(sample['image_size'].int().tolist(), config['input'], profile)
    state = torch.load(
        checkpoint_path.resolve(), map_location='cpu', weights_only=False
    )
    expected_contract = panorama_contract(detail_mode)
    if detail_mode != 'features' and state.get('contract') != expected_contract:
        raise ValueError(f'Native RGB blending requires {expected_contract}; retrain with the current preprocessing')
    trained_detail = state.get('config', {}).get('model', {}).get('detail', {})
    if (trained_detail.get('mode', 'features') != detail_mode
            or (detail_mode != 'features' and trained_detail.get('residual_scale', .1) != detail.get('residual_scale', .1))):
        raise ValueError('Panorama detail architecture differs from checkpoint; use the matching training config')
    if state.get('contract') != expected_contract and not inference_cfg.get('allow_legacy_checkpoint', False):
        raise ValueError(f'Checkpoint contract does not match {expected_contract}. Retrain, or explicitly set inference.allow_legacy_checkpoint for a same-architecture comparison only.')
    trained_exposure = stitcher_exposure(state.get('config', {}).get('input', {}), detail_mode)
    inference_exposure = stitcher_exposure(config['input'], detail_mode)
    if state.get('contract') == expected_contract and trained_exposure != inference_exposure:
        raise ValueError('Exposure preprocessing must match the training checkpoint configuration')
    model = PanoramaModel(
        model_cfg["feature_dim"],
        (model_cfg["pano_feature_height"], model_cfg["pano_feature_width"]),
        (model_cfg["output_height"], model_cfg["output_width"]),
        model_cfg["tile_size"],
        model_cfg["encoder"]["backbone"],
        False,  # A complete checkpoint supplies all encoder weights; no download.
        model_cfg["attention"]["heads"],
        model_cfg["attention"].get("layers", 2),
        inference_cfg.get("output_tile", 1024),
        detail_mode=detail_mode,
        residual_scale=detail.get('residual_scale', .1),
    ).to(device)
    weights = state.get('ema') if isinstance(state, dict) and inference_cfg.get('use_ema', True) else None
    model.load_state_dict(weights if weights is not None else state.get("model", state), strict=True)
    checkpoint_contract = state.get('contract')
    selected_weights = 'ema' if weights is not None else 'model'
    del state, weights
    model.eval()
    batch_size = int(inference_cfg.get("tile_batch_size", 4))
    source_sampler = native_source(detail_mode, sample, coverage_size=shape, harmonize=harmonize_overlaps)
    with torch.inference_mode():
        prediction = model.forward_scene(
            lambda: iter_tile_batches(
                sample, model_cfg["tile_size"], model_cfg["tile_overlap"], batch_size
            ),
            sample["image_size"],
            sample["camera_params"],
            sample["poses"],
            batch_size,
            source_sampler=source_sampler,
        )[0]
    float_panorama = prediction.permute(1, 2, 0).float().cpu().numpy()
    del prediction, model
    initial = np.empty(float_panorama.shape, dtype=np.uint8)
    for y in range(0, len(initial), 128):
        initial[y:y+128] = np.rint(float_panorama[y:y+128] * 255).clip(0, 255)
    float_finish = detail_mode == 'learned_fusion' and 'combined' in correction_pipeline.models
    if not float_finish:
        del float_panorama
    output = (
        Path(output_dir or config_path.parent / inference_cfg["output_dir"])
        / sample["scene"]
    )
    output.mkdir(parents=True, exist_ok=True)
    Image.fromarray(initial).save(output / "initial_panorama.png")
    Image.fromarray(initial).save(
        output / "initial_panorama.tiff", compression="tiff_deflate"
    )
    if source_sampler is not None:
        coverage = source_sampler.coverage_map.numpy()
        Image.fromarray(coverage.astype(np.uint8) * 255).save(output / 'coverage_mask.png')
        defects = load_defect_masks(scene, shape, coverage=coverage)
        correction_mask = union_masks(defects, ('missing_coverage', 'photographer', 'other'))
        auxiliary = {'ghost_mask': defects.get('moving_objects')}
    if 'nadir_zenith' in correction_pipeline.models:
        validate_mask(correction_mask, shape)
    if 'ghost_removal' in correction_pipeline.models:
        validate_mask(auxiliary.get('ghost_mask'), shape)
    if float_finish:
        corrected, corrections = correction_pipeline.finish_learned_panorama(
            float_panorama, coverage, model_cfg['tile_size'])
        del float_panorama
    else:
        corrected, corrections = correction_pipeline.run(
            initial, correction_mask, model_cfg["tile_size"], model_cfg["tile_overlap"],
            output_dir=output, auxiliary=auxiliary, defect_masks=defects)
    Image.fromarray(corrected).save(output / "final_corrected_panorama.png")
    Image.fromarray(corrected).save(output / "final_panorama.png")
    Image.fromarray(corrected).save(
        output / "final_corrected_panorama.tiff", compression="tiff_deflate"
    )
    metadata = {
        "scene": sample["scene"],
        "capture_profile": profile_name,
        "input_resolution": sample["image_size"].int().tolist(),
        "frames": len(sample["frame_paths"]),
        "tiles_per_frame": [len(specs) for specs in sample["tile_specs"]],
        "tile_size": model_cfg["tile_size"],
        "tile_overlap": model_cfg["tile_overlap"],
        "output_resolution": [model_cfg["output_width"], model_cfg["output_height"]],
        "checkpoint": str(checkpoint_path),
        "checkpoint_contract": checkpoint_contract,
        "inference_contract": expected_contract,
        "detail_mode": detail_mode,
        "harmonize_overlaps": harmonize_overlaps,
        "exposure": sample['exposure'],
        "weights": selected_weights,
        "device": str(device),
        "corrections": corrections,
        "defects": save_defect_masks(output, defects),
    }
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(output / "final_corrected_panorama.tiff")
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", required=True)
    parser.add_argument("--config", default="../stitching/config.yaml")
    parser.add_argument("--checkpoint")
    parser.add_argument("--output-dir")
    parser.add_argument('--harmonize-overlaps', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument(
        "--profile",
        default="auto",
        choices=["auto", "dslr_fisheye", "drone_still", "mobile", "mobile_square", "mobile_landscape"],
    )
    args = parser.parse_args()
    run_tiled_inference(
        args.scene,
        Path(__file__).resolve().parent / args.config,
        args.output_dir,
        args.checkpoint,
        args.profile,
        args.harmonize_overlaps,
    )


if __name__ == "__main__":
    main()
