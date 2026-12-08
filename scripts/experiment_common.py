"""Run test-time augmentation and save predictions on the original MRI grid.

Spatial transforms come from the research experiment_common.py. The nnU-Net
array conversion and four-channel output follow its infer_member workflow.
"""

import argparse
from importlib import import_module
import json
import os
from pathlib import Path
import tempfile

import nibabel as nib
import numpy as np
from scipy.ndimage import rotate, zoom


LABELS = np.array([0, 1, 2, 4], dtype=np.uint8)
ROTATION_PLANES = ((0, 1), (0, 2), (1, 2))
STUDY_TTA = Path(__file__).resolve().parents[1] / "configs" / "tta_k24.json"


def tta_configurations(count, seed):
    """Sample the study's TTA distribution in its original random draw order."""
    if count < 2:
        raise ValueError("At least two TTA predictions are required")
    rng = np.random.RandomState(seed)
    configs = []
    for _ in range(count):
        if rng.choice(["single", "combo"], p=[0.6, 0.4]) == "single":
            kind = rng.choice(["rotation", "scale", "flip"], p=[0.4, 0.3, 0.3])
            if kind == "rotation":
                angle = rng.uniform(-20, 20)
                axes = ROTATION_PLANES[rng.randint(0, 3)]
                configs.append({"transform": "rotate", "angle": angle, "axes": axes})
            elif kind == "scale":
                configs.append({"transform": "scale", "factor": rng.uniform(0.8, 1.5)})
            else:
                configs.append({"transform": "flip", "axis": int(rng.choice([0, 1, 2]))})
            continue

        operations = []
        if rng.rand() < 0.4:
            operations.append(sample_combo_rotation(rng))
        if rng.rand() < 0.4:
            operations.append({"transform": "scale", "factor": rng.uniform(0.8, 1.5)})
        if rng.rand() < 0.3:
            operations.append({"transform": "flip", "axis": int(rng.choice([0, 1, 2]))})
        if not operations:
            operations.append(sample_combo_rotation(rng))
        configs.append({"transform": "combo", "operations": operations})
    return configs


def sample_combo_rotation(rng):
    axes = ROTATION_PLANES[rng.randint(0, 3)]
    return {"transform": "rotate", "angle": rng.uniform(-20, 20), "axes": axes}


def scale_array(data, factor, order):
    """严格保留原脚本的中心裁剪/补零缩放约定。"""
    result = zoom(data, factor, order=order, mode='constant', cval=0.0)
    shape = data.shape
    if factor > 1:
        starts = [(s - o) // 2 for s, o in zip(result.shape, shape)]
        return result[tuple(slice(s, s + o) for s, o in zip(starts, shape))]
    output = np.zeros(shape, dtype=result.dtype)
    starts = [(o - s) // 2 for o, s in zip(shape, result.shape)]
    output[tuple(slice(s, s + size) for s, size in zip(starts, result.shape))] = result
    return output


def transform(data, config, inverse=False, order=1):
    """外部变换留在XYZ网格；硬标签/有效视野使用最近邻。"""
    kind = config.get('transform')
    if kind is None:
        return data.copy()
    if kind == 'combo':
        operations = config['operations'][::-1] if inverse else config['operations']
        for operation in operations:
            data = transform(data, operation, inverse=inverse, order=order)
        return data
    if kind == 'flip':
        return np.flip(data, axis=config['axis']).copy()
    if kind == 'scale':
        return scale_array(data, 1 / config['factor'] if inverse else config['factor'], order)
    if kind == 'rotate':
        return rotate(data, -config['angle'] if inverse else config['angle'],
                      axes=config['axes'], reshape=False, order=order,
                      mode='constant', cval=0.0)
    raise ValueError('未知变换：' + str(kind))


def load_mri(paths):
    images = [nib.load(path) for path in paths]
    reference = images[0]
    if len(reference.shape) != 3:
        raise ValueError("Each MRI modality must be a three-dimensional NIfTI image")
    for path, image in zip(paths, images):
        if image.shape != reference.shape or not np.allclose(
            image.affine, reference.affine, atol=1e-4, rtol=1e-5
        ):
            raise ValueError(f"MRI grid does not match the first modality: {path}")
    arrays = np.stack([image.get_fdata(dtype=np.float32) for image in images])
    if not np.isfinite(arrays).all():
        raise ValueError("MRI intensities must be finite")
    return arrays, reference.affine, tuple(reference.header.get_zooms()[:3])


def load_nnunet(model_dir, device, folds, checkpoint):
    """Load the study's categorical nnU-Net v2 prediction interface."""
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    torch_device = torch.device(device)
    engine = nnUNetPredictor(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=False,
        perform_everything_on_device=torch_device.type == "cuda",
        device=torch_device,
        allow_tqdm=False,
    )
    engine.initialize_from_trained_model_folder(
        str(model_dir), use_folds=tuple(folds), checkpoint_name=checkpoint
    )

    def predict(images, spacing):
        # nnU-Net's SimpleITK implementation uses channel-first ZYX arrays.
        model_images = np.ascontiguousarray(images.transpose(0, 3, 2, 1))
        with torch.inference_mode():
            mask, probabilities = engine.predict_single_npy_array(
                model_images, {"spacing": list(reversed(spacing))}, None, None,
                save_or_return_probabilities=True,
            )
        mask = np.asarray(mask).transpose(2, 1, 0)
        probabilities = np.asarray(probabilities).transpose(0, 3, 2, 1)
        if probabilities.shape[0] == 5:
            probabilities = probabilities[LABELS]
        return mask, probabilities

    return predict


def load_predictor(specification):
    """Load a callable that returns common-label masks and probabilities."""
    module, separator, function = specification.partition(":")
    if not (module and separator and function):
        raise ValueError("Use module:function for --predictor")
    predictor = getattr(import_module(module), function)
    if not callable(predictor):
        raise TypeError(f"{specification} is not callable")
    return predictor


def reverse_prediction(mask, probabilities, config, shape, *, nnunet):
    mask = np.asarray(mask)
    probabilities = np.asarray(probabilities, dtype=np.float32)
    if mask.shape != shape or probabilities.shape != (4,) + shape:
        raise ValueError("Expected an XYZ mask and a (4,X,Y,Z) probability array")
    allowed_labels = [0, 1, 2, 3, 4] if nnunet else LABELS
    if not np.isin(mask, allowed_labels).all() or not np.isfinite(probabilities).all():
        raise ValueError("The predictor returned invalid labels or probabilities")

    inverse_mask = transform(mask.astype(np.uint8), config, inverse=True, order=0)
    if nnunet and np.any(inverse_mask == 3):
        conditional_mask = LABELS[np.argmax(probabilities, axis=0)]
        inverse_mask = transform(conditional_mask, config, inverse=True, order=0)

    inverse_probabilities = np.stack([
        transform(channel, config, inverse=True, order=1) for channel in probabilities
    ])
    np.clip(inverse_probabilities, 0, 1, out=inverse_probabilities)
    denominator = inverse_probabilities.sum(axis=0)
    missing = denominator < 1e-8
    inverse_probabilities[:, missing] = 0
    inverse_probabilities[0, missing] = 1
    denominator[missing] = 1
    inverse_probabilities /= denominator + 1e-8
    return inverse_mask, inverse_probabilities


def run_tta(images, spacing, affine, configs, predictor, output, *, nnunet=False):
    """Write one complete case archive using temporary disk-backed arrays."""
    shape = images.shape[1:]
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".tta-", dir=output.parent) as temporary:
        temporary = Path(temporary)
        masks = np.lib.format.open_memmap(
            temporary / "masks.npy", mode="w+", dtype=np.uint8, shape=(len(configs),) + shape
        )
        probabilities = np.lib.format.open_memmap(
            temporary / "probabilities.npy", mode="w+", dtype=np.float32,
            shape=(len(configs), 4) + shape,
        )
        for index, config in enumerate(configs):
            augmented = np.stack([transform(channel, config) for channel in images])
            predicted_mask, predicted_probabilities = predictor(augmented, spacing)
            masks[index], probabilities[index] = reverse_prediction(
                predicted_mask, predicted_probabilities, config, shape, nnunet=nnunet
            )
            print(f"TTA prediction {index + 1}/{len(configs)}", flush=True)
        archive = temporary / "predictions.npz"
        np.savez_compressed(archive, masks=masks, probabilities=probabilities, affine=affine,
                            tta_configurations=np.asarray(json.dumps(configs)))
        del masks, probabilities
        os.replace(archive, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modalities", nargs=4, type=Path, required=True,
                        metavar=("T1", "T1C", "T2", "FLAIR"))
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--nnunet-model", type=Path, help="nnU-Net v2 trained-model folder")
    model.add_argument("--predictor", help="Python callable given as module:function")
    parser.add_argument("--output", type=Path, required=True, help="Output predictions.npz")
    parser.add_argument("--num-tta", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--transforms-file", type=Path, help="Ordered JSON array of TTA transforms")
    parser.add_argument("--folds", nargs="+", type=int, default=range(5))
    parser.add_argument("--checkpoint", default="checkpoint_final.pth")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.output.suffix != ".npz":
        parser.error("--output must end in .npz")
    transforms_file = args.transforms_file
    if transforms_file is None and args.num_tta == 24 and args.seed == 42:
        transforms_file = STUDY_TTA
    if transforms_file is None:
        configs = tta_configurations(args.num_tta, args.seed)
    else:
        configs = json.loads(transforms_file.read_text(encoding="utf-8"))
        if not isinstance(configs, list) or len(configs) < 2:
            parser.error("--transforms-file must contain an ordered list of at least two transforms")
    images, affine, spacing = load_mri(args.modalities)
    if args.nnunet_model is None:
        predictor = load_predictor(args.predictor)
    else:
        predictor = load_nnunet(args.nnunet_model, args.device, args.folds, args.checkpoint)
    run_tta(images, spacing, affine, configs, predictor, args.output,
            nnunet=args.nnunet_model is not None)


if __name__ == "__main__":
    main()
