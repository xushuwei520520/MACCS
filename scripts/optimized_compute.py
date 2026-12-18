"""Fuzzy fusion, sparse pairwise IoU, and optimized PRS certainty from the study."""

import argparse
import json
import re
from dataclasses import dataclass
from tempfile import NamedTemporaryFile

from semantic_rules import extract_features, score_features

import ast
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, generate_binary_structure, distance_transform_edt, label, find_objects
import legacy_scoring_core as legacy

LABELS = np.array([0, 1, 2, 4], np.uint8)


class SparsePrediction:
    """为每份硬预测建立有序前景索引；一份成员只扫描一次。

    IoU使用交集体素数和两个已有体积，等价于整幅布尔与/或的计数。
    已记录不存在的类别不再创建整幅比较数组。
    """
    def __init__(self, prediction, known_counts=None):
        flat = prediction.reshape(-1)
        self.indices = {}
        for lb in (1, 2, 4):
            if known_counts is not None and int(known_counts.get(str(lb), 0)) == 0:
                indices = np.empty(0, np.int32)
            else:
                indices = np.flatnonzero(flat == lb).astype(
                    np.int32 if flat.size < 2 ** 31 else np.int64, copy=False)
            self.indices[lb] = indices


def sparse_consistency_pair(a, b):
    """与原每类IoU→非空类平均完全同义，保留原1e-8分母项。"""
    values = []
    for lb in (1, 2, 4):
        x, y = a.indices[lb], b.indices[lb]
        if not len(x) and not len(y):
            continue
        if len(x) > len(y):
            x, y = y, x
        intersection = 0
        if len(x):
            positions = np.searchsorted(y, x)
            inside = positions < len(y)
            intersection = int(np.count_nonzero(y[positions[inside]] == x[inside]))
        union = len(x) + len(y) - intersection
        values.append(intersection / (union + 1e-8))
    return float(np.mean(values)) if values else 1.


class FuzzyAccumulator:
    """按空间块执行原float32模糊累计，减少临时数组和内存带宽浪费。

    每个体素仍按同一成员顺序、同一算式累加；不改为平均融合，
    不量化概率，不改变隶属函数边界或argmax平局顺序。
    """
    def __init__(self, shape, block_voxels=262144):
        self.shape = tuple(shape)
        self.weights = np.zeros((3, 4) + self.shape, np.float32)
        self.numerators = np.zeros_like(self.weights)
        self.count = 0
        self.block_voxels = block_voxels

    def add(self, probabilities):
        source = probabilities.reshape(4, -1)
        weights = self.weights.reshape(3, 4, -1)
        numerators = self.numerators.reshape(3, 4, -1)
        c, d, e, f, g, h, q = 1 / 6, 1 / 2, 1 / 4, 1 / 2, 3 / 4, 1 / 2, 3 / 4
        for start in range(0, source.shape[1], self.block_voxels):
            stop = start + self.block_voxels
            p = np.clip(source[:, start:stop].astype(np.float32, copy=False), 0, 1)
            for group in range(3):
                mu = np.zeros_like(p)
                if group == 0:
                    mu[p <= c] = 1
                    m = (p > c) & (p < d)
                    mu[m] = (d - p[m]) / (d - c + 1e-8)
                elif group == 1:
                    m = (p > e) & (p < f)
                    mu[m] = (p[m] - e) / (f - e + 1e-8)
                    m = (p >= f) & (p < g)
                    mu[m] = (g - p[m]) / (g - f + 1e-8)
                else:
                    m = (p > h) & (p < q)
                    mu[m] = (p[m] - h) / (q - h + 1e-8)
                    mu[p >= q] = 1
                weights[group, :, start:stop] += mu
                numerators[group, :, start:stop] += mu * p
        self.count += 1

    def fused(self):
        weights = self.weights.reshape(3, 4, -1)
        numerators = self.numerators.reshape(3, 4, -1)
        output = np.empty(weights.shape[1:], np.float32)
        for start in range(0, output.shape[1], self.block_voxels):
            stop = start + self.block_voxels
            w = weights[:, :, start:stop]
            index = np.argmax(w, axis=0)
            means = numerators[:, :, start:stop] / (w + 1e-8)
            p = np.take_along_axis(means, index[None], axis=0)[0]
            total = p.sum(0, keepdims=True)
            output[:, start:stop] = p / np.where(total > 1e-8, total, 1.)
        probabilities = output.reshape((4,) + self.shape)
        prediction = LABELS[np.argmax(probabilities, axis=0)]
        return prediction, probabilities


class SparseMembership:
    """按坐标取样的惰性视图，替代先stack整幅图再取少量坐标。

    原函数仅检查shape及使用membership[x,y,z,:]；这里返回的样本
    排列仍是体素优先、TTA成员次序在最后，保证直方图和浮点结果一致。
    """
    def __init__(self, probabilities, target_label):
        self.probabilities = probabilities
        self.channel = {0: 0, 1: 1, 2: 2, 4: 3}[target_label]
        for p in probabilities:
            if p.ndim != 4 or p.shape[0] != 4:
                raise ValueError('Invalid probability shape: ' + str(p.shape))
        self.shape = probabilities[0].shape[1:] + (len(probabilities),)

    def __getitem__(self, key):
        coordinates, members = key[:3], key[3]
        selected = np.stack([p[self.channel][coordinates] for p in self.probabilities], axis=-1)
        return selected[..., members]


def vector_boundary_partitions(component_mask, ensemble_mask, target_label):
    """原接触边界和EDT保持不变，用argmin替代Python逐体素循环。

    边界遍历顺序仍为0、1、2、4；argmin遇到相等距离取首项，
    与原代码严格小于比较的平局规则相同。
    """
    component = component_mask.astype(bool)
    outer = binary_dilation(component, structure=generate_binary_structure(3, 1)) & ~component
    boundaries = {}
    for neighbor in (0, 1, 2, 4):
        if neighbor == target_label:
            continue
        mask = outer & (ensemble_mask == neighbor)
        if mask.any():
            boundaries['boundary_%s_%s' % (target_label, neighbor)] = mask
    if not boundaries:
        return {'boundary_%s_isolated' % target_label: component}
    if len(boundaries) == 1:
        return {next(iter(boundaries)): component}
    coordinates = np.where(component)
    distances = np.stack([distance_transform_edt(~mask)[coordinates] for mask in boundaries.values()])
    assignment = np.argmin(distances, axis=0)
    result = {}
    for index, name in enumerate(boundaries):
        selected = assignment == index
        if not selected.any():
            continue
        mask = np.zeros_like(component)
        mask[tuple(axis[selected] for axis in coordinates)] = True
        result[name] = mask
    return result


# 仅编译原类的私有副本，原模块/原文件不修改，冻结评分协议SHA保持不变。
# 私有副本内部写死的MultiBoundaryUncertaintyCalculator名称也绑定到此副本，
# 因此惰性membership覆盖能在原分区函数中生效，不污染验证用的原实现。
_tree = ast.parse(Path(legacy.__file__).read_text())
_node = next(n for n in _tree.body if isinstance(n, ast.ClassDef) and n.name == 'MultiBoundaryUncertaintyCalculator')
_namespace = dict(vars(legacy))
exec(compile(ast.Module(body=[_node], type_ignores=[]), '<private-equivalent-uncertainty>', 'exec'), _namespace)
_Core = _namespace['MultiBoundaryUncertaintyCalculator']
_Core.predictions_to_membership_from_probs = staticmethod(SparseMembership)
_Core.partition_component_by_boundaries = staticmethod(vector_boundary_partitions)


class SampleContext:
    """同一个前缀的两个边界模式共享空类采样，避免重复扫描/堆叠。

    只缓存原规则选中的坐标与不确定性，不能使用GT或改变取样区域。
    """
    def __init__(self, predictions, probabilities, ensemble, sparse_predictions=None):
        self.predictions, self.probabilities, self.ensemble = predictions, probabilities, ensemble
        self.sparse = sparse_predictions
        self.cache = {}

    def empty_uncertainty(self, target_label):
        if target_label in self.cache:
            return self.cache[target_label]
        if self.sparse is not None:
            indices = [p.indices[target_label] for p in self.sparse if len(p.indices[target_label])]
            indices = np.unique(np.concatenate(indices)) if indices else np.empty(0, np.int32)
            coordinates = np.unravel_index(indices, self.ensemble.shape) if len(indices) else None
        else:
            mask = np.zeros(self.ensemble.shape, bool)
            for p in self.predictions:
                mask |= p == target_label
            coordinates = np.where(mask) if mask.any() else None
        if coordinates is None:
            tumor = self.ensemble > 0
            if tumor.any():
                surrounding = binary_dilation(tumor, structure=generate_binary_structure(3, 1), iterations=3) & ~tumor
                coordinates = np.where(surrounding) if surrounding.any() else None
        if coordinates is None:
            result = .8
        else:
            samples = SparseMembership(self.probabilities, target_label)[coordinates + (slice(None),)].reshape(-1)
            # 原空类路径同样固定probability_step=.1；保留原浮点公式。
            result = legacy.MultiBoundaryUncertaintyCalculator.official_fuzzy_uncertainty_from_samples(samples, .1)
        self.cache[target_label] = result
        return result


class OptimizedMultiBoundary(_Core):
    """沿用已验证的组件包围盒，并在私有原类中按坐标提取概率。"""
    def __init__(self, *args, sample_context=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.sample_context = sample_context

    def compute_label_uncertainty_custom(self, ensemble_mask, predictions, probabilities,
                                         target_label, use_probabilities=True, probability_step=.1):
        foreground = ensemble_mask == target_label
        volume = int(foreground.sum())
        if volume == 0 and probabilities is not None:
            context = self.sample_context or SampleContext(predictions, probabilities, ensemble_mask)
            return {'label': target_label, 'uncertainty': float(context.empty_uncertainty(target_label)),
                    'distance_boundary_mode': self.distance_boundary_mode,
                    'num_components': 0, 'volume': 0, 'component_details': []}
        if volume == 0:
            return super().compute_label_uncertainty_custom(ensemble_mask, predictions, probabilities,
                    target_label, use_probabilities, probability_step)
        labels, count = label(foreground)
        details, uncertainties, weights = [], [], []
        for component_id, box in enumerate(find_objects(labels), 1):
            if box is None:
                continue
            crop = tuple(slice(max(0, s.start - 1), min(size, s.stop + 1))
                         for s, size in zip(box, ensemble_mask.shape))
            component = labels[crop] == component_id
            local = ensemble_mask[crop].copy()
            local[(local == target_label) & ~component] = 0
            local_predictions = [p[crop] for p in predictions]
            local_probabilities = [p[(slice(None),) + crop] for p in probabilities] if probabilities is not None else None
            base = _Core(self.min_bins, self.max_bins, self.min_voxels_per_bin, self.distance_boundary_mode)
            result = base.compute_label_uncertainty_custom(local, local_predictions, local_probabilities,
                        target_label, use_probabilities, probability_step)
            for entry in result['component_details']:
                entry['component_id'] = component_id
                entry['computation_crop_XYZ'] = [[s.start, s.stop] for s in crop]
                details.append(entry)
            uncertainties.append(float(result['uncertainty']))
            weights.append(int(component.sum()))
        uncertainty = sum(u * v for u, v in zip(uncertainties, weights)) / sum(weights)
        return {'label': target_label, 'uncertainty': float(np.clip(uncertainty, 0, 1)),
                'distance_boundary_mode': self.distance_boundary_mode,
                'num_components': count, 'volume': volume, 'component_details': details}

@dataclass
class Predictions:
    masks: np.ndarray
    probabilities: np.ndarray
    affine: np.ndarray


def _study_files(path, suffix):
    files = [path / f"tta_{k}_{suffix}" for k in range(24)]
    pattern = re.compile(r"tta_[0-9]+_" + re.escape(suffix))
    if {f for f in path.iterdir() if pattern.fullmatch(f.name)} != set(files):
        raise ValueError(f"Expected exactly {files[0].name} through {files[-1].name} in {path}")
    return files


def read_study_masks(path):
    """Read one complete set of original masks in numeric TTA order."""
    import nibabel as nib

    files = _study_files(Path(path), "pred.nii.gz")
    first = nib.load(files[0])
    if len(first.shape) != 3:
        raise ValueError("Expected three-dimensional TTA masks")
    masks = np.empty((len(files), *first.shape), dtype=np.uint8)
    for k, file in enumerate(files):
        image = nib.load(file)
        if image.shape != first.shape or not np.allclose(image.affine, first.affine, atol=1e-4):
            raise ValueError(f"Grid mismatch for TTA mask {k}")
        mask = np.asarray(image.dataobj)
        if not np.isin(mask, LABELS).all():
            raise ValueError(f"Invalid label in TTA mask {k}")
        masks[k] = mask
    return masks, first.affine


def _read_study_case(path):
    files = _study_files(path, "prob.npz")
    masks, affine = read_study_masks(path)
    probabilities = np.empty((len(files), 4, *masks.shape[1:]), dtype=np.float32)
    for k, file in enumerate(files):
        with np.load(file, allow_pickle=False) as data:
            member = data["probabilities"]
        if member.shape != probabilities.shape[1:]:
            raise ValueError(f"Invalid probability shape for TTA member {k}")
        probabilities[k] = member
    return masks, probabilities, affine


def load_predictions(path):
    """Read one case from an NPZ archive or the study's original TTA directory."""
    path = Path(path)
    if path.is_dir():
        masks, probabilities, affine = _read_study_case(path)
    else:
        with np.load(path, allow_pickle=False) as archive:
            masks = archive["masks"]
            probabilities = archive["probabilities"]
            affine = archive["affine"]
    if masks.ndim != 4 or min(masks.shape) == 0:
        raise ValueError("Expected nonempty masks with shape (K,X,Y,Z)")
    if not np.isin(masks, LABELS).all():
        raise ValueError("Masks must use labels 0, 1, 2 and 4")
    if probabilities.shape != (len(masks), 4, *masks.shape[1:]):
        raise ValueError("Expected probabilities with shape (K,4,X,Y,Z)")
    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise ValueError("Expected a finite 4-by-4 affine")
    for member in probabilities:
        if not np.isfinite(member).all() or member.min() < 0 or member.max() > 1:
            raise ValueError("Probabilities must be finite and between 0 and 1")
        # The study used p / (sum(p) + 1e-8) after inverse interpolation.
        # Allow small residuals without renormalizing the saved probabilities.
        if not np.allclose(member.sum(axis=0), 1, rtol=0, atol=1e-4):
            raise ValueError("The four class probabilities must sum to 1 per voxel")
    return Predictions(masks.astype(np.uint8, copy=False),
                       probabilities.astype(np.float32, copy=False), affine)

def write_scores(path, scores):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    contents = json.dumps(scores, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                            prefix=".scores-", delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            temporary.write(contents)
            temporary.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def fuse_predictions(probabilities):
    """Fuse the ordered probability maps using the study's fuzzy accumulator."""
    accumulator = FuzzyAccumulator(probabilities.shape[2:])
    for member in probabilities:
        accumulator.add(member)
    fused, _ = accumulator.fused()
    return fused


def score_maccs(predictions):
    """Compute the final equal-weight MACCS score from aligned predictions."""
    masks, probabilities = predictions.masks, predictions.probabilities
    fused = fuse_predictions(probabilities)
    sparse_masks = [SparsePrediction(mask) for mask in masks]
    if len(masks) < 2:
        consistency = 0.5
    elif not masks.any():
        consistency = 0.0
    else:
        consistency = float(np.mean([
            sparse_consistency_pair(first, second)
            for index, first in enumerate(sparse_masks)
            for second in sparse_masks[:index]
        ]))

    certainty = 0.5
    present = [label for label in LABELS[1:] if np.any(fused == label)]
    if present:
        calculator = OptimizedMultiBoundary(3, 20, 50, "partition")
        class_uncertainties = [calculator.compute_label_uncertainty_custom(
            fused, masks, probabilities, label, use_probabilities=True
        )["uncertainty"] for label in present]
        certainty = float(np.mean([1 - value for value in class_uncertainties]))
    semantics = score_features(extract_features(fused))["semantic"]
    return {"C": certainty, "I": consistency, "S": semantics,
            "MACCS": (certainty + consistency + semantics) / 3}, fused


def main():
    parser = argparse.ArgumentParser(description="Score aligned predictions with MACCS.")
    parser.add_argument("--predictions", type=Path, required=True, help="Predictions NPZ or a 24-member TTA directory")
    parser.add_argument("--output", type=Path, required=True, help="Output scores JSON")
    parser.add_argument("--fused-mask", type=Path, help="Output fused mask as NIfTI")
    args = parser.parse_args()
    predictions = load_predictions(args.predictions)
    scores, fused = score_maccs(predictions)
    if args.fused_mask:
        import nibabel as nib

        args.fused_mask.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(fused, predictions.affine), args.fused_mask)
    write_scores(args.output, scores)


if __name__ == "__main__":
    main()
