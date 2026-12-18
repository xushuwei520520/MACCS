"""Uncertainty-based scores for the five comparison methods in the study."""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from legacy_scoring_core import Type2FuzzyUncertaintyCalculator
from optimized_compute import fuse_predictions, load_predictions, read_study_masks, write_scores

LABELS = (1, 2, 4)
METHODS = ("FQCfuzzy", "VC", "Ulabelled", "IoU", "Dpw")

class LiteratureUncertaintyCalculator:
    """
    文献不确定性方法计算器
    
    官方逐标签策略（与 calculate_official_score 一致）：
      对每个标签 l ∈ {1, 2, 4}:
        binary_pred_l = (pred == l)  ← 当前标签=1,其余(其他标签+背景)全部=0
      各标签独立计算，互不影响
    
    4种文献方法:
    ┌─────────────┬────────────────────────────────────────────────────────┐
    │ VC          │ Voxel-wise Coefficient of Variation (体素变异系数)      │
    │             │  cv_v = std_v / (mean_v + eps)  在前景体素上           │
    │             │  VC = mean(cv_v) / (mean(cv_v) + 1)  → [0,1]         │
    ├─────────────┼────────────────────────────────────────────────────────┤
    │ Ulabelled   │ Binary Entropy on Labeled Voxels (标注体素熵)           │
    │             │  H_v = -p*log2(p) - (1-p)*log2(1-p)                  │
    │             │  仅在 p_v > 0 的体素上取均值 → [0,1]                  │
    ├─────────────┼────────────────────────────────────────────────────────┤
    │ IOU         │ 1 - Mean Pairwise IoU (IoU不确定性)                    │
    │             │  iou_ij = |b_i∩b_j| / |b_i∪b_j|                     │
    │             │  uncertainty = 1 - mean(iou_ij) → [0,1]              │
    ├─────────────┼────────────────────────────────────────────────────────┤
    │ Dpw         │ Pairwise Disagreement Rate (逐对分歧率)                 │
    │             │  dpw_ij = sum(|b_i - b_j|) / |union of all masks|   │
    │             │  Dpw = mean(dpw_ij) → [0,1]                          │
    └─────────────┴────────────────────────────────────────────────────────┘
    
    所有输出 ∈ [0,1],0=完全确定,1=完全不确定
    与现有 label_uncertainties: {1: float, 2: float, 4: float} 格式兼容
    """

    LABELS      = [1, 2, 4]
    LABEL_NAMES = {1: 'NCR', 2: 'ED', 4: 'ET'}
    METHODS     = ['VC', 'Ulabelled', 'IOU', 'Dpw']

    def __init__(self, eps: float = 1e-8):
        self.eps = eps

    # ═══════════════════════════════════════════════════════════════
    # 主入口
    # ═══════════════════════════════════════════════════════════════

    def compute_all(
        self,
        tta_preds: List[np.ndarray]
    ) -> Dict[str, Dict[int, float]]:
        """
        计算所有4种文献方法的逐标签不确定性

        Args:
            tta_preds: TTA预测列表,每个元素为3D整数数组
                       值域 ∈ {0, 1, 2, 4},shape: (D, H, W)

        Returns:
            {
                'VC':        {1: float, 2: float, 4: float},
                'Ulabelled': {1: float, 2: float, 4: float},
                'IOU':       {1: float, 2: float, 4: float},
                'Dpw':       {1: float, 2: float, 4: float},
            }
        """
        if len(tta_preds) == 0:
            raise ValueError("tta_preds 为空,无法计算不确定性")

        results = {m: {} for m in self.METHODS}

        print(f"  [LiteratureUncertainty] N={len(tta_preds)} TTA predictions")

        for label in self.LABELS:
            label_name = self.LABEL_NAMES[label]

            # ── 1. 提取当前标签的二值化TTA预测堆叠 (N, D, H, W) ──
            binary_stack = self._extract_binary_stack(tta_preds, label)

            # ── 2. 预计算共用统计量（避免4个方法重复计算） ──
            stats = self._precompute_stats(binary_stack)

            # ── 3. 计算4种方法 ──
            results['VC'][label]        = self._compute_vc(stats)
            results['Ulabelled'][label] = self._compute_ulabelled(stats)
            results['IOU'][label]       = self._compute_iou(stats)
            results['Dpw'][label]       = self._compute_dpw(stats)

            print(f"  [{label_name}(label={label})]"
                  f"  VC={results['VC'][label]:.4f}"
                  f"  Ulabelled={results['Ulabelled'][label]:.4f}"
                  f"  IOU={results['IOU'][label]:.4f}"
                  f"  Dpw={results['Dpw'][label]:.4f}"
                  f"  (fg_voxels={int(stats['foreground_mask'].sum())})")

        return results

    def compute_single_method(
        self,
        tta_preds: List[np.ndarray],
        method: str
    ) -> Dict[int, float]:
        """
        只计算指定方法的逐标签不确定性

        Args:
            tta_preds: TTA预测列表
            method:    'VC' | 'Ulabelled' | 'IOU' | 'Dpw'

        Returns:
            {1: float, 2: float, 4: float}
        """
        if method not in self.METHODS:
            raise ValueError(f"不支持的方法: '{method}'，可选: {self.METHODS}")

        method_fn = {
            'VC':        self._compute_vc,
            'Ulabelled': self._compute_ulabelled,
            'IOU':       self._compute_iou,
            'Dpw':       self._compute_dpw,
        }

        results = {}
        for label in self.LABELS:
            binary_stack   = self._extract_binary_stack(tta_preds, label)
            stats          = self._precompute_stats(binary_stack)
            results[label] = method_fn[method](stats)

        return results

    def compute_label_uncertainties_for_method(
        self,
        tta_preds: List[np.ndarray],
        method: str
    ) -> Dict:
        """
        计算指定方法的结果,输出格式与现有pipeline兼容
        （可直接替换 label_uncertainties 字段）

        Returns:
            {
                'label_uncertainties': {1: float, 2: float, 4: float},
                'label_volumes':       {1: int,   2: int,   4: int  },
                'certainty_NCR':       float,
                'certainty_ED':        float,
                'certainty_ET':        float,
                'empty_NCR':           int,
                'empty_ED':            int,
                'empty_ET':            int,
                'method':              str,
            }
        """
        label_unc = self.compute_single_method(tta_preds, method)

        # 计算各标签体积（取TTA预测的平均体积）
        label_volumes = {}
        label_empty   = {}
        for label in self.LABELS:
            vols = [int((pred == label).sum()) for pred in tta_preds]
            label_volumes[label] = int(np.mean(vols))
            label_empty[label]   = int(label_volumes[label] == 0)

        return {
            'label_uncertainties': label_unc,
            'label_volumes':       label_volumes,
            'certainty_NCR':       float(1.0 - label_unc[1]),
            'certainty_ED':        float(1.0 - label_unc[2]),
            'certainty_ET':        float(1.0 - label_unc[4]),
            'empty_NCR':           label_empty[1],
            'empty_ED':            label_empty[2],
            'empty_ET':            label_empty[4],
            'method':              f'literature_{method}',
        }

    # ═══════════════════════════════════════════════════════════════
    # 内部：二值化提取 + 统计量预计算
    # ═══════════════════════════════════════════════════════════════

    def _extract_binary_stack(
        self,
        tta_preds: List[np.ndarray],
        label: int
    ) -> np.ndarray:
        """
        官方逐标签法:提取指定标签的二值化TTA预测堆叠

        当前标签 l → 1
        其余所有标签(含背景0、其他标签)→ 0

        Returns:
            binary_stack: shape (N, D, H, W),dtype float32
                          每个体素值严格为 0.0 或 1.0
        """
        return np.stack(
            [(pred == label).astype(np.float32) for pred in tta_preds],
            axis=0
        )  # (N, D, H, W)

    def _precompute_stats(
        self,
        binary_stack: np.ndarray
    ) -> Dict:
        """
        预计算4种方法共用的统计量,避免重复运算

        Args:
            binary_stack: (N, D, H, W) float32

        Returns:
            dict:
              N              : int       - TTA数量
              p_mean         : (D, H, W) - 每体素平均预测概率(∈[0,1])
              p_std          : (D, H, W) - 每体素预测标准差
              foreground_mask: (D, H, W) - bool,p_mean > 0 的体素
              preds_flat     : (N, V)    - 展平,用于向量化pairwise计算
              volumes        : (N,)      - 每次TTA预测的前景体素数
              total_voxels   : int       - 总体素数 D*H*W
              intersections  : (N, N)    - 向量化预计算的交集矩阵(IOU和Dpw共用)
        """
        N = binary_stack.shape[0]

        p_mean = binary_stack.mean(axis=0)         # (D, H, W)
        p_std = binary_stack.std(axis=0, ddof=0)   # (D, H, W),(ddof=0,总体标准差,视TTA全部样本为总体),(ddof=1,样本标准差,视TTA为从更大分布中抽出的样本)

        foreground_mask = p_mean > 0         # bool (D, H, W)

        # 展平用于pairwise向量化计算
        preds_flat   = binary_stack.reshape(N, -1)  # (N, V)
        volumes      = preds_flat.sum(axis=1)        # (N,)  前景体素数
        total_voxels = preds_flat.shape[1]           # D*H*W

        # ── 一次性计算所有对的intersection矩阵 (IOU和Dpw共用) ──
        # intersections[i,j] = sum_v(b_i[v] * b_j[v])
        intersections = preds_flat @ preds_flat.T   # (N, N)

        return {
            'N':               N,
            'p_mean':          p_mean,
            'p_std':           p_std,
            'foreground_mask': foreground_mask,
            'preds_flat':      preds_flat,
            'volumes':         volumes,
            'total_voxels':    total_voxels,
            'intersections':   intersections,
        }

    # ═══════════════════════════════════════════════════════════════
    # 方法1：VC - Voxel-wise Coefficient of Variation
    # 注意！！！！！为与其他方法统一输出范围，对 VC 原始值施加了 x/(x+1) 单调归一化。！！！！！
    # ═══════════════════════════════════════════════════════════════

    def _compute_vc(self, stats: Dict) -> float:
        """
        体素变异系数 (VC)

        公式：
          对每个前景体素 v(p_mean_v > 0):
            cv_v = std_v / (mean_v + eps)
          VC_raw = mean(cv_v)
          VC     = VC_raw / (VC_raw + 1)     ← 映射至 [0,1]

        物理含义：
          cv_v=0   → 该体素在所有TTA中预测完全一致(确定)
          cv_v大   → 该体素在不同TTA中预测差异大(不确定)

        特殊情况：
          所有TTA预测均为空(无前景体素)→ VC=0.0(确定不存在)
        """
        if not stats['foreground_mask'].any():
            return 0.0  # 所有TTA均未预测出该标签 → 高确定性

        p_mean_fg = stats['p_mean'][stats['foreground_mask']]
        p_std_fg  = stats['p_std'][stats['foreground_mask']]

        cv      = p_std_fg / (p_mean_fg + self.eps)
        vc_raw  = float(np.mean(cv))

        # 映射至 [0,1]
        vc_norm = vc_raw / (vc_raw + 1.0)
        return float(np.clip(vc_norm, 0.0, 1.0))

    # ═══════════════════════════════════════════════════════════════
    # 方法2：Ulabelled - Binary Entropy on Labeled Voxels
    # ═══════════════════════════════════════════════════════════════

    def _compute_ulabelled(self, stats: Dict) -> float:
        """
        标注体素熵 (Ulabelled)

        公式：
        标注体素 = {v : p_mean_v > 0}(至少一次TTA预测为该标签)
        H_v = -p_v * log2(p_v) - (1-p_v) * log2(1-p_v)
        Ulabelled = mean(H_v)  over labeled voxels

        范围：[0, 1](二元熵以2为底,p=0.5时最大值=1)

        物理含义：
        H_v=0 → 该体素预测概率趋于0或1(确定)
        H_v=1 → 该体素预测概率趋于0.5(最不确定)

        特殊情况：
        无标注体素 → 返回 0.0
        """
        if not stats['foreground_mask'].any():
            return 0.0

        # ✅ 转为 float64：float32 下 1.0 - 1e-8 == 1.0，clip 无效会产生 NaN
        p = stats['p_mean'][stats['foreground_mask']].astype(np.float64)
        p = np.clip(p, self.eps, 1.0 - self.eps)

        H = - p * np.log2(p) - (1.0 - p) * np.log2(1.0 - p)

        return float(np.clip(np.mean(H), 0.0, 1.0))



    # ═══════════════════════════════════════════════════════════════
    # 方法3：IOU - 1 - Mean Pairwise IoU
    # ═══════════════════════════════════════════════════════════════

    def _compute_iou(self, stats: Dict) -> float:
        """
        IoU不确定性 (1 - Mean Pairwise IoU)

        公式：
          对所有 C(N,2) 对 (i,j):
            intersection_ij = sum_v(b_i[v] AND b_j[v])
            union_ij        = sum_v(b_i[v] OR  b_j[v])
                            = vol_i + vol_j - intersection_ij
            iou_ij = intersection_ij / (union_ij + eps)
          mean_IOU         = mean(iou_ij)
          IOU_uncertainty  = 1 - mean_IOU

        范围：[0, 1]
          IOU_uncertainty≈0 → 各TTA预测高度一致
          IOU_uncertainty≈1 → 各TTA预测几乎无重叠

        特殊情况：
          两个预测均为空(union=0) → iou=1(完全一致,无分歧)

        实现:全向量化,无Python级别pairwise循环
        """
        N       = stats['N']
        volumes = stats['volumes']        # (N,)
        I_mat   = stats['intersections']  # (N, N) 预计算

        if N < 2:
            return 0.0

        # union[i,j] = vol_i + vol_j - intersection[i,j]
        U_mat = volumes[:, None] + volumes[None, :] - I_mat  # (N, N)

        # IoU矩阵，特殊处理双空情况
        iou_mat = np.where(
            U_mat < self.eps,
            1.0,                                  # 双空 → iou=1（一致）
            I_mat / (U_mat + self.eps)            # 正常情况
        )

        # 只取上三角（C(N,2)对，排除对角线和重复）
        triu_i, triu_j = np.triu_indices(N, k=1)
        mean_iou = float(np.mean(iou_mat[triu_i, triu_j]))

        return float(np.clip(1.0 - mean_iou, 0.0, 1.0))

    # ═══════════════════════════════════════════════════════════════
    # 方法4：Dpw - Mean Pairwise Disagreement Rate
    # ═══════════════════════════════════════════════════════════════

    def _compute_dpw(self, stats: Dict) -> float:
        """
        逐对分歧率 (Dpw - Pairwise Disagreement)

        公式：
          对所有 C(N,2) 对 (i,j):
            disagree_ij = sum_v |b_i[v] - b_j[v]| / foreground_voxels
          Dpw = mean(disagree_ij)

        foreground_voxels 是当前亚区所有 TTA 预测的前景并集大小。
        同一个亚区的所有预测对共用该分母。

        范围：[0, 1]
          Dpw≈0 → 各TTA预测几乎完全一致
          Dpw≈1 → 各TTA预测几乎完全相反(极端不确定)

        物理含义：
          平均有多少比例的体素在不同TTA预测之间存在"不一致"

        实现:全向量化,复用预计算的intersections矩阵
        """
        N = stats['N']
        foreground_voxels = np.count_nonzero(stats['foreground_mask'])

        if N < 2 or foreground_voxels == 0:
            return 0.0

        volumes = stats['volumes']
        intersections = stats['intersections']
        i, j = np.triu_indices(N, k=1)
        disagreement = volumes[i] + volumes[j] - 2.0 * intersections[i, j]
        mean_dpw = float(disagreement.mean(dtype=np.float64) / foreground_voxels)

        return float(np.clip(mean_dpw, 0.0, 1.0))


def _joint_mean(uncertainties, labels):
    """The joint analysis averaged class scores exported to six decimals."""
    scores = [round(1.0 - uncertainties[lb], 6) for lb in labels]
    return float(np.mean(scores)) if scores else 0.5


def aggregate_baselines(predictions, uncertainties, fuzzy, *, joint_archive=False):
    """Aggregate the mask scores and, when available, the fuzzy score."""
    if not len(predictions):
        raise ValueError('At least one TTA prediction is required')
    totals = {lb: sum(np.count_nonzero(mask == lb) for mask in predictions) for lb in LABELS}
    present = [lb for lb in LABELS if totals[lb] > 0]
    # Historical VC, Ulabelled and IoU used int(mean volume) > 0.
    # Foreground-normalized Dpw always includes every observed class.
    retained = [lb for lb in LABELS if totals[lb] >= len(predictions)]
    scores = {}
    for method, values in uncertainties.items():
        key = "IoU" if method == "IOU" else method
        if joint_archive and key != "Dpw":
            scores[key] = _joint_mean(values, retained)
        else:
            scores[key] = float(1 - np.mean([values[lb] for lb in present])) if present else 0.5
    if fuzzy is not None:
        labels = [lb for lb in LABELS if fuzzy['label_volumes'][lb] > 0]
        values = fuzzy['label_uncertainties']
        if not present:
            scores['FQCfuzzy'] = 0.5
        elif joint_archive:
            scores['FQCfuzzy'] = _joint_mean(values, labels)
        else:
            scores['FQCfuzzy'] = float(1 - np.mean([values[lb] for lb in labels or LABELS]))
    return scores


def score_baselines(predictions, *, joint_archive=False):
    """Calculate each comparator from the same aligned TTA predictions."""
    masks = list(predictions.masks)
    if not predictions.masks.any():
        return dict.fromkeys(METHODS, 0.5)
    uncertainties = LiteratureUncertaintyCalculator().compute_all(masks)
    fused = fuse_predictions(predictions.probabilities)
    calculator = Type2FuzzyUncertaintyCalculator(distance_bin_width=0.05)
    label_results = {
        label: calculator.compute_label_uncertainty(
            masks, predictions.probabilities, label, use_probabilities=True,
            ensemble_pred=fused,
        )
        for label in LABELS if not fused.any() or np.any(fused == label)
    }
    fuzzy = {
        "label_volumes": {label: int(np.count_nonzero(fused == label)) for label in LABELS},
        "label_uncertainties": {label: result["uncertainty"]
                                for label, result in label_results.items()},
    }
    return aggregate_baselines(masks, uncertainties, fuzzy, joint_archive=joint_archive)


def main():
    parser = argparse.ArgumentParser(description="Score aligned predictions with five comparators.")
    parser.add_argument("--predictions", type=Path, required=True, help="Predictions NPZ or a 24-member TTA directory")
    parser.add_argument("--joint-archive", action="store_true",
                        help="Use the original joint-cohort class inclusion and rounding rules")
    parser.add_argument("--mask-method", choices=METHODS[1:],
                        help="Score one method from a directory of 24 masks without probabilities")
    parser.add_argument("--output", type=Path, required=True, help="Output scores JSON")
    args = parser.parse_args()
    if args.mask_method:
        if not args.predictions.is_dir():
            parser.error("--mask-method requires a TTA mask directory")
        masks, _ = read_study_masks(args.predictions)
        method = "IOU" if args.mask_method == "IoU" else args.mask_method
        values = LiteratureUncertaintyCalculator().compute_single_method(masks, method)
        scores = aggregate_baselines(masks, {method: values}, None, joint_archive=args.joint_archive)
    else:
        scores = score_baselines(load_predictions(args.predictions), joint_archive=args.joint_archive)
    write_scores(args.output, scores)


if __name__ == "__main__":
    main()
