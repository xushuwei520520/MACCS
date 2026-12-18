"""Boundary partition certainty and fuzzy uncertainty from the study's scoring code."""

import math
from typing import Dict, List, Optional

import numpy as np

DISTANCE_BOUNDARY_MODE = "partition"
VALID_DISTANCE_BOUNDARY_MODES = {"partition", "contact"}

def print_with_time(msg, level="INFO"):
    print(msg, flush=True)

def majority_vote_ensemble(predictions: List[np.ndarray]) -> np.ndarray:
    """多数投票集成"""
    if len(predictions) == 1:
        return predictions[0].astype(np.int16)
    stack = np.stack(predictions, axis=-1)
    labels = np.unique(stack)
    votes = np.zeros((*stack.shape[:-1], len(labels)), dtype=np.int32)
    for (i, lbl) in enumerate(labels):
        votes[..., i] = np.sum(stack == lbl, axis=-1)
    return labels[np.argmax(votes, axis=-1)].astype(np.int16)

def compute_empty_label_uncertainty_unified(probabilities: List[np.ndarray], predictions: List[np.ndarray], ensemble_mask: np.ndarray, target_label: int, probability_step: float=0.1) -> float:
    """
    统一的空标签不确定性计算：
    - 优先级1:TTA预测中出现过该标签的体素(最直接证据)。
    - 优先级2:肿瘤周围区域（膨胀后的肿瘤周围，可能包含目标标签的信息）。
    - 若无任何区域可采样,返回较高不确定性0.8(表示完全无信息)。
    始终基于概率图计算Type-2不确定性,使得当模型确信标签不存在(概率集中在0附近)时,
    不确定性接近0(确定性高),符合“确信不存在也是确定”的语义。

    Args:
        probabilities: TTA概率图列表,每个shape=(4,H,W,D)
        predictions: TTA预测列表,每个shape=(H,W,D)
        ensemble_mask: ensemble预测 shape=(H,W,D)
        target_label: 目标标签 (1, 2, 4)
        probability_step: 概率分箱步长

    Returns:
        uncertainty: 不确定性 [0, 1]
    """
    from scipy.ndimage import binary_dilation, generate_binary_structure
    import math
    import numpy as np
    label_to_channel = {0: 0, 1: 1, 2: 2, 4: 3}
    if target_label not in label_to_channel:
        raise ValueError(f'Invalid target_label: {target_label}')
    channel_idx = label_to_channel[target_label]
    membership_list = []
    for prob in probabilities:
        if prob.ndim != 4 or prob.shape[0] != 4:
            raise ValueError(f'Invalid probability shape: {prob.shape}')
        membership_list.append(prob[channel_idx, :, :, :])
    membership = np.stack(membership_list, axis=-1)
    any_predicted_mask = np.zeros_like(ensemble_mask, dtype=bool)
    for pred in predictions:
        any_predicted_mask |= pred == target_label
    if any_predicted_mask.sum() > 0:
        sampling_mask = any_predicted_mask
        strategy = 'TTA_predicted'
    else:
        tumor_mask = ensemble_mask > 0
        if tumor_mask.sum() > 0:
            struct = generate_binary_structure(3, 1)
            dilated = binary_dilation(tumor_mask, structure=struct, iterations=3)
            surrounding = dilated & ~tumor_mask
            if surrounding.sum() > 0:
                sampling_mask = surrounding
                strategy = 'tumor_surrounding'
            else:
                print(f'    [Empty Label {target_label}] 无TTA预测区域且无肿瘤周围区域 → U=0.8')
                return 0.8
        else:
            print(f'    [Empty Label {target_label}] 无TTA预测区域且无肿瘤 → U=0.8')
            return 0.8
    coords = np.argwhere(sampling_mask)
    num_voxels = len(coords)
    (x, y, z) = (coords[:, 0], coords[:, 1], coords[:, 2])
    samples = membership[x, y, z, :].reshape(-1)
    if samples.size == 0:
        print(f'    [Empty Label {target_label}] 采样后无样本 → U=0.8')
        return 0.8
    samples = samples.astype(np.float32)
    n = int(samples.shape[0])
    bins = int(1.0 / probability_step)
    prob_dict = {}
    for i in range(bins):
        bin_min = i * probability_step
        bin_max = (i + 1) * probability_step
        if i == bins - 1:
            mask = (samples >= bin_min) & (samples <= bin_max)
        else:
            mask = (samples >= bin_min) & (samples < bin_max)
        prob_dict[bin_max] = float(np.sum(mask) / n)
    expected = sum((float(u) * float(w) for (u, w) in prob_dict.items()))
    uncertainty = 1.0 - math.sqrt((2.0 * expected - 1.0) ** 2 / (1.0 + 1e-07))
    uncertainty = float(np.clip(uncertainty, 0.0, 1.0))
    prob_mean = float(np.mean(samples))
    prob_std = float(np.std(samples))
    prob_min = float(np.min(samples))
    prob_max = float(np.max(samples))
    print(f'    [Empty Label {target_label}]')
    print(f'      采样策略: {strategy}, 体素数: {num_voxels}')
    print(f'      样本数: {len(samples)}个')
    print(f'      概率范围: [{prob_min:.4f}, {prob_max:.4f}]')
    print(f'      概率均值±标准差: {prob_mean:.4f}±{prob_std:.4f}')
    print(f'      Expected(Type-1): {expected:.4f}')
    print(f'      U={uncertainty:.4f}, C={1 - uncertainty:.4f}')
    return uncertainty

class Type2FuzzyUncertaintyCalculator:
    """
    Type-2 模糊不确定性计算器(Official方法)
    严格遵循论文逻辑
    """
    BRATS_LABELS = [0, 1, 2, 4]

    def __init__(self, distance_bin_width: float=0.05, probability_step: float=0.1, threshold: float=0.5):
        self.w = float(distance_bin_width)
        self.p_step = float(probability_step)

    @staticmethod
    def predictions_to_membership(predictions, target_label: int) -> np.ndarray:
        """从预测结果转换为membership(无概率时使用)"""
        K = len(predictions)
        shape = predictions[0].shape
        membership = np.zeros((*shape, K), dtype=np.float32)
        for k in range(K):
            membership[..., k] = (predictions[k] == target_label).astype(np.float32)
        return membership

    @staticmethod
    def predictions_to_membership_from_probs(probabilities, target_label: int) -> np.ndarray:
        """从概率图转换为membership(官方论文方法)"""
        label_to_channel = {0: 0, 1: 1, 2: 2, 4: 3}
        if target_label not in label_to_channel:
            raise ValueError(f'Invalid target_label: {target_label}')
        ch = label_to_channel[target_label]
        membership_list = []
        for prob in probabilities:
            if prob.ndim != 4 or prob.shape[0] != 4:
                raise ValueError(f'Invalid probability shape: {prob.shape}')
            membership_list.append(prob[ch, :, :, :].astype(np.float32))
        return np.stack(membership_list, axis=-1)

    @staticmethod
    def probability_count(probability_values: np.ndarray, probability_step: float=0.1) -> Dict[float, float]:
        """官方论文的概率分布统计(Type-2 Fuzzy Set)"""
        probability_values = probability_values.astype(np.float32)
        n = int(probability_values.shape[0])
        if n == 0:
            return {}
        bins = int(1.0 / probability_step)
        prob_dict = {}
        for i in range(bins):
            bin_min = i * probability_step
            bin_max = (i + 1) * probability_step
            if i == bins - 1:
                mask = (probability_values >= bin_min) & (probability_values <= bin_max)
            else:
                mask = (probability_values >= bin_min) & (probability_values < bin_max)
            prob_dict[bin_max] = float(np.sum(mask)) / n
        return prob_dict

    def distance_bin_official(self, distance_map: np.ndarray, membership: np.ndarray) -> Dict[float, Dict[float, float]]:
        """
        官方论文的距离分组方法
        
        Args:
            distance_map: EDT距离图 (H, W, D)，值为肿瘤内部像素到边界的距离
            membership: TTA概率分布 (H, W, D, K),K=24
        
        Returns:
            distance_dict: {归一化距离: {概率值: 权重}}
        """
        distance_map = distance_map.astype(np.float32)
        fg_region = distance_map > 0
        fg_count = int(fg_region.sum())
        if fg_count == 0:
            return {}
        dist_fg = distance_map[fg_region]
        d_max = float(dist_fg.max())
        d_min = float(dist_fg.min())
        if d_max - d_min < 1e-08:
            return {}
        dist_norm = (distance_map - d_min) / (d_max - d_min + 1e-08)
        bins = int(1.0 / self.w)
        n_pred = int(membership.shape[3])
        distance_dict = {}
        bins_with_data = 0
        for j in range(bins):
            bin_min = j * self.w
            bin_max = (j + 1) * self.w
            in_bin = (dist_norm > bin_min) & (dist_norm <= bin_max) & fg_region
            idx = np.argwhere(in_bin)
            if idx.size == 0:
                continue
            values_per_bin = []
            (x, y, z) = (idx[:, 0], idx[:, 1], idx[:, 2])
            for k in range(n_pred):
                pm = membership[:, :, :, k]
                values_per_bin.append(pm[x, y, z])
            values = np.concatenate(values_per_bin, axis=0).astype(np.float32)
            if values.size == 0:
                continue
            distance_dict[bin_max] = self.probability_count(values, probability_step=self.p_step)
            bins_with_data += 1
        return distance_dict

    @staticmethod
    def from_type2_to_type1(distance_dict: Dict[float, Dict[float, float]]) -> Dict[float, float]:
        """Type-2 → Type-1 降型（官方论文的加权平均）"""
        type2_to_type1 = {}
        for (k, v) in distance_dict.items():
            result = 0.0
            if isinstance(v, dict):
                for (u, weight) in v.items():
                    result = result + float(u) * float(weight)
            type2_to_type1[k] = float(result)
        return type2_to_type1

    @staticmethod
    def type1_uncertainty(distance_dict: Dict[float, float]) -> float:
        """Type-1不确定性计算(官方论文公式)"""
        if not distance_dict:
            return 0.0
        result1 = 0.0
        for (_, v) in distance_dict.items():
            result1 = result1 + (2.0 * float(v) - 1.0) ** 2
        uncertainty = 1.0 - math.sqrt(result1 / (len(distance_dict) + 1e-07))
        return float(uncertainty)

    def compute_label_uncertainty(self, predictions, probabilities, target_label: int, use_probabilities: bool=False, ensemble_pred: Optional[np.ndarray]=None) -> Dict:
        """
        官方方法：计算单个标签的不确定性
        """
        from scipy.ndimage.morphology import distance_transform_edt as edt
        if ensemble_pred is None:
            print_with_time(f'    [Official] ⚠️ ensemble_pred=None,回退majority_vote(不受开关控制)', 'WARNING')
            ensemble_pred = majority_vote_ensemble(predictions)
        fg_mask = (ensemble_pred == target_label).astype(np.uint8)
        fg_volume = int(fg_mask.sum())
        if fg_volume == 0:
            print_with_time(f'    [Official] Label {target_label}: Ensemble前景体积=0,调用统一函数', 'WARNING')
            if probabilities is not None:
                uncertainty = compute_empty_label_uncertainty_unified(probabilities=probabilities, predictions=predictions, ensemble_mask=ensemble_pred, target_label=target_label, probability_step=self.p_step)
            else:
                print_with_time(f'    [Official] 无概率图，回退到 0.5', 'WARNING')
                uncertainty = 0.5
            return {'uncertainty': float(uncertainty), 'num_bins': 0, 'bin_uncertainties': [], 'bin_edges': [], 'foreground_volume': fg_volume}
        if not use_probabilities or probabilities is None:
            print_with_time(f'    [Official] Label {target_label}: 无概率图，使用后备方法', 'WARNING')
            uncertainty = compute_empty_label_uncertainty_unified(probabilities=probabilities, predictions=predictions, ensemble_mask=ensemble_pred, target_label=target_label, probability_step=0.1)
            return {'uncertainty': float(uncertainty), 'num_bins': 0, 'bin_uncertainties': [], 'bin_edges': [], 'foreground_volume': fg_volume}
        if use_probabilities and probabilities is not None:
            membership = self.predictions_to_membership_from_probs(probabilities, target_label)
        else:
            membership = self.predictions_to_membership(predictions, target_label)
        fg_dist = edt(fg_mask).astype(np.float32)
        dist_dict = self.distance_bin_official(fg_dist, membership)
        if len(dist_dict) == 0:
            print_with_time(f'    [Official] Label {target_label}: distance_bin返回空,U=0.5', 'WARNING')
            return {'uncertainty': 0.5, 'num_bins': 0, 'bin_uncertainties': [], 'bin_edges': [], 'foreground_volume': fg_volume}
        type1_dict = self.from_type2_to_type1(dist_dict)
        u = self.type1_uncertainty(type1_dict)
        print_with_time(f'    [Official] Label {target_label}: vol={fg_volume}, bins={len(type1_dict)}, U={u:.4f}, C={1 - u:.4f}', 'SUCCESS')
        return {'uncertainty': float(u), 'num_bins': int(len(type1_dict)), 'bin_uncertainties': [float(v) for v in type1_dict.values()], 'bin_edges': [float(k) for k in type1_dict.keys()], 'foreground_volume': fg_volume}

class MultiBoundaryUncertaintyCalculator:
    """
    Multi-Boundary不确定性计算器(Custom方法)
    """
    BRATS_LABELS = [0, 1, 2, 4]

    def __init__(self, min_bins: int=3, max_bins: int=20, min_voxels_per_bin: int=50, distance_boundary_mode: Optional[str]=None):
        self.min_bins = int(min_bins)
        self.max_bins = int(max_bins)
        self.min_voxels_per_bin = int(min_voxels_per_bin)
        self.distance_boundary_mode = str(distance_boundary_mode or DISTANCE_BOUNDARY_MODE).strip().lower()
        if self.min_bins < 1 or self.max_bins < self.min_bins or self.min_voxels_per_bin < 1:
            raise ValueError('Custom距离分组参数必须满足1<=min_bins<=max_bins且每组体素数>=1')
        if self.distance_boundary_mode not in VALID_DISTANCE_BOUNDARY_MODES:
            raise ValueError(f"distance_boundary_mode必须是'partition'或'contact'，当前值: {self.distance_boundary_mode}")

    @staticmethod
    def predictions_to_membership_from_probs(probabilities, target_label: int) -> np.ndarray:
        """从概率图转换为membership"""
        label_to_channel = {0: 0, 1: 1, 2: 2, 4: 3}
        if target_label not in label_to_channel:
            raise ValueError(f'Invalid target_label: {target_label}')
        channel_idx = label_to_channel[target_label]
        membership_list = []
        for prob in probabilities:
            if prob.ndim != 4 or prob.shape[0] != 4:
                raise ValueError(f'Invalid probability shape: {prob.shape}')
            membership_list.append(prob[channel_idx, :, :, :])
        return np.stack(membership_list, axis=-1)

    @staticmethod
    def adaptive_bins_selection(region_volume: int, min_bins: int=3, max_bins: int=20, min_voxels_per_bin: int=50) -> int:
        """自适应选择bins数量"""
        if region_volume < 500:
            bins_candidate = 3
        elif region_volume < 1000:
            bins_candidate = 5
        elif region_volume < 3000:
            bins_candidate = 7
        elif region_volume < 5000:
            bins_candidate = 10
        else:
            bins_candidate = 20
        bins_candidate = int(np.clip(bins_candidate, min_bins, max_bins))
        max_allowed_bins = max(min_bins, region_volume // min_voxels_per_bin)
        return min(bins_candidate, max_allowed_bins, max_bins)

    @staticmethod
    def official_fuzzy_uncertainty_from_samples(samples: np.ndarray, probability_step: float=0.1) -> float:
        """从样本计算Type-2 Fuzzy不确定性"""
        samples = samples.astype(np.float32)
        if samples.size == 0:
            return 0.0
        n = int(samples.shape[0])
        bins = int(1.0 / probability_step)
        prob_dict = {}
        for i in range(bins):
            bin_min = i * probability_step
            bin_max = (i + 1) * probability_step
            if i == bins - 1:
                mask = (samples >= bin_min) & (samples <= bin_max)
            else:
                mask = (samples >= bin_min) & (samples < bin_max)
            prob_dict[bin_max] = float(np.sum(mask)) / n
        expected = sum((float(u) * float(w) for (u, w) in prob_dict.items()))
        uncertainty = 1.0 - math.sqrt((2.0 * expected - 1.0) ** 2 / (1.0 + 1e-07))
        return float(np.clip(uncertainty, 0.0, 1.0))

    @staticmethod
    def probability_count(probability_values: np.ndarray, probability_step: float=0.1) -> Dict[float, float]:
        """
        ⭐⭐⭐ 计算概率分布统计(Type-2 Fuzzy Set)
        
        这是用于3D可视化的关键方法
        
        Args:
            probability_values: 概率值数组
            probability_step: 概率分组步长(默认0.1)
            
        Returns:
            Dict[float, float]: {概率值: 权重/频次}
        """
        probability_values = probability_values.astype(np.float32)
        n = int(probability_values.shape[0])
        if n == 0:
            return {}
        bins = int(1.0 / probability_step)
        prob_dict = {}
        for i in range(bins):
            bin_min = i * probability_step
            bin_max = (i + 1) * probability_step
            if i == bins - 1:
                mask = (probability_values >= bin_min) & (probability_values <= bin_max)
            else:
                mask = (probability_values >= bin_min) & (probability_values < bin_max)
            prob_dict[bin_max] = float(np.sum(mask)) / n
        return prob_dict

    @staticmethod
    def partition_component_by_boundaries(component_mask, ensemble_mask, target_label):
        """根据真实接触边界生成Voronoi分区。"""
        from scipy.ndimage import binary_dilation, generate_binary_structure
        from scipy.ndimage.morphology import distance_transform_edt as edt
        component_mask = component_mask.astype(bool)
        boundary_partitions = {}
        struct = generate_binary_structure(3, 1)
        dilated = binary_dilation(component_mask, structure=struct)
        outer_boundary = dilated & ~component_mask.astype(bool)
        boundary_masks = {}
        for neighbor_label in [0, 1, 2, 4]:
            if neighbor_label == target_label:
                continue
            neighbor_mask = ensemble_mask == neighbor_label
            boundary_with_neighbor = outer_boundary & neighbor_mask
            if boundary_with_neighbor.sum() > 0:
                boundary_name = f'boundary_{target_label}_{neighbor_label}'
                boundary_masks[boundary_name] = boundary_with_neighbor
        print_with_time(f'    找到{len(boundary_masks)}个边界: {list(boundary_masks.keys())}', 'INFO')
        if len(boundary_masks) == 0:
            boundary_name = f'boundary_{target_label}_isolated'
            boundary_partitions[boundary_name] = component_mask
            return boundary_partitions
        if len(boundary_masks) == 1:
            boundary_name = list(boundary_masks.keys())[0]
            boundary_partitions[boundary_name] = component_mask
            return boundary_partitions
        coords = np.argwhere(component_mask)
        distance_maps = {}
        for (boundary_name, boundary_mask) in boundary_masks.items():
            boundary_mask = boundary_mask.astype(bool)
            dist = edt(~boundary_mask)
            dist[~component_mask] = np.inf
            distance_maps[boundary_name] = dist
        partition_assignment = {name: [] for name in distance_maps.keys()}
        for idx in range(len(coords)):
            (i, j, k) = (coords[idx, 0], coords[idx, 1], coords[idx, 2])
            min_dist = np.inf
            closest_boundary = None
            for (boundary_name, dist_map) in distance_maps.items():
                d = dist_map[i, j, k]
                if d < min_dist:
                    min_dist = d
                    closest_boundary = boundary_name
            if closest_boundary:
                partition_assignment[closest_boundary].append(idx)
        for (boundary_name, indices) in partition_assignment.items():
            if len(indices) == 0:
                continue
            partition_mask = np.zeros_like(component_mask, dtype=bool)
            partition_coords = coords[indices]
            if len(partition_coords) > 0:
                partition_mask[partition_coords[:, 0], partition_coords[:, 1], partition_coords[:, 2]] = True
                boundary_partitions[boundary_name] = partition_mask
        return boundary_partitions

    @staticmethod
    def contact_boundary_mask_for_partition(component_mask, ensemble_mask, target_label, boundary_name):
        """返回某个Voronoi分区对应的真实接触边界。

        分区仍由真实接触面生成；contact模式只把该接触面作为距离变换的
        零边界，避免把Voronoi分区线误当成额外边界。
        """
        from scipy.ndimage import binary_dilation, generate_binary_structure
        component_mask = component_mask.astype(bool)
        structure = generate_binary_structure(3, 1)
        outer_boundary = binary_dilation(component_mask, structure=structure) & ~component_mask
        prefix = f'boundary_{int(target_label)}_'
        neighbor_label = None
        if str(boundary_name).startswith(prefix):
            suffix = str(boundary_name)[len(prefix):]
            try:
                neighbor_label = int(suffix)
            except ValueError:
                neighbor_label = None
        if neighbor_label in {0, 1, 2, 4}:
            contact_boundary = outer_boundary & (ensemble_mask == neighbor_label)
            if int(contact_boundary.sum()) > 0:
                return contact_boundary.astype(bool)
        return outer_boundary.astype(bool)

    @staticmethod
    def compute_partition_uncertainty_official_style(partition_mask, predictions, probabilities, target_label, num_bins, use_probabilities=True, probability_step=0.1, min_voxels_per_bin: int=50, distance_boundary_mode: Optional[str]=None, contact_boundary_mask: Optional[np.ndarray]=None):
        """
        Official风格的分区不确定性计算。

        partition模式对partition自身做EDT；contact模式对对应的真实接触
        边界做EDT。两种模式共享同一Voronoi分区归属和后续分箱逻辑。
        确保所有返回都包含bin_centers和type2_fuzzy_sets
        """
        from scipy.ndimage.morphology import distance_transform_edt as edt
        eps = 1e-08
        mode = str(distance_boundary_mode or DISTANCE_BOUNDARY_MODE).strip().lower()
        if mode not in VALID_DISTANCE_BOUNDARY_MODES:
            raise ValueError(f'未知距离边界模式: {mode}')
        partition_region = partition_mask > 0
        partition_volume = int(partition_region.sum())
        if partition_volume == 0:
            return {'uncertainty': 0.5, 'volume': 0, 'num_bins': 0, 'max_distance': 0.0, 'distance_boundary_mode': mode, 'bin_uncertainties': [], 'bin_centers': [], 'type2_fuzzy_sets': []}
        coords = np.argwhere(partition_region)
        if len(coords) == 0:
            return {'uncertainty': 0.5, 'volume': 0, 'num_bins': 0, 'max_distance': 0.0, 'distance_boundary_mode': mode, 'bin_uncertainties': [], 'bin_centers': [], 'type2_fuzzy_sets': []}
        if mode == 'partition':
            dist_in_partition = edt(partition_region.astype(np.float32))[partition_region]
        else:
            if contact_boundary_mask is None or int(np.sum(contact_boundary_mask)) == 0:
                contact_boundary_mask = np.logical_not(partition_region)
            dist_to_contact = edt(~contact_boundary_mask.astype(bool)).astype(np.float32)
            dist_in_partition = dist_to_contact[partition_region]
        max_dist = float(dist_in_partition.max()) if dist_in_partition.size > 0 else 0.0
        min_dist = float(dist_in_partition.min()) if dist_in_partition.size > 0 else 0.0
        if max_dist - min_dist < eps:
            if use_probabilities and probabilities is not None:
                membership = MultiBoundaryUncertaintyCalculator.predictions_to_membership_from_probs(probabilities, target_label)
            else:
                K = len(predictions)
                shape = predictions[0].shape
                membership = np.zeros((*shape, K), dtype=np.float32)
                for k in range(K):
                    membership[..., k] = (predictions[k] == target_label).astype(np.float32)
            try:
                samples = membership[coords[:, 0], coords[:, 1], coords[:, 2], :].reshape(-1)
            except IndexError as e:
                return {'uncertainty': 0.5, 'volume': partition_volume, 'num_bins': 0, 'max_distance': max_dist, 'distance_boundary_mode': mode, 'bin_uncertainties': [], 'bin_centers': [], 'type2_fuzzy_sets': []}
            type2_dict = MultiBoundaryUncertaintyCalculator.probability_count(samples, probability_step=probability_step)
            u_single = MultiBoundaryUncertaintyCalculator.official_fuzzy_uncertainty_from_samples(samples, probability_step=probability_step)
            bin_center = 0.5
            return {'uncertainty': float(u_single), 'volume': partition_volume, 'num_bins': 1, 'max_distance': max_dist, 'distance_boundary_mode': mode, 'bin_uncertainties': [float(u_single)], 'bin_centers': [float(bin_center)], 'type2_fuzzy_sets': [type2_dict]}
        norm = (dist_in_partition - min_dist) / (max_dist - min_dist + eps)
        actual_bins = min(num_bins, partition_volume // int(min_voxels_per_bin))
        actual_bins = max(1, actual_bins)
        bin_edges = np.linspace(0.0, 1.0, int(actual_bins) + 1)
        bin_idx = np.digitize(norm, bin_edges) - 1
        bin_idx = np.clip(bin_idx, 0, int(actual_bins) - 1)
        if use_probabilities and probabilities is not None:
            membership = MultiBoundaryUncertaintyCalculator.predictions_to_membership_from_probs(probabilities, target_label)
        else:
            K = len(predictions)
            shape = predictions[0].shape
            membership = np.zeros((*shape, K), dtype=np.float32)
            for k in range(K):
                membership[..., k] = (predictions[k] == target_label).astype(np.float32)
        bin_uncertainties = []
        bin_weights_raw = []
        bin_volumes = []
        bin_centers = []
        type2_fuzzy_sets = []
        for i in range(int(actual_bins)):
            sel = bin_idx == i
            vol = int(np.sum(sel))
            if vol == 0:
                continue
            coords_in_bin = coords[sel]
            if len(coords_in_bin) == 0:
                continue
            try:
                samples = membership[coords_in_bin[:, 0], coords_in_bin[:, 1], coords_in_bin[:, 2], :].reshape(-1)
            except IndexError:
                continue
            type2_dict = MultiBoundaryUncertaintyCalculator.probability_count(samples, probability_step=probability_step)
            u_bin = MultiBoundaryUncertaintyCalculator.official_fuzzy_uncertainty_from_samples(samples, probability_step=probability_step)
            bin_center = 0.5 * (bin_edges[i] + bin_edges[i + 1])
            w = float(max(0.0, 1.0 - bin_center))
            bin_uncertainties.append(float(u_bin))
            bin_weights_raw.append(float(w))
            bin_volumes.append(int(vol))
            bin_centers.append(float(bin_center))
            type2_fuzzy_sets.append(type2_dict)
        valid_bins = len(bin_uncertainties)
        if valid_bins == 0:
            return {'uncertainty': 0.5, 'volume': partition_volume, 'num_bins': 0, 'max_distance': max_dist, 'distance_boundary_mode': mode, 'bin_uncertainties': [], 'bin_centers': [], 'type2_fuzzy_sets': []}
        total_wv = float(sum((w * v for (w, v) in zip(bin_weights_raw, bin_volumes)))) + eps
        norm_weights = [float(w * v / total_wv) for (w, v) in zip(bin_weights_raw, bin_volumes)]
        weighted_uncertainty = float(sum((u * w for (u, w) in zip(bin_uncertainties, norm_weights))))
        weighted_uncertainty = float(np.clip(weighted_uncertainty, 0.0, 1.0))
        return {'uncertainty': weighted_uncertainty, 'volume': partition_volume, 'num_bins': valid_bins, 'max_distance': max_dist, 'distance_boundary_mode': mode, 'bin_uncertainties': bin_uncertainties, 'bin_centers': bin_centers, 'type2_fuzzy_sets': type2_fuzzy_sets}

    def compute_label_uncertainty_custom(self, ensemble_mask, predictions, probabilities, target_label, use_probabilities=True, probability_step=0.1):
        """Custom方法: 连通域→边界分区→EDT→层次加权"""
        from scipy.ndimage import label as nd_label
        if probabilities is not None:
            prob_spatial_shape = probabilities[0].shape[1:]
            if prob_spatial_shape != ensemble_mask.shape:
                print_with_time(f'  ⚠️⚠️⚠️ SHAPE不匹配!', 'ERROR')
        if use_probabilities and probabilities is not None:
            try:
                membership = MultiBoundaryUncertaintyCalculator.predictions_to_membership_from_probs(probabilities, target_label)
                if membership.shape[:3] != ensemble_mask.shape:
                    print_with_time(f'  ⚠️⚠️⚠️ membership和ensemble_mask的空间shape不匹配!', 'ERROR')
            except Exception as e:
                print_with_time(f'  ⚠️ membership构建失败: {e}', 'ERROR')
                import traceback
                traceback.print_exc()
        from scipy.ndimage import label as nd_label
        label_mask = (ensemble_mask == target_label).astype(np.uint8)
        label_volume = int(label_mask.sum())
        if label_volume == 0:
            print_with_time(f'  Custom Label {target_label}: Ensemble为空', 'WARNING')
            if probabilities is not None:
                uncertainty = compute_empty_label_uncertainty_unified(probabilities=probabilities, predictions=predictions, ensemble_mask=ensemble_mask, target_label=target_label, probability_step=0.1)
                return {'label': target_label, 'uncertainty': float(uncertainty), 'distance_boundary_mode': self.distance_boundary_mode, 'num_components': 0, 'volume': 0, 'component_details': []}
        (labeled_array, num_components) = nd_label(label_mask)
        label_names = {1: 'NCR', 2: 'ED', 4: 'ET'}
        print_with_time(f"  [Custom] Label {target_label} ({label_names.get(target_label, '?')}): 体积={label_volume}, 连通域={num_components}", 'INFO')
        component_details = []
        component_uncertainties = []
        component_weights = []
        for comp_id in range(1, num_components + 1):
            comp_mask = (labeled_array == comp_id).astype(np.uint8)
            comp_volume = int(comp_mask.sum())
            if comp_volume < 1:
                continue
            try:
                boundary_partitions = self.partition_component_by_boundaries(component_mask=comp_mask, ensemble_mask=ensemble_mask, target_label=target_label)
            except Exception as e:
                print_with_time(f' [ERROR] ⚠️⚠️⚠️ 连通域{comp_id}的partition失败: {e}')
                import traceback
                traceback.print_exc()
                raise
            print_with_time(f'    连通域{comp_id}: 体积={comp_volume}, 边界分区={len(boundary_partitions)}个 ({list(boundary_partitions.keys())})', 'INFO')
            partition_details = []
            partition_uncertainties = []
            partition_weights = []
            for (partition_idx, (boundary_name, partition_mask)) in enumerate(boundary_partitions.items()):
                partition_volume = int(partition_mask.sum())
                if partition_volume < 1:
                    print_with_time(f' {boundary_name}: 体积={partition_volume}<1,跳过')
                    continue
                partition_coords = np.argwhere(partition_mask)
                if len(partition_coords) > 0:
                    (H, W, D) = ensemble_mask.shape
                    if partition_coords[:, 0].max() >= H or partition_coords[:, 1].max() >= W or partition_coords[:, 2].max() >= D:
                        print_with_time(f'        ⚠️⚠️⚠️ 发现越界坐标！', 'ERROR')
                        print_with_time(f'        图像shape: ({H}, {W}, {D})', 'ERROR')
                        print_with_time(f'        坐标最大值: ({partition_coords[:, 0].max()}, {partition_coords[:, 1].max()}, {partition_coords[:, 2].max()})', 'ERROR')
                        continue
                num_bins = self.adaptive_bins_selection(region_volume=partition_volume, min_bins=self.min_bins, max_bins=self.max_bins, min_voxels_per_bin=self.min_voxels_per_bin)
                partition_result = self.compute_partition_uncertainty_official_style(partition_mask=partition_mask, predictions=predictions, probabilities=probabilities, target_label=target_label, num_bins=num_bins, use_probabilities=use_probabilities, probability_step=probability_step, min_voxels_per_bin=self.min_voxels_per_bin, distance_boundary_mode=self.distance_boundary_mode, contact_boundary_mask=self.contact_boundary_mask_for_partition(component_mask=comp_mask, ensemble_mask=ensemble_mask, target_label=target_label, boundary_name=boundary_name) if self.distance_boundary_mode == 'contact' else None)
                u_partition = float(partition_result['uncertainty'])
                partition_uncertainties.append(u_partition)
                partition_weights.append(float(partition_volume))
                partition_details.append({'boundary_name': boundary_name, 'volume': partition_volume, 'uncertainty': u_partition, 'distance_boundary_mode': self.distance_boundary_mode, 'num_bins': partition_result.get('num_bins', 0), 'max_distance': partition_result.get('max_distance', 0.0), 'bin_uncertainties': partition_result.get('bin_uncertainties', []), 'bin_edges': partition_result.get('bin_edges', []), 'bin_centers': partition_result.get('bin_centers', []), 'type2_fuzzy_sets': partition_result.get('type2_fuzzy_sets', [])})
                print_with_time(f'      {boundary_name}: 体积={partition_volume}, bins={num_bins}, U={u_partition:.4f}')
            if len(partition_uncertainties) == 0:
                print_with_time(f'    连通域{comp_id}: 无有效边界分区', 'WARNING')
                continue
            total_partition_weight = sum(partition_weights)
            if total_partition_weight < 1e-08:
                comp_uncertainty = float(np.mean(partition_uncertainties))
            else:
                comp_uncertainty = float(sum((u * w for (u, w) in zip(partition_uncertainties, partition_weights))) / total_partition_weight)
            comp_uncertainty = float(np.clip(comp_uncertainty, 0.0, 1.0))
            component_uncertainties.append(comp_uncertainty)
            component_weights.append(float(comp_volume))
            component_details.append({'component_id': comp_id, 'volume': comp_volume, 'uncertainty': comp_uncertainty, 'num_partitions': len(partition_details), 'partition_details': partition_details})
            print_with_time(f'    连通域{comp_id}: 分区加权后U={comp_uncertainty:.4f}', 'SUCCESS')
        if len(component_uncertainties) == 0:
            print_with_time(f'  [Custom] Label {target_label}: 无有效连通域,U=0.5', 'WARNING')
            return {'label': target_label, 'uncertainty': 0.5, 'distance_boundary_mode': self.distance_boundary_mode, 'num_components': 0, 'volume': label_volume, 'component_details': []}
        total_component_weight = sum(component_weights)
        if total_component_weight < 1e-08:
            label_uncertainty = float(np.mean(component_uncertainties))
        else:
            label_uncertainty = float(sum((u * w for (u, w) in zip(component_uncertainties, component_weights))) / total_component_weight)
        label_uncertainty = float(np.clip(label_uncertainty, 0.0, 1.0))
        print_with_time(f'  [Custom] Label {target_label}: 有效连通域={len(component_uncertainties)}/{num_components}, 最终U={label_uncertainty:.4f}', 'SUCCESS')
        return {'label': target_label, 'uncertainty': label_uncertainty, 'distance_boundary_mode': self.distance_boundary_mode, 'num_components': len(component_uncertainties), 'volume': label_volume, 'component_details': component_details}
