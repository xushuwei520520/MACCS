"""Four semantic scoring rules and the final study coefficients."""

import numpy as np
from scipy.ndimage import binary_dilation, label

LABELS = (1, 2, 4)
SEMANTIC_PARAMETERS=dict(connectivity=[1.,.8,.6,.4],present_mean=True,weights=[.25]*4,adj_share=.5,et_ncr_nonadj=.5,et_ncr_single=.5,et_ncr_absent=.5,ed_core_nonadj=.5,ed_only_adj=.5,ed_absent=.5,volume_partial=.9,volume_outside=.2,compactness=[1.,.95,.9,.8],ed_only_compactness=.25)


def extract_features(prediction):
    """保存足够重评分的分支信息，不凭旧语义总分反推。"""
    if not set(np.unique(prediction)).issubset({0, 1, 2, 4}):
        raise ValueError('必须先明确映射到QA标签0/1/2/4')
    masks = {lb: prediction == lb for lb in LABELS}
    volumes = {str(lb): int(mask.sum()) for lb, mask in masks.items()}
    total = sum(volumes.values())
    present = {lb: volumes[str(lb)] > 0 for lb in LABELS}
    counts = {str(lb): int(label(masks[lb])[1]) if present[lb] else 0 for lb in LABELS}
    core = masks[1] | masks[4]
    if present[1] and present[4]:
        et_ncr = 'adjacent' if np.any(binary_dilation(masks[4], iterations=2) & masks[1]) else 'nonadjacent'
    else:
        et_ncr = 'single' if present[1] or present[4] else 'absent'
    if present[2] and np.any(core):
        ed_core = 'adjacent' if np.any(binary_dilation(masks[2], iterations=3) & core) else 'nonadjacent'
    else:
        ed_core = 'ed_only' if present[2] else 'ed_absent'
    ranges = {1: (.02, .60, .005, .70), 2: (.10, .85, .05, .90), 4: (.02, .70, .005, .80)}
    ratios, branches = {}, {}
    for lb in LABELS:
        if not present[lb]:
            ratios[str(lb)], branches[str(lb)] = None, 'absent'
            continue
        ratio = volumes[str(lb)] / total
        lo, hi, outer_lo, outer_hi = ranges[lb]
        branches[str(lb)] = 'full' if lo <= ratio <= hi else (
            'partial' if outer_lo <= ratio <= outer_hi else 'outside')
        ratios[str(lb)] = ratio
    if core.any():
        ratio = (int(binary_dilation(core, iterations=2).sum()) - int(core.sum())) / int(core.sum())
        compactness_bin = 0 if ratio < .5 else 1 if ratio < 1 else 2 if ratio < 2 else 3
    else:
        ratio, compactness_bin = None, None
    return {'empty': total == 0, 'volumes': volumes, 'components': counts,
            'et_ncr': et_ncr, 'ed_core': ed_core, 'ratios': ratios,
            'volume_branches': branches, 'compactness_ratio': ratio,
            'compactness_bin': compactness_bin, 'ed_only': present[2] and not core.any(),
            'connectivity_neighborhood': 6, 'dilation_unit': 'voxel'}

def score_features(features, params=None):
    """分别返回四项实际贡献和总分，便于判断分数来自何处。"""
    p = SEMANTIC_PARAMETERS if params is None else params
    if features['empty']:
        return {'connectivity': 0., 'adjacency': 0., 'volume': 0., 'compactness': 0., 'semantic': 0.}
    component_scores = [p['connectivity'][min(n, 4) - 1]
                        for n in features['components'].values() if n > 0]
    conn = sum(component_scores) / (len(component_scores) if p['present_mean'] else 3)
    a = {'adjacent': 1., 'nonadjacent': p['et_ncr_nonadj'],
         'single': p['et_ncr_single'], 'absent': p['et_ncr_absent']}[features['et_ncr']]
    b = {'adjacent': 1., 'nonadjacent': p['ed_core_nonadj'],
         'ed_only': p['ed_only_adj'], 'ed_absent': p['ed_absent']}[features['ed_core']]
    adj = p['adj_share'] * a + (1 - p['adj_share']) * b
    volume_scores = [{'full': 1., 'partial': p['volume_partial'],
                      'outside': p['volume_outside']}[branch]
                     for branch in features['volume_branches'].values() if branch != 'absent']
    vol = float(np.mean(volume_scores))
    compact = (p['ed_only_compactness'] if features['ed_only'] else
               p['compactness'][features['compactness_bin']])
    contributions = np.array([conn, adj, vol, compact]) * np.array(p['weights'])
    result = dict(zip(('connectivity', 'adjacency', 'volume', 'compactness'), contributions.tolist()))
    result['semantic'] = float(contributions.sum())
    return result
