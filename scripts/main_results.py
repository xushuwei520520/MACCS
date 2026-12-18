"""Evaluate MACCS with the calculations used for the revised manuscript.

Correlation and bootstrap routines come from the P1795 shared.py.
Threshold and AUC routines come from the P1795 main_results.py. Dice
aggregation follows clinical.py, and patient folds follow calibration.py.
The CSV/JSON entry point connects these routines to the public scoring scripts.
"""

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score, roc_curve

REPEATS = 5000

SUBREGIONS = {"NCR": (1,), "ED": (2,), "ET": (4,)}
REGIONS = {**SUBREGIONS, "TC": (1, 4), "WT": (1, 2, 4)}
REFERENCES = tuple(f"{region} Dice" for region in REGIONS) + ("Macro Dice", "Micro Dice")
METHODS = ("MACCS", "FQCfuzzy", "VC", "Ulabelled", "IoU", "Dpw")
POLICIES = ("Youden", "Specificity90")
CORRELATIONS = ("Pearson", "Spearman")


def weights(frame,n=REPEATS,seed=20261110,stratified=True):
 rng=np.random.default_rng(seed);w=np.zeros((n,len(frame)),dtype=np.int16)
 ds=frame.dataset.to_numpy() if stratified and 'dataset' in frame else np.zeros(len(frame))
 for d in np.unique(ds):
  ix=np.flatnonzero(ds==d);_,inv=np.unique(frame.patient_id.to_numpy()[ix],return_inverse=True);npat=inv.max()+1
  w[:,ix]=rng.multinomial(npat,np.ones(npat)/npat,size=n)[:,inv]
 return w


def weighted_ranks(x,w):
 _,inv=np.unique(x,return_inverse=True);o=np.argsort(inv,kind='stable');ends=np.r_[np.flatnonzero(np.diff(inv[o])),len(x)-1];c=np.cumsum(w[:,o],axis=1)[:,ends];return ((c+np.c_[np.zeros(len(w)),c[:,:-1]]+1)/2)[:,inv]


def corr_draws(x,y,w,kind):
 x=np.asarray(x,float);y=np.asarray(y,float);w=np.asarray(w,float);valid=np.isfinite(x)&np.isfinite(y);x=x[valid];y=y[valid];w=w[:,valid]
 if len(x)<3 or np.ptp(x)==0 or np.ptp(y)==0:return np.nan,np.full(len(w),np.nan)
 point=float((spearmanr if kind=='Spearman' else pearsonr)(x,y)[0]);total=w.sum(1)
 xx=weighted_ranks(x,w) if kind=='Spearman' else x[None,:];yy=weighted_ranks(y,w) if kind=='Spearman' else y[None,:]
 with np.errstate(invalid='ignore',divide='ignore'):
  a=xx-(w*xx).sum(1)[:,None]/total[:,None];b=yy-(w*yy).sum(1)[:,None]/total[:,None];r=(w*a*b).sum(1)/np.sqrt((w*a*a).sum(1)*(w*b*b).sum(1))
 return point,r


def effect(point,draws):
 d=np.asarray(draws);d=d[np.isfinite(d)]
 if not len(d):return dict(CI_low=np.nan,CI_high=np.nan,p_raw=np.nan,valid_bootstraps=0)
 lo,hi=np.quantile(d,[.025,.975]);p=min(1,2*min((np.sum(d<=0)+1)/(len(d)+1),(np.sum(d>=0)+1)/(len(d)+1)))
 return dict(CI_low=float(lo),CI_high=float(hi),p_raw=float(p),valid_bootstraps=len(d))


def select(y,s,policy):
 fpr,tpr,t=roc_curve(y,s,drop_intermediate=False)
 if policy=='Youden':ids=np.flatnonzero(np.isclose(tpr-fpr,np.max(tpr-fpr),atol=1e-12,rtol=0))
 else:
  valid=(1-fpr)>=.9-1e-12;ids=np.flatnonzero(valid&np.isclose(tpr,np.max(tpr[valid]),atol=1e-12,rtol=0))
 # ROC thresholds are descending: choose maximal specificity, then strictest threshold.
 ids=ids[np.isclose(fpr[ids],np.min(fpr[ids]),atol=1e-12,rtol=0)]
 return float(t[ids[0]])


def metrics(y,a):
 y=np.asarray(y,bool);a=np.asarray(a,bool);TP=int((y&a).sum());FN=int((y&~a).sum());FP=int((~y&a).sum());TN=int((~y&~a).sum())
 div=lambda x,n:x/n if n else np.nan
 sensitivity=div(TP,TP+FN);specificity=div(TN,TN+FP)
 return dict(TP=TP,FN=FN,FP=FP,TN=TN,n=len(y),accuracy=div(TP+TN,len(y)),sensitivity=sensitivity,specificity=specificity,PPV=div(TP,TP+FP),NPV=div(TN,TN+FN),false_accept_among_accepted=div(FP,TP+FP),false_accept_among_low_quality=div(FP,FP+TN),review_fraction=div(TN+FN,len(y)),Youden_index=sensitivity+specificity-1)


def metric_boot(y,a,w):
 y=np.asarray(y,bool);a=np.asarray(a,bool);TP=w@(y&a);FN=w@(y&~a);FP=w@(~y&a);TN=w@(~y&~a)
 def div(x,n):
  with np.errstate(invalid='ignore',divide='ignore'):return x/n
 se=div(TP,TP+FN);sp=div(TN,TN+FP)
 return dict(accuracy=div(TP+TN,w.sum(1)),sensitivity=se,specificity=sp,PPV=div(TP,TP+FP),NPV=div(TN,TN+FN),false_accept_among_accepted=div(FP,TP+FP),false_accept_among_low_quality=div(FP,FP+TN),review_fraction=div(FN+TN,w.sum(1)),Youden_index=se+sp-1)


def auc_boot(y,s,w):
 y=np.asarray(y,bool);_,inv=np.unique(s,return_inverse=True);o=np.argsort(inv,kind='stable');ends=np.r_[np.flatnonzero(np.diff(inv[o])),len(s)-1];neg=w*(~y);cum=np.cumsum(neg[:,o],axis=1)[:,ends];prev=np.c_[np.zeros(len(w)),cum[:,:-1]];below=(cum+prev)/2
 with np.errstate(invalid='ignore',divide='ignore'):return (w*y*below[:,inv]).sum(1)/(w[:,y].sum(1)*w[:,~y].sum(1))


def make_weights(g,rng,n):
    w=np.zeros((n,len(g)),dtype=np.int16)
    labels=g.dataset.to_numpy() if 'dataset' in g else np.zeros(len(g))
    for ds in np.unique(labels):
        ix=np.flatnonzero(labels==ds)
        _,inv=np.unique(g.patient_id.to_numpy()[ix],return_inverse=True)
        k=inv.max()+1
        w[:,ix]=rng.multinomial(k,np.ones(k)/k,size=n)[:,inv]
    return w


def ablations(f):
 c=f.C;i=f.I;s=f.S;cp=f.C_no_PRS
 return {'Full':(c+i+s)/3,'Without partition reference surface':(cp+i+s)/3,'Without consistency':(c+s)/2,'Without semantics':(c+i)/2,'Certainty without partition reference surface + semantics':(cp+s)/2,'Certainty without partition reference surface + consistency':(cp+i)/2,'Consistency + semantics':(i+s)/2,'Certainty':c,'Certainty without partition reference surface':cp,'Consistency':i,'Semantics':s}


def patient_folds(frame):
    """Use the supplied folds or split sorted patient IDs within each dataset."""
    if "fold" in frame and frame["fold"].notna().any():
        folds = frame["fold"].to_numpy(dtype=float)
        if not np.isfinite(folds).all() or set(folds) != set(range(1, 6)):
            raise ValueError("Provide fold values 1 through 5 for all cases")
        folds = folds.astype(int)
    else:
        folds = np.zeros(len(frame), dtype=int)
        for _, cohort in frame.groupby("dataset", sort=True):
            patients = np.sort(cohort["patient_id"].unique())
            for fold, patient_ids in zip(range(5, 0, -1), np.array_split(patients, 5)):
                folds[cohort.index[cohort["patient_id"].isin(patient_ids)]] = fold
    if set(folds) != set(range(1, 6)):
        raise ValueError("Five nonempty patient folds are required")
    patient_folds = frame.assign(fold=folds).groupby(["dataset", "patient_id"])["fold"].nunique()
    if patient_folds.max() != 1:
        raise ValueError("Each patient within each dataset must be assigned to one fold")
    return folds


def dice_scores(prediction, reference, valid):
    """Use the overlap calculations from clinical.region_metrics and clinical.metrics."""
    counts = {}
    results = {}
    for name, labels in REGIONS.items():
        pred = np.isin(prediction, labels) & valid
        target = np.isin(reference, labels) & valid
        intersection = int((pred & target).sum())
        denominator = int(pred.sum()) + int(target.sum())
        results[f"{name} Dice"] = 2 * intersection / denominator if denominator else np.nan
        counts[name] = (intersection, denominator)
    present = [results[f"{name} Dice"] for name in SUBREGIONS if counts[name][1]]
    intersection, denominator = np.sum([counts[name] for name in SUBREGIONS], axis=0)
    results["Macro Dice"] = float(np.mean(present)) if present else np.nan
    results["Micro Dice"] = 2 * intersection / denominator if denominator else np.nan
    return results


def select_threshold(target, scores, policy):
    if np.unique(target).size != 2:
        raise ValueError("Threshold fitting requires both quality classes in each calibration set")
    return select(target, scores, policy)


def classification_summary(target, accepted, bootstrap_weights):
    result = metrics(target, accepted)
    for metric, draws in metric_boot(target, accepted, bootstrap_weights).items():
        interval = effect(result[metric], draws)
        for key in ("CI_low", "CI_high", "valid_bootstraps"):
            result[f"{metric}_{key}"] = interval[key]
    return result


def auc_point(target, scores):
    return float(roc_auc_score(target, scores)) if np.unique(target).size == 2 else np.nan


def compute_correlations(frame, methods, references, bootstrap_weights):
    for reference in references:
        y = frame[reference].to_numpy(dtype=float)
        for method, values in methods.items():
            x = values.to_numpy(dtype=float)
            keep = np.isfinite(x) & np.isfinite(y)
            for kind in CORRELATIONS:
                point, draws = corr_draws(x, y, bootstrap_weights, kind)
                yield dict(
                    method=method, reference=reference, kind=kind, coefficient=point,
                    n=int(keep.sum()), patients=patient_count(frame.loc[keep]),
                    **effect(point, draws),
                )


def compute_auc(frame, methods, cutoff, bootstrap_weights):
    for method in methods:
        keep = frame[[method, "Macro Dice"]].notna().all(axis=1).to_numpy()
        target = frame.loc[keep, "Macro Dice"].to_numpy() >= cutoff
        scores = frame.loc[keep, method].to_numpy()
        point = auc_point(target, scores)
        draws = auc_boot(target, scores, bootstrap_weights[:, keep]) if len(scores) else []
        yield dict(
            method=method, quality_cutoff=cutoff, AUC=point, n=len(scores),
            patients=patient_count(frame.loc[keep]), **effect(point, draws),
        )


def paired_auc(frame, methods, cutoff, bootstrap_weights):
    for method in methods:
        if method == "MACCS":
            continue
        keep = frame[["MACCS", method, "Macro Dice"]].notna().all(axis=1).to_numpy()
        if not keep.any():
            continue
        maccs, baseline = (frame.loc[keep, key].to_numpy() for key in ("MACCS", method))
        target = frame.loc[keep, "Macro Dice"].to_numpy() >= cutoff
        paired_weights = bootstrap_weights[:, keep]
        first, second = auc_point(target, maccs), auc_point(target, baseline)
        difference = first - second
        draws = auc_boot(target, maccs, paired_weights) - auc_boot(target, baseline, paired_weights)
        yield dict(
            baseline=method, quality_cutoff=cutoff, AUC_difference=difference,
            MACCS_AUC=first, baseline_AUC=second, n=len(target), **effect(difference, draws),
        )


def paired_correlations(frame, methods, references, replicates, seed):
    for reference in references:
        for method in methods:
            if method == "MACCS":
                continue
            paired = frame.dropna(subset=["MACCS", method, reference])
            if len(paired) < 3:
                continue
            maccs, baseline, target = (paired[key].to_numpy() for key in ("MACCS", method, reference))
            rng = np.random.default_rng(seed)
            draws_by_kind = {kind: [] for kind in CORRELATIONS}
            for offset in range(0, replicates, 256):
                bootstrap_weights = make_weights(paired, rng, min(256, replicates - offset))
                for kind in CORRELATIONS:
                    _, first_draws = corr_draws(maccs, target, bootstrap_weights, kind)
                    _, second_draws = corr_draws(baseline, target, bootstrap_weights, kind)
                    draws_by_kind[kind].append(first_draws - second_draws)
            for kind, draws in draws_by_kind.items():
                no_draws = np.empty((0, len(target)))
                first = corr_draws(maccs, target, no_draws, kind)[0]
                second = corr_draws(baseline, target, no_draws, kind)[0]
                difference = first - second
                yield dict(
                    baseline=method, reference=reference, kind=kind, n=len(target),
                    difference=difference, MACCS_correlation=first, baseline_correlation=second,
                    **effect(difference, np.concatenate(draws)),
                )


IDS = ("dataset", "case_id", "patient_id")
MANIFEST_COLUMNS = (*IDS, "reference_mask", "fused_mask", "maccs_scores")
COMPONENTS = ("C", "I", "S", "C_no_PRS")


def read_cases(path, required):
    frame = pd.read_csv(
        path, dtype={key: str for key in (*IDS, "model")},
        keep_default_na=False, float_precision="round_trip",
    )
    missing = set(required) - set(frame)
    if missing:
        raise ValueError(f"{path} is missing columns {', '.join(sorted(missing))}")
    ids = list(IDS) + (["model"] if "model" in frame else [])
    if frame.empty or frame[ids].apply(lambda col: col.str.strip().eq("")).any().any():
        raise ValueError("Dataset, case, patient and optional model identifiers must be nonempty")
    scan_key = ["dataset", "case_id"] + (["model"] if "model" in frame else [])
    if frame.duplicated(scan_key).any():
        raise ValueError("Case IDs must be unique within a dataset and model")
    if "fold" in frame:
        frame["fold"] = pd.to_numeric(frame["fold"], errors="raise")
    return frame


def load_masks(row, parent):
    pred_image = nib.load(parent / row["fused_mask"])
    ref_image = nib.load(parent / row["reference_mask"])
    if len(pred_image.shape) != 3 or pred_image.shape != ref_image.shape or not np.allclose(
        pred_image.affine, ref_image.affine, atol=1e-4, rtol=1e-5
    ):
        raise ValueError("Fused and reference masks must share a 3D voxel grid and affine")
    prediction = np.asarray(pred_image.dataobj)
    raw_reference = np.asarray(ref_image.dataobj)
    if not np.isfinite(raw_reference).all() or not np.equal(raw_reference, np.rint(raw_reference)).all():
        raise ValueError("Reference labels must be finite integers")
    mapping = json.loads(row.get("reference_label_map") or "{}")
    ignored = json.loads(row.get("ignore_reference_labels") or "[]")
    reference = raw_reference.copy()
    for original, target in mapping.items():
        reference[raw_reference == int(original)] = int(target)
    valid = ~np.isin(raw_reference, ignored)
    if row.get("evaluation_mask"):
        evaluation = nib.load(parent / row["evaluation_mask"])
        if evaluation.shape != pred_image.shape or not np.allclose(
            evaluation.affine, pred_image.affine, atol=1e-4, rtol=1e-5
        ):
            raise ValueError("The evaluation mask must share the fused mask's voxel grid and affine")
        support = np.asarray(evaluation.dataobj)
        if not np.isfinite(support).all():
            raise ValueError("Evaluation mask values must be finite")
        valid &= support != 0
    for name, mask in (("Fused", prediction), ("Reference", reference[valid])):
        if not np.isin(mask, (0, 1, 2, 4)).all():
            raise ValueError(f"{name} mask labels must map to background 0, NCR 1, ED 2 and ET 4")
    return dice_scores(prediction, reference, valid)


def load_manifest(path):
    frame = read_cases(path, MANIFEST_COLUMNS)
    rows = []
    for record in frame.to_dict("records"):
        case = {key: record[key] for key in (*IDS, "model", "fold") if key in record}
        try:
            case.update(load_masks(record, path.parent))
            maccs = json.loads((path.parent / record["maccs_scores"]).read_text())
            case.update({key: maccs[key] for key in ("MACCS", *COMPONENTS) if key in maccs})
            if "MACCS" not in case:
                raise ValueError("MACCS score JSON is missing the MACCS key")
            if record.get("baseline_scores"):
                baseline = json.loads((path.parent / record["baseline_scores"]).read_text())
                case.update({key: baseline[key] for key in METHODS[1:] if key in baseline})
        except (OSError, ValueError, KeyError) as exc:
            raise ValueError(f"{record['dataset']} / {record['case_id']}: {exc}") from exc
        rows.append(case)
    return pd.DataFrame(rows)


def load_scores(path):
    frame = read_cases(path, IDS)
    aliases = {reference.lower().replace(" ", "_"): reference for reference in REFERENCES}
    for alias, name in aliases.items():
        if alias not in frame:
            continue
        if name not in frame:
            frame.rename(columns={alias: name}, inplace=True)
            continue
        # Older exports can contain two different Micro Dice series.
        # Never silently select one by its spelling.
        values = frame[[alias, name]].replace("", np.nan).apply(pd.to_numeric)
        match = np.isclose(values[alias], values[name], rtol=0, atol=1e-12, equal_nan=True)
        if not match.all():
            raise ValueError(f"{alias} and {name} disagree in {(~match).sum()} rows. "
                             "Verify the reference values and supply one column.")
        frame.drop(columns=alias, inplace=True)
    return frame


def validate_scores(frame):
    for key in (*REFERENCES, *METHODS, *COMPONENTS):
        if key not in frame:
            continue
        frame[key] = pd.to_numeric(frame[key].replace("", np.nan), errors="raise")
        recorded = frame[key].dropna()
        if not recorded.between(0.0, 1.0).all():
            raise ValueError(f"{key} values must be between 0 and 1")
    if "Macro Dice" not in frame or not frame["Macro Dice"].notna().any():
        raise ValueError("At least one evaluable Macro Dice value is required")
    if "MACCS" not in frame or not frame["MACCS"].notna().any():
        raise ValueError("At least one MACCS score is required")
    return frame


def analysis_groups(frame, per_dataset):
    model_groups = frame.groupby("model", sort=False) if "model" in frame else [("", frame)]
    for name, scans in model_groups:
        multiple_datasets = scans["dataset"].nunique() > 1
        dataset = "Pooled" if multiple_datasets else scans["dataset"].iloc[0]
        yield dict(dataset=dataset, model=name), scans.reset_index(drop=True)
        if per_dataset and multiple_datasets:
            for dataset, cohort in scans.groupby("dataset", sort=False):
                yield dict(dataset=dataset, model=name), cohort.reset_index(drop=True)


def patient_count(frame):
    return len(frame[["dataset", "patient_id"]].drop_duplicates())


def threshold_value(value):
    return np.inf if value is None else float(value)


def json_threshold(value):
    return float(value) if np.isfinite(value) else None


def calibrate(frame, methods, cutoff, seed, repeats):
    all_folds = patient_folds(frame)
    points, fold_results, decisions = [], [], []
    locked = {}
    for method in methods:
        keep = frame[[method, "Macro Dice"]].notna().all(axis=1).to_numpy()
        scans = frame.loc[keep].reset_index(drop=True)
        folds = all_folds[keep]
        if set(folds) != set(range(1, 6)):
            raise ValueError(f"{method} requires evaluable cases in each of the five folds")
        scores = scans[method].to_numpy()
        high_quality = scans["Macro Dice"].to_numpy() >= cutoff
        bootstrap_weights = weights(scans, repeats, seed)
        locked[method] = {}
        for policy in POLICIES:
            thresholds = np.zeros(len(scans))
            for fold in range(1, 6):
                test = folds == fold
                train = ~test
                threshold = select_threshold(high_quality[train], scores[train], policy)
                thresholds[test] = threshold
                point = classification_summary(
                    high_quality[test], scores[test] >= threshold,
                    np.empty((0, test.sum()), dtype=int),
                )
                fold_results.append(dict(
                    method=method, policy=policy, fold=fold, threshold=threshold,
                    fit_patients=patient_count(scans.loc[train]),
                    validation_patients=patient_count(scans.loc[test]),
                    **{key: value for key, value in point.items() if "_CI_" not in key and not key.endswith("_bootstraps")},
                ))
            accepted = scores >= thresholds
            locked[method][policy] = json_threshold(select_threshold(high_quality, scores, policy))
            points.append(dict(
                method=method, policy=policy, quality_cutoff=cutoff,
                **classification_summary(high_quality, accepted, bootstrap_weights),
            ))
            decisions.append(scans[list(IDS)].assign(
                fold=folds, method=method, policy=policy, threshold=thresholds, score=scores,
                high_quality=high_quality, accepted=accepted,
            ))
    return points, fold_results, pd.concat(decisions, ignore_index=True), {
        "quality_cutoff": cutoff, "acceptance_rule": "score >= threshold", "thresholds": locked,
    }


def transfer(frame, lock, repeats, seed, transferred_methods):
    group_keys = ["dataset"] + (["model"] if "model" in frame else [])
    methods = lock["thresholds"]
    points, decisions = [], []
    for _, cohort in frame.groupby(group_keys, sort=False):
        group = {key: cohort.iloc[0][key] for key in group_keys}
        for method in transferred_methods:
            if method not in cohort or method not in methods:
                raise ValueError(f"{method} must be present in both scores and the threshold file")
            scans = cohort.dropna(subset=[method, "Macro Dice"]).reset_index(drop=True)
            if scans.empty:
                continue
            scores = scans[method].to_numpy()
            high_quality = scans["Macro Dice"].to_numpy() >= lock["quality_cutoff"]
            bootstrap_weights = weights(scans, repeats, seed)
            for policy in POLICIES:
                threshold = threshold_value(methods[method][policy])
                accepted = scores >= threshold
                points.append(dict(
                    **group, method=method, policy=policy, threshold=threshold,
                    quality_cutoff=lock["quality_cutoff"],
                    **classification_summary(high_quality, accepted, bootstrap_weights),
                ))
                decisions.append(scans[group_keys + ["case_id", "patient_id"]].assign(
                    method=method, policy=policy, threshold=threshold, score=scores,
                    high_quality=high_quality, accepted=accepted,
                ))
    if not decisions:
        raise ValueError("No evaluable cases were available for fixed-threshold evaluation")
    return points, pd.concat(decisions, ignore_index=True)


def output_table(directory, name, data):
    frame = pd.DataFrame(data)
    if len(frame.columns):
        frame.to_csv(directory / f"{name}.csv", index=False)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--manifest", type=Path, help="Case CSV with paths to masks and score JSON files")
    inputs.add_argument("--scores", type=Path, help="Case CSV with precomputed quality scores and Dice values")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--calibrate", action="store_true", help="Run five-fold evaluation and save full-cohort thresholds")
    modes.add_argument("--thresholds", type=Path, help="Apply thresholds.json from a development cohort")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dice-cutoff", type=float, help="High-quality Macro Dice cutoff (default 0.80)")
    parser.add_argument("--bootstrap", type=int, default=5000, help="Patient-cluster bootstrap replicates")
    parser.add_argument("--paired-correlation-bootstrap", type=int, default=0,
                        help="Enable paired correlation comparisons with this many replicates")
    parser.add_argument("--seed", type=int, default=20261110)
    parser.add_argument("--per-dataset", action="store_true", help="Also summarize each cohort separately")
    parser.add_argument("--ablation", action="store_true", help="Evaluate component combinations from C, I, S and optional C_no_PRS")
    parser.add_argument("--transfer-method", choices=METHODS, nargs="+", default=["MACCS"],
                        help="Methods to evaluate with fixed thresholds (default MACCS)")
    args = parser.parse_args()
    if args.bootstrap < 0 or args.paired_correlation_bootstrap < 0 or args.seed < 0:
        parser.error("Bootstrap counts and seed must be nonnegative")
    if args.dice_cutoff is not None and not 0 <= args.dice_cutoff <= 1:
        parser.error("--dice-cutoff must be between 0 and 1")
    return args


def main():
    args = parse_args()
    if args.manifest:
        cases = validate_scores(load_manifest(args.manifest))
    else:
        cases = validate_scores(load_scores(args.scores))
    cutoff = 0.80 if args.dice_cutoff is None else args.dice_cutoff
    if args.thresholds:
        lock = json.loads(args.thresholds.read_text())
        if lock.get("acceptance_rule") != "score >= threshold":
            raise ValueError("A MACCS threshold file must use the score >= threshold rule")
        if args.dice_cutoff is not None and cutoff != lock["quality_cutoff"]:
            raise ValueError("--dice-cutoff must match the threshold file")
        cutoff = lock["quality_cutoff"]
    methods = [method for method in METHODS if method in cases]
    references = [reference for reference in REFERENCES if reference in cases]
    if args.calibrate and "model" in cases and cases["model"].nunique() != 1:
        raise ValueError("Use one model per threshold calibration run")

    tables = {name: [] for name in ("correlations", "auc", "paired_auc", "paired_correlations", "ablation")}
    for group, scans in analysis_groups(cases, args.per_dataset or bool(args.thresholds)):
        bootstrap_weights = weights(scans, args.bootstrap, args.seed)
        analyses = {
            "correlations": compute_correlations(scans, {key: scans[key] for key in methods}, references, bootstrap_weights),
            "auc": compute_auc(scans, methods, cutoff, bootstrap_weights),
            "paired_auc": paired_auc(scans, methods, cutoff, bootstrap_weights),
        }
        if args.paired_correlation_bootstrap:
            analyses["paired_correlations"] = paired_correlations(
                scans, methods, references, args.paired_correlation_bootstrap, args.seed,
            )
        if args.ablation:
            analyses["ablation"] = compute_correlations(scans, ablations(scans.assign(C_no_PRS=scans.get("C_no_PRS", np.nan))), references, bootstrap_weights)
        for name, rows in analyses.items():
            tables[name].extend(dict(**group, **row) for row in rows)

    if args.calibrate:
        summary, folds, decisions, lock = calibrate(cases, methods, cutoff, args.seed, args.bootstrap)
        tables.update(threshold_metrics=summary, fold_metrics=folds, decisions=decisions)
    if args.thresholds:
        summary, decisions = transfer(cases, lock, args.bootstrap, args.seed, args.transfer_method)
        tables.update(threshold_metrics=summary, decisions=decisions)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_table(args.output_dir, "case_scores", cases)
    for name, data in tables.items():
        output_table(args.output_dir, name, data)
    if args.calibrate:
        (args.output_dir / "thresholds.json").write_text(json.dumps(lock, indent=2) + "\n")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(str(error)) from error
