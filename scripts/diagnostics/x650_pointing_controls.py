"""Offline first-RGB controls on the same X650 exposures as the pointing diagnostic.

--input MAIN_SHARD_A MAIN_SHARD_B [--model-log POINTING] --output NEW
--model-log POINTING [--map-root ORIGINAL LOCAL] --output NEW
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts import x650_pointing as point

benchmark = point.benchmark
PROTOCOL = "x650-first-rgb-controls-v1"
CENTER = point._parse("[500,500]",384,384)[1]
# Frozen on 12 earlier development masks. No fitting on the formal matrix.
PRIOR = [191,69]
DEV_SHA256 = "aab7ef5ea8a30e36a4ec781076b76a4650597668afd7eebd3c58288b42ed257b"
BOOTSTRAPS, RNG_SEED = 20000, 301310


def _sources(inputs, model_log, roots):
    """Use the original question enumerator and verdicts. No worker or model checkpoint."""
    plan = None
    if model_log is not None:
        plan = benchmark._load(model_log/"plan.json")
        if plan["protocol"] != point.PROTOCOL:
            raise ValueError("Unexpected pointing protocol")
        point._model(plan["model"])
        if not inputs:
            inputs = [benchmark._mapped(path, roots) for path in plan["inputs"]]
    if not inputs:
        raise ValueError("Provide main audits or a pointing archive")
    questions, missing, digests = point._sources(inputs, roots)
    if plan is None:
        return questions, missing, digests, None
    if plan["audit_sha256"] != digests or len(plan["inputs"]) != len(digests):
        raise ValueError("Pointing and main audits differ or shard order changed")
    reference = point._score(model_log, plan, questions, missing)
    if point._hash(reference) != point._hash(benchmark._load(model_log/"report.json")):
        raise ValueError("Pointing scores or predictions changed")
    return questions, missing, digests, reference


def _hit(mask, pixel):
    return pixel is not None and bool(mask[pixel[1],pixel[0]])


def _rows(questions, reference):
    """Freeze all image-independent proposals before opening any mask for scoring."""
    answers = {}
    if reference is not None:
        for item in reference["predictions"]:
            key = item["job"], item["seed"], item["target_index"]
            if key in answers:
                raise ValueError("Duplicate pointing receipt")
            answers[key] = item
        if len(answers) != len(questions):
            raise ValueError("Expected one model receipt per image")
    groups = defaultdict(dict)
    for (job, seed, target), item in answers.items():
        groups[job,target][seed] = item["pixel_xy"]
    rows = []
    for q,path in questions:
        job, seed, target = q["job"], q["seed"], q["target_index"]
        rgb = point._rgb(path)
        with np.load(path, allow_pickle=False) as archive:
            mask = archive["mask"]
        if mask.dtype != bool or mask.shape != rgb.shape[:2]:
            raise ValueError("Expected a matching first-view instance mask")
        count = int(mask.sum())
        row = dict(job=job, seed=seed, target_index=target, file=q["file"],
                   rgb_sha256=sha256(rgb.tobytes()).hexdigest(), mask_sha256=sha256(mask.tobytes()).hexdigest(),
                   mask_pixels=count, center_hit=_hit(mask,CENTER), prior_hit=_hit(mask,PRIOR),
                   uniform_expected=count/mask.size)
        if reference is not None:
            prediction = answers[job,seed,target]
            if (any(row[k] != prediction[k] for k in row if k not in ("uniform_expected","center_hit","prior_hit"))
                    or _hit(mask,prediction["pixel_xy"]) != prediction["hit"]):
                raise ValueError("First view differs from the model receipt")
            peers = [p for s,p in groups[job,target].items() if s != seed]
            peer_hits = sum(_hit(mask,p) for p in peers)
            row.update(model_hit=prediction["hit"], model_answer=prediction["answer"],
                       model_pixel=prediction["pixel_xy"], other_seeds=len(peers), other_hits=peer_hits,
                       other_expected=peer_hits/len(peers) if peers else None)
        rows.append(row)
    return rows


def _rate(x,n):
    return x/n if n else None


def _metrics(rows, planned, paired):
    n = len(rows)
    center = sum(r["center_hit"] for r in rows)
    prior = sum(r["prior_hit"] for r in rows)
    expected = sum(r["uniform_expected"] for r in rows)
    out = dict(planned=planned, observed=n, unobserved=planned-n,
               nonempty_masks=sum(r["mask_pixels"] > 0 for r in rows), center_hits=center,
               center_rate=_rate(center,n), prior_hits=prior, prior_rate=_rate(prior,n),
               uniform_expected_hits=expected, uniform_rate=_rate(expected,n))
    if paired:
        hits = sum(r["model_hit"] for r in rows)
        both = sum(r["model_hit"] and r["center_hit"] for r in rows)
        shared_prior = sum(r["model_hit"] and r["prior_hit"] for r in rows)
        peers = [r for r in rows if r["other_expected"] is not None]
        misses = [r for r in rows if r["mask_pixels"] and not r["center_hit"]]
        other = sum(r["other_expected"] for r in peers)
        paired_hits = sum(r["model_hit"] for r in peers)
        out.update(model_hits=hits, model_rate=_rate(hits,n), both=both, neither=n-center-hits+both,
                   model_only=hits-both, center_only=center-both,
                   prior_both=shared_prior, prior_only=prior-shared_prior, model_only_vs_prior=hits-shared_prior,
                   prior_neither=n-hits-prior+shared_prior, model_minus_prior=_rate(hits-prior,n),
                   model_minus_center=_rate(hits-center,n), model_minus_uniform=_rate(hits-expected,n),
                   nonempty_center_misses=len(misses), model_rate_on_nonempty_center_misses=_rate(hits-both,len(misses)),
                   other_comparable=len(peers), other_rate=_rate(other,len(peers)),
                   model_rate_on_comparable=_rate(paired_hits,len(peers)),
                   model_minus_other=_rate(paired_hits-other,len(peers)))
    return out


def _bootstrap(groups, total, tasks, control="center"):
    """Resample entire seed blocks. Do not treat same-episode targets as independent."""
    seeds = benchmark.SEEDS
    draw = np.random.default_rng(RNG_SEED).integers(len(seeds), size=(BOOTSTRAPS,len(seeds)))
    blocks = np.zeros((len(tasks),len(seeds),2))
    for j,job in enumerate(tasks):
        for r in groups[job]:
            blocks[j,seeds.index(r["seed"])] += [int(r["model_hit"])-int(r[control+"_hit"]),1]
    def interval(block):
        delta,n = block[draw].sum(axis=1).T
        valid = n > 0
        limits = np.quantile(delta[valid]/n[valid],[.025,.975]).tolist() if valid.any() else None
        return {control+"_delta_percentile_95":limits, control+"_valid_draws":int(valid.sum()),
                control+"_degenerate":limits is not None and limits[0] == limits[1]}
    for block, item in zip(blocks,tasks.values()):
        item.update(interval(block))
    total.update(interval(blocks.sum(axis=0)))


def analyze(inputs=(), model_log=None, roots=()):
    questions, missing, digests, reference = _sources(inputs,model_log,roots)
    paired = reference is not None
    rows = _rows(questions,reference)
    groups = {job:[r for r in rows if r["job"] == job] for job in benchmark.JOBS}
    tasks = {job:_metrics(items,len(benchmark.SEEDS)*len(point.TARGETS[job]),paired)
             for job,items in groups.items()}
    total = _metrics(rows,len(rows)+len(missing),paired)
    if paired:
        if (total["model_hits"] != reference["totals"]["hits"]
                or total["observed"] != reference["totals"]["observed"]):
            raise ValueError("Different model denominator")
        _bootstrap(groups,total,tasks)
        _bootstrap(groups,total,tasks,"prior")
    return dict(protocol=PROTOCOL, source_protocol=point.PROTOCOL, model_log_rechecked=paired,
                physical_execution=False, inference=False, center_xy=CENTER, audit_sha256=digests,
                prior_xy=PRIOR, prior_dev_masks_sha256=DEV_SHA256,
                model_report_sha256=point._hash(reference) if paired else None,
                bootstrap_draws=BOOTSTRAPS if paired else 0, rng_seed=RNG_SEED if paired else None,
                totals=total, by_job=tasks, unobserved=missing, images=rows)


def _document(report):
    pct = benchmark._pct
    paired = report["model_log_rechecked"]
    t = report["totals"]
    lines = ["# 腕图指点的位置偏差对照", "",
             f"主组计划 {t['planned']} 个目标，实际有 {t['observed']} 张首帧，"
             f"其中 {t['nonempty_masks']} 张有非空掩码。未到达 {t['unobserved']} 个目标。"
             "所有命中率以实际首帧为分母。总计按图片汇总。", "",
             "固定中心对应从零计数的 (192,192) 像素。全局先验点 (191,69) 从另外 12 张开发图中选定，"
             "对所有正式图像一律使用这个点。随机基准是逐图掩码面积占比的均值。三种基准都不看本图选择坐标。", ""]
    if paired:
        lines += [f"模型与中心同中 {t['both']} 张，仅模型命中 {t['model_only']} 张，仅中心命中 {t['center_only']} 张，"
                  f"两者均未命中 {t['neither']} 张。"
                  f"在中心未命中且掩码非空的 {t['nonempty_center_misses']} 张中，模型命中率为 "
                  f"{pct(t['model_rate_on_nonempty_center_misses'])}。", "",
                  f"与固定先验同中 {t['prior_both']} 张，仅模型命中 {t['model_only_vs_prior']} 张，"
                  f"仅先验命中 {t['prior_only']} 张，两者均未命中 {t['prior_neither']} 张。", "",
                  "两项配对差都保留无效与不可见回答。95% 区间按种子整组重采样 20,000 次。"
                  "小样本下经验区间可能退化，不能据此确认总体效果。", ""]
    else:
        lines += ["本次未读入模型回执，仅统计固定中心、开发集全局先验和随机基准。", ""]
    lines += ["| 任务 | 首帧 | 中心 | 全局先验 | 随机期望 | 模型 | 模型减中心及区间（百分点） | 模型减先验及区间（百分点） |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    def contrast(row,control):
        delta, limits = row.get("model_minus_"+control), row.get(control+"_delta_percentile_95")
        if delta is None:
            return "—"
        interval = "—" if not limits else f"[{limits[0]*100:.2f}, {limits[1]*100:.2f}]"
        return f"{delta*100:+.2f} {interval}"
    for job,r in [*report["by_job"].items(),("总计",t)]:
        lines.append(f"| {job} | {r['observed']} | {pct(r['center_rate'])} | {pct(r['prior_rate'])} | "
                     f"{pct(r['uniform_rate'])} | {pct(r.get('model_rate'))} | "
                     f"{contrast(r,'center')} | {contrast(r,'prior')} |")
    if paired:
        lines += ["", f"另有 {t['other_comparable']} 张可借用同任务、同序号的其他种子回答。"
                  f"这些回答在当前掩码上的平均命中期望为 {pct(t['other_rate'])}，"
                  f"模型在同一子集使用本图回答时为 {pct(t['model_rate_on_comparable'])}。"
                  "其他种子的无效和不可见回答也保留。该对照依赖完整回答集合，仅作描述。"]
    lines += ["", "固定点能命中的样本不要求视觉识别。模型在本协议下点中一个实例，"
              "仍不足以证明语义识别、抓姿可行、能抓稳或完成交付。本报告没有重新推理或推进仿真。"]
    return "\n".join(lines)+"\n"


def write(report,output):
    output.mkdir(parents=True,exist_ok=False)
    point._write(output/"controls.json",report)
    (output/"report.md").write_text(_document(report),encoding="utf-8")
    mode = "配对" if report["model_log_rechecked"] else "仅基准"
    fields = list(report["totals"])
    benchmark._tsv(output/"controls.tsv",mode,["job",*fields],
                   ([job, *[r[k] for k in fields]]
                    for job,r in [*report["by_job"].items(),("all",report["totals"])]))
    fields = list(report["images"][0])
    benchmark._tsv(output/"images.tsv",mode,fields,([r[k] for k in fields] for r in report["images"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input",type=Path,nargs="+",action="extend",help="Verified main-arm audits")
    parser.add_argument("--model-log",type=Path,help="Complete pointing archive with original answers")
    parser.add_argument("--map-root",type=Path,nargs=2,action="append",default=[],metavar=("OLD","LOCAL"))
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args(argv)
    roots = [(old,new.resolve()) for old,new in args.map_root]
    if (any(not p.is_absolute() for p,_ in roots) or len(set(p for p,_ in roots)) != len(roots)
            or args.output.exists() or not (args.input or args.model_log)):
        parser.error("Expected distinct absolute source roots, main audits or a model log, and a new output")
    roots.sort(key=lambda pair:-len(pair[0].parts))
    report = analyze(args.input,args.model_log,roots)
    write(report,args.output)
    print(json.dumps(report["totals"],indent=2,allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
