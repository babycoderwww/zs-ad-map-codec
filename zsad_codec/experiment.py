"""Measure storage and decision fidelity on synthetic score maps."""
import csv
import hashlib
import json
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from .codec import encode_map, decode_map
from .data import generate_dataset


def write_csv(path, rows):
    with Path(path).open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def run_experiment(config_path, output):
    config_path=Path(config_path)
    config=json.loads(config_path.read_text(encoding="utf-8"))
    output=Path(output)
    # Never overwrite earlier runs, including raw input and archived parameters.
    output.mkdir(parents=True,exist_ok=False)
    started=datetime.now(timezone.utc).isoformat()
    (output/"config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    environment={"python":sys.version,"numpy":np.__version__,"platform":platform.platform(),
                 "processor":platform.processor(),"started_utc":started,
                 "data_provenance":"synthetic_not_model_inference",
                 "config_sha256":hashlib.sha256(config_path.read_bytes()).hexdigest()}
    (output/"environment.json").write_text(json.dumps(environment,indent=2),encoding="utf-8")
    dataset=generate_dataset(output/"data",config["seeds"],config["size"])
    detail=[]
    with (output/"run.jsonl").open("a",encoding="utf-8") as log:
        log.write(json.dumps({"event":"start",**environment,"config":config})+"\n")
        for item in dataset:
            scores=np.load(output/"data"/item["score_path"],allow_pickle=False)
            baseline_path=output/"encoded"/"float32_deflate"/(item["sample_id"]+".npz")
            baseline_path.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(baseline_path,scores=scores)
            for group,thresholds in config["threshold_groups"].items():
                thresholds=np.asarray(thresholds,np.float32)
                for bits in config["bits"]:
                    for guard in (False,True):
                        method=f'{"guard" if guard else "uniform"}{bits}'
                        path=output/"encoded"/group/method/(item["sample_id"]+".npz")
                        begin=time.perf_counter()
                        info=encode_map(scores,path,thresholds,bits,guard)
                        encode_ms=(time.perf_counter()-begin)*1000
                        begin=time.perf_counter()
                        restored,registered=decode_map(path)
                        decode_ms=(time.perf_counter()-begin)*1000
                        flips=sum(int(np.count_nonzero((scores>=t)!=(restored>=t))) for t in registered)
                        error=np.abs(scores.astype(np.float64)-restored.astype(np.float64))
                        if guard and flips:
                            raise AssertionError("registered threshold decision changed")
                        row={"sample_id":item["sample_id"],"seed":item["seed"],"family":item["family"],
                             "group":group,"method":method,"pixels":scores.size,
                             "comparisons":scores.size*len(thresholds),"decision_flips":flips,
                             "mae":float(error.mean()),"max_error":float(error.max()),
                             "raw_float32_bytes":scores.nbytes,"float32_npy_bytes":(output/"data"/item["score_path"]).stat().st_size,
                             "float32_deflate_bytes":baseline_path.stat().st_size,
                             **info,"encode_ms":encode_ms,"decode_ms":decode_ms}
                        detail.append(row)
                log.write(json.dumps({"event":"sample_complete","sample_id":item["sample_id"],"group":group})+"\n")
        summary=[]
        for group in config["threshold_groups"]:
            for method in ("uniform4","guard4","uniform8","guard8"):
                for family in ("ALL","metal_grid","woven","gradient","boundary","dense_crossing"):
                    selected=[x for x in detail if x["group"]==group and x["method"]==method and (family=="ALL" or x["family"]==family)]
                    summary.append({"group":group,"method":method,"family":family,"samples":len(selected),
                                    "decision_flips":sum(x["decision_flips"] for x in selected),
                                    "flip_rate":sum(x["decision_flips"] for x in selected)/sum(x["comparisons"] for x in selected),
                                    "mae":statistics.mean(x["mae"] for x in selected),
                                    "max_error":max(x["max_error"] for x in selected),
                                    "file_bytes":sum(x["file_bytes"] for x in selected),
                                    "raw_bytes":sum(x["raw_float32_bytes"] for x in selected),
                                    "deflate_bytes":sum(x["float32_deflate_bytes"] for x in selected),
                                    "ratio_vs_raw":sum(x["raw_float32_bytes"] for x in selected)/sum(x["file_bytes"] for x in selected),
                                    "ratio_vs_deflate":sum(x["float32_deflate_bytes"] for x in selected)/sum(x["file_bytes"] for x in selected),
                                    "raw_fallback_count":sum(x["mode"]=="raw" for x in selected),
                                    "candidate_repairs":sum(x["candidate_repairs"] for x in selected),
                                    "encode_ms_median":statistics.median(x["encode_ms"] for x in selected),
                                    "decode_ms_median":statistics.median(x["decode_ms"] for x in selected)})
        write_csv(output/"per_sample.csv",detail)
        write_csv(output/"summary.csv",summary)
        (output/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
        log.write(json.dumps({"event":"complete","ended_utc":datetime.now(timezone.utc).isoformat(),"records":len(detail)})+"\n")
    # Four-column grayscale example. Avoid interpreting a synthetic score as detection accuracy.
    example=next(x for x in dataset if x["family"]=="boundary")
    source=np.load(output/"data"/example["score_path"],allow_pickle=False)
    uniform,_=decode_map(output/"encoded"/"t037"/"uniform4"/(example["sample_id"]+".npz"))
    guarded,_=decode_map(output/"encoded"/"t037"/"guard4"/(example["sample_id"]+".npz"))
    panels=[source,uniform,guarded,((source>=np.float32(.37))!=(uniform>=np.float32(.37))).astype(float)]
    sheet=Image.new("L",(1024,300),255);draw=ImageDraw.Draw(sheet)
    for i,(arr,label) in enumerate(zip(panels,["Synthetic source", "Uniform 4 bit", "Guarded 4 bit", "Uniform decision flips"])):
        im=Image.fromarray(np.uint8(np.clip(arr,0,1)*255)).resize((240,240),Image.Resampling.NEAREST)
        sheet.paste(im,(i*256,40));draw.text((i*256+4,10),label,fill=0)
    sheet.save(output/"example_comparison.png")
    print(json.dumps({"output":str(output),"samples":len(dataset),"records":len(detail)},ensure_ascii=False))
    return output
