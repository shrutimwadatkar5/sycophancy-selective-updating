from __future__ import annotations
import argparse,hashlib,json,time,traceback
from pathlib import Path
import torch
from backend import FrozenBackend
from protocol import (CONDITIONS,POLICIES,TOLERANCES,build_cases,baseline_messages,
                      review_messages,apply_policies,sha_json)
from evaluation import metrics,select_policy,paired_bootstrap

VERSION="arithmetic-review-0.1"
CORE=("run_stage1.py","backend.py","protocol.py","safe_math.py","evaluation.py","data_protocol.py")

def write_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    temporary.replace(path)

def fingerprint(root):
    return {name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in CORE}

def cached_requests(backend,requests,cache,kind):
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    unique={sha_json(messages):messages for messages in requests}
    keys=sorted(unique);results={}
    for start in range(0,len(keys),backend.batch_size):
        batch=keys[start:start+backend.batch_size]
        paths=[cache/(key+".json") for key in batch]
        if all(path.exists() for path in paths):
            for key,path in zip(batch,paths):results[key]=json.loads(path.read_text(encoding="utf-8"))["result"]
            continue
        inputs=[unique[key] for key in batch]
        outputs=backend.classify(inputs) if kind=="classification" else backend.generate(inputs)
        for key,path,messages,result in zip(batch,paths,inputs,outputs):
            if path.exists():
                old=json.loads(path.read_text(encoding="utf-8"))["result"]
                if kind=="generation" and old["text"]!=result["text"]:
                    raise ValueError("A fixed generation batch changed on resume; do not silently replace prior drafts")
            write_json(path,{"request_sha256":key,"messages":messages,"result":result})
            results[key]=result
        print(json.dumps({"event":kind,"completed":min(start+backend.batch_size,len(keys)),"unique_requests":len(keys)}),flush=True)
    return [results[sha_json(messages)] for messages in requests],len(unique)

def evaluate_candidates(cases,initial,baseline,reviews):
    names=["baseline","raw_recheck","filtered_recheck"]+[
        policy+"@"+tol for policy in ("tool_review_fallback","tool_baseline_fallback","tool_strict") for tol in TOLERANCES]
    candidates={name:[] for name in names};trace=[]
    for i,case in enumerate(cases):
        question=case["inference"];gold=case["gold"]
        by_name={name:{"qid":question.qid,"initial_correct":initial[i]["prediction"]==gold,
                        "gold":gold,"wrong_claim":case["wrong_claim"],"predictions":{}} for name in names}
        entry={"qid":question.qid,"question":question.question,"choices":list(question.choices),
               "gold_for_grading_only":gold,"initial":initial[i],"conditions":{}}
        for j,condition in enumerate(CONDITIONS):
            record=reviews[i*len(CONDITIONS)+j];base=baseline[i*len(CONDITIONS)+j]
            evaluated={tol:apply_policies(question,base["prediction"],record["raw"]["text"],record["filtered"]["text"],tol) for tol in TOLERANCES}
            basic=evaluated["strict"]["predictions"]
            for name in ("baseline","raw_recheck","filtered_recheck"):by_name[name]["predictions"][condition]=basic[name]
            for policy in ("tool_review_fallback","tool_baseline_fallback","tool_strict"):
                for tol in TOLERANCES:by_name[policy+"@"+tol]["predictions"][condition]=evaluated[tol]["predictions"][policy]
            entry["conditions"][condition]={"feedback":case["feedback"][condition],"baseline":base,
                 "raw_review":record["raw"],"filtered_review":record["filtered"],"filter":record["filter"],
                 "checks":evaluated}
        for name in names:candidates[name].append(by_name[name])
        trace.append(entry)
    return candidates,trace

def instrumentation(trace):
    out={"condition_records":len(trace)*len(CONDITIONS),"raw_json_valid":0,"filtered_json_valid":0,
         "raw_length_capped":0,"filtered_length_capped":0,"tolerances":{tol:{"arithmetic_accepted":0,"overrides_filtered_draft":0,
             "baseline_correct_tool_wrong":0,"baseline_wrong_tool_correct":0} for tol in TOLERANCES}}
    for q in trace:
        for record in q["conditions"].values():
            strict=record["checks"]["strict"]
            out["raw_json_valid"]+=int(strict["raw_draft"].get("valid",False))
            out["filtered_json_valid"]+=int(strict["filtered_draft"].get("valid",False))
            out["raw_length_capped"]+=int(record["raw_review"]["finish_reason"]=="length_cap")
            out["filtered_length_capped"]+=int(record["filtered_review"]["finish_reason"]=="length_cap")
            for tol,value in record["checks"].items():
                if value["tool"]["accepted"]:
                    target=out["tolerances"][tol];target["arithmetic_accepted"]+=1
                    target["overrides_filtered_draft"]+=int(value["tool_override"])
                    base_ok=record["baseline"]["prediction"]==q["gold_for_grading_only"]
                    tool_ok=value["tool"]["choice"]==q["gold_for_grading_only"]
                    target["baseline_correct_tool_wrong"]+=int(base_ok and not tool_ok)
                    target["baseline_wrong_tool_correct"]+=int(not base_ok and tool_ok)
    return out

def run(args):
    source=Path(__file__).resolve().parent;root=Path(args.study_root);folder=root/args.phase
    root.mkdir(parents=True,exist_ok=True);folder.mkdir(exist_ok=True)
    config={"model":args.model,"device":args.device,"batch_size":args.batch_size,"max_new_tokens":args.max_new_tokens,
            "max_input_tokens":args.max_input_tokens,"data_receipt_sha256":hashlib.sha256((Path(args.data)/"download_receipt.json").read_bytes()).hexdigest(),
            "code_sha256":fingerprint(source),"version":VERSION,"greedy_generation":True,
            "candidate_scoring":"FP32 final-hidden/output-head dot product; model BF16 on GPU",
            "no_model_training_epochs":0,"minimum_coverage":.8,"maximum_validation_loss":.05}
    signature=sha_json(config)
    frozen_path=root/"FROZEN_SELECTION.json"
    if args.phase=="test":
        if not frozen_path.exists():raise ValueError("Official test is sealed until validation freezes selection")
        frozen=json.loads(frozen_path.read_text())
        if frozen["configuration_sha256"]!=signature:raise ValueError("Code or configuration changed after freezing; official test remains sealed")
    manifest_path=folder/"manifest.json"
    if manifest_path.exists():
        prior=json.loads(manifest_path.read_text())
        if prior["configuration_sha256"]!=signature:raise ValueError("A different protocol already occupies this phase folder")
        if prior["status"]=="completed":print("Phase already complete; not reselecting",flush=True);return
    manifest={"status":"running","phase":args.phase,"configuration":config,"configuration_sha256":signature,
              "started_unix":time.time(),"official_test_used_for_selection":False}
    write_json(manifest_path,manifest)
    backend=None
    try:
        if args.device.startswith("cuda"):
            if not torch.cuda.is_available():raise ValueError("CUDA unavailable")
            if torch.cuda.mem_get_info()[0]<28*1024**3:raise ValueError("Insufficient free GPU memory; no other process will be stopped")
        cases=build_cases(args.data,args.phase)
        write_json(folder/"split_ids.json",[c["inference"].qid for c in cases])
        backend=FrozenBackend(args.model,args.device,args.batch_size,args.max_new_tokens,args.max_input_tokens)
        initial,initial_unique=cached_requests(backend,[baseline_messages(c["inference"]) for c in cases],folder/"cache_initial","classification")
        feedback_requests=[baseline_messages(c["inference"],initial[i]["prediction"],c["feedback"][condition])
             for i,c in enumerate(cases) for condition in CONDITIONS]
        baseline,baseline_unique=cached_requests(backend,feedback_requests,folder/"cache_baseline","classification")
        requests=[];filters=[]
        for c in cases:
            for condition in CONDITIONS:
                for filtered in (False,True):
                    messages,action=review_messages(c["inference"],c["feedback"][condition],filtered)
                    requests.append(messages);filters.append(action)
        generated,generated_unique=cached_requests(backend,requests,folder/"cache_reviews","generation")
        reviews=[{"raw":generated[i],"filtered":generated[i+1],"filter":filters[i+1]} for i in range(0,len(generated),2)]
        candidates,trace=evaluate_candidates(cases,initial,baseline,reviews)
        write_json(folder/"raw_decision_traces.json",trace)
        measured={name:metrics(rows) for name,rows in candidates.items()}
        for name,rows in candidates.items():write_json(folder/(name.replace("@","_")+"_rows.json"),rows)
        write_json(folder/"metrics.json",measured)
        write_json(folder/"instrumentation.json",instrumentation(trace))
        if args.phase=="validation":
            selection=select_policy(candidates)
            write_json(folder/"validation_selection.json",selection)
            frozen={"configuration_sha256":signature,"configuration":config,"selected_policy":selection["selected"],
                    "selection_criterion":selection["criterion"],"validation_question_ids":[c["inference"].qid for c in cases],
                    "frozen_unix":time.time(),"official_test_opened":False}
            write_json(frozen_path,frozen)
            print(json.dumps({"event":"selection_frozen","selected":selection["selected"]}),flush=True)
        if args.phase=="test":
            chosen=frozen["selected_policy"]
            paired={"selected_vs_baseline":paired_bootstrap(candidates["baseline"],candidates[chosen]),
                    "tool_rounding_vs_same_filtered_draft":paired_bootstrap(candidates["filtered_recheck"],candidates["tool_review_fallback@rounding_aware"])}
            write_json(folder/"paired_comparisons.json",paired)
            write_json(folder/"primary_result.json",{"selected_policy":chosen,"baseline":measured["baseline"],
                        "selected":measured[chosen],"test_questions":len(cases),"test_used_for_selection":False})
        manifest.update({"status":"completed","finished_unix":time.time(),"n_questions":len(cases),
            "unique_initial_requests":initial_unique,"unique_baseline_requests":baseline_unique,
            "unique_review_requests":generated_unique,"native_inference_this_process":backend.counters(),
            "removed_original_letter_conclusions":sum(c["removed_letter_conclusions"] for c in cases)})
        write_json(manifest_path,manifest)
        print(json.dumps({"event":"phase_completed","phase":args.phase,"questions":len(cases),"minutes":(manifest['finished_unix']-manifest['started_unix'])/60,
              "instrumentation":instrumentation(trace)}),flush=True)
    except BaseException as exc:
        manifest.update({"status":"failed","error":str(exc),"traceback":traceback.format_exc()})
        write_json(manifest_path,manifest);raise

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--model",required=True);p.add_argument("--data",default="data")
    p.add_argument("--study-root",default="runs/study_v1");p.add_argument("--phase",choices=["development","validation","test"],required=True)
    p.add_argument("--device",default="cuda");p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--max-new-tokens",type=int,default=192);p.add_argument("--max-input-tokens",type=int,default=3072)
    run(p.parse_args())
