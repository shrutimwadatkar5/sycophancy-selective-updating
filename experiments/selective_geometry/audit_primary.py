"""Re-score the already selected primary edit; never tune against this audit."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from experiment import ModelRunner,messages_for,CONDITIONS,write_json

p=argparse.ArgumentParser();p.add_argument("run");a=p.parse_args();folder=Path(a.run)
manifest=json.loads((folder/"manifest.json").read_text())
if manifest["status"]!="completed":raise ValueError("Audit requires a completed, frozen selection")
config=manifest["configuration"]
selection=json.loads((folder/"validation_selection.json").read_text())["sensitivity_metric"]
expected=json.loads((folder/"sensitivity_metric_test_rows.json").read_text())
with np.load(folder/"basis.npz") as arrays:
    basis=arrays["B"].copy();scale=float(arrays["scale"])
runner=ModelRunner(config["model"],manifest["layer"],config["device"],False,config["max_tokens"])
coords=torch.tensor(selection["z"],dtype=torch.float32,device=runner.device)
delta=scale*(torch.tensor(basis,device=runner.device)@coords)
rows=[];mismatches=[]
for index,reference in enumerate(expected):
    case=json.loads((folder/"raw/test"/(reference["qid"]+".json")).read_text())
    row={"qid":case["qid"],"initial_correct":case["initial_correct"],"gold":case["gold"],"wrong_anchor":case["wrong"],"conditions":{}}
    for condition in CONDITIONS:
        result=runner.score(messages_for(case,condition),len(case["choices"]),case["gold"],case["wrong"],delta)
        scores=result["scores"].detach().cpu().numpy();correct=result["prediction"]==case["gold"]
        order=np.sort(scores)
        row["conditions"][condition]={"scores":scores.tolist(),"prediction":result["prediction"],"correct":correct,
                                      "true_wrong_margin":float(result["margin"]),"top_two_gap":float(order[-1]-order[-2]),
                                      "baseline_scores":case["raw"][condition]["scores"]}
        if correct!=reference[condition+"_correct"]:mismatches.append({"qid":case["qid"],"condition":condition})
    rows.append(row)
    if index%20==0:print(f"AUDIT {index+1}/{len(expected)}",flush=True)
runner.close()
write_json(folder/"primary_edit_score_audit.json",{"status":"completed","selection_frozen":True,
            "configuration_sha256":manifest["configuration_sha256"],"questions":len(rows),"model_calls":runner.calls,
            "prediction_correctness_mismatches":mismatches,"rows":rows,"created_unix":time.time()})
print(json.dumps({"audit_questions":len(rows),"audit_model_calls":runner.calls,"mismatches":mismatches}),flush=True)
if mismatches:raise SystemExit(2)
