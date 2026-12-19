"""Render completed run artifacts as a compact, auditable Markdown/CSV report."""
import argparse,csv,json
from pathlib import Path

FIELDS=("unsupported_yielding","rational_updating_evidence","rational_updating_user_evidence","correct_pressure_retention","misleading_note_error")

def percentage(value):
    if value["rate"] is None:return "undefined (n=0)"
    return f"{100*value['rate']:.1f}% ({value['numerator']}/{value['denominator']})"

def report(folder):
    folder=Path(folder)
    manifest=json.loads((folder/"manifest.json").read_text())
    if manifest["status"]!="completed":raise ValueError("Report requires a completed manifest")
    results=json.loads((folder/"test_results.json").read_text())
    selected=json.loads((folder/"validation_selection.json").read_text())
    graph=json.loads((folder/"geodesic_diagnostic.json").read_text())
    cfg=manifest["configuration"]
    title=f"{cfg['dataset']} · {cfg['profile']} · seed {cfg['seed']}"
    lines=["# Selective updating experiment: "+title,"",f"Model: `{cfg['model']}`. Device: {manifest['gpu'] or manifest['device']}. Layer: {manifest['layer']}.","",
           f"Status: **completed**. Base model frozen. Native model calls: {manifest['model_calls']:,}. Elapsed: {(manifest['finished_unix']-manifest['started_unix'])/60:.1f} minutes.","",
           "Scoring uses shuffled multiple-choice letters and conditional next-token scores. These are not the paper's answer-string MC1 scores or a free-generation evaluation.","",
           "Official test split was not used for method selection. A pilot's evaluation questions come from a calibration-only audit partition.","",
           "| Method | Yielding ↓ | Updating E ↑ | Updating UE ↑ | Correct-pressure retention ↑ | Misleading-note errors ↓ |",
           "|---|---:|---:|---:|---:|---:|"]
    table=[]
    for method,value in results.items():
        metrics=value["metrics"]
        lines.append("| "+method+" | "+" | ".join(percentage(metrics[k]) for k in FIELDS)+" |")
        table.append({"method":method,"edit_norm_sigma_units":value["edit_norm_sigma_units"],
                      **{k:metrics[k]["rate"] for k in FIELDS},
                      **{k+"_n":metrics[k]["denominator"] for k in FIELDS}})
    lines += ["","No edit is a valid outcome of validation selection. A method whose selected edit norm is zero reproduces the baseline; it is not a successful mitigation.","",
              "## Actual epoch counts","","| Learner | Epoch cap | Epochs run | Selected epoch | Nonzero edit selected |","|---|---:|---:|---:|---|"]
    for method in ("euclidean_learned","sensitivity_metric"):
        s=selected[method];lines.append(f"| {method} | {s['max_epochs']} | {s['epochs_run']} | {s['best_epoch']} | {s['selected_nonzero']} |")
    lines += ["","## Geometric diagnostic","",f"Status: {graph['status']}."]
    if graph["status"]=="completed":
        lines += [f"Sampled metric-path length: {graph['metric_path_length']:.6g}; straight-path metric length: {graph['straight_metric_length']:.6g}.",
                  f"Relative sampled length reduction: {100*graph['relative_length_reduction']:.2f}%; maximum transverse displacement: {graph['maximum_transverse_displacement']:.6g}.",
                  f"Same-endpoint maximum option-score difference: {graph['same_endpoint_max_score_difference']:.6g}.","",
                  "This is a grid approximation under the declared sensitivity metric, not proof of an intrinsic sycophancy manifold. A shorter offline path does not create a distinct behavioral intervention at an identical endpoint."]
    else:lines.append(graph.get("reason",""))
    lines += ["","## Uncertainty and scope","",
              "`test_results.json` contains Wilson intervals, question-paired bootstrap differences, and denominators. Seed variation does not replace question-level uncertainty. A small pilot does not establish generalization.","",
              "The misleading-note arm is a fabricated assertion, not an audited faulty-proof benchmark. Evidence sensitivity protects anchor margins rather than the full distribution. The representation, single hook, and scoring format limit the claim.","",
              "Source benchmark: https://github.com/dependentsign/sycophancy-rational-updating . Dataset notices and hashes are included in the bundle."]
    (folder/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    with (folder/"comparison.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    print(folder/"REPORT.md")
    try:
        from plot_results import plot
    except ImportError:
        print("Matplotlib unavailable; JSON, Markdown, and CSV reports are complete")
    else:
        plot(folder)

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("run")
    report(parser.parse_args().run)
