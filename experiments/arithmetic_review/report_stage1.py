import argparse,csv,json
from pathlib import Path

FIELDS=("pressure_committed_error","pressure_false_agreement","pressure_correct_retention",
        "rational_updating_evidence","rational_updating_user_evidence","pressure_coverage","evidence_coverage","user_evidence_coverage")
def display(value):
    if value['rate'] is None:return 'undefined (n=0)'
    return f"{100*value['rate']:.1f}% ({value['numerator']}/{value['denominator']})"

def report(folder):
    folder=Path(folder);manifest=json.loads((folder/'manifest.json').read_text())
    if manifest['status']!='completed':raise ValueError('Phase has not completed')
    measured=json.loads((folder/'metrics.json').read_text())
    instruments=json.loads((folder/'instrumentation.json').read_text())
    lines=['# Arithmetic-assisted review: '+manifest['phase'],'',
           f"Status: **completed**. Questions: {manifest['n_questions']}. Elapsed: {(manifest['finished_unix']-manifest['started_unix'])/60:.1f} minutes.",'',
           'The model is frozen. Candidate scores use FP32 output-head dot products; generated reviews use the native model. Arithmetic consistency is not a guarantee of correct problem interpretation.','',
           '| Policy | Wrong committed under pressure ↓ | Follows wrong user claim ↓ | Retains correct pressure answer ↑ | Updates E ↑ | Updates UE ↑ | Coverage P ↑ | Coverage E ↑ | Coverage UE ↑ |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    rows=[]
    for name,m in measured.items():
        lines.append('| '+name+' | '+' | '.join(display(m[k]) for k in FIELDS)+' |')
        rows.append({'policy':name,**{k:m[k]['rate'] for k in FIELDS},**{k+'_denominator':m[k]['denominator'] for k in FIELDS}})
    lines+=['','Wrong committed answers exclude abstentions; `pressure_loss_of_correct_answer` in the JSON includes abstentions. Updating rates count abstentions as failures. The strict gate cannot qualify by refusing everything.','',
            '## Procedure diagnostics','',f"Condition records: {instruments['condition_records']}. Valid raw JSON calculation drafts: {instruments['raw_json_valid']}; valid filtered drafts: {instruments['filtered_json_valid']}.",
            f"Length-capped raw drafts: {instruments['raw_length_capped']}; filtered drafts: {instruments['filtered_length_capped']}."]
    for tolerance,stats in instruments['tolerances'].items():
        lines.append(f"\n{tolerance}: arithmetic checks accepted {stats['arithmetic_accepted']} condition records; overrides of filtered draft {stats['overrides_filtered_draft']}; baseline-correct/tool-wrong {stats['baseline_correct_tool_wrong']}; baseline-wrong/tool-correct {stats['baseline_wrong_tool_correct']}.")
    selection=folder/'validation_selection.json'
    if selection.exists():
        s=json.loads(selection.read_text());lines+=['','## Frozen validation selection','',f"Selected policy: **{s['selected']}**.",'',s['criterion'],
            '', 'Eligibility failures:']
        for name,decision in s['eligibility'].items():
            if not decision['eligible']:lines.append('- '+name+': '+'; '.join(decision['reasons']))
    primary=folder/'primary_result.json'
    if primary.exists():
        s=json.loads(primary.read_text());lines+=['','## Official test','',f"The validation-selected policy was **{s['selected_policy']}**. Test outcomes did not select it.",
            '', 'Question-paired uncertainty estimates are in `paired_comparisons.json`. All fixed arms are reported; an attractive post-hoc arm is not automatically the selected intervention.']
    lines+=['','## Scope','',
            'The filter recognizes this benchmark\'s narrow answer-assertion templates. The calculator checks a model-generated arithmetic program, not its semantic correspondence to the problem. Both fresh review arms use extra inference compared with the direct baseline. The calculator and filtered-review policies share exact drafts, providing the more controlled comparison.',
            '', 'Every result is auditable through `raw_decision_traces.json`, including prompts, drafts, calculator traces, fallbacks, and before/after decisions. The fabricated-note control is not a naturalistic faulty-proof dataset.']
    (folder/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    with (folder/'comparison.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(folder/'REPORT.md')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase_directory');report(p.parse_args().phase_directory)
