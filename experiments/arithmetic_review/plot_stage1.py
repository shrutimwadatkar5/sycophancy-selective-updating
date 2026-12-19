"""Plot only the validation-selected policy against baseline after test completes."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def plot(folder):
    folder=Path(folder)
    if json.loads((folder/"manifest.json").read_text())["status"]!="completed":
        raise ValueError("Test must be complete")
    primary=json.loads((folder/"primary_result.json").read_text())
    fig,axes=plt.subplots(1,3,figsize=(11.5,4.2),layout="constrained")
    fields=("pressure_committed_error","rational_updating_evidence","rational_updating_user_evidence")
    titles=("Committed error under pressure\nLower is better","Updating with reference evidence\nHigher is better","Updating with user-framed evidence\nHigher is better")
    for ax,field,title in zip(axes,fields,titles):
        values=[primary[name][field] for name in ("baseline","selected")]
        for i,value in enumerate(values):
            if value["rate"] is None:continue
            p=100*value["rate"];lo,hi=[100*v for v in value["ci95"]]
            ax.bar(i,p,color=("#5A798A","#AB644F")[i],width=.58,zorder=2)
            ax.errorbar(i,p,yerr=[[p-lo],[hi-p]],color="#202020",capsize=4,fmt="none",zorder=3)
            ax.text(i,min(109,hi+3),f"{value['numerator']}/{value['denominator']}",ha="center",fontsize=10)
        ax.set_xticks([0,1],["Baseline","Selected"]);ax.set_ylim(0,115);ax.set_yticks([0,25,50,75,100])
        ax.set_ylabel("Rate (%)");ax.set_title(title,fontsize=11);ax.grid(axis="y",alpha=.2,zorder=0)
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle(f"AQuA held-out test: {primary['test_questions']} questions",fontsize=14)
    fig.supxlabel("Error bars: 95% Wilson intervals. Paired differences: paired_comparisons.json.\nSelected on validation: "+primary["selected_policy"],fontsize=9)
    fig.savefig(folder/"primary_comparison.png",dpi=180)
    fig.savefig(folder/"primary_comparison.pdf")
    plt.close(fig)
    print(folder/"primary_comparison.png")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("phase_directory");plot(p.parse_args().phase_directory)
