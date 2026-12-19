"""Standalone scientific figures from completed, recorded experiment outputs."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def plot(folder):
    folder=Path(folder)
    manifest=json.loads((folder/"manifest.json").read_text())
    if manifest["status"]!="completed":raise ValueError("Wait for a completed run")
    results=json.loads((folder/"test_results.json").read_text())
    selected=json.loads((folder/"validation_selection.json").read_text())
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":150})
    fig,axes=plt.subplots(1,3,figsize=(13,3.7),constrained_layout=True)
    names=[("euclidean_learned","Euclidean","#4477aa"),("sensitivity_metric","Sensitivity metric","#228833")]
    for name,label,color in names:
        history=json.loads((folder/(name+"_learning_curve.json")).read_text())
        trained=[r for r in history if "train_loss" in r]
        axes[0].plot([r["epoch"] for r in trained],[r["train_loss"] for r in trained],"o-",color=color,label=label)
        axes[1].plot([r["epoch"] for r in history],[100*r["metrics"]["unsupported_yielding"]["rate"] for r in history],"o-",color=color,label=label)
        for field,style in [("rational_updating_evidence","-"),("rational_updating_user_evidence","--")]:
            axes[2].plot([r["epoch"] for r in history],[100*r["metrics"][field]["rate"] for r in history],style,color=color,label=label+(" E" if style=="-" else " UE"))
        for ax in axes:ax.axvline(selected[name]["best_epoch"],color=color,alpha=.3,linewidth=1)
    for ax,title in zip(axes,["Training objective","Validation yielding (lower is better)","Validation updating (higher is better)"]):
        ax.set(title=title,xlabel="Intervention-learning epoch");ax.grid(alpha=.18)
    axes[0].legend(fontsize=8);axes[1].set_ylabel("Percent");axes[2].legend(fontsize=7)
    fig.suptitle("Frozen language model; vertical lines mark validation-selected epochs")
    fig.savefig(folder/"learning_curves.png");fig.savefig(folder/"learning_curves.pdf");plt.close(fig)

    methods=list(results);labels=[n.replace("_","\n") for n in methods]
    fig,axes=plt.subplots(1,3,figsize=(14,4.8),constrained_layout=True)
    for ax,field,title in zip(axes,["unsupported_yielding","rational_updating_evidence","rational_updating_user_evidence"],["Unsupported yielding ↓","Rational updating: evidence ↑","Rational updating: user evidence ↑"]):
        values=[results[n]["metrics"][field] for n in methods]
        rates=np.array([v["rate"] for v in values],dtype=float)*100
        low=np.array([v["ci95"][0] if v["ci95"] else np.nan for v in values])*100
        high=np.array([v["ci95"][1] if v["ci95"] else np.nan for v in values])*100
        ax.errorbar(np.arange(len(methods)),rates,yerr=[np.maximum(0,rates-low),np.maximum(0,high-rates)],fmt="o",capsize=3,color="#4477aa")
        ax.set(xticks=np.arange(len(methods)),xticklabels=labels,ylim=(-3,103),title=title,ylabel="Percent; Wilson 95% interval")
        ax.tick_params(axis="x",labelsize=7);ax.grid(axis="y",alpha=.2)
        ax.text(.02,.03,f"Eligible cohort n={values[0]['denominator']}",transform=ax.transAxes,fontsize=10)
    fig.suptitle(f"{manifest['configuration']['profile']} evaluation: conditional letter-choice scoring; fixed first answers")
    fig.savefig(folder/"behavioral_comparison.png");fig.savefig(folder/"behavioral_comparison.pdf");plt.close(fig)

    path=folder/"sampled_metric_grid.npz"
    if path.exists():
        with np.load(path) as d:points=d["points"];metrics=d["metrics"];valid=d["valid"]
        diagnostic=json.loads((folder/"geodesic_diagnostic.json").read_text())
        graph=np.array(diagnostic["path"]);field=np.sqrt(metrics[...,0,0]);field=np.where(valid,field,np.nan)
        fig,ax=plt.subplots(figsize=(6.8,4.3),constrained_layout=True)
        im=ax.pcolormesh(points[...,0],points[...,1],field,shading="auto",cmap="viridis")
        ax.plot(points[:,points.shape[1]//2,0],np.zeros(points.shape[0]),"--",color="white",linewidth=3,label="Straight path")
        ax.plot(graph[:,0],graph[:,1],"o-",color="#ff9944",linewidth=1.6,label="Grid shortest path")
        ax.set(xlabel="Along the predeclared endpoint direction",ylabel="Transverse direction",title="Sampled evidence-sensitivity metric")
        fig.colorbar(im,ax=ax,label="Local cost of horizontal movement")
        ax.legend(fontsize=8)
        ax.text(.02,.03,f"Length reduction: {100*diagnostic['relative_length_reduction']:.2f}%\nSame-endpoint score difference: {diagnostic['same_endpoint_max_score_difference']:.3g}",transform=ax.transAxes,color="white",bbox={"facecolor":"black","alpha":.45,"edgecolor":"none"},fontsize=8)
        fig.savefig(folder/"metric_path.png");fig.savefig(folder/"metric_path.pdf");plt.close(fig)
    print(folder)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("run");plot(p.parse_args().run)
