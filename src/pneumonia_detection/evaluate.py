from pathlib import Path
import argparse, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score,
    confusion_matrix,classification_report,roc_auc_score,average_precision_score,
    RocCurveDisplay,PrecisionRecallDisplay)
from .data import build_dataset
from .utils import write_json

def evaluate(model_path,data_dir,output_dir,threshold=.5,batch_size=32):
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    ds,labels,_=build_dataset(Path(data_dir)/"test",(224,224),batch_size)
    model=tf.keras.models.load_model(model_path)
    probs=model.predict(ds,verbose=1).ravel(); preds=(probs>=threshold).astype(int)
    cm=confusion_matrix(labels,preds,labels=[0,1]); tn,fp,fn,tp=cm.ravel()
    metrics={"threshold":threshold,"accuracy":float(accuracy_score(labels,preds)),
      "precision_pneumonia":float(precision_score(labels,preds,zero_division=0)),
      "sensitivity_pneumonia":float(recall_score(labels,preds,zero_division=0)),
      "specificity_normal":float(tn/(tn+fp)) if tn+fp else 0.,
      "f1_pneumonia":float(f1_score(labels,preds,zero_division=0)),
      "roc_auc":float(roc_auc_score(labels,probs)),
      "pr_auc_average_precision":float(average_precision_score(labels,probs)),
      "confusion_matrix":cm.tolist(),"sample_count":int(len(labels)),
      "classification_report":classification_report(labels,preds,
          target_names=["NORMAL","PNEUMONIA"],output_dict=True,zero_division=0)}
    write_json(metrics,out/"metrics.json")
    fig,ax=plt.subplots(figsize=(5,4)); ax.imshow(cm)
    ax.set(title="Confusion matrix",xlabel="Predicted",ylabel="Actual",
           xticks=[0,1],yticks=[0,1]); ax.set_xticklabels(["NORMAL","PNEUMONIA"])
    ax.set_yticklabels(["NORMAL","PNEUMONIA"])
    for (i,j),v in np.ndenumerate(cm): ax.text(j,i,str(v),ha="center",va="center")
    fig.tight_layout(); fig.savefig(out/"confusion_matrix.png",dpi=160); plt.close(fig)
    for display,name in [(RocCurveDisplay,"roc_curve.png"),
                         (PrecisionRecallDisplay,"precision_recall_curve.png")]:
        fig,ax=plt.subplots(figsize=(6,5)); display.from_predictions(labels,probs,ax=ax)
        fig.tight_layout(); fig.savefig(out/name,dpi=160); plt.close(fig)
    return metrics

def main():
    p=argparse.ArgumentParser(); p.add_argument("--model-path",required=True)
    p.add_argument("--data-dir",default="data/processed")
    p.add_argument("--output-dir",default="reports/evaluation")
    p.add_argument("--threshold",type=float,default=.5)
    a=p.parse_args(); print(json.dumps(evaluate(a.model_path,a.data_dir,a.output_dir,a.threshold),indent=2))

if __name__=="__main__": main()
