"""Evaluate the trained Sign MNIST CNN on the official test split.
Usage: python cnn_classifier/evaluate_cnn.py   (from the repo root)
Outputs accuracy, per-letter report, confusion matrix and latency to results/."""
import os, sys, time, json
os.environ["TF_CPP_MIN_LOG_LEVEL"]="3"
import numpy as np, pandas as pd, tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, seaborn as sns
import pathlib
ROOT=pathlib.Path(__file__).resolve().parent.parent
SRC=str(ROOT)+"/"  # expects models/smnist.h5 and data/sign_mnist_test.csv
m=tf.keras.models.load_model(SRC+"models/smnist.h5", compile=False)
_lines=[]; m.summary(print_fn=lambda s, **k: _lines.append(s)); open(SRC+"results/cnn_summary.txt","w").write("\n".join(_lines))
df=pd.read_csv(SRC+"data/sign_mnist_test.csv")
y=df.pop("label").values; x=(df.values/255.0).reshape(-1,28,28,1).astype("float32")
# LabelBinarizer sorted labels 0..24 skipping 9 (J) -> index order
labels=sorted(np.unique(y)); L="ABCDEFGHIJKLMNOPQRSTUVWXYZ"; names=[L[i] for i in labels]
t=time.time(); p=m.predict(x,batch_size=256,verbose=0); dt=time.time()-t
pred=np.array(labels)[p.argmax(1)]
acc=accuracy_score(y,pred)
t1=time.time(); [m(x[i:i+1],training=False) for i in range(200)]; single=(time.time()-t1)/200*1000
rep=classification_report(y,pred,labels=labels,target_names=names,digits=4,output_dict=True)
open(SRC+"results/cnn_classification_report.txt","w").write(classification_report(y,pred,labels=labels,target_names=names,digits=4))
cm=confusion_matrix(y,pred,labels=labels)
plt.figure(figsize=(11,9)); sns.heatmap(cm,annot=True,fmt="d",cmap="Blues",xticklabels=names,yticklabels=names,cbar=False,annot_kws={"size":7})
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title(f"Sign MNIST CNN — test accuracy {acc*100:.2f}% (n={len(y)})"); plt.tight_layout(); plt.savefig(SRC+"results/cnn_confusion_matrix.png",dpi=130)
off=[(names[i],names[j],int(cm[i,j])) for i in range(len(names)) for j in range(len(names)) if i!=j and cm[i,j]>0]
off.sort(key=lambda r:-r[2])
out=dict(test_images=int(len(y)),classes=len(labels),accuracy=round(acc,4),macro_f1=round(rep["macro avg"]["f1-score"],4),
 params=int(m.count_params()),model_mb=round(os.path.getsize(SRC+"models/smnist.h5")/1e6,2),
 batch_ms_per_img=round(dt/len(y)*1000,3),single_img_ms_cpu=round(single,2),
 worst=sorted([(n,round(rep[n]["f1-score"],4)) for n in names],key=lambda r:r[1])[:5],top_confusions=off[:8])
json.dump(out,open(SRC+"results/cnn_metrics.json","w"),indent=1); print(json.dumps(out,indent=1))
