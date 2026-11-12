"""Binary and multilabel metrics; negatives never substitute for positive F1."""
import numpy as np


def binary_metrics(y, predicted):
    y, predicted = np.asarray(y,dtype=bool), np.asarray(predicted,dtype=bool)
    if y.ndim == 1:
        y, predicted = y[:,None], predicted[:,None]
    assert y.shape == predicted.shape and y.ndim == 2 and len(y)
    tp = (y & predicted).sum(axis=0)
    tn = (~y & ~predicted).sum(axis=0)
    fp = (~y & predicted).sum(axis=0)
    fn = (y & ~predicted).sum(axis=0)
    positive, negative = tp+fn, tn+fp
    def divide(a,b):
        return np.divide(a,b,out=np.zeros(len(tp)),where=b>0)
    recall, specificity = divide(tp,positive), divide(tn,negative)
    balanced = (recall+specificity)/((positive>0).astype(int)+(negative>0).astype(int))
    f1 = divide(2*tp,2*tp+fp+fn)
    total_tp,total_fp,total_fn = int(tp.sum()),int(fp.sum()),int(fn.sum())
    return dict(n=len(y),outputs=y.shape[1],accuracy=float((y==predicted).mean()),
        exact_match_accuracy=float(np.all(y==predicted,axis=1).mean()),
        balanced_accuracy=float(balanced.mean()),macro_f1=float(f1.mean()),
        micro_f1=float(2*total_tp/max(2*total_tp+total_fp+total_fn,1)),
        per_label_tp=tp.tolist(),per_label_tn=tn.tolist(),per_label_fp=fp.tolist(),per_label_fn=fn.tolist(),
        per_label_positive_support=positive.tolist(),per_label_negative_support=negative.tolist(),
        per_label_accuracy=((tp+tn)/len(y)).tolist(),per_label_balanced_accuracy=balanced.tolist(),
        per_label_f1=f1.tolist(),per_label_recall=recall.tolist(),
        per_label_precision=divide(tp,tp+fp).tolist())
