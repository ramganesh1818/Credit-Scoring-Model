"""Compare three classifiers using a leakage-safe split and cross-validation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve, confusion_matrix, ConfusionMatrixDisplay,
    average_precision_score)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from src.features import RAW_FEATURES, ENGINEERED_FEATURES, TARGET, engineer_features

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs"
SEED = 42
THRESHOLD = .5

def build_models():
    classifiers = {
        "Logistic Regression": LogisticRegression(max_iter=1500, random_state=SEED),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=45, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=180, max_depth=8, min_samples_leaf=15,
                                                random_state=SEED, n_jobs=1),
    }
    return {
        name: Pipeline([
            ("features", FunctionTransformer(engineer_features, validate=False)),
            ("imputation", SimpleImputer(strategy="median")),
            ("scaling", StandardScaler() if name=="Logistic Regression" else "passthrough"),
            ("classifier", estimator),
        ]) for name, estimator in classifiers.items()
    }

def run():
    OUTPUT.mkdir(exist_ok=True)
    df = pd.read_csv(ROOT/"data"/"synthetic_credit_history.csv")
    if df["record_id"].duplicated().any():
        raise ValueError("Duplicate record IDs")
    x = df[RAW_FEATURES]
    y = df[TARGET].astype(int)
    x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=.2,random_state=SEED,stratify=y)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    models = build_models()
    cv = {name:cross_val_score(model,x_train,y_train,cv=folds,scoring="roc_auc").tolist()
          for name,model in models.items()}
    best = max(cv, key=lambda n:np.mean(cv[n]))
    rows, predictions = [], {}
    for name, model in models.items():
        model.fit(x_train,y_train)
        p = model.predict_proba(x_test)[:,1]
        pred = (p>=THRESHOLD).astype(int)
        predictions[name] = (p,pred)
        rows.append(dict(model=name, cv_roc_auc=float(np.mean(cv[name])),
                         cv_roc_auc_std=float(np.std(cv[name])),
                         accuracy=accuracy_score(y_test,pred),
                         precision=precision_score(y_test,pred,zero_division=0),
                         recall=recall_score(y_test,pred,zero_division=0),
                         f1=f1_score(y_test,pred,zero_division=0),
                         roc_auc=roc_auc_score(y_test,p),
                         average_precision=average_precision_score(y_test,p),
                         selected=(name==best)))
    results = pd.DataFrame(rows)
    results.to_csv(OUTPUT/"model_metrics.csv",index=False)
    p,pred = predictions[best]
    cm = confusion_matrix(y_test,pred,labels=[0,1])
    # Threshold exploration: choose an alternative from out-of-fold training
    # predictions; do not optimize thresholds on held-out test data.
    oof = cross_val_predict(build_models()[best],x_train,y_train,cv=folds,
                            method="predict_proba")[:,1]
    thresholds=np.round(np.arange(.10,.81,.01),2)
    threshold_rows=[{"threshold":float(t),
                     "training_oof_f1":float(f1_score(y_train,oof>=t,zero_division=0))}
                    for t in thresholds]
    alternative=max(threshold_rows,key=lambda r:r["training_oof_f1"])
    t=alternative["threshold"]
    alt=p>=t
    alternative.update({"test_accuracy":float(accuracy_score(y_test,alt)),
                        "test_precision":float(precision_score(y_test,alt,zero_division=0)),
                        "test_recall":float(recall_score(y_test,alt,zero_division=0)),
                        "test_f1":float(f1_score(y_test,alt,zero_division=0))})
    pd.DataFrame(threshold_rows).to_csv(OUTPUT/"threshold_analysis.csv",index=False)
    info = {
        "dataset": "Synthetic financial history (fictional)",
        "n_records": len(df), "train_records": len(x_train), "test_records": len(x_test),
        "positive_rate": float(y.mean()), "test_positive_rate":float(y_test.mean()),
        "positive_label": "Simulated delinquency within the following 12 months",
        "selection_rule": "Highest mean 5-fold stratified CV ROC-AUC on training data only",
        "selected_model": best, "threshold":THRESHOLD,
        "models": rows, "confusion_matrix":cm.tolist(),
        "majority_class_test_accuracy": float((y_test==0).mean()),
        "alternative_threshold": alternative,
        "raw_features": RAW_FEATURES, "engineered_features": ENGINEERED_FEATURES,
        "cv_folds": cv,
        "missing_counts": {k:int(v) for k,v in df[RAW_FEATURES].isna().sum().items()}
    }
    (OUTPUT/"evaluation.json").write_text(json.dumps(info,indent=2))
    joblib.dump({"pipeline": models[best], "model_name": best, "threshold": THRESHOLD,
                 "features": RAW_FEATURES}, OUTPUT/"credit_model.joblib")
    # Save held-out predictions for independently reproducible checks.
    pd.DataFrame({"record_id":df.loc[x_test.index,"record_id"].to_numpy(),
                  "actual":y_test.to_numpy(),"probability":p,"prediction":pred}
                 ).to_csv(OUTPUT/"test_predictions.csv",index=False)

    plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False,
                         "font.size":11,"axes.titleweight":"bold"})
    colors = ["#087F8C","#CE8054","#5967B3"]
    fig,ax=plt.subplots(figsize=(8,5))
    for (name,(prob,_)),color in zip(predictions.items(),colors):
        fpr,tpr,_=roc_curve(y_test,prob)
        ax.plot(fpr,tpr,label=f"{name} (AUC {roc_auc_score(y_test,prob):.3f})",lw=2.4,color=color)
    ax.plot([0,1],[0,1],"--",color="#9CA3AF",label="Random ranking")
    ax.set(xlabel="False positive rate",ylabel="True positive rate",title="ROC curves · held-out test set")
    ax.legend(loc="lower right",frameon=False);ax.grid(alpha=.15)
    fig.tight_layout();fig.savefig(OUTPUT/"roc_curves.png",dpi=160);plt.close(fig)

    metrics=["accuracy","precision","recall","f1","roc_auc"]
    fig,ax=plt.subplots(figsize=(10,5))
    xs=np.arange(len(metrics)); width=.23
    for i,(row,color) in enumerate(zip(rows,colors)):
        bars=ax.bar(xs+(i-1)*width,[row[m] for m in metrics],width,label=row["model"],color=color)
        ax.bar_label(bars,fmt="%.2f",fontsize=8,padding=3)
    ax.set_xticks(xs,["Accuracy","Precision","Recall","F1-score","ROC-AUC"])
    ax.set_ylim(0,1.1);ax.set_ylabel("Score");ax.set_title("Classifier comparison · held-out test set")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.12),ncol=3,frameon=False)
    ax.grid(axis="y",alpha=.15);fig.tight_layout();fig.savefig(OUTPUT/"model_comparison.png",dpi=160,bbox_inches="tight");plt.close(fig)

    fig,ax=plt.subplots(figsize=(6,5))
    ConfusionMatrixDisplay(cm,display_labels=["No delinquency","Delinquency"]).plot(ax=ax,cmap="Blues",colorbar=False)
    ax.set_title(f"{best}\nConfusion matrix · threshold {THRESHOLD:.2f}")
    fig.tight_layout();fig.savefig(OUTPUT/"confusion_matrix.png",dpi=160);plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(10,4))
    counts=y.value_counts().reindex([0,1])
    bars=axes[0].bar(["No delinquency","Delinquency"],counts,color=["#087F8C","#CE8054"])
    axes[0].bar_label(bars,padding=3);axes[0].set_title("Simulated outcome balance");axes[0].set_ylabel("Records")
    engineered=engineer_features(x)
    for label,color in [(0,"#087F8C"),(1,"#CE8054")]:
        axes[1].hist(engineered.loc[y==label,"debt_to_income"].dropna(),bins=25,density=True,
                     alpha=.55,color=color,label=["No delinquency","Delinquency"][label])
    axes[1].set_title("Debt-to-income distribution");axes[1].set_xlabel("Monthly debt / monthly income")
    axes[1].set_ylabel("Density");axes[1].legend(frameon=False)
    fig.tight_layout();fig.savefig(OUTPUT/"data_exploration.png",dpi=160);plt.close(fig)
    print(results.to_string(index=False,float_format=lambda n:f"{n:.4f}"))
    print(f"Selected by training CV: {best}; saved outputs to {OUTPUT}")
    return info

if __name__ == "__main__":
    run()
