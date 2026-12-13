import io, json, os, joblib, numpy as np, pandas as pd
from fastapi import FastAPI, UploadFile, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, f1_score, r2_score, mean_absolute_error, silhouette_score
from sklearn.inspection import permutation_importance
from sklearn.cluster import KMeans
from sklearn import linear_model as lm, neighbors as nb, svm, tree, ensemble as en
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier, MLPRegressor

app = FastAPI()
S = {}  # one dataset at a time, kept in memory

CLF = {"Logistic Regression": lm.LogisticRegression(max_iter=2000), "KNN": nb.KNeighborsClassifier(),
       "SVM": svm.SVC(), "Naive Bayes": GaussianNB(), "Decision Tree": tree.DecisionTreeClassifier(random_state=1),
       "Random Forest": en.RandomForestClassifier(random_state=1), "Extra Trees": en.ExtraTreesClassifier(random_state=1),
       "Gradient Boosting": en.GradientBoostingClassifier(random_state=1), "AdaBoost": en.AdaBoostClassifier(random_state=1)}
REG = {"Linear Regression": lm.LinearRegression(), "Ridge": lm.Ridge(), "Lasso": lm.Lasso(),
       "KNN": nb.KNeighborsRegressor(), "SVM": svm.SVR(), "Decision Tree": tree.DecisionTreeRegressor(random_state=1),
       "Random Forest": en.RandomForestRegressor(random_state=1), "Extra Trees": en.ExtraTreesRegressor(random_state=1),
       "Gradient Boosting": en.GradientBoostingRegressor(random_state=1), "AdaBoost": en.AdaBoostRegressor(random_state=1)}

def df():
    if "df" not in S: raise HTTPException(400, "Upload a dataset first.")
    return S["df"]

def js(frame): return json.loads(frame.to_json(orient="records"))

def prepare(target):
    d = df()
    if target not in d: raise HTTPException(400, "Choose a target column.")
    d = d.dropna(subset=[target])
    if len(d) > 5000: d = d.sample(5000, random_state=1)
    X, y = d.drop(columns=target), d[target]
    X = X.dropna(axis=1, how="all")
    clf = not pd.api.types.is_numeric_dtype(y) or y.nunique() <= 10
    if clf: y = y.astype(str)
    num = X.select_dtypes("number").columns
    cat = X.columns.difference(num)
    X = X.astype({c: str for c in cat})
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", max_categories=20, sparse_output=False), cat)])
    strat = y if clf and y.value_counts().min() >= 2 else None
    return clf, pre, train_test_split(X, y, test_size=0.2, random_state=1, stratify=strat)

def scores(clf, y, p):
    if clf: return {"Accuracy": accuracy_score(y, p), "F1": f1_score(y, p, average="weighted")}
    return {"R2": r2_score(y, p), "MAE": mean_absolute_error(y, p)}

@app.post("/api/upload")
def upload(file: UploadFile):
    try: d = pd.read_csv(file.file)
    except Exception: raise HTTPException(400, "Could not read that file. Use a CSV.")
    S.clear(); S["df"] = d
    cols = [{"Column": c, "Type": str(d[c].dtype), "Missing": int(d[c].isna().sum()), "Unique": int(d[c].nunique())} for c in d]
    return {"rows": len(d), "cols": d.shape[1], "duplicates": int(d.duplicated().sum()),
            "missing": int(d.isna().sum().sum()), "columns": cols, "preview": js(d.head(8))}

@app.get("/api/analysis")
def analysis():
    n = df().select_dtypes("number").dropna(axis=1, how="all")
    if n.empty: raise HTTPException(400, "No numeric columns to analyse.")
    st = n.describe().T.round(3)
    q1, q3 = n.quantile(.25), n.quantile(.75)
    st["outliers"] = ((n < q1 - 1.5*(q3-q1)) | (n > q3 + 1.5*(q3-q1))).sum()
    st["skew"] = n.skew().round(3)
    corr = n.corr().round(2)
    X = StandardScaler().fit_transform(n.fillna(n.median()))[:3000]
    km = []
    for k in range(2, min(7, len(X))):
        lab = KMeans(k, n_init=10, random_state=1).fit_predict(X)
        if len(set(lab)) > 1: km.append({"Clusters": k, "Silhouette": round(float(silhouette_score(X, lab)), 3)})
    return {"stats": js(st.reset_index(names="Column")), "corr": js(corr.reset_index(names="Column")), "kmeans": km}

class Req(BaseModel):
    target: str
    models: list[str] = []
    layers: list[int] = [64, 32]
    epochs: int = 200

@app.get("/api/models")
def models(target: str):
    clf = prepare(target)[0]
    return {"task": "classification" if clf else "regression", "models": list(CLF if clf else REG)}

@app.post("/api/features")
def features(r: Req):
    clf, pre, (Xa, Xb, ya, yb) = prepare(r.target)
    forest = (en.RandomForestClassifier if clf else en.RandomForestRegressor)(random_state=1)
    p = Pipeline([("pre", pre), ("m", forest)]).fit(Xa, ya)
    imp = permutation_importance(p, Xb, yb, n_repeats=5, random_state=1)
    rows = sorted(zip(Xa.columns, imp.importances_mean), key=lambda t: -t[1])
    return {"importance": [{"Feature": f, "Importance": round(float(v), 4)} for f, v in rows],
            "engineered": list(p["pre"].get_feature_names_out())}

@app.post("/api/train")
def train(r: Req):
    clf, pre, (Xa, Xb, ya, yb) = prepare(r.target)
    zoo = CLF if clf else REG
    board, fitted = [], {}
    for name in (r.models or zoo):
        if name not in zoo: continue
        try:
            p = Pipeline([("pre", pre), ("m", zoo[name])])
            cv = cross_val_score(p, Xa, ya, cv=3, scoring="f1_weighted" if clf else "r2", error_score="raise").mean()
            fitted[name] = p.fit(Xa, ya)
            board.append({"Model": name, "CV score": round(float(cv), 4),
                          **{k: round(float(v), 4) for k, v in scores(clf, yb, fitted[name].predict(Xb)).items()}})
        except Exception as e:
            print(name, e)
    if not board: raise HTTPException(400, "No model could train on this data.")
    board.sort(key=lambda x: -x["CV score"])  # pick by CV, not by test score
    S["best"] = fitted[board[0]["Model"]]
    return {"best": board[0]["Model"], "board": board}

@app.get("/api/download")
def download():
    if "best" not in S: raise HTTPException(400, "Train a model first.")
    b = io.BytesIO(); joblib.dump(S["best"], b)
    return Response(b.getvalue(), media_type="application/octet-stream",
                    headers={"Content-Disposition": "attachment; filename=model.pkl"})

@app.post("/api/deep")
def deep(r: Req):
    clf, pre, (Xa, Xb, ya, yb) = prepare(r.target)
    kw = dict(hidden_layer_sizes=tuple(r.layers), max_iter=min(r.epochs, 1000), random_state=1)
    m = MLPClassifier(**kw) if clf else TransformedTargetRegressor(MLPRegressor(**kw), transformer=StandardScaler())
    p = make_pipeline(pre, m).fit(Xa, ya)
    net = m if clf else p[-1].regressor_
    return {"scores": {k: round(float(v), 4) for k, v in scores(clf, yb, p.predict(Xb)).items()},
            "loss": [float(v) for v in net.loss_curve_]}

class Q(BaseModel):
    question: str

@app.post("/api/ask")
def ask(q: Q):
    d = df()
    if not os.getenv("ANTHROPIC_API_KEY"): raise HTTPException(400, "Set ANTHROPIC_API_KEY and restart the backend.")
    import anthropic
    ctx = f"Columns: {d.dtypes.astype(str).to_dict()}\nSummary:\n{d.describe().to_string()[:4000]}"
    m = anthropic.Anthropic().messages.create(model="claude-haiku-5-5", max_tokens=800,
        system="Explain the dataset and ML choices in simple words.\n" + ctx,
        messages=[{"role": "user", "content": q.question}])
    return {"answer": "".join(b.text for b in m.content if b.type == "text")}
