import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import math

# Category features
continuous_features  = ['age', 'chol', 'oldpeak', 'thalach', 'trestbps']
categorical_features = ['ca', 'cp', 'restecg', 'slope', 'thal', 'sex', 'fbs', 'exang']

#read training data, normalize continous features using (X - mean) / std
def readdata():
    df = pd.read_csv("heart_disease_uci.csv").replace("?", np.nan)
    y = (df["num"] > 0).astype(int)
    cont = [("thalch" if c == "thalach" else c) for c in continuous_features]
    cont = [c for c in cont if c in df.columns]
    cat  = [c for c in categorical_features if c in df.columns]
    X = df[cont + cat].copy()
    X[cont] = X[cont].apply(pd.to_numeric, errors="coerce").astype("float64")
    means = X[cont].mean()
    stds  = X[cont].std(ddof=0).replace(0, 1.0)
    X.loc[:, cont] = (X[cont] - means) / stds
    return X, y

# separate data into training and testing sets
X_all, y_all = readdata()
n = len(X_all)
perm = np.random.permutation(n)
n_train = int(0.80 * n)
idx_train = perm[:n_train]
idx_test  = perm[n_train:]
train = X_all.iloc[idx_train].copy()
train["y"] = y_all.iloc[idx_train].values
test = X_all.iloc[idx_test].copy()
test["y"] = y_all.iloc[idx_test].values
cont_cols = [("thalch" if c == "thalach" else c) for c in continuous_features]
cont_cols = [c for c in cont_cols if c in train.columns]
train.loc[:, cont_cols] = train[cont_cols].apply(pd.to_numeric, errors="coerce")
test.loc[:,  cont_cols] = test[cont_cols].apply(pd.to_numeric,  errors="coerce")
train_means = train[cont_cols].mean()
train_stds  = train[cont_cols].std(ddof=0).replace(0, 1.0)
train.loc[:, cont_cols] = train[cont_cols].fillna(train_means)
test.loc[:,  cont_cols] = test[cont_cols].fillna(train_means)
train.loc[:, cont_cols] = (train[cont_cols] - train_means) / train_stds
test.loc[:,  cont_cols] = (test[cont_cols]  - train_means) / train_stds


# NB algorithm
def train_nb(train_df, cont_cols, cat_cols):
    y = train_df["y"].to_numpy()
    classes, counts = np.unique(y, return_counts=True)
    priors = {int(c): counts[i] / len(y) for i, c in enumerate(classes)}
    gauss_params = {int(c): {} for c in classes}
    eps = 1e-9
    for c in classes:
        dfc = train_df[train_df["y"] == c]
        for f in cont_cols:
            if f in train_df.columns:
                vals = pd.to_numeric(dfc[f], errors="coerce").astype(float)
                mu = float(np.nanmean(vals))
                var = float(np.nanvar(vals)) + eps
                gauss_params[int(c)][f] = (mu, var)
    cat_probs = {int(c): {} for c in classes}
    for c in classes:
        dfc = train_df[train_df["y"] == c]
        for f in cat_cols:
            if f in train_df.columns:
                counts_f = dfc[f].astype("category").value_counts(dropna=False)
                V = int(counts_f.size)
                total = int(counts_f.sum())
                alpha = 1.0
                probs_f = {}
                for v, cnt in counts_f.items():
                    probs_f[v] = (cnt + alpha) / (total + alpha * V)
                cat_probs[int(c)][f] = probs_f
    return priors, gauss_params, cat_probs

def getFmeasure(tp, fp, tn, fn):
    return getFScore(tp, fp, tn, fn)

#calculate catogorical feature probability
def calcCatProb(value, feature, cls, cat_probs, fallback=1e-9):
    table_c = cat_probs.get(int(cls), {})
    table_f = table_c.get(feature, {})
    return float(table_f.get(value, fallback))


#calculate continous feature probability using Maximum Likelihood estimator for Gaussian Distribution
def calcGaussProb(x, mu, var):
    coef = 1.0 / math.sqrt(2.0 * math.pi * var)
    expo = math.exp(-0.5 * ((x - mu) ** 2) / var)
    return float(coef * expo)


#naive bayes classifier
def naiveBayes(train_df=None, test_df=None):
    global test
    cont = [("thalch" if c == "thalach" else c) for c in continuous_features]
    cont = [c for c in cont if c in train_df.columns]
    cat  = [c for c in categorical_features if c in train_df.columns]
    priors, gauss_params, cat_probs = train_nb(train_df, cont, cat)
    y_true = test_df["y"].to_numpy()
    y_pred = np.zeros_like(y_true)
    classes = sorted(priors.keys())
    tiny = 1e-12
    for i in range(len(test_df)):
        log_scores = {}
        for c in classes:
            s = math.log(priors[c] + tiny)
            for f in cont:
                x = float(test_df.iloc[i][f])
                mu, var = gauss_params[c][f]
                p = max(calcGaussProb(x, mu, var), tiny)
                s += math.log(p)
            for f in cat:
                v = test_df.iloc[i][f]
                p = max(calcCatProb(v, f, c, cat_probs), tiny)
                s += math.log(p)
            log_scores[c] = s
        y_pred[i] = max(log_scores, key=log_scores.get)
    test = test_df.copy()
    test["y_true"] = y_true
    test["y_pred"] = y_pred

#run naive bayes
naiveBayes(train, test)

# Print results of Naive Bayes classifier

def printConfusionMatrix(tp, fp, tn, fn):
    print("\n%15sActual" % "")
    print("%6s %7s %7s" % ("", "1", "0"))
    print("P%6s +--------+--------+" % "")
    print("r%6s | %-6s | %-6s |" % ("1", 'TP='+str(tp), 'FP='+str(fp)))
    print("e%6s +--------+--------+" % "")
    print("d%6s | %-6s | %-6s |" % ("0", 'FN='+str(fn), 'TN='+str(tn)))
    print(".%6s +--------+--------+\n" % "")

def getConfusionMatrix(test):
    y_true = test["y_true"].to_numpy()
    y_pred = test["y_pred"].to_numpy()

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    return tp, fp, tn, fn

def getAccuracy(tp, fp, tn, fn):
    total = tp + fp + tn + fn
    return (tp + tn) / total if total > 0 else 0.0

def getPrecision(tp, fp, tn, fn):
    denom = tp + fp
    return tp / denom if denom > 0 else 0.0

def getRecall(tp, fp, tn, fn):
    denom = tp + fn
    return tp / denom if denom > 0 else 0.0

def getFScore(tp, fp, tn, fn):
    prec = getPrecision(tp, fp, tn, fn)
    rec  = getRecall(tp, fp, tn, fn)
    return 0.0 if (prec + rec) == 0 else 2 * prec * rec / (prec + rec)

tp, fp, tn, fn = getConfusionMatrix(test)
printConfusionMatrix(tp, fp, tn, fn)

print('Accuracy:  %8.5f' % getAccuracy(tp, fp, tn, fn))
print('Precison:  %8.5f' % getPrecision(tp, fp, tn, fn))
print('Recall:    %8.5f' % getRecall(tp, fp, tn, fn))
print('F-Measure: %8.5f' % getFmeasure(tp, fp, tn, fn))