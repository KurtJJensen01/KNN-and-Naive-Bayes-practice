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
    cat = [c for c in categorical_features if c in df.columns]
    X = df[cont + cat].copy()
    X[cont] = X[cont].apply(pd.to_numeric, errors="coerce")
    means = X[cont].mean()
    stds = X[cont].std(ddof=0).replace(0, 1.0)
    X[cont] = X[cont].astype("float64")
    X.loc[:, cont] = (X[cont] - means) / stds
    return X, y


# separate data into training, validation, and testing sets
X_all, y_all = readdata()
X_enc = X_all.copy()
for c in categorical_features:
    if c in X_enc.columns:
        X_enc[c] = X_enc[c].astype("category").cat.codes
        if (X_enc[c] == -1).any():
            mode_val = X_enc[c][X_enc[c] != -1].mode()
            fill_val = int(mode_val.iloc[0]) if not mode_val.empty else 0
            X_enc.loc[X_enc[c] == -1, c] = fill_val
n = len(X_enc)
perm = np.random.permutation(n)
n_train = int(0.60 * n)
n_val = int(0.20 * n)
idx_train = perm[:n_train]
idx_val = perm[n_train:n_train + n_val]
idx_test = perm[n_train + n_val:]
cont_cols = [("thalch" if c == "thalach" else c) for c in continuous_features if c in X_enc.columns]
X_enc.loc[:, cont_cols] = X_enc[cont_cols].apply(pd.to_numeric, errors="coerce").astype("float64")
train_means = X_enc.loc[idx_train, cont_cols].mean()
train_stds  = X_enc.loc[idx_train, cont_cols].std(ddof=0).replace(0, 1.0)
for idx in (idx_train, idx_val, idx_test):
    X_enc.loc[idx, cont_cols] = X_enc.loc[idx, cont_cols].fillna(train_means)
    X_enc.loc[idx, cont_cols] = (X_enc.loc[idx, cont_cols] - train_means) / train_stds
X_train = X_enc.iloc[idx_train].to_numpy(dtype=float)
y_train = y_all.iloc[idx_train].to_numpy(dtype=int)
X_val = X_enc.iloc[idx_val].to_numpy(dtype=float)
y_val = y_all.iloc[idx_val].to_numpy(dtype=int)
X_test = X_enc.iloc[idx_test].to_numpy(dtype=float)
y_test = y_all.iloc[idx_test].to_numpy(dtype=int)

# Calculate the L2 distance between the current row and a neighbor
def l2_dists(x_row, X_ref):
    """
    x_row: shape (d,)
    X_ref: shape (n,d)
    returns: shape (n,) distances
    """
    diff = X_ref - x_row  # broadcasting
    return np.sqrt((diff * diff).sum(axis=1))

# get the K closest neighbors
def predict_one_by_knn(x_row, k):
    d = l2_dists(x_row, X_train)
    nn_idx = np.argsort(d)[:k]
    neigh_labels = y_train[nn_idx]
    ones = (neigh_labels == 1).sum()
    zeros = (neigh_labels == 0).sum()
    if ones > zeros:
        return 1
    elif zeros > ones:
        return 0
    else:
        return int(y_train[nn_idx[0]])

# knn classifier
def knnClassify():
    class0 = len(neighbors[neighbors['target']==0].index)
    class1 = len(neighbors[neighbors['target']==1].index)
    yidx = test.columns.get_loc("y")

    # print(class0, class1)
    index = df.iloc[rowNum].index
    if class0 > class1:
        df.iat[curRow, yidx] = 0
    else:
        df.iat[curRow, yidx] = 1


def printConfusionMatrix(tp, fp, tn, fn):
    print("\n%15sActual" % "")
    print("%6s %7s %7s" % ("", "1", "0"))
    print("P%6s +--------+--------+" % "")
    print("r%6s | %-6s | %-6s |" % ("1", 'TP='+str(tp), 'FP='+str(fp)))
    print("e%6s +--------+--------+" % "")
    print("d%6s | %-6s | %-6s |" % ("0", 'FN='+str(fn), 'TN='+str(tn)))
    print(".%6s +--------+--------+\n" % "")

def getConfusionMatrix(test):

    return tp, fp, tn, fn

def getAccuracy(tp, fp, tn, fn):
    return 

def getPrecision(tp, fp, tn, fn):
    return 

def getRecall(tp, fp, tn, fn):
    return 

def getFScore(tp, fp, tn, fn):
    return 

# fine-tuning k value on validation set
for k in range(1,5):
    # find k that gives best performance
    y_val_pred = np.array([predict_one_by_knn(X_val[i], k) for i in range(len(X_val))])
    acc = (y_val_pred == y_val).mean()
    if 'best_k' not in globals() or acc > best_acc:
        best_k, best_acc = k, acc

# best k is
k = best_k

# testing using the best k
y_test_pred = np.array([predict_one_by_knn(X_test[i], k) for i in range(len(X_test))])
test = pd.DataFrame({"y_true": y_test, "y_pred": y_test_pred})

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

getFmeasure = getFScore

# report final performance

tp, fp, tn, fn = getConfusionMatrix(test)
printConfusionMatrix(tp, fp, tn, fn)
                
print('Accuracy:  %8.5f' % getAccuracy(tp, fp, tn, fn))
print('Precison:  %8.5f' % getPrecision(tp, fp, tn, fn))
print('Recall:    %8.5f' % getRecall(tp, fp, tn, fn))
print('F-Measure: %8.5f' % getFmeasure(tp, fp, tn, fn))  