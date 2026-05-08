import marimo

__generated_with = "0.21.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    from sklearn.metrics import f1_score, recall_score, precision_score, accuracy_score
    from sklearn.model_selection import train_test_split, GridSearchCV
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.compose import ColumnTransformer

    return (
        ColumnTransformer,
        OneHotEncoder,
        Pipeline,
        RandomForestClassifier,
        accuracy_score,
        f1_score,
        pd,
        train_test_split,
    )


@app.cell
def _(pd):
    raw_data = pd.read_csv('churn_modelling.csv')
    raw_data.head()
    return (raw_data,)


@app.cell
def _(raw_data):
    df1 = raw_data.drop(columns=['RowNumber','CustomerId','Surname'])
    return (df1,)


@app.cell
def _(df1):
    x = df1[[x for x in df1.columns if x!= 'Exited']]
    return (x,)


@app.cell
def _(df1):
    y = df1['Exited']
    return (y,)


@app.cell
def _(df1, train_test_split, x, y):
    x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=.2,stratify=df1["Exited"])
    return x_test, x_train, y_test, y_train


@app.cell
def _(ColumnTransformer, OneHotEncoder):
    transforms = ColumnTransformer([("cat",OneHotEncoder(drop='first',handle_unknown='ignore',sparse_output=False),['Geography','Gender'])],remainder="passthrough")
    return (transforms,)


@app.cell
def _(Pipeline, RandomForestClassifier, transforms):
    pipe = Pipeline([("preprocess",transforms),("model",RandomForestClassifier(class_weight='balanced'))])
    return (pipe,)


@app.cell
def _(pipe, x_train, y_train):
    pipe.fit(x_train,y_train)
    return


@app.cell
def _(pipe, x_test):
    pipe.predict(x_test)
    return


@app.cell
def _(accuracy_score, pipe, x_test, y_test):
    accuracy_score(y_test,pipe.predict(x_test))
    return


@app.cell
def _(f1_score, pipe, x_test, y_test):
    f1_score(y_test,pipe.predict(x_test))
    return


@app.cell
def _():
    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
    import matplotlib.pyplot as plt

    return ConfusionMatrixDisplay, confusion_matrix, plt


@app.cell
def _(ConfusionMatrixDisplay, confusion_matrix, pipe, plt, x_test, y_test):
    cm = ConfusionMatrixDisplay(confusion_matrix(y_test,pipe.predict(x_test)),display_labels=["stayed","exited"])
    cm.plot(cmap=plt.cm.Blues)
    plt.show()
    return


@app.cell
def _(pd, pipe, x_test):
    pd.DataFrame(pipe.predict_proba(x_test)[:,1],columns=["probability_of_exit"])

    return


@app.cell
def _(raw_data, x_test):
    raw_data.loc[x_test.index]
    return


@app.cell
def _():
    from sklearn.inspection import permutation_importance

    return (permutation_importance,)


@app.cell
def _(permutation_importance, pipe, x_test, y_test):
    result = permutation_importance(
        pipe,
        x_test,
        y_test,
        n_repeats=10,
        random_state=42
    )
    return (result,)


@app.cell
def _(pd, result, x_test):
    importance_df = pd.DataFrame({
        "feature": x_test.columns,
        "importance": result.importances_mean
    })
    return (importance_df,)


@app.cell
def _(importance_df):
    importance_df.sort_values(by="importance",ascending=False)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
