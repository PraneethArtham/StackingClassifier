import streamlit as st
import pandas as pd
import numpy as np
import os
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import StackingClassifier

from sklearn.metrics import accuracy_score

# -----------------------------------
# CREATE FOLDERS
# -----------------------------------

os.makedirs("models", exist_ok=True)

# -----------------------------------
# TITLE
# -----------------------------------

st.title("Titanic Survival Prediction")
st.subheader("Stacking Classifier")

# -----------------------------------
# LOAD DATA
# -----------------------------------

df = pd.read_csv("data/Titanic-Dataset.csv")

# -----------------------------------
# PREPROCESSING
# -----------------------------------

df.drop(
    ["PassengerId", "Name", "Ticket", "Cabin"],
    axis=1,
    inplace=True
)

df["Age"].fillna(df["Age"].mean(), inplace=True)

df["Embarked"].fillna(
    df["Embarked"].mode()[0],
    inplace=True
)

le = LabelEncoder()

df["Sex"] = le.fit_transform(df["Sex"])

df["Embarked"] = le.fit_transform(df["Embarked"])

# -----------------------------------
# FEATURES / TARGET
# -----------------------------------

X = df.drop("Survived", axis=1)

y = df["Survived"]

# -----------------------------------
# SPLIT
# -----------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------------
# SCALING
# -----------------------------------

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

# -----------------------------------
# BASE MODELS
# -----------------------------------

base_models = [

    ("lr",
     LogisticRegression()),

    ("dt",
     DecisionTreeClassifier()),

    ("rf",
     RandomForestClassifier(
         n_estimators=100,
         random_state=42
     ))
]

# -----------------------------------
# META MODEL
# -----------------------------------

meta_model = LogisticRegression()

# -----------------------------------
# STACKING MODEL
# -----------------------------------

model = StackingClassifier(
    estimators=base_models,
    final_estimator=meta_model
)

model.fit(X_train, y_train)

# -----------------------------------
# SAVE MODEL
# -----------------------------------

pickle.dump(
    model,
    open(
        "models/stacking_model.pkl",
        "wb"
    )
)

# -----------------------------------
# EVALUATION
# -----------------------------------

predictions = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    predictions
)

st.write(
    f"Accuracy : {accuracy:.2f}"
)

# -----------------------------------
# USER INPUT
# -----------------------------------

st.subheader("Passenger Details")

Pclass = st.selectbox(
    "Passenger Class",
    [1, 2, 3]
)

Sex = st.selectbox(
    "Sex",
    ["Male", "Female"]
)

Age = st.slider(
    "Age",
    1,
    80,
    25
)

SibSp = st.slider(
    "Siblings/Spouses",
    0,
    8,
    0
)

Parch = st.slider(
    "Parents/Children",
    0,
    6,
    0
)

Fare = st.slider(
    "Fare",
    0.0,
    600.0,
    50.0
)

Embarked = st.selectbox(
    "Embarked",
    ["C", "Q", "S"]
)

# -----------------------------------
# ENCODING
# -----------------------------------

Sex = 1 if Sex == "Male" else 0

embark_map = {
    "C": 0,
    "Q": 1,
    "S": 2
}

Embarked = embark_map[Embarked]

# -----------------------------------
# PREDICT
# -----------------------------------

if st.button("Predict"):

    data = np.array([[
        Pclass,
        Sex,
        Age,
        SibSp,
        Parch,
        Fare,
        Embarked
    ]])

    data = scaler.transform(data)

    result = model.predict(data)

    if result[0] == 1:

        st.success(
            "Passenger Survived"
        )

    else:

        st.error(
            "Passenger Did Not Survive"
        )