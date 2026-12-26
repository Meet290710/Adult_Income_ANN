from pathlib import Path
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
import keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             )
from sklearn.utils.class_weight import compute_class_weight

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "adult.csv"
SEED = 42
FEATURES = ["age","workclass","education","education.num","marital.status",
            "occupation","relationship","race","sex","capital.gain",
            "capital.loss","hours.per.week","native.country"]

st.set_page_config(page_title="Adult Income • Deep Learning PR 1",
                   page_icon="🧠", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
.main .block-container {max-width: 1250px; padding-top: 1.8rem;}
.hero {padding: 1.4rem 1.6rem; border-radius: 16px;
       background: linear-gradient(120deg,#20243a,#3b1d2a); color:white;}
.hero h1 {color:white; margin-bottom:.2rem;}
.small-muted {color:#9aa0ad;}
div[data-testid="stMetric"] {background:#f6f7fb;padding:12px;border-radius:12px;}
</style>
""", unsafe_allow_html=True)

@st.cache_data(show_spinner="Loading Adult Income dataset...")
def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError("data/adult.csv is missing. Keep the data folder in the project.")
    frame = pd.read_csv(DATA_PATH)
    frame.columns = [str(c).strip().lower() for c in frame.columns]
    aliases = {"education-num":"education.num","marital-status":"marital.status",
               "capital-gain":"capital.gain","capital-loss":"capital.loss",
               "hours-per-week":"hours.per.week","native-country":"native.country",
               "class":"income","income_bracket":"income"}
    frame = frame.rename(columns=aliases)
    required = set(FEATURES + ["income"])
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError("Dataset is missing required columns: " + ", ".join(sorted(missing)))
    for col in frame.select_dtypes(include="object"):
        frame[col] = frame[col].str.strip()
    frame = frame.replace("?", np.nan)
    frame["income"] = frame["income"].astype(str).str.replace(r"\.$","",regex=True).str.strip()
    frame = frame.dropna(subset=FEATURES+["income"]).copy()
    frame = frame[frame["income"].isin(["<=50K",">50K"])]
    frame["income_binary"] = (frame["income"] == ">50K").astype("int8")
    frame = frame.drop(columns=[c for c in ["fnlwgt","education"] if c in frame.columns])
    return frame

def prepare_data(frame):
    X = frame.drop(columns=["income","income_binary"], errors="ignore").copy()
    y = frame["income_binary"].astype("int32").copy()
    cats = X.select_dtypes(include=["object","category"]).columns.tolist()
    X = pd.get_dummies(X, columns=cats, drop_first=True, dtype=np.float32)
    x_train_raw, x_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=.20, random_state=SEED, stratify=y)
    numeric = [c for c in ["age","education.num","capital.gain","capital.loss","hours.per.week"] if c in X]
    scaler = StandardScaler()
    x_train = x_train_raw.copy()
    x_test = x_test_raw.copy()
    x_train[numeric] = x_train[numeric].astype(np.float32)
    x_test[numeric] = x_test[numeric].astype(np.float32)
    x_train.loc[:,numeric] = scaler.fit_transform(x_train[numeric]).astype(np.float32)
    x_test.loc[:,numeric] = scaler.transform(x_test[numeric]).astype(np.float32)
    x_train = x_train.astype("float32")
    x_test = x_test.astype("float32")
    return x_train, x_test, y_train, y_test, scaler, list(X.columns), numeric, cats

def build_model(input_dim, activation="relu", initializer="he_normal", batch_norm=True):
    model = keras.Sequential(name="adult_income_ann")
    model.add(keras.layers.Input(shape=(input_dim,)))
    for units in (128,64):
        if batch_norm:
            model.add(keras.layers.Dense(units, kernel_initializer=initializer, use_bias=False))
            model.add(keras.layers.BatchNormalization())
            model.add(keras.layers.Activation(activation))
        else:
            model.add(keras.layers.Dense(units, activation=activation,
                                        kernel_initializer=initializer))
    model.add(keras.layers.Dense(1, activation="sigmoid"))
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model

@st.cache_resource(show_spinner=False)
def train_cached(epochs, use_class_weights):
    tf.keras.utils.set_random_seed(SEED)
    frame = load_data()
    x_train, x_test, y_train, y_test, scaler, columns, numeric, cats = prepare_data(frame)
    x_fit, x_val, y_fit, y_val = train_test_split(
        x_train, y_train, test_size=.10, random_state=SEED, stratify=y_train)
    model = build_model(x_train.shape[1])
    weights = None
    if use_class_weights:
        vals = np.array([0,1])
        w = compute_class_weight(class_weight="balanced", classes=vals, y=np.asarray(y_fit))
        weights = {0:float(w[0]),1:float(w[1])}
    history = model.fit(x_fit, y_fit, validation_data=(x_val,y_val),
                        epochs=int(epochs), batch_size=128, verbose=0,
                        class_weight=weights,
                        callbacks=[keras.callbacks.EarlyStopping(
                            monitor="val_loss", patience=4, restore_best_weights=True)])
    probs = model.predict(x_test, verbose=0).ravel()
    preds = (probs >= .5).astype(int)
    metrics = {
        "Accuracy": accuracy_score(y_test,preds),
        "Precision (>$50K)": precision_score(y_test,preds,zero_division=0),
        "Recall (>$50K)": recall_score(y_test,preds,zero_division=0),
        "F1 (>$50K)": f1_score(y_test,preds,zero_division=0),
        "ROC-AUC": roc_auc_score(y_test,probs)
    }
    cm = confusion_matrix(y_test,preds)
    return model, history.history, metrics, cm, x_train.shape[1], columns, scaler, numeric, cats

def fig_to_container(fig):
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

st.markdown("""
<div class="hero">
  <p class="small-muted">RED & WHITE SKILL EDUCATION · DEEP LEARNING · PR 1</p>
  <h1>🧠 Adult Income Prediction</h1>
  <p>Artificial Neural Network (MLP) · Binary classification · UCI Census Income dataset</p>
</div>
""", unsafe_allow_html=True)

try:
    df = load_data()
except Exception as exc:
    st.error(f"Could not load the project dataset: {exc}")
    st.stop()

with st.sidebar:
    st.header("Project controls")
    page = st.radio("Navigate", ["Overview & EDA","Train ANN","Predict income","About the project"])
    st.divider()
    st.caption("Dataset: UCI Adult / Census Income")
    st.caption("Educational demonstration only")

if page == "Overview & EDA":
    st.subheader("Dataset overview")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Clean records", f"{len(df):,}")
    c2.metric("Input features", "13")
    c3.metric("Income > $50K", f"{df['income_binary'].mean():.1%}")
    c4.metric("Missing values after cleaning", f"{int(df.isna().sum().sum()):,}")
    st.write("The task is to predict whether annual income exceeds $50K. The positive class is the minority class, so accuracy is not sufficient on its own.")
    st.dataframe(df.drop(columns="income_binary").head(12), use_container_width=True)
    left, right = st.columns(2)
    with left:
        fig,ax = plt.subplots(figsize=(6,4))
        sns.countplot(data=df,x="income",ax=ax)
        ax.set(title="Income class distribution",xlabel="Annual income",ylabel="Records")
        fig_to_container(fig)
    with right:
        fig,ax = plt.subplots(figsize=(6,4))
        sns.histplot(data=df,x="age",hue="income",bins=30,stat="density",
                     common_norm=False,element="step",fill=False,ax=ax)
        ax.set(title="Age distribution by income",xlabel="Age",ylabel="Density")
        fig_to_container(fig)
    left,right = st.columns(2)
    with left:
        fig,ax = plt.subplots(figsize=(6,4))
        sns.boxplot(data=df,x="income",y="hours.per.week",ax=ax)
        ax.set(title="Weekly working hours by income")
        fig_to_container(fig)
    with right:
        fig,ax = plt.subplots(figsize=(6,4))
        sns.countplot(data=df,x="education.num",hue="income",ax=ax)
        ax.set(title="Education level by income")
        fig_to_container(fig)
    st.info("Preprocessing follows the assignment: strip whitespace, replace '?' with missing, drop incomplete rows, remove fnlwgt and redundant education text, one-hot encode categories and scale numeric features only.")

elif page == "Train ANN":
    st.subheader("Train and evaluate the neural network")
    st.write("Architecture: 128 → 64 → 1 sigmoid. ReLU hidden layers, He Normal initialization, Batch Normalization and Adam optimizer.")
    c1,c2 = st.columns(2)
    with c1:
        epochs = st.slider("Maximum training epochs", min_value=5, max_value=40, value=20, step=5)
    with c2:
        class_weights = st.toggle("Use balanced class weights", value=True)
    if st.button("🚀 Train / evaluate model", type="primary"):
        train_cached.clear()
        with st.spinner("Training ANN. This may take a few minutes on first run..."):
            try:
                model, hist, metrics, cm, n_features, *_ = train_cached(epochs,class_weights)
                st.session_state["ann_trained"] = True
                st.session_state["last_epochs"] = epochs
                st.session_state["last_weights"] = class_weights
                st.success(f"Training completed. Model used {n_features} encoded input features.")
            except Exception as exc:
                st.error(f"Training failed: {type(exc).__name__}: {exc}")
                st.stop()
    if st.session_state.get("ann_trained"):
        model, hist, metrics, cm, n_features, *_ = train_cached(epochs,class_weights)
        st.markdown("#### Held-out test metrics")
        cards = st.columns(len(metrics))
        for col,(name,value) in zip(cards,metrics.items()):
            col.metric(name,f"{value:.3f}")
        left,right = st.columns(2)
        with left:
            fig,ax=plt.subplots(figsize=(6,4))
            ax.plot(hist["loss"],label="Training loss")
            ax.plot(hist["val_loss"],label="Validation loss")
            ax.set(title="Training and validation loss",xlabel="Epoch",ylabel="Loss")
            ax.legend()
            fig_to_container(fig)
        with right:
            fig,ax=plt.subplots(figsize=(6,4))
            ax.plot(hist["accuracy"],label="Training accuracy")
            ax.plot(hist["val_accuracy"],label="Validation accuracy")
            ax.set(title="Training and validation accuracy",xlabel="Epoch",ylabel="Accuracy")
            ax.legend()
            fig_to_container(fig)
        fig,ax=plt.subplots(figsize=(5,4))
        sns.heatmap(cm,annot=True,fmt="d",cmap="Reds",
                    xticklabels=["<=50K",">50K"],yticklabels=["<=50K",">50K"],ax=ax)
        ax.set(title="Confusion matrix",xlabel="Predicted",ylabel="Actual")
        fig_to_container(fig)
        st.caption("Metrics are measured on a stratified held-out test split. Results depend on the dataset and training run.")
    else:
        st.warning("Choose the training settings and click the button to train the model.")

elif page == "Predict income":
    st.subheader("Try a single-record prediction")
    st.write("Train the model first in the **Train ANN** section. Select realistic feature values below.")
    if not st.session_state.get("ann_trained"):
        st.info("No trained model in this session yet. Open Train ANN and train the model first.")
    else:
        model, hist, metrics, cm, n_features, columns, scaler, numeric, cats = train_cached(
            st.session_state.get("last_epochs",20), st.session_state.get("last_weights",True))
        # Use the same model run selected in the training section; session defaults match the UI defaults.
        with st.form("prediction_form"):
            a,b,c = st.columns(3)
            age = a.number_input("Age",17,90,37)
            workclass = b.selectbox("Workclass",["Private","Self-emp-not-inc","Self-emp-inc","Federal-gov","Local-gov","State-gov","Without-pay","Never-worked"])
            education = c.selectbox("Education",["HS-grad","Some-college","Bachelors","Masters","Assoc-voc","Assoc-acdm","11th","10th","7th-8th","9th","12th","5th-6th","1st-4th","Preschool","Prof-school","Doctorate"])
            marital = a.selectbox("Marital status",["Never-married","Married-civ-spouse","Divorced","Separated","Widowed","Married-spouse-absent","Married-AF-spouse"])
            occupation = b.selectbox("Occupation",["Adm-clerical","Exec-managerial","Handlers-cleaners","Prof-specialty","Other-service","Sales","Craft-repair","Transport-moving","Machine-op-inspct","Farming-fishing","Tech-support","Protective-serv","Priv-house-serv","Armed-Forces"])
            relationship = c.selectbox("Relationship",["Not-in-family","Husband","Wife","Own-child","Unmarried","Other-relative"])
            race = a.selectbox("Race",["White","Black","Asian-Pac-Islander","Amer-Indian-Eskimo","Other"])
            sex = b.selectbox("Sex",["Male","Female"])
            education_num = c.slider("Education.num",1,16,10)
            capital_gain = a.number_input("Capital gain",0,99999,0)
            capital_loss = b.number_input("Capital loss",0,4356,0)
            hours = c.slider("Hours per week",1,99,40)
            country = st.selectbox("Native country",["United-States","Mexico","Philippines","Germany","Canada","India","Other"])
            submitted = st.form_submit_button("Predict income",type="primary")
        if submitted:
            row = pd.DataFrame([{
                "age":age,"workclass":workclass,"education.num":education_num,
                "marital.status":marital,"occupation":occupation,"relationship":relationship,
                "race":race,"sex":sex,"capital.gain":capital_gain,"capital.loss":capital_loss,
                "hours.per.week":hours,"native.country":country
            }])
            encoded = pd.get_dummies(row,columns=cats,drop_first=True,dtype=np.float32)
            encoded = encoded.reindex(columns=columns,fill_value=0)
            encoded[numeric] = encoded[numeric].astype(np.float32)
            encoded.loc[:,numeric] = scaler.transform(encoded[numeric]).astype(np.float32)
            probability = float(model.predict(encoded.astype("float32"),verbose=0)[0][0])
            st.metric("Estimated probability of income > $50K",f"{probability:.1%}")
            if probability >= .5:
                st.success("Model prediction: >$50K")
            else:
                st.info("Model prediction: <=$50K")
            st.warning("Educational demonstration only. Do not use this prediction for employment, lending, insurance or public-benefit decisions.")

else:
    st.subheader("About this project")
    st.markdown("""
    **Objective:** Binary classification of whether annual income exceeds $50,000 using the UCI Adult Census Income dataset.

    **Concepts covered**
    - Multilayer Perceptron (MLP) and sigmoid output
    - ReLU activation and He Normal initialization
    - Binary cross-entropy and class weighting
    - Batch Normalization
    - Adam optimizer and validation-based evaluation

    **Data preparation**
    - Strip text whitespace and treat `?` as missing.
    - Drop rows with missing values, as required by the project brief.
    - Drop `fnlwgt` and redundant `education`.
    - One-hot encode categorical features.
    - Standardize numeric features using training data only.
    - Use a stratified 80/20 train/test split.

    **Responsible use:** Income is a sensitive socioeconomic attribute. This model is for coursework and learning only, not real-world decisions.
    """)
    st.markdown("[UCI Adult dataset](https://archive.ics.uci.edu/dataset/2/adult) · [Project repository](https://github.com/)")
