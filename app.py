import pickle
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Titanic Predictor", page_icon="🚢")

st.title("🚢 Titanic Survival Predictor")
st.write("Enter passenger details to predict survival probability.")


@st.cache_resource
def load_model():
    # Update the filename if your saved model uses a different name
    for filename in ["model.pkl", "titanic_model.pkl", "model.joblib"]:
        try:
            return joblib.load(filename)
        except Exception:
            try:
                with open(filename, "rb") as f:
                    return pickle.load(f)
            except Exception:
                continue
    raise FileNotFoundError("Could not find model file (e.g., model.pkl).")


model = load_model()

# --- User Inputs ---
pclass = st.selectbox("Passenger Class", [1, 2, 3], index=2)
sex = st.radio("Sex", ["male", "female"], index=0)
age = st.slider("Age", min_value=0.0, max_value=80.0, value=28.0, step=1.0)
embarked_label = st.selectbox(
    "Embarkation Port", ["Southampton", "Cherbourg", "Queenstown"], index=0
)
fare = st.number_input("Fare Paid ($)", min_value=0.0, value=15.0, step=1.0)
sibsp = st.number_input("Siblings / Spouses aboard", min_value=0, max_value=10, value=0)
parch = st.number_input("Parents / Children aboard", min_value=0, max_value=10, value=0)

embarked_map = {"Southampton": "S", "Cherbourg": "C", "Queenstown": "Q"}
embarked = embarked_map[embarked_label]


def prepare_features(model):
    # Base feature dictionary matching standard Kaggle Titanic column names
    raw_data = {
        "Pclass": pclass,
        "Sex": sex,
        "Age": age,
        "SibSp": sibsp,
        "Parch": parch,
        "Fare": fare,
        "Embarked": embarked,
    }
    df = pd.DataFrame([raw_data])

    if not hasattr(model, "feature_names_in_"):
        return df

    expected_cols = list(model.feature_names_in_)

    # Case 1: Model expects raw column names (e.g., a sklearn Pipeline)
    # Match case-insensitively in case training used lowercase ('pclass', 'sex', etc.)
    lower_map = {col.lower(): col for col in df.columns}
    if all(col.lower() in lower_map for col in expected_cols):
        df = df.rename(columns={lower_map[col.lower()]: col for col in expected_cols})
        return df[expected_cols]

    # Case 2: Model was trained on one-hot encoded columns (pd.get_dummies)
    # Generate dummies for both full names ("Southampton") and single letters ("S")
    df_encoded = pd.DataFrame(
        [
            {
                "Pclass": pclass,
                "pclass": pclass,
                "Age": age,
                "age": age,
                "SibSp": sibsp,
                "sibsp": sibsp,
                "Parch": parch,
                "parch": parch,
                "Fare": fare,
                "fare": fare,
                "Sex_male": 1 if sex == "male" else 0,
                "Sex_female": 1 if sex == "female" else 0,
                "sex_male": 1 if sex == "male" else 0,
                "sex_female": 1 if sex == "female" else 0,
                "Sex": 1 if sex == "male" else 0,
                "sex": 1 if sex == "male" else 0,
                "Embarked_C": 1 if embarked == "C" else 0,
                "Embarked_Q": 1 if embarked == "Q" else 0,
                "Embarked_S": 1 if embarked == "S" else 0,
                "embarked_C": 1 if embarked == "C" else 0,
                "embarked_Q": 1 if embarked == "Q" else 0,
                "embarked_S": 1 if embarked == "S" else 0,
                "Embarked_Cherbourg": 1 if embarked_label == "Cherbourg" else 0,
                "Embarked_Queenstown": 1 if embarked_label == "Queenstown" else 0,
                "Embarked_Southampton": 1 if embarked_label == "Southampton" else 0,
            }
        ]
    )

    # Align strictly to the exact columns and order the model expects
    return df_encoded.reindex(columns=expected_cols, fill_value=0)


if st.button("Predict Survival", type="primary"):
    input_df = prepare_features(model)
    prediction = model.predict(input_df)[0]

    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(input_df)[0][1]
        if prediction == 1:
            st.success(f"Survived (Survival Probability: {prob:.1%})")
        else:
            st.error(f"Did Not Survive (Survival Probability: {prob:.1%})")
    else:
        if prediction == 1:
            st.success("Prediction: Survived")
        else:
            st.error("Prediction: Did Not Survive")
