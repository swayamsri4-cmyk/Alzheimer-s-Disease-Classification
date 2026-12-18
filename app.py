# Alzheimer's Disease Classificatin - Streamlit App
import streamlit as st
import pandas as pd
import numpy as np
import pickle

# Load trained model
with open("decision_tree.pkl", "rb") as file:
    dt_model = pickle.load(file)

with open("svm.pkl", "rb") as file:
    svm_model = pickle.load(file)

with open("knn.pkl", "rb") as file:
    knn_model = pickle.load(file)

with open("scaler.pkl", "rb") as file:
    scaler = pickle.load(file)


# Page configuration
st.set_page_config(
    page_title = "Alzheimer's Disease Classification",
    page_icon = "🧠",
    layout = "wide"
)

st.title("🧠 Alzheimer's Disease Classification")
st.write(
    "Enter teh patient's information to predict the diagnosis."
)


# Select machine learning model
model_name = st.selectbox(
    "Select Model",
    [
        "Decision Tree",
        "SVM",
        "KNN"
    ]
)

# Patient input section
st.subheader("Patient Information")
col1, col2, col3 = st.columns(3)

with col1:
    Age = st.number_input(
        "Age",
        min_value = 60,
        max_value = 90,
        value = 70
    )

    Gender = st.selectbox(
        "Gender",
        [0, 1],
        format_func = lambda x: "Male" if x == 0 else "Female"
    )

    Ethnicity = st.selectbox(
        "Ethnicity",
        [0, 1, 2, 3]
    )

    EducationLevel = st.selectbox(
        "Education Level",
        [0, 1, 2, 3]
    )

    BMI = st.number_input(
        "BMI",
        min_value = 15.0,
        max_value = 40.0,
        value = 25.0
    )

    Smoking = st.selectbox(
        "Smoking",
        [0, 1]
    )

with col2:
    AlcoholConsumption = st.number_input(
        "Alcohol Consumption",
        min_value = 0.0,
        max_value = 20.0,
        value = 5.0
    )

    PhysicalActivity = st.number_input(
        "Physical Activity",
        min_value = 0.0,
        max_value = 10.0,
        value = 5.0
    )

    DietQuality = st.number_input(
        "Diet Quality",
        max_value = 10.0,
        min_value = 10.0,
        value = 5.0
    )

    SleepQuality = st.number_input(
        "Sleep Quality",
        min_value=4.0,
        max_value=10.0,
        value=7.0
    )

    FamilyHistoryAlzheimers = st.selectbox(
        "Family History of Alzheimer's",
        [0, 1]
    )

    CardiovascularDisease = st.selectbox(
        "Cardiovascular Disease",
        [0, 1]
    )

with col3:
    Diabetes = st.selectbox(
        "Diabetes",
        [0, 1]
    )

    Depression = st.selectbox(
        "Depression",
        [0, 1]
    )

    HeadInjury = st.selectbox(
        "Head Injury",
        [0, 1]
    )

    Hypertension = st.selectbox(
        "Hypertension",
        [0, 1]
    )

    SystolicBP = st.number_input(
        "Systolic BP",
        min_value= 90.0,
        max_value= 180.0,
        value= 120.0
    )

    DiastolicBP = st.number_input(
        "Diastolic BP",
        max_value= 120.0,
        min_value= 60.0,
        value= 80.0
    )

# Clinical and cognitive information

st.subheader("Clinical & Cognitive Information")

col1, col2, col3 = st.columns(3)

with col1:

    CholesterolTotal = st.number_input(
        "Total Cholesterol",
        min_value=150.0,
        max_value=300.0,
        value=200.0
    )

    CholesterolLDL = st.number_input(
        "LDL Cholesterol",
        min_value=50.0,
        max_value=200.0,
        value=100.0
    )

    CholesterolHDL = st.number_input(
        "HDL Cholesterol",
        min_value=20.0,
        max_value=100.0,
        value=50.0
    )

    CholesterolTriglycerides = st.number_input(
        "Triglycerides",
        min_value=50.0,
        max_value=400.0,
        value=150.0
    )

with col2:

    MMSE = st.number_input(
        "MMSE",
        min_value=0.0,
        max_value=30.0,
        value=25.0
    )

    FunctionalAssessment = st.number_input(
        "Functional Assessment",
        min_value=0.0,
        max_value=10.0,
        value=7.0
    )

    MemoryComplaints = st.selectbox(
        "Memory Complaints",
        [0, 1]
    )

    BehavioralProblems = st.selectbox(
        "Behavioral Problems",
        [0, 1]
    )

    ADL = st.number_input(
        "ADL",
        min_value=0.0,
        max_value=10.0,
        value=7.0
    )

with col3:

    Confusion = st.selectbox(
        "Confusion",
        [0, 1]
    )

    Disorientation = st.selectbox(
        "Disorientation",
        [0, 1]
    )

    PersonalityChanges = st.selectbox(
        "Personality Changes",
        [0, 1]
    )

    DifficultyCompletingTasks = st.selectbox(
        "Difficulty Completing Tasks",
        [0, 1]
    )

    Forgetfulness = st.selectbox(
        "Forgetfulness",
        [0, 1]
    )

# Create input DataFrame
input_data = pd.DataFrame([{
    "Age": Age,
    "Gender": Gender,
    "Ethnicity": Ethnicity,
    "EducationLevel": EducationLevel,
    "BMI": BMI,
    "Smoking": Smoking,
    "AlcoholConsumption": AlcoholConsumption,
    "PhysicalActivity": PhysicalActivity,
    "DietQuality": DietQuality,
    "SleepQuality": SleepQuality,
    "FamilyHistoryAlzheimers": FamilyHistoryAlzheimers,
    "CardiovascularDisease": CardiovascularDisease,
    "Diabetes": Diabetes,
    "Depression": Depression,
    "HeadInjury": HeadInjury,
    "Hypertension": Hypertension,
    "SystolicBP": SystolicBP,
    "DiastolicBP": DiastolicBP,
    "CholesterolTotal": CholesterolTotal,
    "CholesterolLDL": CholesterolLDL,
    "CholesterolHDL": CholesterolHDL,
    "CholesterolTriglycerides": CholesterolTriglycerides,
    "MMSE": MMSE,
    "FunctionalAssessment": FunctionalAssessment,
    "MemoryComplaints": MemoryComplaints,
    "BehavioralProblems": BehavioralProblems,
    "ADL": ADL,
    "Confusion": Confusion,
    "Disorientation": Disorientation,
    "PersonalityChanges": PersonalityChanges,
    "DifficultyCompletingTasks": DifficultyCompletingTasks,
    "Forgetfulness": Forgetfulness
}])

# Prediction

if st.button("Predict Diagnosis"):

    if model_name == "Decision Tree":

        prediction = dt_model.predict(input_data)[0]
        probability = dt_model.predict_proba(input_data)[0][1]

    elif model_name == "SVM":

        input_scaled = scaler.transform(input_data)

        prediction = svm_model.predict(input_scaled)[0]
        probability = svm_model.predict_proba(input_scaled)[0][1]

    else:

        input_scaled = scaler.transform(input_data)

        prediction = knn_model.predict(input_scaled)[0]
        probability = knn_model.predict_proba(input_scaled)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:

        st.error(
            "Prediction: Alzheimer's Disease"
        )

    else:

        st.success(
            "Prediction: No Alzheimer's Disease"
        )

    st.write(
        f"Prediction Probability: {probability:.2%}"
    )