import streamlit as st 
import pandas as pd
import numpy as np
import joblib 
import json
import os
import matplotlib.pyplot as plt
import seaborn as sns 
import xgboost as xgb
import plotly.figure_factory as ff 
import plotly.express as px
import base64


from sklearn.metrics import confusion_matrix
from collections import Counter
from fpdf import FPDF
from io import BytesIO

model = joblib.load(os.path.join("..", "models", "xgboost_final_model.joblib"))
scaler = joblib.load(os.path.join("..", "models", "scaler.joblib"))

with open(os.path.join("..", "models", "label_encoder.joblib"), "rb") as f:
    label_encoder = joblib.load(f)

with open(os.path.join("..", "models", "selected_features.json"), "r") as f:
    selected_features = json.load(f)

st.set_page_config(page_title="Student Mental Health Predictor", layout="centered")
st.title("Student Mental Health Predictor")
st.write("Enter student lifestyle details to predict their mental health status.")

mood_score = st.slider("Mood Score (0-10)", 0, 10, 5)
social_activity_freq = st.slider("Social Activity Frequency (0-10)", 0, 10, 5)
study_stress = st.slider("Study Stress Level (0-10)", 0, 10, 5)
screen_time = st.slider("Screen Time (hrs/day)", 0, 16, 4)
sleep_hours = st.slider("Sleep Hours (hrs/night)", 0, 12, 7)
academic_score = st.slider("Academic Score (%)", 0, 100, 70)
exercise_hours = st.slider("Exercise Hours (hrs/week)", 0, 10, 3)
gender = st.selectbox("Gender", ["Male", "Female", "Other"])
age = st.number_input("Age", 10, 30, 18)

gender_other = 1 if gender == "Other" else 0

input_data = np.array([[
    mood_score,
    social_activity_freq,
    study_stress,
    screen_time,
    sleep_hours,
    academic_score,
    exercise_hours,
    gender_other,
    age
]])

input_data = input_data.reshape(1, -1)
numeric_indices = [0, 1, 2, 3, 4, 5, 6, 8]  
gender_indices = [7]
numeric_part = scaler.transform(input_data[:, numeric_indices])
gender_part = input_data[:, gender_indices]
final_input = np.concatenate([numeric_part, gender_part], axis=1)

prediction = model.predict(final_input)

with open(os.path.join("..", "models", "selected_features.json"), "r") as f:
    selected_features = json.load(f)

inv_label_mapping = {
    "0": "Normal",
    "1": "Anxious",
    "2": "Depressed"
}

predicted_label = inv_label_mapping[str(prediction[0])]


st.subheader("Predicted Mental Health Category: ")
st.success(f"**{predicted_label}**")

#recommendations part
def get_recommendations(predicted_label, input_data):
    mood_score, social_activity, study_stress, screen_time, sleep_hours, academic_score, exercise_hours, gender_other, age = input_data.flatten()
    recommendations = []

    if predicted_label == "Normal":
        recommendations.append("Keep up the good work! Maintain your current lifestyle.")
        if sleep_hours < 6:
            recommendations.append("Try to get at least 7-8 hours of sleep to stay healthy.")
        if screen_time > 6:
            recommendations.append("Consider reducing screen time to avoid burnout.")
    
    elif predicted_label == "Anxious":
        recommendations.append("Try mindfulness or meditation exercises daily.")
        if study_stress > 6:
            recommendations.append("Break study sessions into smaller chunks with breaks.")
        if sleep_hours < 6:
            recommendations.append("Improve sleep hygiene to manage anxiety better.")
        if exercise_hours < 2:
            recommendations.append("Try light workouts like walking or yoga to ease anxiety.")
    
    elif predicted_label == "Depressed":
        recommendations.append("Talk to a counselor or trusted person. You're not alone.")
        if mood_score < 4:
            recommendations.append("Engage in mood-lifting activities like hobbies or music.")
        if social_activity < 3:
            recommendations.append("Try spending time with friends or family, even briefly.")
        if sleep_hours < 6:
            recommendations.append("Aim for consistent sleep patterns to boost mood.")
        if exercise_hours < 2:
            recommendations.append("Regular physical activity can help improve mood.")

    return recommendations

st.subheader("Recommendations Based on Your Inputs: ")
recommendations = get_recommendations(predicted_label, input_data)
for rec in recommendations:
    st.write("- " + rec)

#pdf part
def generate_pdf(prediction_label, recommendations, input_data_dict):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)

    pdf.set_text_color(33, 37, 41)
    pdf.set_fill_color(240, 240, 240)

    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 10, "Student Mental Health Report", ln=True, align='C')

    pdf.ln(5)

    pdf.set_font("Arial", "B", 14)
    pdf.cell(0, 10, "Predicted Mental Health Status:", ln=True)
    pdf.set_font("Arial", "", 12)
    pdf.multi_cell(0, 10, f"{prediction_label}")

    pdf.ln(5)

    pdf.set_font("Arial", "B", 14)
    pdf.cell(0, 10, "Input Summary:", ln=True)
    pdf.set_font("Arial", "", 12)
    for key, value in input_data_dict.items():
        pdf.cell(0, 8, f"{key}: {value}", ln=True)

    pdf.ln(5)

    pdf.set_font("Arial", "B", 14)
    pdf.cell(0, 10, "Personalized Recommendations:", ln=True)
    pdf.set_font("Arial", "", 12)
    for idx, rec in enumerate(recommendations, 1):
        pdf.multi_cell(0, 8, f"{idx}. {rec}")

    pdf_bytes = pdf.output(dest='S').encode('latin1')
    return BytesIO(pdf_bytes)

input_summary = {
    "Mood Score": mood_score,
    "Social Activity Frequency": social_activity_freq,
    "Study Stress Level": study_stress,
    "Screen Time (hrs/day)": screen_time,
    "Sleep Hours (hrs/night)": sleep_hours,
    "Academic Score (%)": academic_score,
    "Exercise Hours (hrs/week)": exercise_hours,
    "Gender": gender,
    "Age": age
}
pdf_buffer = generate_pdf(predicted_label, recommendations, input_summary)
b64_pdf = base64.b64encode(pdf_buffer.read()).decode("utf-8")

st.markdown("Download Your Mental Health Report:")
download_link = f'<a href="data:application/pdf;base64,{b64_pdf}" download="Mental_Health_Report.pdf"> Click here to download the PDF</a>'
st.markdown(download_link, unsafe_allow_html=True)



st.subheader("Model Performance Metrics")

#confusion matrix
y_test = joblib.load(os.path.join("..", "models", "y_test.joblib"))
y_pred = joblib.load(os.path.join("..", "models", "y_pred.joblib"))
cm = confusion_matrix(y_test, y_pred)
labels = ["Normal", "Anxious", "Depressed"]
fig_cm = ff.create_annotated_heatmap(
    z = cm,
    x = labels,
    y = labels,
    colorscale = "Blues",
    showscale = True,
    annotation_text = cm.astype(str),
    hoverinfo = "z"
)
fig_cm.update_layout(
    title_text = "Confusion Matrix",
    xaxis_title = "Predicted",
    yaxis_title = "Actual"
)
st.write("Confusion Matrix:")
st.plotly_chart(fig_cm)

#feature importance
importances = model.feature_importances_ *  100
features = selected_features
fig_imp = px.bar(
    x = importances,
    y = features,
    orientation = "h",
    title = "Feature Importance",
    labels = {"x": "Importance (%)", "y": "Feature"},
    color = importances,
    color_continuous_scale = "Viridis"
)
fig_imp.update_layout(
    yaxis = {'categoryorder':'total ascending'},
    hoverlabel = dict(bgcolor="white", font_size=12),
)
fig_imp.update_traces(
    hovertemplate = '%{y}: %{x:.2f}%'
)
st.write("Feature Importance:")
st.plotly_chart(fig_imp)


#pie chart
labels = [inv_label_mapping[str(int(i))] for i in y_pred]
df_pie = pd.DataFrame({'Mental Health Status': labels})
custom_colors = ['#FFD93D', '#7FB77E', '#EF6262']
fig_pie = px.pie(df_pie,
                 names = 'Mental Health Status',
                 title = 'Distribution of Predicted Mental Health Status',
                 hole = 0.4, 
                 color_discrete_sequence = custom_colors,
                 category_orders={'Mental Health Status': ['Normal', 'Anxious', 'Depressed']}
)
fig_pie.update_traces(textinfo='label+percent')
st.plotly_chart(fig_pie)