import streamlit as st
import requests

st.set_page_config(page_title="Task Recommender", layout="centered")
st.title("🧠 Task Recommendation System")

emotion = st.selectbox("Emotion", [
    "happy", "sad", "angry", "fear", "disgust", "surprised", "neutral"
])

task_nature = st.selectbox("Task Nature", ["routine", "strategic", "creative"])
social_demand = st.selectbox("Social Demand", ["solo", "team", "client_facing"])
time_pressure = st.selectbox("Time Pressure", ["flexible", "moderate", "urgent", "critical"])
emotional_sensitivity = st.selectbox("Emotional Sensitivity", ["low", "medium", "high"])

stress = st.selectbox("Stress Level", ["low", "medium", "high"])
energy = st.selectbox("Energy Level", ["low", "medium", "high"])

cognitive_load = st.slider("Cognitive Load", 1, 10, 5)
estimated_time = st.number_input("Estimated Time (mins)", min_value=5, value=60)

if st.button("Recommend Tasks"):
    payload = {
        "emotion": emotion,
        "task_nature": task_nature,
        "social_demand": social_demand,
        "time_pressure": time_pressure,
        "emotional_sensitivity": emotional_sensitivity,
        "stress_level": stress,
        "energy_level": energy,
        "cognitive_load": cognitive_load,
        "estimated_time": estimated_time
    }

    res = requests.post("http://127.0.0.1:8000/recommend", json=payload)

    if res.status_code == 200:
        for t in res.json()["recommended_tasks"][:5]:
            st.success(t)
    else:
        st.error(res.text)
