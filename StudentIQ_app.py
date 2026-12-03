import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

st.set_page_config(page_title="StudentIQ", page_icon="🎓", layout="wide")

DATA_FILE = "final_student_dataset.csv"
MODEL_FILE = "student_risk_model.pkl"
ENCODER_FILE = "risk_encoder.pkl"
FEATURES = ["Attendance", "Assignment_Score", "Internal_Marks", "Study_Hours", "Final_Marks"]

st.markdown("""
<style>
.stApp {background: linear-gradient(135deg,#08111f,#101c32); color:#f1f5f9;}
[data-testid="stSidebar"] {background:#0b1526;}
div[data-testid="stMetric"] {background:#17263d; padding:15px; border-radius:12px;}
</style>
""", unsafe_allow_html=True)

def risk_level(marks):
    if marks < 40:
        return "High Risk"
    if marks < 60:
        return "Medium Risk"
    return "Low Risk"

def load_data():
    data = pd.read_csv(DATA_FILE)
    required = ["Student_ID"] + FEATURES
    missing = [column for column in required if column not in data.columns]
    if missing:
        st.error("Dataset is missing columns: " + ", ".join(missing))
        st.stop()
    data["Risk_Level"] = data["Final_Marks"].apply(risk_level)
    return data

def save_data(data):
    data = data.copy()
    data["Risk_Level"] = data["Final_Marks"].apply(risk_level)
    data.to_csv(DATA_FILE, index=False)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE), joblib.load(ENCODER_FILE)

df = load_data()

try:
    model, encoder = load_model()
except Exception as error:
    st.error(f"Could not load the trained model files: {error}")
    st.stop()

st.sidebar.title("🎓 StudentIQ")
st.sidebar.caption("ACADEMIC INTELLIGENCE SYSTEM")
page = st.sidebar.radio(
    "NAVIGATION",
    ["Dashboard", "Student Records", "Performance Analytics", "Risk Prediction", "Manage Students"]
)
st.sidebar.divider()
st.sidebar.success("System Status: Active")

st.title("🎓 Student Performance Analytics")
st.caption("Intelligent Academic Risk Monitoring & Prediction System")
st.divider()

if page == "Dashboard":
    st.subheader("📊 Dashboard Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Students", len(df))
    c2.metric("Average Marks", f"{df['Final_Marks'].mean():.2f}" if len(df) else "N/A")
    c3.metric("Attendance", f"{df['Attendance'].mean():.2f}%" if len(df) else "N/A")
    c4.metric("Study Hours", f"{df['Study_Hours'].mean():.2f}" if len(df) else "N/A")

    if len(df):
        left, right = st.columns(2)
        with left:
            st.subheader("🎯 Risk Distribution")
            risk_data = df["Risk_Level"].value_counts().rename_axis("Risk Level").reset_index(name="Students")
            fig = px.pie(risk_data, names="Risk Level", values="Students", hole=0.5,
                         color="Risk Level",
                         color_discrete_map={"Low Risk": "#22c55e", "Medium Risk": "#f59e0b", "High Risk": "#ef4444"})
            fig.update_layout(template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)
        with right:
            st.subheader("📈 Marks Distribution")
            fig = px.histogram(df, x="Final_Marks", nbins=20, color_discrete_sequence=["#60a5fa"])
            fig.update_layout(template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)
        st.subheader("Recent Student Records")
        st.dataframe(df.head(10), use_container_width=True)
    else:
        st.info("No student records are available yet.")

elif page == "Student Records":
    st.subheader("👨‍🎓 Student Records")
    search = st.text_input("Search Student ID")
    filtered = df.copy()
    if search:
        filtered = filtered[filtered["Student_ID"].astype(str).str.contains(search, case=False, na=False)]
    st.dataframe(filtered, use_container_width=True)
    st.download_button(
        "⬇ Download Student Dataset",
        df.to_csv(index=False).encode("utf-8"),
        file_name="student_records.csv",
        mime="text/csv"
    )

elif page == "Performance Analytics":
    st.subheader("📈 Performance Analytics")
    if len(df):
        left, right = st.columns(2)
        with left:
            fig = px.scatter(df, x="Attendance", y="Final_Marks", color="Risk_Level",
                             hover_data=["Student_ID"], template="plotly_dark",
                             title="Attendance vs Final Marks")
            st.plotly_chart(fig, use_container_width=True)
        with right:
            fig = px.scatter(df, x="Study_Hours", y="Final_Marks", color="Risk_Level",
                             hover_data=["Student_ID"], template="plotly_dark",
                             title="Study Hours vs Final Marks")
            st.plotly_chart(fig, use_container_width=True)
        average = df.groupby("Risk_Level", as_index=False)["Final_Marks"].mean()
        fig = px.bar(average, x="Risk_Level", y="Final_Marks", color="Risk_Level",
                     template="plotly_dark", title="Average Marks by Risk Level")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No data available for analytics.")

elif page == "Risk Prediction":
    st.subheader("🤖 Academic Risk Prediction")
    st.write("Enter all five model input values to estimate a student's risk category.")
    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        with col1:
            attendance = st.number_input("Attendance (%)", 0.0, 100.0, 75.0)
            assignment = st.number_input("Assignment Score", 0.0, 100.0, 70.0)
            internal = st.number_input("Internal Marks", 0.0, 100.0, 65.0)
        with col2:
            hours = st.number_input("Study Hours", 0.0, 24.0, 4.0)
            final_marks = st.number_input("Final Marks", 0.0, 100.0, 60.0)
        predict = st.form_submit_button("Predict Risk")
    if predict:
        input_data = pd.DataFrame(
            [[attendance, assignment, internal, hours, final_marks]],
            columns=FEATURES
        )
        try:
            prediction = model.predict(input_data)
            result = encoder.inverse_transform(prediction)[0]
            st.success(f"Predicted Risk: {result}")
        except Exception as error:
            st.error(f"Prediction could not be completed: {error}")
    st.caption("Predictions are experimental estimates based on synthetic demonstration data, not validated academic decisions.")

elif page == "Manage Students":
    st.subheader("📝 Student Data Management")
    add_tab, edit_tab, delete_tab = st.tabs(["➕ Add Student", "✏️ Edit Student", "🗑️ Delete Student"])

    with add_tab:
        st.markdown("### Add New Student")
        with st.form("add_student_form", clear_on_submit=True):
            new_id = st.text_input("Student ID")
            new_attendance = st.number_input("Attendance (%)", 0.0, 100.0, 75.0, key="add_att")
            new_assignment = st.number_input("Assignment Score", 0.0, 100.0, 70.0, key="add_assignment")
            new_internal = st.number_input("Internal Marks", 0.0, 100.0, 65.0, key="add_internal")
            new_hours = st.number_input("Study Hours", 0.0, 24.0, 4.0, key="add_hours")
            new_final = st.number_input("Final Marks", 0.0, 100.0, 60.0, key="add_final")
            add_submit = st.form_submit_button("Add Student")
        if add_submit:
            if not new_id.strip():
                st.error("Enter a Student ID.")
            elif df["Student_ID"].astype(str).eq(new_id.strip()).any():
                st.error("That Student ID already exists.")
            else:
                new_row = pd.DataFrame([{
                    "Student_ID": new_id.strip(),
                    "Attendance": new_attendance,
                    "Assignment_Score": new_assignment,
                    "Internal_Marks": new_internal,
                    "Study_Hours": new_hours,
                    "Final_Marks": new_final,
                    "Risk_Level": risk_level(new_final)
                }])
                save_data(pd.concat([df, new_row], ignore_index=True))
                st.success("Student added. The dataset CSV has been updated.")
                st.rerun()

    with edit_tab:
        st.markdown("### Edit Student Details")
        if len(df):
            student_ids = df["Student_ID"].astype(str).tolist()
            selected_id = st.selectbox("Select Student ID", student_ids, key="edit_id")
            selected_row = df[df["Student_ID"].astype(str) == selected_id].iloc[0]
            with st.form("edit_student_form"):
                edit_attendance = st.number_input("Attendance (%)", 0.0, 100.0, float(selected_row["Attendance"]))
                edit_assignment = st.number_input("Assignment Score", 0.0, 100.0, float(selected_row["Assignment_Score"]))
                edit_internal = st.number_input("Internal Marks", 0.0, 100.0, float(selected_row["Internal_Marks"]))
                edit_hours = st.number_input("Study Hours", 0.0, 24.0, float(selected_row["Study_Hours"]))
                edit_final = st.number_input("Final Marks", 0.0, 100.0, float(selected_row["Final_Marks"]))
                edit_submit = st.form_submit_button("Save Changes")
            if edit_submit:
                updated = df.copy()
                row_index = updated[updated["Student_ID"].astype(str) == selected_id].index[0]
                updated.loc[row_index, "Attendance"] = edit_attendance
                updated.loc[row_index, "Assignment_Score"] = edit_assignment
                updated.loc[row_index, "Internal_Marks"] = edit_internal
                updated.loc[row_index, "Study_Hours"] = edit_hours
                updated.loc[row_index, "Final_Marks"] = edit_final
                save_data(updated)
                st.success("Student details updated.")
                st.rerun()
        else:
            st.info("There are no students to edit.")

    with delete_tab:
        st.markdown("### Delete Student Record")
        if len(df):
            delete_id = st.selectbox("Select Student ID to delete", df["Student_ID"].astype(str).tolist(), key="delete_id")
            confirm_delete = st.checkbox("I confirm that I want to delete this student.")
            if st.button("Delete Student", type="primary"):
                if confirm_delete:
                    updated = df[df["Student_ID"].astype(str) != delete_id].copy()
                    save_data(updated)
                    st.success("Student deleted.")
                    st.rerun()
                else:
                    st.warning("Please confirm before deleting.")
        else:
            st.info("There are no students to delete.")

    st.divider()
    st.subheader("Current Student Dataset")
    st.dataframe(df, use_container_width=True)

st.divider()
st.caption("StudentIQ | Academic Risk Prediction System | AIML Project")
