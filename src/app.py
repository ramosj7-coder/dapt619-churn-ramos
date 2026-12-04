"""Run from the repo root:  python src/app.py"""
import joblib
import pandas as pd
import gradio as gr

bundle = joblib.load("models/churn_model.joblib")
model, FEATURES = bundle["model"], bundle["features"]
SVC = ["No", "Yes", "No internet service"]


def predict(age, gender, tenure_months, contract_type, payment_method, paperless_billing,
            internet_service, phone_service, online_security, tech_support, monthly_charges):
    if age is None or not 18 <= age <= 100:
        raise gr.Error("Age must be between 18 and 100.")
    if tenure_months is None or not 0 <= tenure_months <= 72:
        raise gr.Error("Tenure must be between 0 and 72 months.")
    if monthly_charges is None or monthly_charges <= 0:
        raise gr.Error("Monthly charges must be greater than $0.")
    if internet_service == "No" and (online_security != "No internet service" or tech_support != "No internet service"):
        raise gr.Error("Customers without internet must have 'No internet service' for online security and tech support.")
    if internet_service != "No" and "No internet service" in (online_security, tech_support):
        raise gr.Error("'No internet service' only applies when Internet service is 'No'.")

    row = pd.DataFrame([{
        "age": age, "gender": gender, "tenure_months": tenure_months, "contract_type": contract_type,
        "payment_method": payment_method, "paperless_billing": paperless_billing,
        "internet_service": internet_service, "phone_service": phone_service,
        "online_security": online_security, "tech_support": tech_support,
        "monthly_charges": monthly_charges,
        "total_charges": tenure_months * monthly_charges,  # derived so staff don't have to look it up
    }])[FEATURES]
    p = model.predict_proba(row)[0, 1]
    return f"Churn probability: {p:.0%}"


demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Number(label="Age", value=45),
        gr.Dropdown(["Female", "Male"], value="Female", label="Gender"),
        gr.Number(label="Tenure (months)", value=6),
        gr.Dropdown(["Month-to-month", "One year", "Two year"], value="Month-to-month", label="Contract"),
        gr.Dropdown(["Electronic check", "Mailed check", "Credit card", "Bank transfer"],
                    value="Electronic check", label="Payment method"),
        gr.Dropdown(["Yes", "No"], value="Yes", label="Paperless billing"),
        gr.Dropdown(["Fiber optic", "DSL", "No"], value="Fiber optic", label="Internet service"),
        gr.Dropdown(["Yes", "No"], value="Yes", label="Phone service"),
        gr.Dropdown(SVC, value="No", label="Online security"),
        gr.Dropdown(SVC, value="No", label="Tech support"),
        gr.Number(label="Monthly charges ($)", value=85.0),
    ],
    outputs=gr.Textbox(label="Prediction"),
    title="Churn Risk: Retention Team",
    description="Enter a customer's details to estimate the probability that they cancel.",
)

if __name__ == "__main__":
    demo.launch()