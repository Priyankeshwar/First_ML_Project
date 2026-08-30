""" 
Streamlit UI : call Flask for predictions
Flask holds the model. Streamlit only sends years and shows the result.
To start Flask : python flask_api/app.py
To start Streamlit : streamlit run <path_to_this_file>.py
"""
import os
import requests
import streamlit as st

FLASK_API_URL = os.environ.get("FLASK_API_URL", "http://127.0.0.1:5000")


def predict_salary(years: float) -> float:
    response = requests.post(
        f"{FLASK_API_URL}/predict",
        json={"years_of_experience": years},
        timeout=10,
    )
    payload = response.json()
    if response.status_code != 200:
        raise RuntimeError(payload.get("error", f"API Error {response.status_code}"))
    return float(payload["predicted_salary"])


def main() -> None:
    st.set_page_config(page_title="Salary Predictor")
    st.title("Salary Predictor")
    st.write("This UI does not load the model.\n" + "It sends years of experience to Flask at '/predict'.")
    st.caption(f"API: {FLASK_API_URL}")

    years = st.number_input(
        "Years of experience",
        min_value=0.0,
        max_value=50.0,
        value=8.0,
        step=1.0,
    )

    if st.button("Submit"):
        try:
            salary = predict_salary(years)
            st.success(f"Predicted Salary : ₹{salary:,.2f}")
        except requests.exceptions.ConnectionError:
            st.error("Flask is not running. In another terminal run: python flask_api/app.py")
        except requests.exceptions.Timeout:
            st.error("Request timed out. Flask took too long to respond.")
        except Exception as e:
            st.error(f"Error: {e}")


if __name__ == "__main__":
    main()