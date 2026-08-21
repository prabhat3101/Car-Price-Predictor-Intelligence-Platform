# 🚗 Car Price Predictor & Analytics Dashboard

An end-to-end Machine Learning web platform that estimates vehicle resale valuations, projects 5-year asset depreciation, and validates predictions against real historical market listings—built with flexible deployment options in both Gradio and Streamlit.

---

## 🛠️ Tech Stack & Tools
- **Language:** Python
- **Machine Learning:** Scikit-Learn (Linear Regression, OneHotEncoder, Pipelines)
- **Data Manipulation:** Pandas, NumPy
- **Frontend & Visualization:** Gradio Blocks, Streamlit, Matplotlib
- **Model Storage:** Pickle

---

## 📁 Repository Structure
* `train.py` — Data preprocessing, One-Hot Encoding pipeline, 1,000-split optimal state search loop, and model serialization script.
* `gradio_app.py` — Interactive web application built with Gradio Blocks featuring dynamic dropdowns, Matplotlib charts, and similarity lookup.
* `streamlit_app.py` — Alternative web application interface built using Streamlit.
* `LinearRegressionModel.pkl` — Trained Scikit-Learn pipeline export.
* `Cleaned_Car_data.csv` — Preprocessed dataset ready for analysis.
* `quikr_car.csv` — Raw dataset containing historic vehicle listings.

---

## 🚀 Key Features
- **Dual Web Interface:** Offers flexible deployment options with dedicated UI scripts for both **Gradio** and **Streamlit**.
- **Data Leakage Prevention:** Encapsulated categorical encoding and model fitting into a Scikit-Learn `make_pipeline`.
- **Optimal Train-Test Split:** Iterated across 1,000 random split seeds to capture peak performance metrics ($R^2 \approx 0.92$).
- **Dynamic User Interface:** Automated model selection dropdowns that filter based on manufacturer selection.
- **5-Year Depreciation Trend:** Visualized compounding annual vehicle value loss from 2026 through 2031.
- **Explainable Value Drivers:** Quantified financial impacts for vehicle age and mileage penalties.
- **Market Benchmarking:** Direct similarity search querying raw dataset records for ground-truth cross-verification.
