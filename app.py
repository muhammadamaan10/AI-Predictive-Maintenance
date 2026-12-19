
import os
from datetime import datetime
from pathlib import Path
import shap
import joblib
import numpy as np
import pandas as pd
import sqlite3
import streamlit as st
import matplotlib.pyplot as plt
from sensor_simulator import get_live_sensor_data
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    RocCurveDisplay,
)
from sklearn.model_selection import train_test_split
from notifications import send_email_alert
from database import (
    save_prediction,
    get_prediction_history,
    clear_prediction_history,
)
from maintenance_tasks import (
    create_task,
    get_all_tasks,
    update_task_status,
    delete_task,
)


# ============================================================
# PAGE CONFIGURATION AND PATHS
# ============================================================

st.set_page_config(
    page_title="AI Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"

MODEL_PATH = MODEL_DIR / "xgboost_model.pkl"
THRESHOLD_PATH = MODEL_DIR / "threshold.pkl"
FEATURE_PATH = MODEL_DIR / "feature_names.pkl"
DATA_PATH = DATA_DIR / "ai4i2020.csv"


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource
def load_model():
    for path in (MODEL_PATH, THRESHOLD_PATH, FEATURE_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    model = joblib.load(MODEL_PATH)
    threshold = float(joblib.load(THRESHOLD_PATH))
    feature_names = list(joblib.load(FEATURE_PATH))

    if not 0 <= threshold <= 1:
        raise ValueError("The model threshold must be between 0 and 1.")

    if not hasattr(model, "predict_proba"):
        raise TypeError("The loaded model must support predict_proba().")

    return model, threshold, feature_names


try:
    model, threshold, feature_names = load_model()
except Exception as exc:
    st.error("The trained model could not be loaded.")
    st.exception(exc)
    st.stop()


# ============================================================
# SESSION STATE
# ============================================================

if "latest_prediction" not in st.session_state:
    st.session_state.latest_prediction = None


# ============================================================
# LIVE SENSOR CONFIGURATION
# ============================================================

if "live_sensor_enabled" not in st.session_state:
    st.session_state.live_sensor_enabled = False

if "latest_sensor_data" not in st.session_state:
    st.session_state.latest_sensor_data = None

if "last_live_prediction" not in st.session_state:
    st.session_state.last_live_prediction = None
# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_risk_level(probability):
    if probability >= threshold:
        return "HIGH"
    if probability >= 0.20:
        return "MEDIUM"
    return "LOW"


def get_health_score(probability):
    return round(100 * (1 - probability), 1)


def get_recommendations(probability, tool_wear, torque, rotational_speed):
    recommendations = []

    if probability >= 0.70:
        recommendations.append(
            "High model-estimated risk: arrange an inspection and follow site safety procedures."
        )
    elif probability >= 0.40:
        recommendations.append(
            "Moderate model-estimated risk: monitor operating conditions and review maintenance plans."
        )
    else:
        recommendations.append(
            "The model estimates relatively low risk. Continue scheduled inspections."
        )

    if tool_wear >= 200:
        recommendations.append("Tool wear is high; inspect the tool condition.")
    elif tool_wear >= 150:
        recommendations.append("Monitor tool wear closely.")

    if torque >= 60:
        recommendations.append("Review the operating conditions associated with the torque reading.")

    if rotational_speed >= 2200:
        recommendations.append("Review the operating conditions associated with rotational speed.")

    return recommendations


def create_input_data(
    machine_type,
    air_temperature,
    process_temperature,
    rotational_speed,
    torque,
    tool_wear,
):
    raw = {
        "Air temperature [K]": air_temperature,
        "Process temperature [K]": process_temperature,
        "Rotational speed [rpm]": rotational_speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear,
        "Type_H": int(machine_type == "H"),
        "Type_L": int(machine_type == "L"),
        "Type_M": int(machine_type == "M"),
    }

    return pd.DataFrame([raw])


def prepare_model_input(input_data):
    # Match the exact feature order used when the model was trained.
    final_input = pd.DataFrame(0, index=[0], columns=feature_names)

    for column in input_data.columns:
        if column in final_input.columns:
            final_input[column] = input_data[column].values

    return final_input


# ============================================================
# EXPLAINABLE AI (SHAP)
# ============================================================

@st.cache_resource
def load_shap_explainer():
    """
    Create a SHAP TreeExplainer for the loaded tree-based model.
    The default output for binary XGBoost models is commonly
    the raw model output (log-odds), not probability.
    """
    return shap.TreeExplainer(model)


def get_shap_explanation(input_data):
    """
    Explain one prediction using SHAP.

    Positive SHAP values push the model output toward class 1
    (machine failure); negative values push it away from class 1.

    For the usual binary XGBoost configuration, these contributions
    are in raw log-odds space, not percentage points.
    """
    final_input = prepare_model_input(input_data)
    explainer = load_shap_explainer()

    shap_output = explainer.shap_values(final_input)

    # Handle SHAP versions that return a list for each class.
    if isinstance(shap_output, list):
        if len(shap_output) > 1:
            values = np.asarray(shap_output[1])
        else:
            values = np.asarray(shap_output[0])
    else:
        values = np.asarray(shap_output)

        # Handle output shaped as (samples, features, classes).
        if values.ndim == 3:
            values = values[0, :, 1] if values.shape[-1] > 1 else values[0, :, 0]
        elif values.ndim == 2:
            values = values[0]
        elif values.ndim != 1:
            raise ValueError(
                f"Unexpected SHAP output shape: {values.shape}"
            )

    if len(values) != len(feature_names):
        raise ValueError(
            "SHAP values do not match the model feature names."
        )

    explanation_df = pd.DataFrame({
        "Feature": feature_names,
        "Input Value": final_input.iloc[0].to_numpy(),
        "SHAP Contribution": values,
    })

    explanation_df["Effect"] = np.where(
        explanation_df["SHAP Contribution"] > 0,
        "Pushes toward failure",
        np.where(
            explanation_df["SHAP Contribution"] < 0,
            "Pushes away from failure",
            "No directional contribution",
        ),
    )

    explanation_df["Absolute Contribution"] = (
        explanation_df["SHAP Contribution"].abs()
    )

    explanation_df = explanation_df.sort_values(
        "Absolute Contribution",
        ascending=False,
    ).reset_index(drop=True)

    return explanation_df


# ============================================================
# MODEL EVALUATION
# ============================================================

@st.cache_data
def load_evaluation_data():
    """Load labelled AI4I data and create a held-out test set."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    target_column = "Machine failure"

    if target_column not in df.columns:
        raise ValueError(
            f"Required target column '{target_column}' is missing."
        )

    # Use only features that the saved model expects.
    # Drop identifiers and target-related columns not used as inputs.
    feature_df = df.drop(
        columns=[
            "UDI",
            "Product ID",
            "Machine failure",
            "TWF",
            "HDF",
            "PWF",
            "OSF",
            "RNF",
        ],
        errors="ignore",
    )

    # Match the input encoding used by the application.
    if "Type" in feature_df.columns:
        feature_df = pd.get_dummies(
            feature_df,
            columns=["Type"],
            prefix="Type",
            dtype=int,
        )

    X = feature_df.reindex(
        columns=feature_names,
        fill_value=0,
    )

    y = pd.to_numeric(
        df[target_column],
        errors="raise",
    ).astype(int)

    if not set(y.unique()).issubset({0, 1}):
        raise ValueError("Failure labels must be binary (0 or 1).")

    if y.nunique() != 2:
        raise ValueError(
            "Evaluation requires both failure and non-failure examples."
        )

    # Reproducible stratified holdout.
    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    return X_test, y_test


def evaluate_saved_model():
    """Calculate metrics using the saved model and saved threshold."""

    X_test, y_test = load_evaluation_data()

    probabilities_all = model.predict_proba(X_test)
    classes = list(model.classes_)

    if 1 not in classes or 0 not in classes:
        raise ValueError(
            "The saved model must support both binary classes 0 and 1."
        )

    positive_index = classes.index(1)
    probabilities = probabilities_all[:, positive_index]

    predictions = (probabilities >= threshold).astype(int)

    metrics = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1-score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_test, probabilities),
    }

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    )

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["No Failure", "Failure"],
        output_dict=True,
        zero_division=0,
    )

    return metrics, cm, report, y_test, probabilities, predictions

def run_prediction(
    machine_type,
    air_temperature,
    process_temperature,
    rotational_speed,
    torque,
    tool_wear,
):
    input_data = create_input_data(
        machine_type,
        air_temperature,
        process_temperature,
        rotational_speed,
        torque,
        tool_wear,
    )
    final_input = prepare_model_input(input_data)

    probabilities = model.predict_proba(final_input)
    classes = list(getattr(model, "classes_", [0, 1]))

    if 1 not in classes:
        raise ValueError("The trained model has no positive failure class (1).")

    probability = float(probabilities[0][classes.index(1)])
    prediction = int(probability >= threshold)
    risk = get_risk_level(probability)
    health_score = get_health_score(probability)

    recommendations = get_recommendations(
        probability, tool_wear, torque, rotational_speed
    )

    return (
        probability,
        prediction,
        risk,
        health_score,
        recommendations,
    )


def add_kpi_card(column, label, value, help_text=None):
    """Display a consistent KPI card using Streamlit's native metric."""
    with column:
        st.metric(label=label, value=value, help=help_text)


def load_history_df():
    records = get_prediction_history()

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records)

    # Ensure numeric fields have consistent types.
    numeric_columns = [
        "air_temperature", "process_temperature",
        "rotational_speed", "torque", "tool_wear",
        "failure_probability", "prediction", "health_score",
    ]
    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def make_display_history(df):
    if df.empty:
        return df

    display_df = df.copy()

    rename_map = {
        "id": "Record ID",
        "timestamp": "Timestamp",
        "machine_id": "Machine ID",
        "machine_type": "Machine Type",
        "air_temperature": "Air Temperature (K)",
        "process_temperature": "Process Temperature (K)",
        "rotational_speed": "Rotational Speed (rpm)",
        "torque": "Torque (Nm)",
        "tool_wear": "Tool Wear (min)",
        "failure_probability": "Failure Probability (%)",
        "prediction": "Prediction",
        "risk_level": "Risk Level",
        "health_score": "Health Indicator",
    }

    display_df = display_df.rename(columns=rename_map)

    if "Failure Probability (%)" in display_df.columns:
        display_df["Failure Probability (%)"] = (
            display_df["Failure Probability (%)"] * 100
        ).round(2)

    if "Prediction" in display_df.columns:
        display_df["Prediction"] = display_df["Prediction"].map(
            {0: "No failure predicted", 1: "Failure risk predicted"}
        ).fillna(display_df["Prediction"].astype(str))

    return display_df


def verify_sqlite_database(db_path, required_tables):
    """Verify that a SQLite database exists and has required tables."""
    path = Path(db_path)

    if not path.exists():
        return False, f"Database file not found: {path}"

    try:
        with sqlite3.connect(path) as conn:
            rows = conn.execute("""
                SELECT name
                FROM sqlite_master
                WHERE type = 'table'
            """).fetchall()

            existing_tables = {row[0] for row in rows}
            missing = set(required_tables) - existing_tables

            if missing:
                return False, f"Missing tables: {', '.join(sorted(missing))}"

        return True, "Database connection and table verification successful."

    except sqlite3.Error as exc:
        return False, f"SQLite verification failed: {exc}"

# ============================================================
# HEADER
# ============================================================

st.title("⚙️ AI Predictive Maintenance & Equipment Health System")
st.markdown(
    """
    Estimate equipment failure risk from operating conditions,
    review maintenance recommendations, and explore saved prediction history.

    **Important:** Predictions are model estimates, not guarantees of failure
    or a substitute for qualified inspection and maintenance procedures.
    """
)
st.divider()


# ============================================================
# SIDEBAR: INPUTS
# ============================================================

st.sidebar.title("⚙️ Machine Parameters")

machine_id = st.sidebar.text_input(
    "Machine ID", value="MACHINE-001"
).strip()

machine_type = st.sidebar.selectbox(
    "Machine Type", ["L", "M", "H"],
    help="Machine category encoded by the training data."
)

air_temperature = st.sidebar.number_input(
    "Air Temperature [K]", min_value=250.0, max_value=350.0,
    value=300.0, step=0.1,
)

process_temperature = st.sidebar.number_input(
    "Process Temperature [K]", min_value=250.0, max_value=400.0,
    value=310.0, step=0.1,
)

rotational_speed = st.sidebar.number_input(
    "Rotational Speed [rpm]", min_value=500, max_value=3000,
    value=1500, step=10,
)

torque = st.sidebar.number_input(
    "Torque [Nm]", min_value=0.0, max_value=100.0,
    value=40.0, step=0.5,
)

tool_wear = st.sidebar.number_input(
    "Tool Wear [min]", min_value=0, max_value=300,
    value=100, step=1,
)

st.sidebar.caption(f"Model decision threshold: {threshold:.3f}")
predict_button = st.sidebar.button(
    "🔍 Predict Machine Failure", use_container_width=True
)


# ============================================================
# RUN AND SAVE A PREDICTION — ONLY ONE INSERT
# ============================================================

if predict_button:
    if not machine_id:
        st.sidebar.error("Please enter a Machine ID.")
    elif process_temperature < air_temperature:
        st.sidebar.error(
            "Process temperature is lower than air temperature. "
            "Check the readings before predicting."
        )
    else:
        try:
            (
                probability,
                prediction,
                risk,
                health_score,
                recommendations,
            ) = run_prediction(
                machine_type,
                air_temperature,
                process_temperature,
                rotational_speed,
                torque,
                tool_wear,
            )

            
            # Generate the SHAP explanation for this input.
            xai_explanation = None

            try:
                xai_input = create_input_data(
                    machine_type,
                    air_temperature,
                    process_temperature,
                    rotational_speed,
                    torque,
                    tool_wear,
                )

                xai_df = get_shap_explanation(xai_input)
                xai_explanation = xai_df.to_dict(orient="records")

            except Exception as xai_error:
                # A SHAP error should not prevent saving the prediction.
                st.warning(
                    f"Prediction succeeded, but its SHAP explanation "
                    f"could not be generated: {xai_error}"
                )

            timestamp = datetime.now().astimezone().isoformat(
                timespec="seconds"
            )

            record = {
                "timestamp": timestamp,
                "machine_id": machine_id,
                "machine_type": machine_type,
                "air_temperature": float(air_temperature),
                "process_temperature": float(process_temperature),
                "rotational_speed": float(rotational_speed),
                "torque": float(torque),
                "tool_wear": float(tool_wear),
                "failure_probability": float(probability),
                "prediction": int(prediction),
                "risk_level": risk,
                "health_score": float(health_score),
            }

            # The ONLY save_prediction() call for this button click.
            save_prediction(record)

          
            st.session_state.latest_prediction = {
                **record,
                "probability": probability,
                "risk": risk,
                "recommendations": recommendations,
                "xai_explanation": xai_explanation,
            }

            # Send an email only for HIGH-risk predictions.
            if risk == "HIGH":
                with st.spinner("Sending high-risk notification..."):
                    sent, message = send_email_alert(
                        machine_id=machine_id,
                        probability=probability,
                        risk=risk,
                        recommendations=recommendations,
                    )

                if sent:
                    st.success(message)
                else:
                    st.warning(
                        f"Prediction was saved, but notification status: {message}"
                    )
            else:
                st.info(
                    f"No email sent because the current risk level is {risk}."
                )

            st.success("Prediction completed and saved.")

        except Exception as exc:
            st.error("The prediction could not be completed or saved.")
            st.exception(exc)


# ============================================================
# LOAD HISTORY FROM SQLITE
# ============================================================

try:
    history_df = load_history_df()
except Exception as exc:
    st.error("Could not read prediction history from the database.")
    st.exception(exc)
    st.stop()


# ============================================================
# TABS
# ============================================================

tab_dashboard, tab_prediction, tab_analytics, tab_history, tab_evaluation,tab_live_sensor,tab_maintenance,tab_database  = st.tabs(
    [
        "🏠 Dashboard",
        "🔮 Prediction",
        "📊 Analytics",
        "📋 History & Reports",
        "🧪 Model Evaluation",
        "📡 Live Sensors",
        "🛠️ Maintenance Tasks",
        "🗄️ Database Verification",
    ]
)


# ============================================================
# DATABASE VERIFICATION
# ============================================================

with tab_database:
    st.subheader("🗄️ Database Integration Verification")

    st.markdown(
        "Check SQLite connectivity, required tables, "
        "and prediction history."
    )

    if st.button(
        "Run Database Verification",
        use_container_width=True,
    ):
        # Use the actual database path configured by database.py.
        prediction_db = DATA_DIR / "predictions.db"
        task_db = DATA_DIR / "maintenance_tasks.db"

        checks = [
            (
                "Prediction Database",
                prediction_db,
                ["predictions"],
            ),
            (
                "Maintenance Task Database",
                task_db,
                ["maintenance_tasks"],
            ),
        ]

        for label, db_path, required_tables in checks:
            st.markdown(f"### {label}")

            ok, message = verify_sqlite_database(
                db_path,
                required_tables,
            )

            if ok:
                st.success(message)
            else:
                st.error(message)

            st.caption(f"Configured path: {db_path}")

        try:
            records = get_prediction_history()
            st.metric("Saved Prediction Records", len(records))
            st.success("Prediction history can be read.")
        except Exception as exc:
            st.error("Could not retrieve prediction history.")
            st.exception(exc)

        try:
            tasks = get_all_tasks()
            st.metric("Saved Maintenance Tasks", len(tasks))
            st.success("Maintenance tasks can be read.")
        except Exception as exc:
            st.error("Could not retrieve maintenance tasks.")
            st.exception(exc)



# ============================================================
# DASHBOARD: KPI CARDS
# ============================================================

with tab_dashboard:
    st.subheader("📊 Predictive Maintenance Control Center")

    if history_df.empty:
        total_predictions = 0
        high_risk_count = 0
        medium_risk_count = 0
        low_risk_count = 0
        average_probability = 0.0
        average_health = 0.0
        unique_machines = 0
    else:
        total_predictions = len(history_df)
        high_risk_count = int((history_df["risk_level"] == "HIGH").sum())
        medium_risk_count = int((history_df["risk_level"] == "MEDIUM").sum())
        low_risk_count = int((history_df["risk_level"] == "LOW").sum())
        average_probability = float(history_df["failure_probability"].mean() * 100)
        average_health = float(history_df["health_score"].mean())
        unique_machines = int(history_df["machine_id"].nunique())

    # Advanced KPI cards
    row1 = st.columns(4)
    add_kpi_card(row1[0], "Total Predictions", f"{total_predictions:,}")
    add_kpi_card(row1[1], "High-Risk Predictions", f"{high_risk_count:,}")
    add_kpi_card(row1[2], "Average Failure Probability", f"{average_probability:.2f}%")
    add_kpi_card(row1[3], "Average Health Indicator", f"{average_health:.1f}/100")

    row2 = st.columns(3)
    add_kpi_card(row2[0], "Medium-Risk Predictions", f"{medium_risk_count:,}")
    add_kpi_card(row2[1], "Low-Risk Predictions", f"{low_risk_count:,}")
    add_kpi_card(row2[2], "Machines in History", f"{unique_machines:,}")

    st.caption(
        "KPIs summarize saved prediction records. They do not represent "
        "confirmed real-world failures unless outcomes are separately recorded."
    )
    st.divider()

    latest = st.session_state.latest_prediction

    if latest:
        st.subheader("🚨 Latest Assessment")
        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Machine", latest["machine_id"])
        c2.metric("Failure Probability", f"{latest['probability'] * 100:.2f}%")
        c3.metric("Risk Level", latest["risk"])
        c4.metric("Health Indicator", f"{latest['health_score']:.1f}/100")

        if latest["risk"] == "HIGH":
            st.error(
                f"🚨 HIGH RISK ALERT | Machine: {latest['machine_id']} | "
                f"Estimated failure probability: "
                f"{latest['probability'] * 100:.2f}%"
            )
            st.warning(
                "Arrange an inspection and follow site safety procedures."
            )

        elif latest["risk"] == "MEDIUM":
            st.warning(
                "⚠️ MEDIUM RISK | Continue close monitoring and review "
                "the maintenance plan."
            )

        else:
            st.success(
                "✅ LOW RISK | The model estimates relatively low failure risk."
            )

        st.subheader("🔧 Suggested Maintenance Actions")
        for item in latest["recommendations"]:
            st.write(f"- {item}")
    else:
        st.info("Enter machine conditions in the sidebar and run a prediction.")

    if not history_df.empty:
        st.subheader("Recent Saved Predictions")
        recent = make_display_history(history_df.head(10))
        st.dataframe(recent, use_container_width=True, hide_index=True)


# ============================================================
# PREDICTION DETAILS
# ============================================================

with tab_prediction:
    st.subheader("🔮 Latest Machine Prediction")

    latest = st.session_state.latest_prediction

    if latest is None:
        st.info("Make a prediction from the sidebar to see details here.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Failure Probability", f"{latest['probability'] * 100:.2f}%")
        c2.metric("Risk Level", latest["risk"])
        c3.metric("Health Indicator", f"{latest['health_score']:.1f}/100")

        st.progress(float(np.clip(latest["probability"], 0.0, 1.0)))
        st.caption("Failure probability is the model's estimated probability, not a certainty.")

        if latest["prediction"] == 1:
            st.error("⚠️ The model classified this input as failure risk.")
        else:
            st.success("✅ The model did not classify this input as failure risk.")

        st.subheader("Operating Conditions")
        condition_df = pd.DataFrame({
            "Parameter": [
                "Machine Type", "Air Temperature (K)", "Process Temperature (K)",
                "Rotational Speed (rpm)", "Torque (Nm)", "Tool Wear (min)",
            ],
            "Value": [
                latest["machine_type"], latest["air_temperature"],
                latest["process_temperature"], latest["rotational_speed"],
                latest["torque"], latest["tool_wear"],
            ],
        })
        st.dataframe(condition_df, use_container_width=True, hide_index=True)

        st.subheader("Maintenance Recommendations")
        for item in latest["recommendations"]:
            st.write(f"- {item}")

        
        # ====================================================
        # EXPLAINABLE AI: WHY DID THE MODEL MAKE THIS PREDICTION?
        # ====================================================

        st.divider()
        st.subheader("🧠 Explainable AI — SHAP Analysis")

        st.markdown(
            """
            SHAP shows how individual model features influence the
            model output for this prediction.

            - **Positive contribution:** pushes the output toward
              the failure class.
            - **Negative contribution:** pushes the output away
              from the failure class.

            Contributions are shown in the model's raw output
            space, typically log-odds for binary XGBoost models.
            They are not percentages or causal explanations.
            """
        )

        xai_records = latest.get("xai_explanation")

        if xai_records:
            xai_df = pd.DataFrame(xai_records)

            # Show the most influential features first.
            top_features = xai_df.head(10).copy()

            st.markdown("**Top 10 influential features**")

            chart_df = top_features.set_index("Feature")[
                ["SHAP Contribution"]
            ]

            st.bar_chart(
                chart_df,
                horizontal=True,
            )

            st.markdown("**Feature-by-feature explanation**")

            display_xai = xai_df[
                [
                    "Feature",
                    "Input Value",
                    "SHAP Contribution",
                    "Effect",
                ]
            ].copy()

            display_xai["SHAP Contribution"] = (
                display_xai["SHAP Contribution"].round(5)
            )

            st.dataframe(
                display_xai,
                use_container_width=True,
                hide_index=True,
            )

            strongest = xai_df.head(3)

            st.markdown("**Main factors influencing this prediction**")

            for _, item in strongest.iterrows():
                direction = (
                    "toward failure"
                    if item["SHAP Contribution"] > 0
                    else "away from failure"
                    if item["SHAP Contribution"] < 0
                    else "with no directional contribution"
                )

                st.write(
                    f"- **{item['Feature']}** "
                    f"(input: {item['Input Value']}): "
                    f"{direction}; SHAP contribution = "
                    f"{item['SHAP Contribution']:.5f}."
                )

        else:
            st.info(
                "A SHAP explanation is unavailable for this prediction. "
                "The prediction itself may still be valid."
            )

        report = f"""AI PREDICTIVE MAINTENANCE REPORT
Generated: {latest['timestamp']}
Machine ID: {latest['machine_id']}
Machine Type: {latest['machine_type']}

OPERATING CONDITIONS
Air Temperature: {latest['air_temperature']} K
Process Temperature: {latest['process_temperature']} K
Rotational Speed: {latest['rotational_speed']} rpm
Torque: {latest['torque']} Nm
Tool Wear: {latest['tool_wear']} min

MODEL OUTPUT
Failure Probability: {latest['probability'] * 100:.2f}%
Prediction: {'Failure risk predicted' if latest['prediction'] == 1 else 'No failure risk predicted'}
Risk Level: {latest['risk']}
Health Indicator: {latest['health_score']:.1f}/100
Decision Threshold: {threshold:.4f}

RECOMMENDATIONS
""" + "\n".join(f"- {item}" for item in latest["recommendations"]) + """

Note: The model output is an estimate and should be reviewed alongside
equipment inspections, sensor quality, and maintenance procedures.
"""

        # Add Explainable AI results to the downloadable report.
        report += "\n\nEXPLAINABLE AI (SHAP) ANALYSIS\n"

        xai_records = latest.get("xai_explanation")

        if xai_records:
            xai_df = pd.DataFrame(xai_records)

            for _, item in xai_df.head(10).iterrows():
                report += (
                    f"\n{item['Feature']}: "
                    f"input={item['Input Value']}, "
                    f"SHAP={item['SHAP Contribution']:.5f}, "
                    f"effect={item['Effect']}"
                )
        else:
            report += "\nSHAP explanation was unavailable."

        report += (
            "\n\nSHAP values explain model output, typically log-odds "
            "for binary XGBoost. They are not percentages or proof "
            "of causation.\n"
        )

        st.download_button(
            "📄 Download Latest Report",
            data=report,
            file_name=f"{latest['machine_id']}_maintenance_report.txt",
            mime="text/plain",
            use_container_width=True,
        )


# ============================================================
# ANALYTICS
# ============================================================

with tab_analytics:
    st.subheader("📈 Prediction Analytics")

    if history_df.empty:
        st.info("Save at least one prediction to see history analytics.")
    else:
        risk_order = ["LOW", "MEDIUM", "HIGH"]
        risk_counts = (
            history_df["risk_level"]
            .value_counts()
            .reindex(risk_order, fill_value=0)
        )

        left, right = st.columns(2)

        with left:
            st.markdown("**Risk-Level Distribution**")
            st.bar_chart(risk_counts)

        with right:
            st.markdown("**Average Probability by Machine**")
            machine_summary = (
                history_df.groupby("machine_id")["failure_probability"]
                .mean()
                .mul(100)
                .sort_values(ascending=False)
                .head(15)
            )
            st.bar_chart(machine_summary)

        st.markdown("**Failure Probability Over Time**")
        chart_df = history_df.copy()
        chart_df["timestamp"] = pd.to_datetime(
        chart_df["timestamp"],
            errors="coerce",
             utc=True
        )

# Remove invalid timestamps
        chart_df = chart_df.dropna(subset=["timestamp"])

# Convert to timezone-naive datetime for chart compatibility
        chart_df["timestamp"] = chart_df["timestamp"].dt.tz_convert(None)
        chart_df = chart_df.dropna(subset=["timestamp"]).sort_values("timestamp")

        if not chart_df.empty:
            chart_df = chart_df.set_index("timestamp")
            chart_df["Failure Probability (%)"] = (
                chart_df["failure_probability"] * 100
            )
            st.line_chart(chart_df["Failure Probability (%)"])

        st.markdown("**Operating-Condition Summary**")
        numeric_fields = [
            "air_temperature", "process_temperature",
            "rotational_speed", "torque", "tool_wear",
            "failure_probability", "health_score",
        ]
        st.dataframe(
            history_df[numeric_fields].describe().T,
            use_container_width=True,
        )

    st.divider()
    st.subheader("📚 Training Dataset Overview")

    if DATA_PATH.exists():
        try:
            dataset = pd.read_csv(DATA_PATH)
            d1, d2, d3 = st.columns(3)
            d1.metric("Dataset Rows", f"{len(dataset):,}")
            d2.metric("Dataset Columns", f"{len(dataset.columns):,}")

            if "Machine failure" in dataset.columns:
                failures = int(dataset["Machine failure"].sum())
                failure_rate = float(dataset["Machine failure"].mean() * 100)
                d3.metric("Recorded Failure Rate", f"{failure_rate:.2f}%")
                st.caption(f"Rows labelled as failure: {failures:,}")
            else:
                d3.metric("Failure Labels", "Not found")

            st.dataframe(dataset.describe(include="all").T, use_container_width=True)
        except Exception as exc:
            st.warning(f"Could not read the dataset: {exc}")
    else:
        st.info("Dataset not found at data/ai4i2020.csv.")


# ============================================================
# HISTORY, FILTERS, AND EXPORTS
# ============================================================

with tab_history:
    st.subheader("📋 Saved Prediction History")

    if history_df.empty:
        st.info("No saved predictions yet.")
    else:
        f1, f2 = st.columns(2)

        machine_options = sorted(
            history_df["machine_id"].dropna().astype(str).unique().tolist()
        )
        selected_machines = f1.multiselect(
            "Filter by Machine ID",
            options=machine_options,
            default=machine_options,
        )

        selected_risks = f2.multiselect(
            "Filter by Risk Level",
            options=["HIGH", "MEDIUM", "LOW"],
            default=["HIGH", "MEDIUM", "LOW"],
        )

        filtered_df = history_df[
            history_df["machine_id"].astype(str).isin(selected_machines)
            & history_df["risk_level"].isin(selected_risks)
        ].copy()

        st.caption(f"Showing {len(filtered_df):,} of {len(history_df):,} records.")

        st.dataframe(
            make_display_history(filtered_df),
            use_container_width=True,
            hide_index=True,
        )

        csv_bytes = make_display_history(filtered_df).to_csv(index=False).encode("utf-8")

        st.download_button(
            "📥 Download Filtered History (CSV)",
            data=csv_bytes,
            file_name="prediction_history.csv",
            mime="text/csv",
            use_container_width=True,
        )

        st.divider()
        st.subheader("⚠️ Clear Database History")

        confirm_clear = st.checkbox(
            "I understand this permanently deletes all saved prediction records."
        )

        if st.button(
            "🗑️ Delete All Prediction History",
            type="secondary",
            disabled=not confirm_clear,
        ):
            try:
                clear_prediction_history()
                st.session_state.latest_prediction = None
                st.success("Prediction history deleted.")
                st.rerun()
            except Exception as exc:
                st.error("Could not clear history.")
                st.exception(exc)


# ============================================================
# LIVE SENSOR MONITORING
# ============================================================

with tab_live_sensor:
    st.subheader("📡 Live Machine Sensor Monitoring")
    st.caption(
        "Demo mode: simulated readings refresh every 3 seconds. "
        "No physical sensor is connected yet."
    )

    @st.fragment(run_every="3s")
    def live_sensor_monitor():

        sensor_data = get_live_sensor_data()

        (
            probability,
            prediction,
            risk,
            health_score,
            recommendations,
        ) = run_prediction(
            sensor_data["machine_type"],
            sensor_data["air_temperature"],
            sensor_data["process_temperature"],
            sensor_data["rotational_speed"],
            sensor_data["torque"],
            sensor_data["tool_wear"],
        )

        # Store the latest live assessment.
        live_result = {
            **sensor_data,
            "probability": probability,
            "prediction": prediction,
            "risk": risk,
            "health_score": health_score,
            "recommendations": recommendations,
        }

        st.session_state.last_live_prediction = live_result

        st.markdown("### Latest Sensor Readings")

        st.caption(
            f"Machine: {sensor_data['machine_id']} | "
            f"Reading time: {sensor_data['timestamp']}"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Air Temperature",
            f"{sensor_data['air_temperature']:.2f} K",
        )
        c2.metric(
            "Process Temperature",
            f"{sensor_data['process_temperature']:.2f} K",
        )
        c3.metric(
            "Rotational Speed",
            f"{sensor_data['rotational_speed']} rpm",
        )

        c4, c5, c6 = st.columns(3)

        c4.metric("Torque", f"{sensor_data['torque']:.2f} Nm")
        c5.metric("Tool Wear", f"{sensor_data['tool_wear']} min")
        c6.metric("Machine Type", sensor_data["machine_type"])

        st.divider()
        st.markdown("### Live AI Prediction")

        p1, p2, p3 = st.columns(3)

        p1.metric(
            "Failure Probability",
            f"{probability * 100:.2f}%",
        )
        p2.metric("Risk Level", risk)
        p3.metric("Health Indicator", f"{health_score:.1f}/100")

        st.progress(float(np.clip(probability, 0.0, 1.0)))

        if risk == "HIGH":
            st.error("High model-estimated risk. Inspect the machine.")
        elif risk == "MEDIUM":
            st.warning("Moderate model-estimated risk. Monitor the machine.")
        else:
            st.success("The model estimates relatively low failure risk.")

        st.markdown("### Maintenance Recommendations")

        for recommendation in recommendations:
            st.write(f"- {recommendation}")

        st.caption(
            "Each refresh runs a new prediction. Simulated readings and "
            "predictions are not evidence of actual machine failure."
        )

        # Save only when explicitly requested, not on every refresh.
        if st.button(
            "💾 Save This Live Prediction",
            key="save_live_prediction",
            use_container_width=True,
        ):
            record = {
                "timestamp": sensor_data["timestamp"],
                "machine_id": sensor_data["machine_id"],
                "machine_type": sensor_data["machine_type"],
                "air_temperature": float(sensor_data["air_temperature"]),
                "process_temperature": float(sensor_data["process_temperature"]),
                "rotational_speed": float(sensor_data["rotational_speed"]),
                "torque": float(sensor_data["torque"]),
                "tool_wear": float(sensor_data["tool_wear"]),
                "failure_probability": float(probability),
                "prediction": int(prediction),
                "risk_level": risk,
                "health_score": float(health_score),
            }

            save_prediction(record)
            st.success("Live prediction saved to database.")

    live_sensor_monitor()

# ============================================================
# MODEL INFORMATION
# ============================================================

st.divider()
st.subheader("🤖 Model Information")

m1, m2, m3 = st.columns(3)
m1.metric("Model", "XGBoost")
m2.metric("Decision Threshold", f"{threshold:.4f}")
m3.metric("Input Features", str(len(feature_names)))

with st.expander("View expected model feature names"):
    st.write(feature_names)

st.caption(
    "AI Predictive Maintenance | Validate predictions against real equipment outcomes "
    "before using this application for operational decisions."
)


# ============================================================
# MODEL EVALUATION TAB
# ============================================================

with tab_evaluation:
    st.subheader("🧪 XGBoost Model Evaluation")

    st.markdown(
        """
        This evaluation uses labelled data held out from the AI4I
        dataset. The saved XGBoost model and its existing decision
        threshold are used without retraining.
        """
    )

    st.caption(
        f"Decision threshold used: {threshold:.4f}"
    )

    if st.button(
        "Run Model Evaluation",
        key="run_model_evaluation",
        use_container_width=True,
    ):
        try:
            (
                metrics,
                cm,
                report,
                y_test,
                probabilities,
                predictions,
            ) = evaluate_saved_model()

            st.session_state["evaluation_results"] = {
                "metrics": metrics,
                "cm": cm,
                "report": report,
                "y_test": y_test.tolist(),
                "probabilities": probabilities.tolist(),
                "predictions": predictions.tolist(),
            }

        except Exception as exc:
            st.error("Model evaluation failed.")
            st.exception(exc)

    results = st.session_state.get("evaluation_results")

    if results:
        metrics = results["metrics"]

        st.divider()
        st.subheader("Performance Metrics")

        c1, c2, c3, c4, c5 = st.columns(5)

        c1.metric("Accuracy", f"{metrics['Accuracy']:.2%}")
        c2.metric("Precision", f"{metrics['Precision']:.2%}")
        c3.metric("Recall", f"{metrics['Recall']:.2%}")
        c4.metric("F1-score", f"{metrics['F1-score']:.2%}")
        c5.metric("ROC-AUC", f"{metrics['ROC-AUC']:.3f}")

        st.caption(
            "These metrics describe this evaluation split, not "
            "guaranteed performance on future machines."
        )

        st.divider()
        st.subheader("Confusion Matrix")

        cm = np.array(results["cm"])

        confusion_df = pd.DataFrame(
            cm,
            index=["Actual: No Failure", "Actual: Failure"],
            columns=["Predicted: No Failure", "Predicted: Failure"],
        )

        st.dataframe(
            confusion_df,
            use_container_width=True,
        )

        tn, fp, fn, tp = cm.ravel()

        a, b, c, d = st.columns(4)
        a.metric("True Negatives", int(tn))
        b.metric("False Positives", int(fp))
        c.metric("False Negatives", int(fn))
        d.metric("True Positives", int(tp))

        st.warning(
            "False negatives are particularly important in predictive "
            "maintenance because a real failure may be missed. "
            "Review recall alongside precision and the operating threshold."
        )

        st.divider()
        st.subheader("ROC Curve")

        y_test = np.array(results["y_test"])
        probabilities = np.array(results["probabilities"])

        fig, ax = plt.subplots(figsize=(7, 5))

        RocCurveDisplay.from_predictions(
            y_test,
            probabilities,
            ax=ax,
            name="XGBoost",
        )

        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            color="gray",
            label="Random classifier",
        )

        ax.set_title("ROC Curve — Machine Failure")
        ax.grid(alpha=0.25)
        ax.legend()

        st.pyplot(fig)
        plt.close(fig)

        st.divider()
        st.subheader("Classification Report")

        report_df = pd.DataFrame(
            results["report"]
        ).T

        st.dataframe(
            report_df.round(4),
            use_container_width=True,
        )

        st.download_button(
            "Download Evaluation Metrics (CSV)",
            data=pd.DataFrame(
                [metrics]
            ).to_csv(index=False).encode("utf-8"),
            file_name="model_evaluation_metrics.csv",
            mime="text/csv",
            use_container_width=True,
        )

    else:
        st.info(
            "Click 'Run Model Evaluation' to calculate your model's "
            "performance metrics."
        )


# ============================================================
# MAINTENANCE TASK MANAGEMENT
# ============================================================

with tab_maintenance:
    st.subheader("🛠️ Maintenance Task Management")
    st.caption(
        "Create, assign, prioritize, and track machine maintenance work."
    )

    latest = st.session_state.get("latest_prediction")

    st.markdown("### Create a Maintenance Task")

    # Prefill task details from the latest prediction when available.
    default_machine = (
        latest["machine_id"] if latest else "MACHINE-001"
    )
    default_priority = (
        "High"
        if latest and latest["risk"] == "HIGH"
        else "Medium"
        if latest and latest["risk"] == "MEDIUM"
        else "Low"
    )

    with st.form("create_maintenance_task"):
        task_machine = st.text_input(
            "Machine ID",
            value=default_machine,
        ).strip()

        task_title = st.text_input(
            "Task Title",
            value=(
                "Inspect machine - HIGH risk"
                if latest and latest["risk"] == "HIGH"
                else "Routine machine inspection"
            ),
        )

        task_description = st.text_area(
            "Task Description",
            value=(
                f"Latest estimated failure probability: "
                f"{latest['probability'] * 100:.2f}%. "
                "Inspect the machine and verify its condition."
                if latest
                else "Inspect machine condition and review sensor readings."
            ),
        )

        task_priority = st.selectbox(
            "Priority",
            ["High", "Medium", "Low"],
            index=["High", "Medium", "Low"].index(default_priority),
        )

        assigned_to = st.text_input(
            "Assigned Technician",
            placeholder="Enter technician name",
        )

        due_date = st.date_input(
            "Due Date",
            min_value=datetime.now().date(),
        )

        submitted = st.form_submit_button(
            "➕ Create Maintenance Task",
            use_container_width=True,
        )

        if submitted:
            if not task_machine:
                st.error("Please enter a Machine ID.")
            elif not task_title.strip():
                st.error("Please enter a task title.")
            else:
                try:
                    create_task(
                        machine_id=task_machine,
                        task_title=task_title.strip(),
                        description=task_description.strip(),
                        priority=task_priority,
                        assigned_to=assigned_to.strip(),
                        due_date=due_date.isoformat(),
                    )
                    st.success("Maintenance task created successfully.")
                    st.rerun()
                except Exception as exc:
                    st.error("Could not create the maintenance task.")
                    st.exception(exc)

    st.divider()
    st.markdown("### Maintenance Task Overview")

    try:
        tasks = get_all_tasks()
        tasks_df = pd.DataFrame(tasks)

        if tasks_df.empty:
            st.info("No maintenance tasks have been created yet.")
        else:
            total = len(tasks_df)
            pending = int((tasks_df["status"] == "Pending").sum())
            in_progress = int(
                (tasks_df["status"] == "In Progress").sum()
            )
            completed = int(
                (tasks_df["status"] == "Completed").sum()
            )

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Total Tasks", total)
            k2.metric("Pending", pending)
            k3.metric("In Progress", in_progress)
            k4.metric("Completed", completed)

            st.dataframe(
                tasks_df,
                use_container_width=True,
                hide_index=True,
            )

            st.divider()
            st.markdown("### Update or Delete a Task")

            task_ids = tasks_df["id"].astype(int).tolist()

            selected_id = st.selectbox(
                "Select Task ID",
                task_ids,
                key="maintenance_selected_task",
            )

            selected_task = tasks_df[
                tasks_df["id"] == selected_id
            ].iloc[0]

            st.write(
                f"**Machine:** {selected_task['machine_id']}  \n"
                f"**Task:** {selected_task['task_title']}  \n"
                f"**Priority:** {selected_task['priority']}  \n"
                f"**Technician:** "
                f"{selected_task['assigned_to'] or 'Unassigned'}"
            )

            new_status = st.selectbox(
                "Task Status",
                ["Pending", "In Progress", "Completed", "Cancelled"],
                index=[
                    "Pending", "In Progress", "Completed", "Cancelled"
                ].index(selected_task["status"]),
                key=f"maintenance_status_{selected_id}",
            )

            col_update, col_delete = st.columns(2)

            with col_update:
                if st.button(
                    "💾 Update Status",
                    use_container_width=True,
                ):
                    update_task_status(selected_id, new_status)
                    st.success("Task status updated.")
                    st.rerun()

            with col_delete:
                confirm_delete = st.checkbox(
                    "Confirm deletion",
                    key=f"confirm_delete_{selected_id}",
                )

                if st.button(
                    "🗑️ Delete Task",
                    disabled=not confirm_delete,
                    use_container_width=True,
                ):
                    delete_task(selected_id)
                    st.success("Task deleted.")
                    st.rerun()

    except Exception as exc:
        st.error("Could not load maintenance tasks.")
        st.exception(exc)