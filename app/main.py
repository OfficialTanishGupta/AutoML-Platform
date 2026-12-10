from pathlib import Path

import streamlit as st

from src.data.loader import load_dataset
from src.data.profiler import profile_dataset
from src.workflow.automl import run_automl
from src.explainability.explainer import explain_model
from src.insights.insight_engine import generate_insights
from src.insights.prediction_insights import explain_prediction

st.set_page_config(
    page_title="AutoML Platform",
    page_icon="",
    layout="wide",
)

st.title("AutoML Platform")
st.write(
    "Upload your dataset, select a target column, "
    "and let the platform train and evaluate machine learning models."
)

uploaded_file = st.file_uploader(
    "Upload your dataset",
    type=["csv", "xlsx"],
)

if uploaded_file is not None:

    try:
        df = load_dataset(
            uploaded_file,
            filename=uploaded_file.name,
        )

        st.success("Dataset uploaded successfully.")

        st.subheader("Dataset Preview")
        st.dataframe(df.head(10), use_container_width=True)

        profile = profile_dataset(df)

        st.subheader("Dataset Overview")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Rows", profile["total_rows"])
        col2.metric("Columns", profile["total_columns"])
        col3.metric("Missing Values", profile["total_missing_values"])
        col4.metric("Duplicate Rows", profile["duplicate_rows"])

        with st.expander("View Dataset Profile"):
            st.write("**Numeric Columns**")
            st.write(profile["numeric_columns"])

            st.write("**Categorical Columns**")
            st.write(profile["categorical_columns"])

            st.write("**Datetime Columns**")
            st.write(profile["datetime_columns"])

            st.write("**Missing Values by Column**")
            st.json(profile["missing_values"])

            st.write("**Numeric Summary**")
            st.json(profile["numeric_summary"])

            st.write("**Categorical Summary**")
            st.json(profile["categorical_summary"])

        st.divider()

        st.subheader("Configure Machine Learning")

        target_column = st.selectbox(
            "Select the target column",
            options=df.columns.tolist(),
        )

        test_size = st.slider(
            "Test dataset percentage",
            min_value=10,
            max_value=40,
            value=20,
            step=5,
        )

        if st.button("Run AutoML", type="primary"):

            with st.spinner("Training and evaluating models..."):

                model_path = Path("models/automl_model.joblib")

                try:
                    result = run_automl(
                        df=df,
                        target_column=target_column,
                        test_size=test_size / 100,
                        model_path=model_path,
                    )

                    try:
                        result["feature_importance"] = explain_model(
                            model=result["best_model"],
                            X_test=result["test_features"],
                            y_test=result["test_target"],
                            task_type=result["task_type"],
                        )
                    except Exception as error:
                        result["explainability_error"] = str(error)

                    try:
                        result["insights"] = generate_insights(
                            task_type=result["task_type"],
                            metrics=result["metrics"],
                            feature_importance=result.get("feature_importance"),
                        )
                    except Exception as error:
                        result["insights_error"] = str(error)

                    st.session_state["automl_result"] = result
                    st.session_state["automl_filename"] = uploaded_file.name

                except Exception as error:
                    st.error(f"AutoML execution failed: {error}")

        if (
            "automl_result" in st.session_state
            and st.session_state.get("automl_filename") == uploaded_file.name
        ):

            result = st.session_state["automl_result"]

            st.divider()
            st.subheader("AutoML Results")

            st.write(f"**Detected Task:** {result['task_type'].title()}")
            st.write(f"**Best Model:** {result['best_model_name']}")

            st.subheader("Model Comparison")
            st.dataframe(
                result["comparison"],
                use_container_width=True,
            )

            st.subheader("Best Model Metrics")

            metric_columns = st.columns(len(result["metrics"]))

            for column, (metric, value) in zip(
                metric_columns,
                result["metrics"].items(),
            ):
                column.metric(
                    metric.replace("_", " ").title(),
                    f"{value:.4f}",
                )

            st.divider()
            st.subheader("Feature Importance")

            if "feature_importance" in result:

                importance_df = result["feature_importance"]

                st.write(
                    "This chart shows how much each feature contributes "
                    "to the model's predictive performance."
                )

                st.bar_chart(importance_df.set_index("feature")["importance_mean"])

                st.write("**Feature Importance Details**")

                st.dataframe(
                    importance_df,
                    use_container_width=True,
                )

            elif "explainability_error" in result:
                st.warning(
                    f"Feature importance could not be calculated: "
                    f"{result['explainability_error']}"
                )

            st.divider()
            st.subheader("Business Insights")

            if "insights" in result:
                for insight in result["insights"]:
                    st.info(insight)

            elif "insights_error" in result:
                st.warning(
                    f"Business insights could not be generated: "
                    f"{result['insights_error']}"
                )

            st.divider()
            st.subheader("Test Predictions")

            prediction_results = result["test_features"].copy()
            prediction_results["Actual"] = result["test_target"].values
            prediction_results["Predicted"] = result["predictions"]

            st.dataframe(
                prediction_results,
                use_container_width=True,
            )

            # Individual Prediction Insights
            st.divider()
            st.subheader("Individual Prediction Insights")

            st.write(
                "Select an individual test record to understand "
                "how the trained model arrives at its prediction."
            )

            test_features = result["test_features"]

            if len(test_features) > 0:

                selected_position = st.selectbox(
                    "Select a test record",
                    options=list(range(len(test_features))),
                    format_func=lambda position: (
                        f"Test Record {position + 1} "
                        f"(Row Index: {test_features.index[position]})"
                    ),
                )

                input_record = test_features.iloc[[selected_position]].copy()

                actual_value = result["test_target"].iloc[selected_position]

                try:
                    with st.spinner("Generating prediction explanation..."):

                        prediction_result = explain_prediction(
                            model=result["best_model"],
                            input_data=input_record,
                            task_type=result["task_type"],
                        )

                    st.write("**Selected Input Record**")
                    st.dataframe(
                        input_record,
                        use_container_width=True,
                    )

                    st.write(f"**Actual Value:** {actual_value}")

                    if result["task_type"] == "classification":

                        prediction_col, confidence_col = st.columns(2)

                        prediction_col.metric(
                            "Predicted Class",
                            str(prediction_result["prediction"]),
                        )

                        confidence_col.metric(
                            "Prediction Confidence",
                            f"{prediction_result['confidence']:.2%}",
                        )

                        st.write("**Class Probabilities**")
                        st.json(prediction_result["class_probabilities"])

                    else:

                        st.metric(
                            "Predicted Numerical Value",
                            f"{prediction_result['prediction']:.4f}",
                        )

                    st.info(prediction_result["summary"])

                    st.write("**Feature-Level Prediction Effects**")

                    feature_effects = prediction_result["feature_effects"]

                    if feature_effects:
                        st.dataframe(
                            feature_effects,
                            use_container_width=True,
                        )

                        st.write("**Explanation**")

                        for explanation in prediction_result["explanation"]:
                            st.write(f"- {explanation}")

                        st.caption(
                            "These effects are based on one-feature-at-a-time "
                            "perturbation tests. They describe model sensitivity, "
                            "not causal relationships."
                        )

                    else:
                        st.info(
                            "No numeric or boolean feature effects "
                            "could be calculated for this record."
                        )

                except Exception as error:
                    st.warning(
                        f"Individual prediction explanation could not "
                        f"be generated: {error}"
                    )

            else:
                st.info("No test records are available for explanation.")

            model_file = Path("models/automl_model.joblib")

            if model_file.exists():
                st.download_button(
                    label="Download Trained Model",
                    data=model_file.read_bytes(),
                    file_name="automl_model.joblib",
                    mime="application/octet-stream",
                )

    except Exception as error:
        st.error(f"Unable to process dataset: {error}")

else:
    st.info("Upload a CSV or Excel dataset to get started.")
