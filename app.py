"""
Student Performance Prediction System
-------------------------------------
Predicts a student's final grade (0-20) from the first period grade and study habits.

Run with:   python -m streamlit run app.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

DATA_FILE = Path(__file__).parent / "student_performance.csv"
TARGET = "G3"      # final grade, 0 to 20
PASS_MARK = 10     # pass mark in the Portuguese grading system
SAFE_MARK = 12     # predictions below this get a warning, even if they pass

# The inputs the model uses, with the names shown on screen.
# G2 (second period grade) is left out on purpose: it is almost the same as the
# final grade and comes too late in the year for the school to act on it.
# Sex, family background and parents' jobs are left out on purpose:
# a student cannot change them, and they could make predictions unfair.
NUMERIC = {
    "G1": "First period grade",
    "studytime": "Weekly study time",
    "failures": "Past class failures",
    "absences": "Absences",
    "goout": "Going out with friends",
}
YES_NO = {
    "schoolsup": "Extra school support",
    "famsup": "Family study support",
    "higher": "Wants higher education",
    "internet": "Internet at home",
}
FEATURES = {**NUMERIC, **YES_NO}

STUDY_TIME = {1: "Under 2 hours", 2: "2 to 5 hours", 3: "5 to 10 hours", 4: "Over 10 hours"}

BLUE = "#257de0"
GREY = "#8a8a8a"


# ---------------------------------------------------------------- data + model

@st.cache_data
def load_data():
    return pd.read_csv(DATA_FILE)


def build_pipeline(model):
    """Prepare the columns, then apply the model, as one single object."""
    prepare = ColumnTransformer([
        ("numbers", StandardScaler(), list(NUMERIC)),
        ("yes_no", OneHotEncoder(drop="if_binary"), list(YES_NO)),
    ])
    return Pipeline([("prepare", prepare), ("model", model)])


@st.cache_resource(show_spinner="Training the models...")
def train_models():
    """Compare three models and return the best one with its test results."""
    data = load_data()
    X, y = data[list(FEATURES)], data[TARGET]

    # Keep 20% of the students aside. The models never see them in training.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    candidates = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=5, random_state=42),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, min_samples_leaf=3, random_state=42
        ),
    }
    folds = KFold(n_splits=5, shuffle=True, random_state=42)

    fitted, rows = {}, []
    for name, model in candidates.items():
        pipeline = build_pipeline(model)
        cv_r2 = cross_val_score(pipeline, X_train, y_train, cv=folds, scoring="r2").mean()
        pipeline.fit(X_train, y_train)
        predicted = pipeline.predict(X_test)
        fitted[name] = pipeline
        rows.append({
            "Model": name,
            "Cross-validation R²": cv_r2,
            "Test R²": r2_score(y_test, predicted),
            "Test MAE": mean_absolute_error(y_test, predicted),
            "Test RMSE": root_mean_squared_error(y_test, predicted),
        })
    scores = pd.DataFrame(rows).set_index("Model")

    # Choose using cross-validation on the training data only, so the test
    # score stays an honest estimate for students the model has not seen.
    best_name = scores["Cross-validation R²"].idxmax()
    best = fitted[best_name]

    # How much worse does the model get when one input is shuffled?
    shuffled = permutation_importance(
        best, X_test, y_test, n_repeats=10, random_state=42, scoring="r2"
    )
    importance = pd.Series(
        shuffled.importances_mean, index=[FEATURES[c] for c in X_test.columns]
    ).sort_values()

    return {
        "model": best,
        "best_name": best_name,
        "scores": scores,
        "importance": importance,
        "actual": y_test.to_numpy(),
        "predicted": best.predict(X_test),
        "n_train": len(X_train),
        "n_test": len(X_test),
    }


def predict_grade(model, student):
    """Predict one student's final grade, kept inside the 0-20 scale."""
    row = pd.DataFrame([student])[list(FEATURES)]
    return round(float(np.clip(model.predict(row)[0], 0, 20)), 1)


def grade_band(grade):
    """Turn a grade into a label and the Streamlit box used to show it."""
    if grade < PASS_MARK:
        return "At risk of failing", st.error
    if grade < SAFE_MARK:
        return "Passing, but close to the limit", st.warning
    if grade < 16:
        return "On track", st.success
    return "Excellent", st.success


def suggestions(student):
    """Simple advice based on fixed rules. This is not part of the ML model."""
    tips = []
    if student["G1"] < PASS_MARK:
        tips.append("The first period grade is below the pass mark. Review those topics before moving on.")
    if student["studytime"] <= 1:
        tips.append("Study time is under 2 hours a week. Try to build up to 5 hours or more.")
    if student["absences"] > 10:
        tips.append("There are more than 10 absences. Attend regularly and catch up on missed lessons.")
    if student["failures"] > 0:
        tips.append("There are past failures. Ask a teacher for help with the basics early on.")
    if student["goout"] >= 4 and student["G1"] < 12:
        tips.append("Going out is high while grades are low. Set fixed study hours first.")
    return tips or ["No warning signs in these answers. Keep the current routine going."]


# --------------------------------------------------------------------- charts

def style(fig, x_title, y_title, height=340):
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=30, b=10),
        showlegend=False, bargap=0.35,
    )
    fig.update_xaxes(title=x_title, showgrid=False)
    fig.update_yaxes(title=y_title, zeroline=False)
    return fig


def grade_distribution_chart(data):
    counts = data[TARGET].value_counts().reindex(range(21), fill_value=0)
    fig = go.Figure(go.Bar(
        x=counts.index, y=counts.values, marker_color=BLUE,
        hovertemplate="Grade %{x}: %{y} students<extra></extra>",
    ))
    fig.add_vline(
        x=PASS_MARK - 0.5, line_dash="dash", line_width=1.5, line_color=GREY,
        annotation_text=f"Pass mark: {PASS_MARK}", annotation_position="top left", annotation_xshift=-6,
    )
    fig.update_xaxes(dtick=2)
    return style(fig, "Final grade", "Students")


def average_grade_chart(data, column, labels, x_title):
    groups = data.groupby(column)[TARGET].agg(["mean", "count"])
    fig = go.Figure(go.Bar(
        x=[labels.get(i, str(i)) for i in groups.index], y=groups["mean"],
        marker_color=BLUE, width=0.4, customdata=groups["count"],
        text=groups["mean"].map("{:.1f}".format), textposition="outside",
        hovertemplate="%{x}<br>Average grade %{y:.1f}<br>%{customdata} students<extra></extra>",
    ))
    fig.update_xaxes(type="category")
    fig.update_yaxes(range=[0, 16])
    return style(fig, x_title, "Average final grade")


def actual_vs_predicted_chart(actual, predicted):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[0, 20], y=[0, 20], mode="lines", hoverinfo="skip",
        line=dict(color=GREY, dash="dash", width=1.5),
    ))
    fig.add_trace(go.Scatter(
        x=actual, y=predicted, mode="markers",
        marker=dict(color=BLUE, size=9, opacity=0.6, line=dict(color="white", width=1)),
        hovertemplate="Actual %{x}<br>Predicted %{y:.1f}<extra></extra>",
    ))
    fig.add_annotation(x=17.5, y=19.4, text="Perfect prediction", showarrow=False, xanchor="right")
    fig.update_xaxes(range=[-0.5, 20.5])
    fig.update_yaxes(range=[-0.5, 20.5])
    return style(fig, "Actual final grade", "Predicted final grade", height=400)


def importance_chart(importance):
    # A tiny negative value is only random noise, so show it as zero.
    importance = importance.clip(lower=0)
    fig = go.Figure(go.Bar(
        x=importance.values, y=importance.index, orientation="h", marker_color=BLUE,
        text=importance.map("{:.2f}".format), textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: R² falls by %{x:.3f}<extra></extra>",
    ))
    return style(fig, "Drop in R² when this input is shuffled", None, height=400)


# ----------------------------------------------------------------------- pages

def predict_page(result):
    st.subheader("Enter the student's details")

    with st.form("student"):
        left, middle, right = st.columns(3)
        with left:
            st.markdown("**Grades**")
            g1 = st.number_input("First period grade (0-20)", 0, 20, 11)
            failures = st.selectbox("Past class failures", [0, 1, 2, 3],
                                    format_func=lambda n: "3 or more" if n == 3 else str(n))
        with middle:
            st.markdown("**Habits**")
            studytime = st.selectbox("Weekly study time", list(STUDY_TIME), index=1,
                                     format_func=STUDY_TIME.get)
            absences = st.number_input("Absences this year (0-32)", 0, 32, 4)
            goout = st.slider("Going out with friends (1 = rarely, 5 = very often)", 1, 5, 3)
        with right:
            st.markdown("**Support**")
            schoolsup = st.toggle("Gets extra support at school")
            famsup = st.toggle("Gets study support from family", value=True)
            higher = st.toggle("Wants to go to higher education", value=True)
            internet = st.toggle("Has internet at home", value=True)
        submitted = st.form_submit_button("Predict final grade", type="primary")

    if not submitted:
        st.info("Fill in the form and press **Predict final grade**.")
        return

    yes_no = lambda value: "yes" if value else "no"
    student = {
        "G1": g1, "studytime": studytime, "failures": failures,
        "absences": absences, "goout": goout,
        "schoolsup": yes_no(schoolsup), "famsup": yes_no(famsup),
        "higher": yes_no(higher), "internet": yes_no(internet),
    }
    grade = predict_grade(result["model"], student)
    label, box = grade_band(grade)
    typical_error = result["scores"].loc[result["best_name"], "Test MAE"]

    st.subheader("Prediction")
    first, second, third = st.columns(3)
    first.metric("Predicted final grade", f"{grade:.1f} / 20")
    second.metric("As a percentage", f"{grade * 5:.0f}%")
    third.metric("Average model error", f"± {typical_error:.1f} marks")
    box(f"**{label}.** The pass mark is {PASS_MARK} out of 20.")

    st.markdown("**Suggestions**")
    for tip in suggestions(student):
        st.markdown(f"- {tip}")
    st.caption("Suggestions come from simple rules, not from the model. "
               "Use the prediction to start a conversation, not to make a final decision.")


def data_page(data):
    first, second, third = st.columns(3)
    first.metric("Students", f"{len(data):,}")
    second.metric("Average final grade", f"{data[TARGET].mean():.1f} / 20")
    third.metric("Passed", f"{(data[TARGET] >= PASS_MARK).mean():.0%}")

    st.subheader("How final grades are spread")
    st.plotly_chart(grade_distribution_chart(data))

    left, right = st.columns(2)
    with left:
        st.subheader("Study time and grades")
        st.plotly_chart(average_grade_chart(data, "studytime", STUDY_TIME, "Weekly study time"))
    with right:
        st.subheader("Past failures and grades")
        st.plotly_chart(average_grade_chart(data, "failures", {3: "3 or more"}, "Past class failures"))

    with st.expander("See the dataset"):
        st.dataframe(data)
        st.caption("Source: Student Performance dataset (Portuguese course), P. Cortez, "
                   "UCI Machine Learning Repository, CC BY 4.0.")


def model_page(result):
    best = result["scores"].loc[result["best_name"]]
    st.markdown(f"Three models were trained on {result['n_train']} students and tested on "
                f"{result['n_test']} students they had never seen. The app uses "
                f"**{result['best_name']}**, which had the best cross-validation score.")

    first, second, third = st.columns(3)
    first.metric("Test R²", f"{best['Test R²']:.2f}", help="1.0 is perfect. 0 is no better than guessing the average.")
    second.metric("Average error (MAE)", f"{best['Test MAE']:.2f} marks")
    third.metric("RMSE", f"{best['Test RMSE']:.2f} marks", help="Like MAE, but large mistakes count more.")

    st.subheader("Model comparison")
    st.dataframe(result["scores"].style.format("{:.3f}"))

    failed = result["actual"] < PASS_MARK
    warned = result["predicted"] < SAFE_MARK
    st.markdown(
        f"**Does it catch students who need help?** {failed.sum()} of the test students failed, "
        f"and the app gave a warning (predicted grade below {SAFE_MARK}) for "
        f"{(failed & warned).sum()} of them. It also warned {(~failed & warned).sum()} of the "
        f"{(~failed).sum()} students who passed."
    )

    left, right = st.columns(2)
    with left:
        st.subheader("Actual and predicted grades")
        st.plotly_chart(actual_vs_predicted_chart(result["actual"], result["predicted"]))
    with right:
        st.subheader("What the model relies on")
        st.plotly_chart(importance_chart(result["importance"]))
        st.caption("The first period grade matters most by far. Habits make small adjustments.")


def main():
    st.set_page_config(page_title="Student Performance Prediction", page_icon="🎓", layout="wide")
    st.title("🎓 Student Performance Prediction System")
    st.write("Predict a student's final grade early, while there is still time to help.")

    data = load_data()
    result = train_models()

    predict_tab, data_tab, model_tab = st.tabs(["Predict", "Explore the data", "Model performance"])
    with predict_tab:
        predict_page(result)
    with data_tab:
        data_page(data)
    with model_tab:
        model_page(result)


if __name__ == "__main__":
    main()
