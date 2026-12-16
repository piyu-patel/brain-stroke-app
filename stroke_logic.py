"""stroke_logic.py - turns what the user types into the exact numbers your model was trained on."""
import pandas as pd

# The 7 columns, in the SAME order as your notebook's `x` (df.drop(['stroke'], axis=1)).
FEATURES = ["gender", "age", "hypertension", "heart_disease",
            "avg_glucose_level", "bmi", "smoking_status"]

# !!! CONFIRM THESE TWO MAPPINGS against the encoding you used to create the CSV !!!
# These are what sklearn's LabelEncoder produces (alphabetical order), and the average of
# smoking_status in your data (1.35) matches that order. If you encoded differently, edit here.
GENDER = {"Female": 0, "Male": 1}
SMOKING = {"Unknown": 0, "formerly smoked": 1, "never smoked": 2, "smokes": 3}


def build_row(gender, age, hypertension, heart_disease, glucose, bmi, smoking):
    """One-row DataFrame with the exact column names and order used in training."""
    return pd.DataFrame([[
        GENDER[gender], float(age), int(hypertension), int(heart_disease),
        float(glucose), float(bmi), SMOKING[smoking],
    ]], columns=FEATURES)


def risk_band(score):
    # Your training data is 50/50 stroke / no-stroke, so these are model scores, not real-world
    # probabilities. Adjust the cut-offs if you like.
    if score < 0.30:
        return "Low"
    if score < 0.60:
        return "Moderate"
    return "High"
