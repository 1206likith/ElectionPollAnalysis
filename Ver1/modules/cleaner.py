from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

NUMERIC_COLS = [
	"Registered_Voters",
	"Votes_Cast",
	"Male_Voters",
	"Female_Voters",
	"Age_Group_18_25",
	"Age_Group_26_40",
	"Age_Group_41_60",
	"Age_Group_60plus",
]


def clean_and_validate(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
	clean = df.copy()
	issues: Dict[str, int] = {}

	# Dates
	clean["Date"] = pd.to_datetime(clean["Date"], errors="coerce")
	issues["invalid_dates"] = int(clean["Date"].isna().sum())
	clean = clean.dropna(subset=["Date"])  # drop rows with invalid dates

	# Numeric coercion and negatives to NaN then fill
	for col in NUMERIC_COLS:
		clean[col] = pd.to_numeric(clean[col], errors="coerce")
		negatives = (clean[col] < 0).sum()
		if negatives:
			issues[f"negatives_{col}"] = int(negatives)
		clean.loc[clean[col] < 0, col] = np.nan

	# Fill NaNs with 0 for counts
	clean[NUMERIC_COLS] = clean[NUMERIC_COLS].fillna(0)

	# Logical consistency: component sums should not exceed votes or registered
	demo_sum = (
		clean["Male_Voters"]
		+ clean["Female_Voters"]
	)
	age_sum = (
		clean["Age_Group_18_25"]
		+ clean["Age_Group_26_40"]
		+ clean["Age_Group_41_60"]
		+ clean["Age_Group_60plus"]
	)

	issues["votes_gt_registered"] = int((clean["Votes_Cast"] > clean["Registered_Voters"]).sum())
	issues["gender_sum_gt_votes"] = int((demo_sum > clean["Votes_Cast"]).sum())
	issues["age_sum_gt_votes"] = int((age_sum > clean["Votes_Cast"]).sum())

	# Clip impossible values
	clean["Votes_Cast"] = clean[["Votes_Cast", "Registered_Voters"]].min(axis=1)
	for comp_col in ["Male_Voters", "Female_Voters", "Age_Group_18_25", "Age_Group_26_40", "Age_Group_41_60", "Age_Group_60plus"]:
		clean[comp_col] = clean[[comp_col, "Votes_Cast"]].min(axis=1)

	# Add turnout percentage per station
	clean["Turnout_Percent"] = np.where(
		clean["Registered_Voters"] > 0,
		(clean["Votes_Cast"] / clean["Registered_Voters"]) * 100.0,
		0.0,
	)

	return clean, issues
