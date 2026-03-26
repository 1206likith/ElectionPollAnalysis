import os
from typing import List
import pandas as pd

REQUIRED_COLUMNS = [
	"Date",
	"Region",
	"Polling_Station",
	"Registered_Voters",
	"Votes_Cast",
	"Male_Voters",
	"Female_Voters",
	"Age_Group_18_25",
	"Age_Group_26_40",
	"Age_Group_41_60",
	"Age_Group_60plus",
]


def _read_any(path: str) -> pd.DataFrame:
	_, ext = os.path.splitext(path.lower())
	if ext in (".csv", ".txt"):
		return pd.read_csv(path)
	elif ext in (".xlsx", ".xls"):
		return pd.read_excel(path)
	else:
		raise ValueError(f"Unsupported file type: {ext}")


def load_datasets(paths: List[str]) -> pd.DataFrame:
	frames = []
	for p in paths:
		df = _read_any(p)
		missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
		if missing:
			raise ValueError(f"{p} missing required columns: {missing}")
		frames.append(df)
	merged = pd.concat(frames, ignore_index=True)
	return merged
