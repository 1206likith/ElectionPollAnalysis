from __future__ import annotations
from typing import Dict, Optional
import numpy as np
import pandas as pd

try:
	from sklearn.linear_model import LinearRegression  # type: ignore
	sk_available = True
except Exception:
	sk_available = False
	LinearRegression = object  # type: ignore


class Predictor:
	def __init__(self, turnout_by_day: pd.DataFrame) -> None:
		self.by_day = turnout_by_day.sort_values("Date").reset_index(drop=True).copy()

	def slope_estimate(self) -> float:
		values = self.by_day["Turnout_Percent"].to_numpy(dtype=float)
		if len(values) < 2:
			return 0.0
		x = np.arange(len(values))
		return float(np.polyfit(x, values, 1)[0])

	def lr_predict(self) -> Optional[float]:
		if not sk_available:
			return None
		values = self.by_day["Turnout_Percent"].to_numpy(dtype=float)
		if len(values) < 2:
			return None
		x = np.arange(len(values)).reshape(-1, 1)
		model = LinearRegression()
		model.fit(x, values)
		next_x = np.array([[len(values)]])
		pred = float(model.predict(next_x)[0])
		return pred

	def predict_next_day(self) -> Dict[str, object]:
		if self.by_day.empty:
			return {"summary_text": "No data for prediction."}
		next_date = pd.to_datetime(self.by_day.iloc[-1]["Date"]) + pd.Timedelta(days=1)
		lr_pred = self.lr_predict()
		if lr_pred is None:
			# fallback to slope method
			slope = self.slope_estimate()
			last = float(self.by_day.iloc[-1]["Turnout_Percent"])
			pred = last + slope
			method = f"slope {slope:.2f}"
		else:
			pred = lr_pred
			method = "linear regression"
		pred = max(0.0, min(100.0, pred))
		return {
			"next_date": next_date.date(),
			"predicted_turnout_percent": pred,
			"summary_text": f"Predicted turnout for next day ({next_date.date()}): {pred:.1f}% using {method}.",
		}
