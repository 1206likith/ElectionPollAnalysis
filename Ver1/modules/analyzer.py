from __future__ import annotations
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd


class Analyzer:
	def __init__(self, df: pd.DataFrame) -> None:
		self.df = df.copy()
		if "Turnout_Percent" not in self.df.columns:
			raise ValueError("DataFrame must include Turnout_Percent. Run cleaner first.")

	def turnout_by_day(self) -> pd.DataFrame:
		by_day = (
			self.df.groupby("Date", as_index=False)["Turnout_Percent"].mean().sort_values("Date")
		)
		return by_day

	def region_turnout(self) -> pd.DataFrame:
		return self.df.groupby("Region", as_index=False)["Turnout_Percent"].mean().sort_values(
			"Turnout_Percent", ascending=False
		)

	def region_participation(self) -> pd.DataFrame:
		return self.region_turnout()

	def gender_participation(self) -> pd.Series:
		total_votes = self.df["Votes_Cast"].sum()
		if total_votes <= 0:
			return pd.Series({"Male": 0.0, "Female": 0.0})
		male = self.df["Male_Voters"].sum() / total_votes * 100.0
		female = self.df["Female_Voters"].sum() / total_votes * 100.0
		return pd.Series({"Male": male, "Female": female})

	def age_group_participation(self) -> pd.Series:
		total_votes = self.df["Votes_Cast"].sum()
		if total_votes <= 0:
			return pd.Series({
				"18-25": 0.0,
				"26-40": 0.0,
				"41-60": 0.0,
				"60+": 0.0,
			})
		return pd.Series({
			"18-25": self.df["Age_Group_18_25"].sum() / total_votes * 100.0,
			"26-40": self.df["Age_Group_26_40"].sum() / total_votes * 100.0,
			"41-60": self.df["Age_Group_41_60"].sum() / total_votes * 100.0,
			"60+": self.df["Age_Group_60plus"].sum() / total_votes * 100.0,
		})

	def correlation_matrix(self) -> pd.DataFrame:
		df = self.df.copy()
		total = df["Votes_Cast"].replace(0, np.nan)
		df["male_ratio"] = df["Male_Voters"] / total
		df["female_ratio"] = df["Female_Voters"] / total
		df["age_18_25_ratio"] = df["Age_Group_18_25"] / total
		df["age_26_40_ratio"] = df["Age_Group_26_40"] / total
		df["age_41_60_ratio"] = df["Age_Group_41_60"] / total
		df["age_60_plus_ratio"] = df["Age_Group_60plus"] / total
		corr_cols = [
			"Turnout_Percent",
			"male_ratio",
			"female_ratio",
			"age_18_25_ratio",
			"age_26_40_ratio",
			"age_41_60_ratio",
			"age_60_plus_ratio",
		]
		cmat = df[corr_cols].corr(method="pearson").fillna(0)
		return cmat

	def _trend_slope(self) -> float:
		series = self.turnout_by_day()["Turnout_Percent"].to_numpy()
		if len(series) < 2:
			return 0.0
		x = np.arange(len(series))
		slope = np.polyfit(x, series, 1)[0]
		return float(slope)

	def _day_to_day_jumps(self, threshold_pct: float = 30.0) -> pd.DataFrame:
		by_day = self.turnout_by_day().copy()
		by_day["Delta"] = by_day["Turnout_Percent"].diff()
		by_day["Anomaly"] = by_day["Delta"].abs() > threshold_pct
		return by_day[by_day["Anomaly"]]

	def compute_turnout_stats(self) -> Dict[str, object]:
		by_day = self.turnout_by_day()
		max_row = by_day.loc[by_day["Turnout_Percent"].idxmax()] if len(by_day) else None
		min_row = by_day.loc[by_day["Turnout_Percent"].idxmin()] if len(by_day) else None
		region = self.region_participation()
		slope = self._trend_slope()
		anomalies = self._day_to_day_jumps()

		summary_lines: List[str] = []
		if max_row is not None:
			summary_lines.append(
				f"Highest turnout day: {max_row['Date'].date()} at {max_row['Turnout_Percent']:.1f}%"
			)
		if min_row is not None:
			summary_lines.append(
				f"Lowest turnout day: {min_row['Date'].date()} at {min_row['Turnout_Percent']:.1f}%"
			)
		if not region.empty:
			best = region.iloc[0]
			worst = region.iloc[-1]
			summary_lines.append(
				f"Top region: {best['Region']} ({best['Turnout_Percent']:.1f}%), Bottom region: {worst['Region']} ({worst['Turnout_Percent']:.1f}%)"
			)
		trend_word = "increasing" if slope > 0 else ("decreasing" if slope < 0 else "flat")
		summary_lines.append(f"Trend: {trend_word} (slope {slope:.2f} %/day)")
		if len(anomalies):
			first = anomalies.iloc[0]
			summary_lines.append(
				f"Anomaly: {first['Date'].date()} jump {first['Delta']:+.1f} pp"
			)

		return {
			"by_day": by_day,
			"region": region,
			"gender": self.gender_participation(),
			"age": self.age_group_participation(),
			"correlation": self.correlation_matrix(),
			"anomalies": anomalies,
			"slope": slope,
			"summary_text": "\n".join(summary_lines) or "No data",
		}

	def generate_summary_report(self) -> str:
		stats = self.compute_turnout_stats()
		lines: List[str] = ["Turnout Summary Report", "======================", ""]
		lines.append(stats["summary_text"])
		lines.append("")
		lines.append("Top 3 Regions by Avg Turnout (%):")
		for _, row in stats["region"].head(3).iterrows():
			lines.append(f"- {row['Region']}: {row['Turnout_Percent']:.1f}%")
		lines.append("")
		lines.append("Gender Participation (% of total votes):")
		gp = stats["gender"]
		lines.append(f"- Male: {gp.get('Male', 0.0):.1f}%")
		lines.append(f"- Female: {gp.get('Female', 0.0):.1f}%")
		lines.append("")
		lines.append("Age Group Participation (% of total votes):")
		ag = stats["age"]
		for k in ["18-25", "26-40", "41-60", "60+"]:
			lines.append(f"- {k}: {ag.get(k, 0.0):.1f}%")
		return "\n".join(lines)
