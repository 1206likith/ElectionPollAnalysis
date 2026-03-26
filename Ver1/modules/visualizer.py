from __future__ import annotations
from typing import Optional
import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


class Visualizer:
	def __init__(self, output_dir: str) -> None:
		self.output_dir = output_dir
		os.makedirs(self.output_dir, exist_ok=True)
		sns.set_theme(style="whitegrid")

	def _save(self, fig: plt.Figure, name: str) -> None:
		path = os.path.join(self.output_dir, name)
		fig.tight_layout()
		fig.savefig(path, dpi=140)

	def plot_daily_turnout(self, by_day: pd.DataFrame):
		fig, ax = plt.subplots(figsize=(8, 4))
		sns.lineplot(data=by_day, x="Date", y="Turnout_Percent", marker="o", ax=ax)
		ax.set_title("Daily Turnout Trend")
		ax.set_ylabel("Turnout (%)")
		self._save(fig, "daily_turnout.png")
		return fig

	def plot_region_turnout(self, region_df: pd.DataFrame):
		fig, ax = plt.subplots(figsize=(8, 4))
		sns.barplot(data=region_df, x="Region", y="Turnout_Percent", ax=ax)
		ax.set_title("Region-wise Average Turnout")
		ax.set_ylabel("Turnout (%)")
		ax.tick_params(axis='x', rotation=45)
		self._save(fig, "region_turnout.png")
		return fig

	def plot_gender_pie(self, gender_series: pd.Series):
		fig, ax = plt.subplots(figsize=(5, 5))
		ax.pie(gender_series.values, labels=gender_series.index, autopct="%1.1f%%", startangle=90)
		ax.set_title("Gender Participation")
		self._save(fig, "gender_pie.png")
		return fig

	def plot_correlation_heatmap(self, corr: pd.DataFrame):
		fig, ax = plt.subplots(figsize=(6, 5))
		sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
		ax.set_title("Correlation Matrix")
		self._save(fig, "correlation_heatmap.png")
		return fig
