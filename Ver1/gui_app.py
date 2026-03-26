import os
from pathlib import Path
import streamlit as st
import pandas as pd

from modules.data_loader import load_datasets
from modules.cleaner import clean_and_validate
from modules.analyzer import Analyzer
from modules.predictor import Predictor
from modules.visualizer import Visualizer
from modules.reporting import export_summary

BASE_DIR = Path(__file__).parent.resolve()
OUTPUTS_DIR = BASE_DIR / "outputs"
GRAPHS_DIR = OUTPUTS_DIR / "graphs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
GRAPHS_DIR.mkdir(parents=True, exist_ok=True)

st.set_page_config(page_title="Election Polling Data Analyzer", layout="wide")
st.title("🗳 Election Polling Data Analyzer")

st.sidebar.header("Data Input")
uploaded = st.sidebar.file_uploader("Upload CSV or Excel (multiple allowed)", type=["csv", "xls", "xlsx"], accept_multiple_files=True)
use_sample = st.sidebar.checkbox("Use sample dataset", value=not uploaded)

@st.cache_data(show_spinner=False)
def read_files(files):
	paths = []
	for f in files:
		path = OUTPUTS_DIR / f.name
		with open(path, "wb") as out:
			out.write(f.getvalue())
		paths.append(str(path))
	return load_datasets(paths)

if use_sample:
	data_path = BASE_DIR / "data" / "polling_data.csv"
	if not data_path.exists():
		st.warning("Sample dataset missing. Please upload files.")
		st.stop()
	df = load_datasets([str(data_path)])
else:
	if not uploaded:
		st.info("Upload at least one file or use the sample dataset.")
		st.stop()
	df = read_files(uploaded)

st.success(f"Loaded {len(df)} rows.")

clean_df, issues = clean_and_validate(df)
st.subheader("Data Quality & Cleaning")
cols = st.columns(4)
cols[0].metric("Invalid dates", issues.get("invalid_dates", 0))
cols[1].metric(
	"Votes > Registered",
	issues.get("votes_gt_registered", 0),
)
cols[2].metric("Gender sum > Votes", issues.get("gender_sum_gt_votes", 0))
cols[3].metric("Age sum > Votes", issues.get("age_sum_gt_votes", 0))

st.download_button("⬇️ Download Cleaned CSV", data=clean_df.to_csv(index=False), file_name="cleaned_data.csv", mime="text/csv")

analyzer = Analyzer(clean_df)
stats = analyzer.compute_turnout_stats()

st.subheader("Key Insights")
st.text(stats["summary_text"]) 

st.subheader("Visualizations")
vis = Visualizer(output_dir=str(GRAPHS_DIR))
col1, col2 = st.columns(2)
with col1:
	st.markdown("**Daily Turnout Trend**")
	fig1 = vis.plot_daily_turnout(stats["by_day"]) 
	st.pyplot(fig1)
	st.markdown("**Gender Participation**")
	fig3 = vis.plot_gender_pie(stats["gender"]) 
	st.pyplot(fig3)
with col2:
	st.markdown("**Region-wise Turnout**")
	fig2 = vis.plot_region_turnout(stats["region"]) 
	st.pyplot(fig2)
	st.markdown("**Correlation Matrix**")
	fig4 = vis.plot_correlation_heatmap(stats["correlation"]) 
	st.pyplot(fig4)

st.subheader("Prediction")
predictor = Predictor(stats["by_day"]) 
pred = predictor.predict_next_day()
st.info(pred["summary_text"]) 

report = analyzer.generate_summary_report() + "\n\n" + pred["summary_text"]
export_summary(report, str(OUTPUTS_DIR / "turnout_summary.txt"))

st.download_button(
	"⬇️ Download Summary Report",
	data=report,
	file_name="turnout_summary.txt",
	mime="text/plain",
)

st.success(f"Graphs saved in: {GRAPHS_DIR}")
