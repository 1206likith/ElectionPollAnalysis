import argparse
import os
import sys
from pathlib import Path

from modules.data_loader import load_datasets
from modules.cleaner import clean_and_validate
from modules.analyzer import Analyzer
from modules.predictor import Predictor
from modules.visualizer import Visualizer
from modules.reporting import export_summary

BASE_DIR = Path(__file__).parent.resolve()
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"
GRAPHS_DIR = OUTPUTS_DIR / "graphs"


def ensure_directories() -> None:
	OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
	GRAPHS_DIR.mkdir(parents=True, exist_ok=True)


def cli_menu():
	ensure_directories()
	loaded_df = None
	clean_df = None
	analyzer = None
	predictor = None
	visualizer = Visualizer(output_dir=str(GRAPHS_DIR))

	while True:
		print("\nElection Polling Data Analyzer")
		print("1. Load Dataset")
		print("2. Clean and Validate Data")
		print("3. Compute Turnout Statistics")
		print("4. Show Regional & Gender Insights")
		print("5. Predict Next Day Turnout")
		print("6. Visualize Trends")
		print("7. Export Reports")
		print("8. Exit")
		choice = input("Enter choice: ").strip()

		if choice == "1":
			paths = input("Enter CSV/Excel paths (comma separated) or leave blank to use sample: ").strip()
			if not paths:
				paths_list = [str(DATA_DIR / "polling_data.csv")]
			else:
				paths_list = [p.strip().strip('"') for p in paths.split(",") if p.strip()]
			loaded_df = load_datasets(paths_list)
			print(f"Loaded {len(loaded_df)} rows from {len(paths_list)} file(s).")

		elif choice == "2":
			if loaded_df is None:
				print("Please load data first.")
				continue
			clean_df, issues = clean_and_validate(loaded_df)
			print("Cleaning complete.")
			if issues:
				print(f"Validation issues found: {issues}")

		elif choice == "3":
			if clean_df is None:
				print("Please clean data first.")
				continue
			analyzer = Analyzer(clean_df)
			stats = analyzer.compute_turnout_stats()
			print(stats["summary_text"]) 

		elif choice == "4":
			if analyzer is None:
				print("Compute statistics first.")
				continue
			region = analyzer.region_participation()
			gender = analyzer.gender_participation()
			age = analyzer.age_group_participation()
			print("\nRegions by avg turnout (%):\n", region.head(10))
			print("\nGender participation (% of total votes cast):\n", gender)
			print("\nAge groups (% of total votes cast):\n", age)

		elif choice == "5":
			if analyzer is None:
				print("Compute statistics first.")
				continue
			predictor = Predictor(analyzer.turnout_by_day())
			pred = predictor.predict_next_day()
			print(pred["summary_text"]) 

		elif choice == "6":
			if analyzer is None:
				print("Compute statistics first.")
				continue
			visualizer.plot_daily_turnout(analyzer.turnout_by_day())
			visualizer.plot_region_turnout(analyzer.region_turnout())
			visualizer.plot_gender_pie(analyzer.gender_participation())
			visualizer.plot_correlation_heatmap(analyzer.correlation_matrix())
			print(f"Graphs saved to {GRAPHS_DIR}")

		elif choice == "7":
			if analyzer is None or clean_df is None:
				print("Run analysis first.")
				continue
			summary_path = OUTPUTS_DIR / "turnout_summary.txt"
			clean_path = OUTPUTS_DIR / "cleaned_data.csv"
			clean_df.to_csv(clean_path, index=False)
			report = analyzer.generate_summary_report()
			if predictor is not None:
				report += "\n\n" + predictor.predict_next_day()["summary_text"]
			export_summary(report, str(summary_path))
			print(f"Exported summary to {summary_path} and cleaned data to {clean_path}")

		elif choice == "8":
			print("Goodbye!")
			break
		else:
			print("Invalid choice.")


def run_streamlit_gui():
	# Defer import to allow CLI-only usage without Streamlit dependency at runtime
	os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")
	os.execv(sys.executable, [sys.executable, "-m", "streamlit", "run", str(BASE_DIR / "gui_app.py")])


def main():
	parser = argparse.ArgumentParser(description="Election Polling Data Analyzer")
	parser.add_argument("--mode", choices=["cli", "gui"], default="cli", help="Run in CLI or Streamlit GUI mode")
	args = parser.parse_args()
	if args.mode == "gui":
		run_streamlit_gui()
	else:
		cli_menu()


if __name__ == "__main__":
	main()
