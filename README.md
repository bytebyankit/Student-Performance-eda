# Student Academic Performance EDA

An Exploratory Data Analysis (EDA) pipeline built in Python using Pandas, NumPy, and Matplotlib to clean student academic datasets, compute statistical metrics, and generate visual performance reports.

## Pipeline & Features
- **Data Ingestion & Cleaning (load_and_clean_data):** Loads and preprocesses student academic records (student_performance.csv) across CSE, CSE-AIML, ECE, and IT departments.
- **Statistical & Correlation Report (print_summary_report):** Computes mean, median, standard deviation, attendance averages, and correlation metrics (attendance and study hours vs. exam score), while flagging at-risk students (<55 exam score).
- **Automated Visualizations (generate_visualizations):** Exports three high-resolution (150 DPI) analytical charts into the output directory:
  1. **Scatter Plot (attendance_vs_score.png):** Attendance percentage vs. exam score fitted with a NumPy linear regression trendline (np.polyfit).
  2. **Bar Chart (department_avg_scores.png):** Department-wise mean exam score comparison sorted in descending order with value labels.
  3. **Histogram (score_distribution.png):** Exam score distribution across 10 bins with a dashed vertical mean indicator line.

## Tech Stack
- Python 3
- Pandas (data loading, grouping, and aggregation)
- NumPy (statistical metrics and linear trendline fitting via polyfit)
- Matplotlib (custom chart generation and automated PNG export)

## How to Run
1. Clone this repository:
  
   git clone https://github.com/bytebyankit/Student-Performance-eda.git
   
2. Install dependencies:
  
   pip install pandas numpy matplotlib
   
3. Run the pipeline:
  
   python student_performance.py
