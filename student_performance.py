import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_FILE = "student_performance.csv"
OUTPUT_DIR = "charts"


def create_sample_dataset(filename=DATA_FILE, num_students=60):
    """Create a realistic student dataset CSV if one does not already exist."""
    np.random.seed(42)
    student_ids = [f"STU{1001 + i}" for i in range(num_students)]
    departments = np.random.choice(["CSE-AIML", "CSE", "IT", "ECE"], size=num_students)
    attendance = np.clip(np.random.normal(82, 11, size=num_students), 50, 100).round(1)
    study_hours = np.clip(np.random.normal(14, 4.5, size=num_students), 2, 28).round(1)

    # Simulate realistic exam score correlated with attendance & study hours
    noise = np.random.normal(0, 5, size=num_students)
    exam_score = (0.35 * attendance) + (1.6 * study_hours) + 22 + noise
    exam_score = np.clip(exam_score, 35, 100).round(1)

    df = pd.DataFrame({
        "Student_ID": student_ids,
        "Department": departments,
        "Attendance_Pct": attendance,
        "Weekly_Study_Hours": study_hours,
        "Exam_Score": exam_score,
    })

    # Inject 2 missing values to demonstrate data cleaning
    df.loc[4, "Weekly_Study_Hours"] = np.nan
    df.loc[19, "Attendance_Pct"] = np.nan

    df.to_csv(filename, index=False)
    print(f"[Info] Generated dataset: {filename} ({len(df)} records)")


def load_and_clean_data(filename=DATA_FILE):
    """Load CSV data, handle missing values, and engineer performance tiers."""
    if not os.path.exists(filename):
        create_sample_dataset(filename)

    df = pd.read_csv(filename)

    # Fill missing numerical values with column median
    df["Attendance_Pct"] = df["Attendance_Pct"].fillna(df["Attendance_Pct"].median())
    df["Weekly_Study_Hours"] = df["Weekly_Study_Hours"].fillna(df["Weekly_Study_Hours"].median())

    # Categorize academic standing using NumPy select
    conditions = [
        df["Exam_Score"] >= 85,
        (df["Exam_Score"] >= 70) & (df["Exam_Score"] < 85),
        (df["Exam_Score"] >= 55) & (df["Exam_Score"] < 70),
    ]
    choices = ["Distinction", "First Class", "Average"]
    df["Performance_Tier"] = np.select(conditions, choices, default="At-Risk")

    return df


def print_summary_report(df):
    """Print statistical insights and correlation metrics to the console."""
    print("\n" + "=" * 55)
    print("       STUDENT ACADEMIC PERFORMANCE SUMMARY")
    print("=" * 55)
    print(f"Total Students Analyzed : {len(df)}")
    print(f"Mean Exam Score         : {df['Exam_Score'].mean():.2f}")
    print(f"Median Exam Score       : {df['Exam_Score'].median():.2f}")
    print(f"Std Dev Exam Score      : {df['Exam_Score'].std():.2f}")
    print(f"Average Attendance      : {df['Attendance_Pct'].mean():.2f}%")

    # Pearson correlation with Exam Score
    corr_att = df["Attendance_Pct"].corr(df["Exam_Score"])
    corr_study = df["Weekly_Study_Hours"].corr(df["Exam_Score"])
    print(f"\nCorrelation (Attendance vs Score)  : {corr_att:.3f}")
    print(f"Correlation (Study Hours vs Score) : {corr_study:.3f}")

    print("\nDepartment-Wise Average Scores:")
    dept_summary = df.groupby("Department")[["Exam_Score", "Attendance_Pct"]].mean().round(2)
    print(dept_summary.to_string())

    at_risk = df[df["Performance_Tier"] == "At-Risk"]
    print(f"\nAt-Risk Students Identified (<55 Score): {len(at_risk)}")
    if not at_risk.empty:
        print(at_risk[["Student_ID", "Department", "Attendance_Pct", "Exam_Score"]].to_string(index=False))


def generate_visualizations(df):
    """Generate and save Matplotlib charts for exploratory data analysis."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. Scatter Plot: Attendance vs Exam Score with Trendline
    plt.figure(figsize=(8, 5))
    plt.scatter(df["Attendance_Pct"], df["Exam_Score"], color="#1f77b4", alpha=0.75, label="Students")
    m, b = np.polyfit(df["Attendance_Pct"], df["Exam_Score"], 1)
    plt.plot(df["Attendance_Pct"], m * df["Attendance_Pct"] + b, color="#d62728", linewidth=2, label="Trendline")
    plt.title("Attendance Percentage vs. Exam Score")
    plt.xlabel("Attendance (%)")
    plt.ylabel("Exam Score (out of 100)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "attendance_vs_score.png"), dpi=150)
    plt.close()

    # 2. Bar Chart: Average Exam Score by Department
    dept_means = df.groupby("Department")["Exam_Score"].mean().sort_values(ascending=False)
    plt.figure(figsize=(7, 5))
    bars = plt.bar(dept_means.index, dept_means.values, color=["#2ca02c", "#1f77b4", "#ff7f0e", "#9467bd"])
    plt.title("Average Exam Score by Department")
    plt.xlabel("Department")
    plt.ylabel("Mean Exam Score")
    plt.ylim(0, 100)
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, yval + 1.5, f"{yval:.1f}", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "department_avg_scores.png"), dpi=150)
    plt.close()

    # 3. Histogram: Distribution of Exam Scores
    plt.figure(figsize=(7, 5))
    plt.hist(df["Exam_Score"], bins=10, color="#17becf", edgecolor="black", alpha=0.8)
    plt.axvline(df["Exam_Score"].mean(), color="red", linestyle="--", linewidth=1.5, label=f"Mean: {df['Exam_Score'].mean():.1f}")
    plt.title("Distribution of Student Exam Scores")
    plt.xlabel("Exam Score")
    plt.ylabel("Number of Students")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "score_distribution.png"), dpi=150)
    plt.close()

    print(f"\n[Success] Saved 3 analysis charts inside '{OUTPUT_DIR}/'.")


if __name__ == "__main__":
    student_df = load_and_clean_data()
    print_summary_report(student_df)
    generate_visualizations(student_df)
