import pandas as pd


PRIORITY_ORDER = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}


def generate_recommendations(employee: pd.Series, resign_prob: float = None) -> list[dict]:
    """
    Generate improvement recommendations for one employee.

    Args:
        employee: A row from the cleaned DataFrame.
        resign_prob: Predicted resignation probability (0–100).

    Returns:
        List of dicts with keys: area, priority, recommendation, reason.
    """
    recs = []

    perf = employee.get("Performance_Score", 3)
    satisfaction = employee.get("Employee_Satisfaction_Score", 3)
    training = employee.get("Training_Hours", 0)
    overtime = employee.get("Overtime_Hours", 0)
    sick_days = employee.get("Sick_Days", 0)
    projects = employee.get("Projects_Handled", 0)
    promotions = employee.get("Promotions", 0)
    work_hours = employee.get("Work_Hours_Per_Week", 40)
    years = employee.get("Years_At_Company", 0)

    if training < 20:
        recs.append({
            "area": "Training & Development",
            "priority": "High" if perf <= 2 else "Medium",
            "recommendation": "Enroll in skills development or certification programs.",
            "reason": f"Only {int(training)} training hours logged — below average."
        })

    if overtime > 20:
        recs.append({
            "area": "Work-Life Balance",
            "priority": "High",
            "recommendation": "Reduce overtime by redistributing tasks or adjusting deadlines.",
            "reason": f"{int(overtime)} overtime hours risks burnout."
        })

    if work_hours > 50:
        recs.append({
            "area": "Workload Management",
            "priority": "High",
            "recommendation": "Review workload — consider delegation or additional headcount.",
            "reason": f"{int(work_hours)} work hours/week is unsustainable."
        })

    if sick_days > 10:
        recs.append({
            "area": "Health & Wellbeing",
            "priority": "High",
            "recommendation": "Offer wellness programs or flexible scheduling.",
            "reason": f"{int(sick_days)} sick days indicates possible health or engagement issues."
        })

    if satisfaction < 2.5:
        recs.append({
            "area": "Employee Engagement",
            "priority": "Critical",
            "recommendation": "Conduct a 1:1 check-in; review workload, recognition, and growth opportunities.",
            "reason": f"Satisfaction score of {satisfaction:.2f} is critically low."
        })
    elif satisfaction < 3.5:
        recs.append({
            "area": "Employee Engagement",
            "priority": "Medium",
            "recommendation": "Increase recognition and gather feedback through regular check-ins.",
            "reason": f"Satisfaction score of {satisfaction:.2f} has room for improvement."
        })

    if perf == 1:
        recs.append({
            "area": "Performance Improvement",
            "priority": "Critical",
            "recommendation": "Create a formal Performance Improvement Plan (PIP) with measurable goals.",
            "reason": "Performance score of 1 is the lowest tier."
        })
    elif perf == 2:
        recs.append({
            "area": "Performance Improvement",
            "priority": "High",
            "recommendation": "Assign a mentor and schedule monthly performance reviews.",
            "reason": "Performance score of 2 is below average."
        })

    if years >= 3 and promotions == 0 and perf >= 3:
        recs.append({
            "area": "Career Development",
            "priority": "High",
            "recommendation": "Review for promotion eligibility or lateral growth opportunities.",
            "reason": f"{int(years)} years with no promotion — retention risk."
        })

    if resign_prob is not None:
        if resign_prob >= 70:
            recs.append({
                "area": "Retention Risk",
                "priority": "Critical",
                "recommendation": "Immediate retention conversation — discuss career path and compensation.",
                "reason": f"Resignation probability is {resign_prob:.1f}% — critically high."
            })
        elif resign_prob >= 40:
            recs.append({
                "area": "Retention Risk",
                "priority": "High",
                "recommendation": "Schedule a retention check-in and address key dissatisfaction factors.",
                "reason": f"Resignation probability is {resign_prob:.1f}% — elevated risk."
            })

    recs.sort(key=lambda x: PRIORITY_ORDER.get(x["priority"], 99))

    if not recs:
        recs.append({
            "area": "Overall",
            "priority": "Low",
            "recommendation": "Maintain current performance — consider stretch goals or mentoring others.",
            "reason": "No significant improvement areas identified."
        })

    return recs
