import pandas as pd

PRIORITY_ORDER = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}


def generate_recommendations(employee: pd.Series, resign_prob: float = None) -> list[dict]:
    """
    Generate improvement recommendations for every employee based on behavioral metrics.
    Always returns at least 4 suggestions covering all key areas.

    Args:
        employee   : One row from the cleaned DataFrame.
        resign_prob: Estimated resignation risk (0–100).

    Returns:
        List of dicts with keys: area, priority, recommendation, reason.
    """
    recs = []

    training    = float(employee.get("Training_Hours", 0))
    overtime    = float(employee.get("Overtime_Hours", 0))
    sick_days   = float(employee.get("Sick_Days", 0))
    projects    = float(employee.get("Projects_Handled", 0))
    promotions  = float(employee.get("Promotions", 0))
    work_hours  = float(employee.get("Work_Hours_Per_Week", 40))
    years       = float(employee.get("Years_At_Company", 0))
    remote_freq = float(employee.get("Remote_Work_Frequency", 0))
    team_size   = float(employee.get("Team_Size", 5))
    score       = int(employee.get("Computed_Score", 3))

    # ── Training & Development ────────────────────────────────────────────────
    if training < 20:
        recs.append({
            "area": "Training & Development",
            "priority": "Critical" if score <= 1 else "High" if score <= 2 else "Medium",
            "recommendation": "Enroll in a structured skills development or certification program immediately.",
            "reason": f"Only {int(training)} training hours logged — far below the 40 h/year benchmark.",
        })
    elif training < 40:
        recs.append({
            "area": "Training & Development",
            "priority": "Medium",
            "recommendation": "Increase training participation — target at least 40 hours this year.",
            "reason": f"{int(training)} training hours is below average; consistent learning drives promotion eligibility.",
        })
    else:
        recs.append({
            "area": "Training & Development",
            "priority": "Low",
            "recommendation": "Continue upskilling — explore advanced certifications or leadership training.",
            "reason": f"{int(training)} training hours is good. Next step is depth, not breadth.",
        })

    # ── Work-Life Balance / Overtime ──────────────────────────────────────────
    if overtime > 40:
        recs.append({
            "area": "Work-Life Balance",
            "priority": "Critical",
            "recommendation": "Immediately redistribute workload and enforce overtime limits.",
            "reason": f"{int(overtime)} overtime hours is a burnout risk and will hurt long-term productivity.",
        })
    elif overtime > 20:
        recs.append({
            "area": "Work-Life Balance",
            "priority": "High",
            "recommendation": "Review task allocation and set clear boundaries on after-hours work.",
            "reason": f"{int(overtime)} overtime hours is elevated — monitor for sustained pressure.",
        })
    else:
        recs.append({
            "area": "Work-Life Balance",
            "priority": "Low",
            "recommendation": "Maintain current work-hour balance and encourage team to do the same.",
            "reason": f"Overtime at {int(overtime)} hours is within a healthy range.",
        })

    # ── Health & Attendance ───────────────────────────────────────────────────
    if sick_days > 15:
        recs.append({
            "area": "Health & Wellbeing",
            "priority": "Critical",
            "recommendation": "Initiate a confidential wellness check-in and explore flexible work options.",
            "reason": f"{int(sick_days)} sick days this year — likely disengagement or health issues.",
        })
    elif sick_days > 8:
        recs.append({
            "area": "Health & Wellbeing",
            "priority": "High",
            "recommendation": "Offer access to wellness resources and review workload for stress contributors.",
            "reason": f"{int(sick_days)} sick days is above average.",
        })
    else:
        recs.append({
            "area": "Health & Wellbeing",
            "priority": "Low",
            "recommendation": "Encourage participation in wellness programs to maintain good attendance.",
            "reason": f"Attendance is healthy at {int(sick_days)} sick days.",
        })

    # ── Project Contribution ──────────────────────────────────────────────────
    if projects < 5:
        recs.append({
            "area": "Project Engagement",
            "priority": "High",
            "recommendation": "Assign cross-functional projects to increase contribution and visibility.",
            "reason": f"Only {int(projects)} projects handled — insufficient for career growth.",
        })
    elif projects < 15:
        recs.append({
            "area": "Project Engagement",
            "priority": "Medium",
            "recommendation": "Take on at least one high-impact project per quarter to build a stronger track record.",
            "reason": f"{int(projects)} projects is average — more ownership signals leadership readiness.",
        })
    else:
        recs.append({
            "area": "Project Engagement",
            "priority": "Low",
            "recommendation": "Consider leading a project instead of contributing — build mentoring skills.",
            "reason": f"{int(projects)} projects handled — high contribution; next step is leadership.",
        })

    # ── Performance Score ─────────────────────────────────────────────────────
    if score == 1:
        recs.append({
            "area": "Performance Improvement",
            "priority": "Critical",
            "recommendation": "Create a formal Performance Improvement Plan (PIP) with measurable goals and 30-day checkpoints.",
            "reason": "Performance score of 1/5 is critically low — immediate structured intervention needed.",
        })
    elif score == 2:
        recs.append({
            "area": "Performance Improvement",
            "priority": "High",
            "recommendation": "Assign a senior mentor and conduct bi-weekly one-on-ones to track progress.",
            "reason": "Performance score of 2/5 is below acceptable — consistent support will accelerate improvement.",
        })
    elif score == 3:
        recs.append({
            "area": "Performance Growth",
            "priority": "Medium",
            "recommendation": "Set stretch goals this quarter — target one measurable improvement in projects or training.",
            "reason": "Performance score of 3/5 is average; a focused push can move this to Good within a cycle.",
        })
    elif score == 4:
        recs.append({
            "area": "Performance Growth",
            "priority": "Low",
            "recommendation": "Identify one high-impact area to sharpen — specialisation or team leadership.",
            "reason": "Performance score of 4/5 is strong. Edge improvements can push to Excellent.",
        })
    else:
        recs.append({
            "area": "Performance Excellence",
            "priority": "Low",
            "recommendation": "Leverage top performance to mentor others and lead strategic initiatives.",
            "reason": "Performance score of 5/5 — focus on sustaining this and multiplying impact across the team.",
        })

    # ── Career Development / Promotion ───────────────────────────────────────
    if years >= 3 and promotions == 0:
        recs.append({
            "area": "Career Development",
            "priority": "High" if score >= 3 else "Medium",
            "recommendation": "Initiate a promotion review or offer a lateral move with expanded responsibilities.",
            "reason": f"{int(years)} years at company with zero promotions — retention risk is high.",
        })
    elif years >= 2 and promotions == 0:
        recs.append({
            "area": "Career Development",
            "priority": "Medium",
            "recommendation": "Discuss a clear promotion roadmap with the employee in the next review cycle.",
            "reason": f"{int(years)} years without a promotion — set visible milestones to maintain motivation.",
        })
    else:
        recs.append({
            "area": "Career Development",
            "priority": "Low",
            "recommendation": "Continue building on current growth trajectory — document achievements for the next review.",
            "reason": f"{int(promotions)} promotion(s) in {int(years)} year(s) — on track.",
        })

    # ── Remote Work / Flexibility ─────────────────────────────────────────────
    if remote_freq == 0 and work_hours > 45:
        recs.append({
            "area": "Flexibility",
            "priority": "Medium",
            "recommendation": "Pilot 1–2 remote days per week to ease commute pressure and improve focus time.",
            "reason": f"No remote work combined with {int(work_hours)} h/week — flexibility may reduce attrition risk.",
        })
    elif remote_freq > 3:
        recs.append({
            "area": "Collaboration",
            "priority": "Low",
            "recommendation": "Schedule regular in-person or synchronous sessions to maintain team cohesion.",
            "reason": f"High remote frequency ({int(remote_freq)} days) — in-person touchpoints prevent isolation.",
        })

    # ── Resignation Risk ──────────────────────────────────────────────────────
    if resign_prob is not None:
        if resign_prob >= 65:
            recs.append({
                "area": "Retention Risk",
                "priority": "Critical",
                "recommendation": "Hold an immediate retention conversation — address career path, compensation, and workload together.",
                "reason": f"Resignation risk is {resign_prob:.0f}% — critically high. Act now.",
            })
        elif resign_prob >= 40:
            recs.append({
                "area": "Retention Risk",
                "priority": "High",
                "recommendation": "Schedule a retention check-in this week and identify the top two dissatisfaction drivers.",
                "reason": f"Resignation risk is {resign_prob:.0f}% — elevated. Early intervention is cheaper than replacement.",
            })
        elif resign_prob >= 20:
            recs.append({
                "area": "Retention Risk",
                "priority": "Medium",
                "recommendation": "Include this employee in the next engagement survey and monitor for early warning signs.",
                "reason": f"Resignation risk is {resign_prob:.0f}% — moderate. Worth monitoring.",
            })

    recs.sort(key=lambda x: PRIORITY_ORDER.get(x["priority"], 99))
    return recs
