
"""Rule-based risk alerts for saved portfolios."""

from app.database.models import RiskAlert, utc_now


# Default monitoring thresholds.
MAX_HOLDING_WEIGHT_PCT = 35.0
MAX_ALLOCATION_DRIFT_PCT = 5.0
MAX_ANNUALIZED_VOLATILITY_PCT = 25.0


def generate_risk_alerts(db, portfolio, monitoring_result):
    """Create, maintain, and resolve portfolio risk alerts."""

    conditions = []

    # Rule 1: Individual holding concentration.
    for holding in monitoring_result["current_weights"]:
        current_weight = holding["current_weight_pct"]

        if current_weight >= MAX_HOLDING_WEIGHT_PCT:
            conditions.append({
                "alert_type": f"concentration:{holding['id']}",
                "severity": "high" if current_weight >= 40 else "medium",
                "title": f"High concentration: {holding['name']}",
                "message": (
                    f"{holding['name']} currently represents "
                    f"{current_weight:.2f}% of the portfolio, exceeding "
                    f"the monitoring threshold of "
                    f"{MAX_HOLDING_WEIGHT_PCT:.2f}%."
                ),
                "metric_value": current_weight,
                "threshold_value": MAX_HOLDING_WEIGHT_PCT,
            })

    # Rule 2: Allocation drift from baseline.
    for holding in monitoring_result["current_weights"]:
        baseline_weight = holding["baseline_weight_pct"]
        current_weight = holding["current_weight_pct"]
        drift = abs(current_weight - baseline_weight)

        if drift >= MAX_ALLOCATION_DRIFT_PCT:
            conditions.append({
                "alert_type": f"allocation_drift:{holding['id']}",
                "severity": "high" if drift >= 10 else "medium",
                "title": f"Allocation drift: {holding['name']}",
                "message": (
                    f"{holding['name']} has moved from its baseline "
                    f"weight of {baseline_weight:.2f}% to "
                    f"{current_weight:.2f}%. The absolute deviation is "
                    f"{drift:.2f} percentage points."
                ),
                "metric_value": drift,
                "threshold_value": MAX_ALLOCATION_DRIFT_PCT,
            })

    # Rule 3: Annualized portfolio volatility.
    volatility = monitoring_result["annualized_volatility_pct"]

    if (
        volatility is not None
        and volatility >= MAX_ANNUALIZED_VOLATILITY_PCT
    ):
        conditions.append({
            "alert_type": "portfolio_volatility",
            "severity": "high" if volatility >= 35 else "medium",
            "title": "Elevated portfolio volatility",
            "message": (
                f"Annualized historical volatility is "
                f"{volatility:.2f}%, exceeding the configured "
                f"threshold of {MAX_ANNUALIZED_VOLATILITY_PCT:.2f}%."
            ),
            "metric_value": volatility,
            "threshold_value": MAX_ANNUALIZED_VOLATILITY_PCT,
        })

    active_types = {item["alert_type"] for item in conditions}

    # Load currently active alerts for this portfolio.
    existing_active = (
        db.query(RiskAlert)
        .filter(
            RiskAlert.portfolio_id == portfolio.id,
            RiskAlert.user_id == portfolio.user_id,
            RiskAlert.is_active.is_(True),
        )
        .all()
    )

    existing_by_type = {
        alert.alert_type: alert for alert in existing_active
    }

    # Resolve alerts whose conditions are no longer present.
    for alert in existing_active:
        if alert.alert_type not in active_types:
            alert.is_active = False
            alert.resolved_at = utc_now()

    created_alerts = []

    # Create new alerts, or refresh metrics for existing active alerts.
    for condition in conditions:
        alert = existing_by_type.get(condition["alert_type"])

        if alert:
            alert.severity = condition["severity"]
            alert.title = condition["title"]
            alert.message = condition["message"]
            alert.metric_value = round(
                float(condition["metric_value"]), 4
            )
            alert.threshold_value = round(
                float(condition["threshold_value"]), 4
            )
            continue

        alert = RiskAlert(
            portfolio_id=portfolio.id,
            user_id=portfolio.user_id,
            alert_type=condition["alert_type"],
            severity=condition["severity"],
            title=condition["title"],
            message=condition["message"],
            metric_value=round(
                float(condition["metric_value"]), 4
            ),
            threshold_value=round(
                float(condition["threshold_value"]), 4
            ),
            is_read=False,
            is_active=True,
        )

        db.add(alert)
        created_alerts.append(alert)

    db.commit()

    for alert in created_alerts:
        db.refresh(alert)

    return created_alerts
