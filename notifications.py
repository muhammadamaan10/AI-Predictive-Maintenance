
import os
import smtplib
from email.message import EmailMessage


def send_email_alert(
    machine_id,
    probability,
    risk,
    recommendations,
):
    """
    Send an email alert for a high-risk prediction.

    Configure the SMTP environment variables before use.
    """

    if risk != "HIGH":
        return False, "Email alerts are only sent for HIGH risk."

    smtp_host = os.getenv("SMTP_HOST")
    smtp_port = int(os.getenv("SMTP_PORT", "587"))
    smtp_user = os.getenv("SMTP_USER")
    smtp_password = os.getenv("SMTP_PASSWORD")
    recipient = os.getenv("ALERT_EMAIL_TO")

    required = [
        smtp_host,
        smtp_user,
        smtp_password,
        recipient,
    ]

    if not all(required):
        return False, (
            "Email is not configured. Set SMTP_HOST, SMTP_USER, "
            "SMTP_PASSWORD and ALERT_EMAIL_TO."
        )

    message = EmailMessage()
    message["Subject"] = (
        f"HIGH MACHINE FAILURE RISK - {machine_id}"
    )
    message["From"] = smtp_user
    message["To"] = recipient

    actions = "\n".join(
        f"- {item}" for item in recommendations
    )

    message.set_content(
        f"""AI PREDICTIVE MAINTENANCE ALERT

Machine ID: {machine_id}
Risk Level: {risk}
Estimated Failure Probability: {probability * 100:.2f}%

Recommended Actions:
{actions}

Please review the machine readings and follow site safety
and maintenance procedures.

This is a model estimate, not confirmation of a failure.
"""
    )

    try:
        with smtplib.SMTP(smtp_host, smtp_port, timeout=15) as server:
            server.starttls()
            server.login(smtp_user, smtp_password)
            server.send_message(message)

        return True, "High-risk email alert sent."

    except (OSError, smtplib.SMTPException) as exc:
        return False, f"Email delivery failed: {exc}"