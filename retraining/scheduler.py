"""
ZTM — retraining/scheduler.py
===============================
Runs the retraining pipeline on a weekly schedule.
Keeps running in the background — start it once and forget it.

Run:
  python retraining/scheduler.py

Or add to Windows Task Scheduler / cron for automatic weekly runs.
"""

import schedule
import time
import logging
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

logging.basicConfig(level=logging.INFO, format="[ZTM-Scheduler] %(message)s")
log = logging.getLogger(__name__)


def run_retrain():
    log.info("Scheduled retraining triggered...")
    try:
        from retraining.pipeline import retrain
        result = retrain(force=False)
        if result.get("skipped"):
            log.info("Skipped — no new feedback data this week")
        elif result.get("deployed"):
            log.info(f"Model updated: F1 {result['f1_old']} → {result['f1_new']}")
        else:
            log.warning(f"Not deployed: {result.get('reason')}")
    except Exception as e:
        log.error(f"Retraining failed: {e}")


# Run every Sunday at 2:00 AM
schedule.every().sunday.at("02:00").do(run_retrain)

log.info("Scheduler started — retraining runs every Sunday at 02:00")
log.info("Press Ctrl+C to stop")

# Run immediately on first start if forced
if "--now" in sys.argv:
    log.info("--now flag: running immediately")
    run_retrain()

while True:
    schedule.run_pending()
    time.sleep(60)