import asyncio
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from apscheduler.schedulers.asyncio import AsyncIOScheduler

from app.core.config import get_settings



def run_fetch_edgar() -> None:
    subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "fetch_edgar.py")], check=True)


async def main() -> None:
    settings = get_settings()
    scheduler = AsyncIOScheduler(timezone="America/Chicago")
    scheduler.add_job(run_fetch_edgar, "cron", hour=6, minute=0, id="fetch_edgar_daily", replace_existing=True)
    scheduler.start()
    print(f"scheduler_started job=fetch_edgar_daily env={settings.app_env}")
    try:
        while True:
            await asyncio.sleep(3600)
    finally:
        scheduler.shutdown()


if __name__ == "__main__":
    asyncio.run(main())

