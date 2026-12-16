"""Reuse the already tested identity and ownership checks. No new calls into the old run loop."""
from pathlib import Path
here=Path(__file__).resolve().parent
base=(here.parent/'night127/night.py').read_text()
pre=base[:base.index('def bench(')]
pre=pre.replace('12, 16, 23, tzinfo','12, 16, 23, 55, tzinfo').replace('END = START + dt.timedelta(hours=7)','')
pre=pre.replace("if not START <= now() < END - dt.timedelta(minutes=4):","if now() < START:")
pre=pre.replace("""        if now() >= END - dt.timedelta(minutes=30):
            raise InterruptedError('Insufficient remaining time for another role')
""","")
pre=pre.replace("HERE/'sources.json'","HERE/'kit_sources.json'").replace("N/'src'/name","N/name")
pre=pre.replace("time.sleep(3 if clear else 45)","""if not clear:
            say('Awaiting validated handover. No unrelated PID signaled.')
        time.sleep(3 if clear else 30)""")
pre=pre.replace("failures = 0","failures = 0").replace("ownership.update(identify(cid, state, name, args))","""rec=identify(cid, state, name, args)
                ownership.update(rec)""")
(here/'controller.py').write_text(pre+(here/'schedule_body.py').read_text())
