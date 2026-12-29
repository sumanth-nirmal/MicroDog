"""Plateau rule: stop a training run once the task metrics stop improving.
Usage: python -m microdog.plateau_stop <train_log> <train_pid> [min_iter=1500] [window=500] [tol=0.01]
For tasks that follow a speed command (walk, run, skate). <train_log> is the text the training command prints, saved to a file.
After every curriculum has reached its final stage (min_iter iterations into this run), compares the mean
error_vel_xy and error_vel_yaw of the last `window` iterations with the `window` before; if neither improved
by more than tol (1%), saves the decision to logs_live/plateau.log and stops the run (SIGINT, so the last
checkpoint is the most recent save_interval one). Checks every 5 minutes."""
import os, re, signal, sys, time
import numpy as np

log, pid = sys.argv[1], int(sys.argv[2])
min_iter, W, tol = (int(sys.argv[3]) if len(sys.argv) > 3 else 1500), (int(sys.argv[4]) if len(sys.argv) > 4 else 500), (float(sys.argv[5]) if len(sys.argv) > 5 else 0.01)
out = "logs_live/plateau.log"; os.makedirs("logs_live", exist_ok=True)
def say(s):
    open(out, "a").write(time.strftime("[%H:%M] ") + s + "\n")
def parse():
    it, first, rows = None, None, {}
    for line in open(log):
        m = re.search(r"Learning iteration (\d+)/", line)
        if m:
            it = int(m.group(1)); first = it if first is None else first; continue
        for k in ("error_vel_xy", "error_vel_yaw"):
            if it is not None and f"Metrics/twist/{k}:" in line:
                rows.setdefault(it, {})[k] = float(line.split(":")[-1])
    return first, rows
say(f"watching {log} pid {pid}: stop when xy & yaw errors improve <{tol:.0%} over {W} it (after {min_iter} it)")
while True:
    try: os.kill(pid, 0)
    except OSError: say("training ended on its own"); break
    first, rows = parse()
    its = sorted(i for i in rows if len(rows[i]) == 2)
    if its and its[-1] - first >= max(min_iter, 2 * W):
        last = [rows[i] for i in its if i > its[-1] - W]; prev = [rows[i] for i in its if its[-1] - 2 * W < i <= its[-1] - W]
        gains = {k: 1 - np.mean([r[k] for r in last]) / np.mean([r[k] for r in prev]) for k in ("error_vel_xy", "error_vel_yaw")}
        say(f"iter {its[-1]}: improvement over last {W}: xy {gains['error_vel_xy']:+.1%}, yaw {gains['error_vel_yaw']:+.1%}")
        if any(g < -0.10 for g in gains.values()):
            say(f"REGRESSION at iter {its[-1]} (errors grew >10%): NOT stopping, flagged for review")
        elif all(abs(g) < tol for g in gains.values()):
            say(f"PLATEAU at iter {its[-1]}: stopping training (pid {pid})"); os.kill(pid, signal.SIGINT); break
    time.sleep(300)
