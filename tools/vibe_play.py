"""One seeded run with a Mistral Vibe model as the `agentic` backend: the model alone makes every decision.

The agent's questions (hands, discards, shop, packs, blinds, consumables) go to one Vibe conversation that
lasts the whole run, through the vault's skills/fan-out-review/vibe_run.py `Session` (Vibe's own vibe-acp
run headless on the owner's own sign-in, sandboxed read-only, under nice -n 19). Each message is the
context the agent built, the question and its options numbered in the agent's order; the answer ends with
MOVE / WHY / PLAN lines. A question the model doesn't answer (no valid MOVE after one reminder, a timeout)
returns nothing, so the backend's own fallback fires and is counted: a run with fallbacks isn't the model's.

The game runs natively, without a window, as balatro-advisor's bot runs it (its LÖVE build and BotMods in
~/.local/share/balatro-advisor/native; the bot's own profile, so the owner's saves are untouched).

    PYTHONPATH=. .venv/bin/python tools/vibe_play.py --model mistral-5-0-flash --seed BAVANG02 \
        --deck ANAGLYPH --stake GOLD

Writes logs/vibe/<seed>-<model>.jsonl (every question, the answer, why, plan, time and tokens) and appends
the run's result to logs/vibe/results.jsonl.
"""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
VIBE_RUN = Path(os.environ.get("BAV_VIBE_RUN") or
                "/media/timo/Storage/Proton Drive/Obsidian/Obsidian hoidla/AI/Agentic/skills/fan-out-review/vibe_run.py")
sys.path.insert(0, str(VIBE_RUN.parent))

from sidecar.bench import BalatroBenchmark  # noqa: E402
from vibe_run import Session, NotStarted  # noqa: E402

HOME = Path.home()
NATIVE = HOME / ".local/share/balatro-advisor/native"
GAME_EXE = HOME / ".steam/debian-installation/steamapps/common/Balatro/Balatro.exe"
# What the model mustn't read: earlier runs of the same seeds, the owner's notes on them, the advisor.
HIDE = [HOME / ".local/share/balatro-advisor", HOME / ".cargo/bin", ROOT.parent,
        Path("/media/timo/Storage/Proton Drive/Obsidian/Obsidian hoidla/Arvutimängud/Balatro")]

GUIDE = """You're playing one run of Balatro ({deck} Deck, {stake} Stake) on your own: every decision is yours, \
the hands included. Each message is one decision: the game's state, the question and its numbered options. \
This conversation lasts the whole run, so your earlier reasons and plans are here.

Moves happen only through your answer. End every answer with exactly these three lines:
MOVE: <the option's number in [ ]>
WHY: <one line>
PLAN: <one line: what you're working toward over the next antes; = if unchanged>"""


def start_game():
    """The game natively with the bot's mods, no window; returns its process once BalatroBot answers."""
    env = dict(os.environ, LD_LIBRARY_PATH=str(NATIVE / "love/lib"), LD_PRELOAD=str(NATIVE / "liblovely.so"),
               BALATROBOT_HEADLESS="1", SDL_VIDEODRIVER="offscreen")
    log = open(NATIVE / "game.log", "w")
    game = subprocess.Popen([str(NATIVE / "love/bin/love"), str(GAME_EXE), "--mod-dir", str(NATIVE / "BotMods")],
                            cwd=str(GAME_EXE.parent), env=env, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)
    os.setpriority(os.PRIO_PROCESS, game.pid, 19)
    return game


class VibePlayer:
    def __init__(self, model, thinking, deck, stake, seed, out_dir):
        self.model, self.thinking, self.deck, self.stake = model, thinking, deck, stake
        self.out_dir = out_dir
        self.log = out_dir / f"{seed}-{model}.jsonl"
        self.session, self.restarts, self.moves = None, 0, []
        self.counts = {"decisions": 0, "answered": 0, "tokens": 0, "minutes": 0.0, "budget_used_eur": [budget()]}

    def _start(self):
        self.session = Session(self.model, self.thinking, self.out_dir / f"vibe-{self.model}{self.restarts or ''}",
                               hide=HIDE, user_instructions=False).start()
        intro = GUIDE.format(deck=self.deck.title(), stake=self.stake.title())
        if self.moves:
            intro += "\n\nThe conversation restarted mid-run. Your last moves:\n" + "\n".join(self.moves[-30:])
        return intro

    def hook(self, *args):
        """The backend's decision hook. The backend swallows a hook's exception and falls back, which would
        quietly turn the run into Python's play: an error here stops the run instead."""
        try:
            return self._answer(*args)
        except Exception as e:
            import traceback
            traceback.print_exc()
            raise SystemExit(f"the driver failed on a question ({e}): run stopped, no fallback play")

    def _answer(self, context, question_id, instructions, criteria):
        keys = list(criteria)
        text = (f"{context}\n\nQuestion ({question_id}): {instructions}\n\nOptions:\n"
                + "\n".join(f"[{i}] {k}: {criteria[k]}" for i, k in enumerate(keys)))
        self.counts["decisions"] += 1
        rec = {"time": int(time.time()), "question": question_id, "options": keys, "turns": []}
        pick = why = plan = None
        for attempt in range(2):
            if self.session is None or not self.session.alive():
                try:
                    msg = self._start() + "\n\n---\n\n" + text
                except NotStarted as e:
                    raise SystemExit(f"the Vibe session didn't start: {e}")
            else:
                msg = text if attempt == 0 else "Your answer had no valid MOVE line. End with MOVE: <number>, WHY: and PLAN: lines."
            r = self.session.turn(msg, timeout=10, idle=90)
            rec["turns"].append({"status": r["status"], "minutes": r["minutes"], "tokens": r["tokens"],
                                 "reply": r["text"][-1200:]})
            self.counts["minutes"] += r["minutes"]
            self.counts["tokens"] += (r["tokens"] or {}).get("totalTokens", 0)
            m = re.search(r"MOVE:\s*[*\[]*\s*(\d+)", r["text"])
            if m and int(m.group(1)) < len(keys):
                pick = keys[int(m.group(1))]
                why = (re.search(r"WHY:\s*(.+)", r["text"]) or [None, ""])[1].strip()
                plan = (re.search(r"PLAN:\s*(.+)", r["text"]) or [None, ""])[1].strip()
                break
            if r["status"] in ("timeout", "ended"):
                self.session.close()
                self.restarts += 1
        rec.update(pick=pick, why=why, plan=plan)
        with open(self.log, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if pick is not None:
            self.counts["answered"] += 1
            self.moves.append(f"- {question_id}: {pick} · {why}")
        print(f"  MODEL {question_id}: {pick or 'NO ANSWER (fallback)'}\n    why: {why}\n    plan: {plan}", flush=True)
        return pick

    def close(self):
        if self.session is not None:
            self.session.close()
            self.session = None
        time.sleep(15)  # the month's spend lags a few seconds
        self.counts["budget_used_eur"].append(budget())


def budget():
    try:
        from usage import mistral_budget  # beside vibe_run.py
        return round(mistral_budget()["windows"][0]["used"], 3)
    except Exception:
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", default="mistral-5-0-flash")
    p.add_argument("--thinking", default="high", choices=["low", "high", "max"])
    p.add_argument("--seed", required=True)
    p.add_argument("--deck", default="RED")
    p.add_argument("--stake", default="WHITE")
    p.add_argument("--max-chars", type=int, default=16000,
                   help="the context per question: the agent's 4000 default cuts an LLM's markdown gamestate")
    args = p.parse_args()
    out = ROOT / "logs/vibe"
    out.mkdir(parents=True, exist_ok=True)
    bench = BalatroBenchmark(backend="agentic", deck=args.deck, stake=args.stake)
    player = VibePlayer(args.model, args.thinking, args.deck, args.stake, args.seed, out)
    bench.agent.backend.decision_hook = player.hook
    bench.agent.backend.max_chars = args.max_chars
    bench.model = args.model
    game = start_game()
    try:
        for _ in range(90):
            if bench.client.health():
                break
            time.sleep(2)
        else:
            raise SystemExit("BalatroBot didn't answer within 3 minutes of starting the game")
        time.sleep(8)
        result = bench.run_single_benchmark(args.seed)
    finally:
        player.close()
        os.killpg(game.pid, signal.SIGTERM)
    result.update(deck=args.deck, stake=args.stake, thinking=args.thinking, vibe=player.counts,
                  commit=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                        capture_output=True, text=True).stdout.strip())
    with open(out / "results.jsonl", "a") as f:
        f.write(json.dumps(result) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
