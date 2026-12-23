"""Headless evaluation of NARRATE's control module (and, with DEMO_LLM_URL, of the whole pipeline).

The upstream classes run unchanged: simulation_http.Simulation, robot.Robot, controller.Controller.
The demo plays the part of the web page: it uploads a plan and its optimisations, or asks for a plan,
and calls the /next_task handler whenever the robot is idle.

Environment variables:
  DEMO_TASKS         comma list of stack,l_shape,pyramid,clean,wet,steak (default: all)
  DEMO_SEED0         first cube scene (default 100)
  DEMO_SCENES        cube scenes per task (default 10); the other tasks have one fixed scene
  DEMO_MODES         constraints,objective (default: both; `objective` empties the constraints)
  DEMO_LLM_URL       base URL of an OpenAI-compatible server; TP and OD then ask it
  DEMO_JOBS          parallel scenes (default 5)
  DEMO_OUT           output directory (default: a temporary one)
"""
import asyncio
import itertools
import json
import math
import os
import random
import sys
import tempfile
import time
import traceback
import warnings
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

from answers import TASKS  # noqa: E402

CUBES = ("blue_cube", "green_cube", "orange_cube", "red_cube")
OPENAI_URL = "https://api.openai.com/v1/chat/completions"


class FakeRequest:
    """Stands for the aiohttp request of the upload handlers."""

    def __init__(self, data):
        self.data = data

    async def json(self):
        return self.data


# ---------------------------------------------------------------- success checks (paper, Sec. V-A)
def check_stack(log):
    pos = log["final"]
    order = sorted(CUBES, key=lambda c: pos[c][2])
    levels = all(abs(pos[c][2] - (0.02 + 0.04 * i)) < 0.01 for i, c in enumerate(order))
    return levels and order[0] == "blue_cube", {"heights": {c: round(pos[c][2], 3) for c in CUBES}}


def check_pyramid(log):
    pos = log["final"]
    middle = (pos["blue_cube"][:2] + pos["red_cube"][:2]) / 2
    base = all(abs(pos[c][2] - 0.02) < 0.01 for c in ("blue_cube", "red_cube"))
    top = any(abs(pos[c][2] - 0.06) < 0.01 and np.linalg.norm(pos[c][:2] - middle) < 0.03
              for c in ("green_cube", "orange_cube"))
    return base and top, {"heights": {c: round(pos[c][2], 3) for c in CUBES}}


def _angle(u, v):
    return math.degrees(math.acos(np.clip(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1)))


def check_l(log):
    pos = log["final"]
    found = False
    if all(abs(pos[c][2] - 0.02) < 0.01 for c in CUBES):
        for a, b, c, d in itertools.permutations([pos[c][:2] for c in CUBES]):  # corner a, a-b-c long side
            close = max(np.linalg.norm(b - a), np.linalg.norm(c - b), np.linalg.norm(d - a)) < 0.15
            if close and _angle(b - a, c - b) < 20 and abs(_angle(b - a, d - a) - 90) < 20:
                found = True
                break
    return found, {"xy": {c: [round(float(v), 3) for v in pos[c][:2]] for c in CUBES}}


def check_clean(log):
    last = [s for s in log["steps"] if s["task"] == log["n_tasks"]]
    if len(last) < 20:
        return False, {"note": "last subtask not reached"}
    xy = np.array([s["pos"]["sponge"][:2] for s in last])
    contact = float(np.mean([s["contact"] for s in last]))
    path = float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())
    ang = np.unwrap(np.arctan2(*(xy - xy.mean(0)).T[::-1]))
    turns = float(abs(ang[-1] - ang[0]) / (2 * math.pi))
    return contact > 0.5 and path > 0.3, {
        "contact_fraction": round(contact, 2), "sponge_path_m": round(path, 2), "turns": round(turns, 2)}


def in_sink(p):  # opening between the four tables of the scene
    return -0.37 < p[0] < 0.07 and -0.52 < p[1] < -0.28


def check_wet(log):
    over = [bool(np.linalg.norm(s["pos"]["sponge"][:2] - s["pos"]["container"][:2]) < log["radius"]
                 and s["pos"]["sponge"][2] > s["pos"]["container"][2]) for s in log["steps"]]
    first = over.index(True) if any(over) else len(over)
    held = bool(over[first:]) and all(over[first:])
    end = in_sink(log["final"]["sponge"]) and in_sink(log["final"]["container"])
    return held and end, {
        "sponge_final": np.round(log["final"]["sponge"], 3).tolist(),
        "container_final": np.round(log["final"]["container"], 3).tolist(),
        "pan_below_sponge_after_first": round(float(np.mean(over[first:])), 3) if over[first:] else 0.0}


def check_steak(log):
    pos = log["final"]
    on_burner = float(np.linalg.norm(pos["pan"][:2] - pos["burner_plate"][:2]))
    # `burner_plate.position` is 0.13 m above the burner mesh (z = 0.17), where the pan comes to rest
    height = float(pos["pan"][2] - 0.17)
    steak = float(np.linalg.norm(pos["steak"][:2] - pos["pan"][:2]))
    ok = on_burner < 0.08 and -0.01 < height < 0.05 and steak < log["radius"] and pos["steak"][2] > pos["pan"][2] - 0.01
    return ok, {"pan_to_burner_xy_m": round(on_burner, 3), "pan_height_over_burner_m": round(height, 3),
                "steak_to_pan_xy_m": round(steak, 3), "steak_z": round(float(pos["steak"][2]), 3)}


CHECKS = {"stack": check_stack, "pyramid": check_pyramid, "l_shape": check_l,
          "clean": check_clean, "wet": check_wet, "steak": check_steak}


# ---------------------------------------------------------------- one run
def redirect_llm(url, record, seed):
    """Send the requests of llm.py to a local server instead of api.openai.com."""
    import llm

    original = llm.requests.post
    counter = itertools.count()

    def post(address, headers=None, json=None):
        if address != OPENAI_URL:
            raise RuntimeError(f"unexpected address {address}")
        # same payload; plain strings instead of the one-element content lists, and a seed
        body = dict(json, seed=seed * 1000 + next(counter))
        body["messages"] = [{"role": m["role"], "content": m["content"][0]["text"]} for m in json["messages"]]
        reply = original(url.rstrip("/") + "/v1/chat/completions", json=body, timeout=600)
        data = reply.json()
        record.append({"user": body["messages"][-1]["content"],
                       "answer": data["choices"][0]["message"]["content"] if "choices" in data else data})
        return reply

    llm.requests.post = post


def picture(sim, path):
    import cv2

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        frame = sim._retrieve_image()
    cv2.imwrite(str(path), cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR))


def run_scene(task, mode, seed, llm_url, out):
    env_name, query, answers, _, _ = TASKS[task]
    name = f"{task}_{mode}_{seed}"
    work = Path(tempfile.mkdtemp(prefix="narrate_"))
    (work / "data/ours/images").mkdir(parents=True)
    os.chdir(work)  # Simulation.reset() writes below ./data
    random.seed(seed)
    np.random.seed(seed)
    with open(Path(out) / f"{name}.log", "w", buffering=1) as logfile:
        os.dup2(logfile.fileno(), 1)  # also catches PyBullet and CasADi, which print from C++
        os.dup2(logfile.fileno(), 2)
        import robot as robot_module
        from config.config import SimulationConfig
        from simulation_http import Simulation

        clock = {"t": 0.0}
        # Upstream ends a subtask after 25 s of wall time. Count simulated seconds instead, so that the
        # result does not depend on the machine; only solves above 1 s (IPOPT failing) add their real time.
        robot_module.time = lambda: clock["t"]
        cfg = SimulationConfig()
        cfg.render = False
        cfg.task = env_name
        sim = Simulation(cfg)
        sim.env.reset = partial(sim.env.reset, seed=seed)
        dialogue = []
        if llm_url:
            redirect_llm(llm_url, dialogue, seed)
            sim.robot.cfg.method = "objective" if mode == "objective" else "optimization"
        sim.reset()
        bullet = sim.env.unwrapped.sim
        client, bodies = bullet.physics_client, bullet._bodies_idx
        objects = [o["name"] for o in sim.env.objects_info]
        plate = bodies.get("plate", bodies.get("container", bodies.get("pan")))
        steps, solve, ee, errors = [], [], [], []

        def positions():
            return {o: np.array(sim.observation[o]["position"]) for o in objects}

        def advance():
            sim.step()
            wall = sim.robot.MPC.solve_time
            clock["t"] += cfg.dt + (wall if wall > 1 else 0)
            ee.append([sim.observation[f"robot{r['name']}"][:3].copy() for r in sim.env.robots_info])
            solve.append(sim.robot.MPC.solve_time)
            touch = "plate" in bodies and any(
                client.getContactPoints(bodies[b], plate) for b in ("sponge", "sponge_scrub"))
            steps.append({"task": sim.task_counter, "pos": positions(), "contact": bool(touch)})

        while sim.robot.is_robot_busy():  # the idle controller needs a few steps to settle
            advance()
        idle_steps = len(steps)
        steps.clear()
        ee.clear()
        solve.clear()
        radius = 0.0
        if plate is not None:
            low, high = client.getAABB(plate)
            radius = (high[0] - low[0]) / 2

        if llm_url:
            asyncio.run(sim.http_make_plan(FakeRequest({"content": query})))
            planned = sim.plan["tasks"]
        else:
            items = answers()
            planned = [text for text, _ in items]
            optimizations = [dict(o) if o else None for _, o in items]
            if mode == "objective":  # as robot.py does for method == "objective"
                for o in filter(None, optimizations):
                    o["equality_constraints"], o["inequality_constraints"] = [], []
            asyncio.run(sim.http_upload_plan(FakeRequest({"query": query, "plan": {"tasks": planned}})))
            asyncio.run(sim.http_upload_optimizations(FakeRequest({"content": optimizations})))

        failed = 0
        while sim.task_counter < len(planned):
            before = sim.task_counter
            reply = json.loads(asyncio.run(sim.http_next_task(None)).text)
            print(f"[{sim.t:6.2f}s] {planned[before]} -> {reply[0]['content']}")
            if sim.task_counter == before:  # no usable optimisation: the page would ask again
                failed += 1
                errors.append(planned[before])
                if failed >= 3 or not llm_url:
                    break
                # the timer restarts, so wait for the robot before asking again
            advance()
            while sim.robot.is_robot_busy():
                advance()
        for _ in range(20):  # let released objects settle
            advance()

        path = np.array(ee)
        log = {"final": positions(), "steps": steps, "n_tasks": len(planned), "radius": radius}
        finished = sim.task_counter >= len(planned)
        ok, detail = CHECKS[task](log)
        picture(sim, Path(out) / f"{name}.png")
    dist = np.linalg.norm(np.diff(path, axis=0), axis=2).sum(axis=0)
    result = {
        "task": task, "mode": mode, "seed": seed, "success": bool(ok and finished), "finished": finished,
        "code_errors": errors, "sim_time_s": round(len(steps) * cfg.dt, 1), "ee_distance_m": np.round(dist, 2).tolist(),
        "mpc_solve_ms_mean": round(1000 * float(np.mean(solve)), 1),
        "slow_solves": int(np.sum(np.array(solve) > 1)), "idle_steps": idle_steps, "detail": detail}
    with open(Path(out) / f"{name}.json", "w") as f:
        json.dump(dict(result, plan=planned, dialogue=dialogue), f, indent=1)
    with open(Path(out) / f"{name}_trace.csv", "w") as f:  # every 5th step (0.25 s)
        f.write("t,subtask," + ",".join(f"{n}_{a}" for n in [f"ee{i}" for i in range(path.shape[1])] + objects
                                        for a in "xyz") + "\n")
        for i in range(0, len(steps), 5):
            row = np.concatenate([path[i].ravel()] + [steps[i]["pos"][o] for o in objects])
            f.write(f"{i * cfg.dt:.2f},{steps[i]['task']}," + ",".join(f"{v:.3f}" for v in row) + "\n")
    return result


def safe_run(job):
    try:
        return run_scene(*job)
    except Exception as error:  # reported as a failed run, never hidden
        traceback.print_exc()
        return {"task": job[0], "mode": job[1], "seed": job[2], "success": False, "finished": False,
                "crash": f"{type(error).__name__}: {error}"}


def main():
    env = os.environ.get
    out = Path(env("DEMO_OUT") or tempfile.mkdtemp(prefix="narrate_out_"))
    llm_url = env("DEMO_LLM_URL", "")
    seed0, scenes = int(env("DEMO_SEED0", "100")), int(env("DEMO_SCENES", "10"))
    tasks = env("DEMO_TASKS", ",".join(TASKS)).split(",")
    modes = env("DEMO_MODES", "constraints,objective").split(",")
    jobs = [(t, m, s, llm_url, str(out)) for m in modes for t in tasks
            for s in range(seed0, seed0 + (scenes if TASKS[t][0] == "Cubes" or llm_url else 1))]
    source = f"language model at {llm_url}" if llm_url else "recorded (clean) and hand-written answers, no LLM"
    print(f"[demo] {len(jobs)} runs; source of plans and optimisations: {source}", flush=True)
    start, results = time.time(), []
    # one fresh process per run: the simulator fork creates some bodies in the default PyBullet client
    with get_context("spawn").Pool(int(env("DEMO_JOBS", "5")), maxtasksperchild=1) as pool:
        for r in pool.imap(safe_run, jobs, chunksize=1):
            results.append(r)
            print("[demo] " + json.dumps(r), flush=True)

    passed = True
    print("\n[demo] task     mode         success   rate   paper   time[s]  EE dist[m] (means over successful runs)")
    for mode in modes:
        for task in tasks:
            rows = [r for r in results if (r["task"], r["mode"]) == (task, mode)]
            good = [r for r in rows if r["success"]]
            rate = 100 * len(good) / len(rows)
            paper = TASKS[task][3 if mode == "constraints" else 4]
            t = f"{np.mean([r['sim_time_s'] for r in good]):7.1f}" if good else "      -"
            d = f"{np.mean([np.mean(r['ee_distance_m']) for r in good]):6.2f}" if good else "     -"
            print(f"[demo] {task:8s} {mode:12s} {len(good):2d}/{len(rows):<3d} {rate:6.0f}%  {paper:4d}%  {t}  {d}")
            passed &= mode != "constraints" or rate >= paper
    with open(out / "summary.json", "w") as f:
        json.dump(results, f, indent=1)
    print(f"[demo] wall time {time.time() - start:.0f} s, files in {out}")
    if llm_url:
        print("[demo] RESULT: DONE (stand-in language model: success rates are not the paper's method)")
        return 0
    print(f"[demo] RESULT: {'PASS' if passed else 'FAIL'} "
          "(control module; criterion: success rate with constraints >= the paper's NARRATE rate in every task)")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
