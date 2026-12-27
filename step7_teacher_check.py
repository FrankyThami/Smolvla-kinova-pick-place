"""
step7_teacher_check.py  --  Can the test scenes be solved at all?

Runs the scripted teacher (which is told the true positions) on the same 290 scenes that are used to test SmolVLA:
standard and mirrored layouts, the five layouts of Test A, Tests B and C and the control. No GPU or camera images needed.

    python step7_teacher_check.py

One line per episode is saved in  results/teacher_all_tests_episodes.csv
(choose another file with --out). Expected result: 289 of 290 scenes solved.
"""
import argparse
import csv
import os

import numpy as np

from distractor_env import DistractorEnv
from expert_controller import plan_episode
from pick_place_env import PickPlaceEnv
from step3_baseline import LAYOUTS, sample_layout

HERE = os.path.dirname(os.path.abspath(__file__))


def plan(env, target, seed):
    """The teacher adds the same small seeded variations as in the demonstrations (watch_live.py does this too).
    The planner moves the yellow cube. For the red target it is pointed at the red cube while it plans."""
    if target == "yellow":
        return plan_episode(env, np.random.default_rng(seed))
    saved = env._cube_body, env._cube_qadr
    env._cube_body, env._cube_qadr = env._red_body, env._red_qadr
    try:
        return plan_episode(env, np.random.default_rng(seed))
    finally:
        env._cube_body, env._cube_qadr = saved


def run(env, seed, target="yellow"):
    """Play the planned motion, then hold still until success or the time limit. Returns (success, time in s)."""
    actions = plan(env, target, seed)
    if actions is None:
        return 0, ""
    k = 0
    while True:
        _, _, success, timeout, _ = env.step(actions[min(k, len(actions) - 1)])
        k += 1
        if success:
            return 1, round(float(env._success_start_time), 2)
        if timeout:
            return 0, ""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(HERE, "results", "teacher_all_tests_episodes.csv"))
    args = p.parse_args()
    rows = []

    def record(test, seed, env, target="yellow"):
        cube = env.data.xpos[env._cube_body if target == "yellow" else env._red_body].copy()
        box = env.data.mocap_pos[env._box_mocap].copy()
        ok, t = run(env, seed, target)
        rows.append(dict(test=test, seed=seed, success=ok, completion_time_s=t,
                         cube_x=round(float(cube[0]), 3), cube_y=round(float(cube[1]), 3),
                         box_x=round(float(box[0]), 3), box_y=round(float(box[1]), 3)))

    env = PickPlaceEnv(camera_names=(), max_seconds=30.0)
    for seed in range(1000, 1050):
        env.reset(seed=seed)
        record("standard", seed, env)
    for seed in range(1000, 1050):
        _, info = env.reset(seed=seed)
        c, b = info["cube_pos"].copy(), info["box_pos"].copy()
        env.reset(seed=seed, cube_xy=(c[0], -c[1]), box_xy=(b[0], -b[1]))
        record("mirrored", seed, env)
    for layout in LAYOUTS:
        for seed in range(1000, 1020):
            c, b = sample_layout(layout, np.random.default_rng(seed))
            env.reset(seed=seed)
            env.reset(seed=seed, cube_xy=c, box_xy=b)
            record("A_" + layout, seed, env)
    for name, target, far in (("B_red_near_target_yellow", "yellow", False), ("control_red_far", "yellow", True),
                              ("C_red_near_target_red", "red", False)):
        env = DistractorEnv(target=target, red_far=far, camera_names=(), max_seconds=30.0)
        for seed in range(1000, 1030):
            env.reset(seed=seed)
            record(name, seed, env, target)

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for test in dict.fromkeys(r["test"] for r in rows):
        mine = [r for r in rows if r["test"] == test]
        print(f"{test:28s} {sum(r['success'] for r in mine)}/{len(mine)}")
    print(f"Total: {sum(r['success'] for r in rows)}/{len(rows)}   saved in {args.out}")


if __name__ == "__main__":
    main()
