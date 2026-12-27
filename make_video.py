"""
make_video.py  --  record an MP4 video of the robot doing the task:
a 3D view of the scene (left) plus the robot's own two cameras (right: front above, wrist below).
Under the picture a caption bar shows the model, layout, seed, time, the sentence the robot was told and the result.

The three standard demo videos (Round 2 model, re-plan every 10 steps):

    $M2 = "outputs\\train_gen3_v2\\checkpoints\\010000\\pretrained_model"
    python make_video.py --model-id $M2 --name test1                                   normal scene, yellow cube -> yellow box
    python make_video.py --model-id $M2 --swap --name test2                            mirrored scene (cube left, box right)
    python make_video.py --model-id $M2 --red-cube --target red --name test3           red cube on the table, told "pick the red cube"

More options:
    --seeds 1000 1001 1002     which scenes to film (default: 1000 1001 1002), one after another in the same video
    --red-cube                 add the red cube to the table (default target stays yellow = Test B)
    --target red               the sentence and the success check are about the red cube (needs --red-cube)
    --prompt "..."             use your own sentence
    --who teacher              the scripted teacher instead of SmolVLA (for comparison; yellow target only)
    --name test1               file name (without .mp4); without it a name with date and time is used
    --out FOLDER               where to save (default: outputs\\videos)

The re-plan interval is 10 steps unless you set  $env:SMOLVLA_REPLAN="50"  first. SWAP_SIDES=1 still works like --swap.
Note: SmolVLA samples its actions randomly, so an episode can end differently each time you run it.
"""
import argparse
import os
from datetime import datetime

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pick_place_env import PickPlaceEnv
from vla_agent import Gen3ToSO100Adapter

HERE = os.path.dirname(os.path.abspath(__file__))
FPS = 20
BIG_W, BIG_H, SIDE, BAR = 640, 480, 240, 80        # 3D view, size of each camera picture, caption bar height
SURFACE, INK = (26, 26, 25), (240, 239, 236)
GREEN, RED, GREY = (12, 163, 12), (240, 110, 100), (195, 194, 183)
PROMPTS = {
    "yellow": "pick the yellow cube and put it in the yellow box",
    "red": "pick the red cube and put it in the yellow box",
}


def get_font(size):
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


FONT = get_font(24)
FONT_SMALL = get_font(20)


class Filmer:
    def __init__(self, env):
        self.env = env
        self.renderer = mujoco.Renderer(env.model, BIG_H, BIG_W)
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = [0.3, 0.0, 0.2]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 1.7, 135, -25

    def frame(self, obs, left_text, status, color, second_line):
        self.renderer.update_scene(self.env.data, camera=self.cam)
        big = self.renderer.render().copy()
        small = [np.asarray(Image.fromarray(obs["images"][k]).resize((SIDE, SIDE))) for k in ("front", "wrist")]
        picture = np.concatenate([big, np.concatenate(small, axis=0)], axis=1)
        bar = Image.new("RGB", (picture.shape[1], BAR), SURFACE)
        draw = ImageDraw.Draw(bar)
        draw.text((14, 10), left_text, font=FONT, fill=INK)
        draw.text((picture.shape[1] - 14 - draw.textlength(status, font=FONT), 10), status, font=FONT, fill=color)
        draw.text((14, 46), second_line, font=FONT_SMALL, fill=GREY)
        return np.concatenate([picture, np.asarray(bar)], axis=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--who", choices=["smolvla", "teacher"], default="smolvla")
    p.add_argument("--model-id", default="lerobot/smolvla_base")
    p.add_argument("--label", default=None, help="name shown in the video")
    p.add_argument("--prompt", default=None, help="default: the sentence that matches --target")
    p.add_argument("--seeds", type=int, nargs="+", default=[1000, 1001, 1002])
    p.add_argument("--max-seconds", type=float, default=30.0)
    p.add_argument("--swap", action="store_true", help="mirrored layout: cube on the LEFT, box on the RIGHT")
    p.add_argument("--red-cube", action="store_true", help="add a red cube to the table (Tests B and C)")
    p.add_argument("--target", choices=["yellow", "red"], default="yellow", help="which cube must end up in the box (red needs --red-cube)")
    p.add_argument("--name", default=None, help="file name without .mp4, for example test1")
    p.add_argument("--out", default=os.path.join(HERE, "outputs", "videos"))
    args = p.parse_args()

    if args.target == "red" and not args.red_cube:
        p.error("--target red needs --red-cube (there is no red cube on the table otherwise)")
    if args.who == "teacher" and args.target == "red":
        p.error("the scripted teacher is only set up for the yellow cube here")
    os.environ.setdefault("SMOLVLA_REPLAN", "10")
    swapped = args.swap or bool(os.environ.get("SWAP_SIDES"))
    replan = os.environ.get("SMOLVLA_REPLAN")
    prompt = args.prompt or PROMPTS[args.target]
    label = args.label or ("scripted teacher" if args.who == "teacher" else "SmolVLA")
    layout = "mirrored" if swapped else "standard"
    second_line = f'told: "{prompt}"' + ("   |   red cube on the table" if args.red_cube else "")

    agent = adapter = None
    if args.who == "teacher":
        from expert_controller import plan_episode
        from record_demos import env_action_to_model
        adapter = Gen3ToSO100Adapter()
    else:
        from vla_agent import SmolVLAAgent
        agent = SmolVLAAgent(args.model_id)

    cams = ("front", "wrist")
    if args.red_cube:
        from distractor_env import DistractorEnv
        env = DistractorEnv(target=args.target, camera_names=cams, max_seconds=args.max_seconds)
    else:
        env = PickPlaceEnv(camera_names=cams, max_seconds=args.max_seconds)
    film = Filmer(env)
    os.makedirs(args.out, exist_ok=True)
    if args.name:
        tag = args.name[:-4] if args.name.lower().endswith(".mp4") else args.name
    else:
        tag = f"{args.who}_{layout}" + ("_redcube" if args.red_cube else "") + (f"_replan{replan}" if args.who == "smolvla" else "")
        tag += f"_{datetime.now():%Y%m%d_%H%M%S}"
    path = os.path.join(args.out, f"{tag}.mp4")
    writer = imageio.get_writer(path, fps=FPS, codec="libx264", macro_block_size=1)

    results, lines = [], []
    for seed in args.seeds:
        obs, info = env.reset(seed=seed)
        if swapped:   # mirror the scene: cube on the LEFT, box on the RIGHT
            c, b = info.get("yellow_pos", info["cube_pos"]), info["box_pos"]
            obs, info = env.reset(seed=seed, cube_xy=(c[0], -c[1]), box_xy=(b[0], -b[1]))
        plan, i = None, 0
        if args.who == "teacher":
            plan = plan_episode(env, np.random.default_rng(seed))
        else:
            agent.reset()
        while True:
            if plan is not None:
                if i >= len(plan):
                    break
                action = adapter.action_for_env(env_action_to_model(plan[i]), obs["state"])
                i += 1
            else:
                action = agent.act(obs, prompt)
            obs, _, terminated, truncated, info = env.step(action)
            left = f"{label}   |   {layout} layout   |   seed {seed}   |   {info['sim_time']:4.1f} s"
            writer.append_data(film.frame(obs, left, "running", GREY, second_line))
            if terminated or truncated:
                break
        ok = bool(info["success"])
        status, color = (f"SUCCESS in {info['success_time']:.1f} s", GREEN) if ok else ("NOT SUCCESSFUL", RED)
        left = f"{label}   |   {layout} layout   |   seed {seed}   |   {info['sim_time']:4.1f} s"
        last = film.frame(obs, left, status, color, second_line)
        for _ in range(int(1.5 * FPS)):   # hold the last picture for 1.5 s
            writer.append_data(last)
        results.append(ok)
        lines.append(f"seed {seed}: {status}")
        print(f"seed {seed}: {status}")
    writer.close()

    summary = f"{sum(results)} of {len(results)} successful"
    with open(os.path.join(args.out, f"{tag}.txt"), "w") as f:     # a small note next to the video: what is in it
        extra = f", re-plan every {replan} steps" if args.who == "smolvla" else ""
        f.write(f"{tag}.mp4\n{label}, {layout} layout, red cube: {'yes' if args.red_cube else 'no'}{extra}\n")
        f.write(f'sentence: "{prompt}"\nmodel: {args.model_id if args.who == "smolvla" else "scripted teacher"}\n')
        f.write("\n".join(lines) + f"\n{summary}\n")
    print(f"\n{summary}.  Video saved: {path}")


if __name__ == "__main__":
    main()