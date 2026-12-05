"""Play back a recorded LeRobot episode — all camera feeds including depth — while the
arm replays the trajectory, with a STOP button that halts the robot immediately.

    ./replay_rgbd.py --root ~/so101-data/rgbd_probe2          # Video + Roboter
    ./replay_rgbd.py --root ... --no-robot                              # nur Video
    ./replay_rgbd.py --root ... --selftest                              # ohne GUI, prueft Dekodierung

Safety:
  * The robot only moves after pressing "ROBOTER STARTEN".
  * It first approaches the trajectory's first pose over --approach-s seconds
    instead of jumping there.
  * STOP (button, ESC or window close) breaks the control loop within one step and
    then holds the current position with torque on, so the arm does not drop.
  * max_relative_target clamps every step as a backstop against a runaway goal.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import tkinter as tk
from dataclasses import dataclass, field
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageTk

from lerobot.datasets.video_utils import dequantize_depth

RGB_BG = "#101014"
FG = "#e8e8ee"


# --------------------------------------------------------------------------- data


def _row_without_metadata(root: Path, info: dict, episode: int) -> tuple[int, pd.DataFrame, pd.Series]:
    """Fallback for a recording that has no meta/episodes yet.

    Physical AI Studio keeps an unfinished session under storage/cache/<uuid>, where
    only info.json, the data parquet and the videos exist. The videos are a straight
    concatenation of the episodes, so each episode's offset is the frame count of all
    preceding ones.
    """
    data_path = root / info["data_path"].format(chunk_index=0, file_index=0)
    if not data_path.exists():
        raise SystemExit(f"weder meta/episodes noch {data_path} in {root}")
    try:
        full = pd.read_parquet(data_path)
    except Exception as exc:  # noqa: BLE001
        # Studio only writes the parquet footer when the session is finalised, so a
        # recording that is still open has readable videos but no usable trajectory.
        print(f"  Hinweis: {data_path.name} noch nicht abgeschlossen ({type(exc).__name__}).")
        print("  -> nur Videowiedergabe, keine Trajektorie und kein Roboter.")
        fields: dict[str, float] = {"data/chunk_index": 0, "data/file_index": 0}
        for key, feat in info["features"].items():
            if feat.get("dtype") == "video":
                fields[f"videos/{key}/chunk_index"] = 0
                fields[f"videos/{key}/file_index"] = 0
                fields[f"videos/{key}/from_timestamp"] = 0.0
                fields[f"videos/{key}/to_timestamp"] = float("inf")
        return 0, None, pd.Series(fields)
    available = sorted(full["episode_index"].unique().tolist())
    if episode < 0:
        episode = available[-1]
    if episode not in available:
        raise SystemExit(f"Episode {episode} nicht vorhanden (da: {available})")

    fps = info["fps"]
    counts = full.groupby("episode_index").size()
    start_frames = int(counts.loc[[e for e in available if e < episode]].sum()) if episode else 0
    t0 = start_frames / fps
    t1 = t0 + int(counts.loc[episode]) / fps

    fields: dict[str, float] = {"data/chunk_index": 0, "data/file_index": 0}
    for key, feat in info["features"].items():
        if feat.get("dtype") == "video":
            fields[f"videos/{key}/chunk_index"] = 0
            fields[f"videos/{key}/file_index"] = 0
            fields[f"videos/{key}/from_timestamp"] = t0
            fields[f"videos/{key}/to_timestamp"] = t1
    df = full[full["episode_index"] == episode].reset_index(drop=True)
    return episode, df, pd.Series(fields)


def load_episode(root: Path, episode: int) -> tuple[dict, pd.DataFrame, pd.Series, int]:
    info = json.loads((root / "meta" / "info.json").read_text())
    meta_dir = root / "meta" / "episodes"
    meta_files = sorted(meta_dir.rglob("*.parquet")) if meta_dir.is_dir() else []
    if not meta_files:
        episode, df, row = _row_without_metadata(root, info, episode)
        return info, df, row, episode

    eps = pd.concat([pd.read_parquet(p) for p in meta_files], ignore_index=True)
    available = sorted(eps["episode_index"].tolist())
    if episode < 0:
        episode = available[-1]
    sel = eps[eps["episode_index"] == episode]
    if sel.empty:
        raise SystemExit(f"Episode {episode} nicht in {root} (vorhanden: {available})")
    row = sel.iloc[0]

    data_path = root / info["data_path"].format(
        chunk_index=int(row["data/chunk_index"]), file_index=int(row["data/file_index"])
    )
    df = pd.read_parquet(data_path)
    df = df[df["episode_index"] == episode].reset_index(drop=True)
    return info, df, row, episode


def video_keys(info: dict) -> list[str]:
    return [k for k, v in info["features"].items() if v.get("dtype") == "video"]


def decode_stream(
    root: Path, info: dict, key: str, row: pd.Series, scale: float
) -> tuple[list[np.ndarray], bool]:
    """Decode one stream's frames for this episode. Returns (frames, is_depth).

    RGB frames come back as BGR uint8, depth frames as uint16 millimetres.
    """
    feat = info["features"][key]
    finfo = feat.get("info", {})
    is_depth = bool(finfo.get("is_depth_map"))
    path = root / info["video_path"].format(
        video_key=key,
        chunk_index=int(row[f"videos/{key}/chunk_index"]),
        file_index=int(row[f"videos/{key}/file_index"]),
    )
    t0 = float(row[f"videos/{key}/from_timestamp"])
    t1 = float(row[f"videos/{key}/to_timestamp"])

    frames: list[np.ndarray] = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for frame in container.decode(stream):
            t = float(frame.time or 0.0)
            if t < t0 - 1e-6:
                continue
            if t >= t1 - 1e-6:
                break
            if is_depth:
                arr = dequantize_depth(
                    frame,
                    depth_min=finfo.get("video.depth_min", 0.01),
                    depth_max=finfo.get("video.depth_max", 10.0),
                    shift=finfo.get("video.shift", 0.0),
                    use_log=bool(finfo.get("video.use_log", True)),
                    pix_fmt=finfo.get("video.pix_fmt", "gray12le"),
                    output_unit="mm",
                    output_tensor=False,
                    output_channel_last=True,
                )
                arr = np.asarray(arr).squeeze().astype(np.uint16)
                if scale != 1.0:
                    arr = cv2.resize(arr, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
            else:
                arr = frame.to_ndarray(format="bgr24")
                if scale != 1.0:
                    arr = cv2.resize(arr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            frames.append(arr)
    return frames, is_depth


def fit_into(img: np.ndarray, box_w: int, box_h: int) -> np.ndarray:
    """Scale into a box keeping the aspect ratio, padding the rest black."""
    h, w = img.shape[:2]
    if (w, h) == (box_w, box_h):
        return img
    scale = min(box_w / w, box_h / h)
    new_w, new_h = max(int(w * scale), 1), max(int(h * scale), 1)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    out = np.zeros((box_h, box_w, 3), dtype=img.dtype)
    y, x = (box_h - new_h) // 2, (box_w - new_w) // 2
    out[y : y + new_h, x : x + new_w] = resized
    return out


def colorize_depth(mm: np.ndarray, lo: float, hi: float) -> np.ndarray:
    valid = mm > 0
    norm = np.clip((mm.astype(np.float32) - lo) / max(hi - lo, 1.0), 0.0, 1.0)
    vis = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    vis[~valid] = (0, 0, 0)
    return vis


# --------------------------------------------------------------------------- robot


@dataclass
class Shared:
    idx: int = 0
    n: int = 0
    robot_state: str = "nicht verbunden"
    measured: dict[str, float] = field(default_factory=dict)
    error: float = 0.0
    lock: threading.Lock = field(default_factory=threading.Lock)


class RobotReplay:
    def __init__(self, port: str, robot_id: str, fps: int, max_rel: float | None, approach_s: float):
        self.port, self.robot_id, self.fps = port, robot_id, fps
        self.max_rel, self.approach_s = max_rel, approach_s
        self.stop_event = threading.Event()
        self.robot = None
        self.thread: threading.Thread | None = None

    def connect(self, shared: Shared) -> None:
        from lerobot.robots.so_follower import SO101FollowerConfig, SOFollower

        cfg = SO101FollowerConfig(
            port=self.port,
            id=self.robot_id,
            max_relative_target=self.max_rel,
            # Keep holding the pose when we disconnect, so the arm never drops.
            disable_torque_on_disconnect=False,
        )
        self.robot = SOFollower(cfg)
        self.robot.connect(calibrate=False)
        # The dataset's action units assume the calibration that was active while
        # recording. If the motors hold different values (Studio writes its own),
        # push the file's calibration back before moving.
        if not self.robot.is_calibrated:
            self.robot.bus.disable_torque()
            self.robot.bus.write_calibration(self.robot.calibration)
            self.robot.configure()
        shared.robot_state = "verbunden, wartet"

    def start(self, actions: np.ndarray, names: list[str], shared: Shared) -> None:
        self.thread = threading.Thread(
            target=self._run, args=(actions, names, shared), daemon=True, name="robot-replay"
        )
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()

    def _hold(self, shared: Shared) -> None:
        """Freeze where we are: command the measured position once, torque stays on."""
        try:
            obs = self.robot.get_observation()
            self.robot.send_action({k: v for k, v in obs.items() if k.endswith(".pos")})
            shared.robot_state = "GESTOPPT (haelt Position)"
        except Exception as exc:  # noqa: BLE001
            shared.robot_state = f"GESTOPPT (Halten fehlgeschlagen: {exc})"

    def _run(self, actions: np.ndarray, names: list[str], shared: Shared) -> None:
        dt = 1.0 / self.fps
        try:
            obs = self.robot.get_observation()
            start = np.array([obs[n] for n in names], dtype=np.float32)
            target = actions[0]

            steps = max(int(self.approach_s * self.fps), 1)
            shared.robot_state = "faehrt Startpose an"
            deadline = time.perf_counter()
            for s in range(1, steps + 1):
                if self.stop_event.is_set():
                    self._hold(shared)
                    return
                blend = start + (target - start) * (s / steps)
                self.robot.send_action(dict(zip(names, blend.tolist(), strict=True)))
                deadline += dt
                self._sleep_until(deadline)

            shared.robot_state = "faehrt Trajektorie"
            deadline = time.perf_counter()
            for i in range(len(actions)):
                if self.stop_event.is_set():
                    self._hold(shared)
                    return
                self.robot.send_action(dict(zip(names, actions[i].tolist(), strict=True)))
                with shared.lock:
                    shared.idx = i
                if i % 5 == 0:
                    obs = self.robot.get_observation()
                    meas = np.array([obs[n] for n in names], dtype=np.float32)
                    with shared.lock:
                        shared.measured = {n: float(v) for n, v in zip(names, meas, strict=True)}
                        shared.error = float(np.abs(meas - actions[i]).max())
                deadline += dt
                self._sleep_until(deadline)
            shared.robot_state = "Trajektorie fertig (haelt Endpose)"
        except Exception as exc:  # noqa: BLE001
            shared.robot_state = f"FEHLER: {type(exc).__name__}: {exc}"
            self.stop_event.set()

    @staticmethod
    def _sleep_until(deadline: float) -> None:
        remaining = deadline - time.perf_counter()
        if remaining > 0:
            time.sleep(remaining)

    def disconnect(self) -> None:
        if self.robot is not None:
            try:
                self.robot.disconnect()
            except Exception:  # noqa: BLE001, S110
                pass


# --------------------------------------------------------------------------- ui


class App:
    def __init__(self, root_win: tk.Tk, streams: dict, info: dict, actions, names, args, replay):
        self.win, self.streams, self.info = root_win, streams, info
        self.actions, self.names, self.args, self.replay = actions, names, args, replay
        self.shared = Shared(n=len(actions))
        self.fps = info["fps"]
        self.free_idx = 0
        self.photo = None

        self.win.title("SO-101 — Episode abspielen")
        self.win.configure(bg=RGB_BG)

        self.canvas = tk.Label(self.win, bg=RGB_BG)
        self.canvas.pack(padx=8, pady=(8, 4))

        self.status = tk.Label(
            self.win, text="", font=("monospace", 11), fg=FG, bg=RGB_BG, justify="left", anchor="w"
        )
        self.status.pack(fill="x", padx=12)

        bar = tk.Frame(self.win, bg=RGB_BG)
        bar.pack(fill="x", padx=8, pady=8)
        self.btn_start = tk.Button(
            bar, text="▶  ROBOTER STARTEN", font=("sans", 14, "bold"), bg="#1f7a3d", fg="white",
            activebackground="#2a9c50", relief="flat", padx=16, pady=10, command=self.on_start,
        )
        self.btn_start.pack(side="left")
        self.btn_stop = tk.Button(
            bar, text="■  STOPP", font=("sans", 20, "bold"), bg="#b3261e", fg="white",
            activebackground="#d6382e", relief="flat", padx=40, pady=14, command=self.on_stop,
        )
        self.btn_stop.pack(side="right")
        if replay is None:
            self.btn_start.configure(state="disabled", text="▶  (kein Roboter)")

        self.win.bind("<Escape>", lambda _e: self.on_stop())
        self.win.bind("<space>", lambda _e: self.on_stop())
        self.win.protocol("WM_DELETE_WINDOW", self.on_close)
        self.tick()

    # -- actions

    def on_start(self) -> None:
        if self.replay is None:
            return
        self.btn_start.configure(state="disabled")
        self.replay.start(self.actions, self.names, self.shared)

    def on_stop(self) -> None:
        if self.replay is not None:
            self.replay.stop()
        self.btn_stop.configure(text="■  GESTOPPT", bg="#5a1a16")

    def on_close(self) -> None:
        self.on_stop()
        self.win.after(250, self._destroy)

    def _destroy(self) -> None:
        if self.replay is not None:
            self.replay.disconnect()
        self.win.destroy()

    # -- rendering

    def mosaic(self, i: int) -> np.ndarray:
        cells, labels = [], []
        for key in self.args.order:
            if key is None:
                cells.append(None)
                labels.append("keine Tiefe")
                continue
            frames, is_depth = self.streams[key]
            f = frames[min(i, len(frames) - 1)]
            if is_depth:
                mm = f
                img = colorize_depth(mm, self.args.depth_min, self.args.depth_max)
                h, w = mm.shape
                centre = mm[h // 2 - 8 : h // 2 + 8, w // 2 - 8 : w // 2 + 8]
                centre = centre[centre > 0]
                mid = f"{np.median(centre):.0f} mm" if centre.size else "--"
                labels.append(f"{key.split('.')[-1]}  Mitte {mid}")
            else:
                img = f.copy()
                labels.append(key.split(".")[-1])
            cells.append(img)

        # The feeds differ in aspect ratio (hand is 4:3, the RealSense views 16:9),
        # so letterbox every cell into one box instead of squashing them.
        w, h = self.args.cell_w, self.args.cell_h
        cells = [np.zeros((h, w, 3), np.uint8) if c is None else fit_into(c, w, h) for c in cells]
        cols = self.args.cols
        rows = []
        for r in range(0, len(cells), cols):
            chunk = cells[r : r + cols]
            while len(chunk) < cols:
                chunk.append(np.zeros_like(cells[0]))
            rows.append(np.hstack(chunk))
        grid = np.vstack(rows)

        for n, label in enumerate(labels):
            x, y = (n % cols) * w + 8, (n // cols) * h + 22
            cv2.putText(grid, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(grid, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        return grid

    def tick(self) -> None:
        running = self.replay is not None and self.replay.thread is not None and self.replay.thread.is_alive()
        if running:
            with self.shared.lock:
                i = self.shared.idx
        else:
            i = self.free_idx
            self.free_idx = (self.free_idx + 1) % self.shared.n

        grid = self.mosaic(i)
        img = Image.fromarray(cv2.cvtColor(grid, cv2.COLOR_BGR2RGB))
        self.photo = ImageTk.PhotoImage(img)
        self.canvas.configure(image=self.photo)

        with self.shared.lock:
            err, meas, state = self.shared.error, dict(self.shared.measured), self.shared.robot_state
        pos = "  ".join(f"{k.split('.')[0][:5]}:{v:6.1f}" for k, v in meas.items())
        self.status.configure(
            text=(
                f"Frame {i + 1:4d}/{self.shared.n}   t={i / self.fps:5.2f}s   "
                f"{'ROBOTER LAEUFT' if running else 'Video laeuft (Roboter steht)'}\n"
                f"Roboter: {state}   max. Abweichung: {err:5.1f}\n{pos}"
            )
        )
        self.win.after(int(1000 / self.fps), self.tick)


# --------------------------------------------------------------------------- main


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=Path("~/so101-data/rgbd_probe2"))
    p.add_argument("--episode", type=int, default=-1, help="-1 = letzte Episode")
    p.add_argument("--scale", type=float, default=0.5, help="Anzeigegroesse der Kacheln")
    p.add_argument("--cols", type=int, default=3)
    p.add_argument("--cell-w", type=int, default=480, help="Kachelbreite im Raster")
    p.add_argument("--cell-h", type=int, default=300, help="Kachelhoehe im Raster")
    p.add_argument("--depth-min", type=float, default=300.0, help="mm, untere Farbgrenze")
    p.add_argument("--depth-max", type=float, default=1200.0, help="mm, obere Farbgrenze")
    p.add_argument("--no-robot", action="store_true", help="nur Video, Arm bleibt unberuehrt")
    p.add_argument("--selftest", action="store_true", help="ohne GUI, prueft nur die Dekodierung")
    p.add_argument(
        "--port", default="/dev/serial/by-id/usb-1a86_USB_Single_Serial_5C94084974-if00"
    )
    p.add_argument("--robot-id", default="follower_arm")
    p.add_argument("--max-rel", type=float, default=5.0, help="Schrittbremse; 0 = aus")
    p.add_argument("--approach-s", type=float, default=2.0, help="Sekunden zum Anfahren der Startpose")
    args = p.parse_args()

    info, df, row, args.episode = load_episode(args.root, args.episode)
    keys = video_keys(info)
    # RGB first, then the depth maps, so each depth sits under its colour feed.
    rgb = [k for k in keys if not info["features"][k].get("info", {}).get("is_depth_map")]
    depth = [k for k in keys if info["features"][k].get("info", {}).get("is_depth_map")]
    # Second row holds each colour feed's depth map directly beneath it; cameras
    # without a depth sensor get an empty cell so the columns stay aligned.
    by_base = {k.removesuffix("_depth"): k for k in depth}
    args.order = rgb + [by_base.get(k) for k in rgb]
    args.cols = len(rgb)

    n_rows = "?" if df is None else len(df)
    print(f"Episode {args.episode}: {n_rows} Frames @ {info['fps']} fps")
    streams = {}
    for key in [k for k in args.order if k is not None]:
        t0 = time.perf_counter()
        frames, is_depth = decode_stream(args.root, info, key, row, args.scale)
        streams[key] = (frames, is_depth)
        print(
            f"  {key:<38} {len(frames):4d} Frames  {'depth' if is_depth else 'rgb':<5} "
            f"{frames[0].shape}  {time.perf_counter() - t0:5.1f}s"
        )

    names = info["features"]["action"]["names"]
    if df is None:
        # No trajectory (unfinished recording): play the videos only.
        n_frames = min(len(f) for f, _ in streams.values())
        actions = np.zeros((n_frames, len(names)), dtype=np.float32)
        args.no_robot = True
    else:
        actions = np.stack(df["action"].to_numpy()).astype(np.float32)

    if args.selftest:
        d = streams[depth[0]][0] if depth else []
        if not depth:
            print("\nSelftest OK — aber keine Tiefenstroeme in diesem Dataset.")
            return
        mid = np.stack([f[f > 0].astype(np.float32) for f in d[:1]][0])
        print(f"\nSelftest OK — Tiefe erster Frame: median {np.median(mid):.0f} mm")
        print(f"Trajektorie: {actions.shape}, erste Aktion {actions[0].round(1)}")
        return

    replay = None
    if not args.no_robot:
        replay = RobotReplay(
            args.port, args.robot_id, info["fps"], args.max_rel or None, args.approach_s
        )
        shared_probe = Shared()
        print("verbinde Roboter ...")
        replay.connect(shared_probe)
        print("  verbunden")

    win = tk.Tk()
    app = App(win, streams, info, actions, names, args, replay)
    if replay is not None:
        app.shared.robot_state = "verbunden, wartet auf Start"
    try:
        win.mainloop()
    finally:
        if replay is not None:
            replay.stop()
            replay.disconnect()


if __name__ == "__main__":
    main()
