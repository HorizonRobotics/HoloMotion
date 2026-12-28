"""Render recorded physical poses only; never load policy weights."""

from pathlib import Path
import json, os, subprocess, xml.etree.ElementTree as ET
from functools import lru_cache

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import mujoco
from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT, FPS = 480, 360, 50
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def banner(text, color=(19, 31, 48), height=28):
    im = Image.new("RGB", (WIDTH, height), color)
    font = (
        ImageFont.truetype(FONT, 15)
        if Path(FONT).exists()
        else ImageFont.load_default()
    )
    ImageDraw.Draw(im).text((8, 5), text, font=font, fill=(245, 247, 250))
    return np.asarray(im)


def verify_video(path, expected_frames):
    # The shared immutable ffmpeg works without a node-local ffprobe install.
    if os.environ.get("RECORDED_VIDEO_FFMPEG_PROBE") != "1":
        raw = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,pix_fmt,width,height,avg_frame_rate,nb_frames",
                "-of",
                "json",
                str(path),
            ]
        )
        stream = json.loads(raw)["streams"][0]
        assert (
            stream["codec_name"] == "h264" and stream["pix_fmt"] == "yuv420p"
        ), stream
        assert int(stream["nb_frames"]) == expected_frames, stream
        return stream
    import re

    result = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-v",
            "info",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-an",
            "-f",
            "null",
            "-",
            "-progress",
            "pipe:1",
            "-nostats",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    frame_counts = [
        int(x) for x in re.findall(r"^frame=(\d+)$", result.stdout, re.M)
    ]
    stream_line = next(
        line for line in result.stderr.splitlines() if "Video: h264" in line
    )
    assert "yuv420p" in stream_line and f"{WIDTH}x{HEIGHT}" in stream_line, (
        stream_line
    )
    assert re.search(r"(?:^|[ ,])50 fps", stream_line), stream_line
    assert frame_counts and frame_counts[-1] == expected_frames, frame_counts
    return dict(
        codec_name="h264",
        pix_fmt="yuv420p",
        width=WIDTH,
        height=HEIGHT,
        avg_frame_rate="50/1",
        nb_frames=str(frame_counts[-1]),
        full_decode_verified=True,
    )


def encode_frames(frames, path, count):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.stem + ".partial.mp4")
    command = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-preset",
        "fast",
        "-crf",
        "22",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temp),
    ]
    with path.with_suffix(".ffmpeg.log").open("w") as log:
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=log,
        )
        try:
            for image in frames:
                process.stdin.write(
                    np.ascontiguousarray(image, dtype=np.uint8).tobytes()
                )
            process.stdin.close()
            if process.wait(timeout=120):
                raise RuntimeError(f"Video encoding failed: {path}")
        except BaseException:
            process.kill()
            process.wait()
            raise
    stream = verify_video(temp, count)
    temp.replace(path)
    return stream


@lru_cache(maxsize=2)
def make_model(xml):
    xml = Path(xml)
    root = ET.parse(xml).getroot()
    compiler = root.find("compiler")
    compiler.set(
        "meshdir", str((xml.parent / compiler.get("meshdir", ".")).resolve())
    )
    asset = root.find("asset")
    ET.SubElement(
        asset,
        "texture",
        name="comparison_grid",
        type="2d",
        builtin="checker",
        rgb1="0.22 0.24 0.27",
        rgb2="0.32 0.34 0.37",
        width="512",
        height="512",
    )
    ET.SubElement(
        asset,
        "material",
        name="comparison_floor",
        texture="comparison_grid",
        texrepeat="4 4",
        texuniform="true",
    )
    world = root.find("worldbody")
    floor = next(
        (g for g in world.findall("geom") if g.get("type") == "plane"), None
    )
    if floor is None:
        floor = ET.SubElement(
            world,
            "geom",
            name="comparison_ground",
            type="plane",
            size="0 0 0.1",
        )
    floor.set("material", "comparison_floor")
    floor.set("rgba", "1 1 1 1")
    ET.SubElement(
        world,
        "light",
        name="comparison_light",
        pos="2 -2 5",
        dir="-1 1 -3",
        directional="true",
    )
    model = mujoco.MjModel.from_xml_string(
        ET.tostring(root, encoding="unicode")
    )
    model.vis.global_.offwidth = WIDTH
    model.vis.global_.offheight = HEIGHT
    return model


def camera_for(trace_path, receipt, index):
    with np.load(trace_path, allow_pickle=False) as trace:
        active = trace["active"][:, index].astype(bool)
        xyz = trace["root_xyz"][:, index][active]
        if not len(xyz):
            raise ValueError("No recorded active pose")
        low, high = xyz[:, :2].min(0), xyz[:, :2].max(0)
    return dict(
        lookat=[*(((low + high) / 2).tolist()), 0.65],
        distance=max(2.8, float(np.linalg.norm(high - low)) * 0.65 + 2.2),
        azimuth=130.0,
        elevation=-13.0,
    )


def validate_render_timeline(
    active, warmup, count, first_failure_step, require_complete_trace
):
    active = np.asarray(active, dtype=bool)
    if require_complete_trace and (
        len(active) != warmup + count or not active.all()
    ):
        raise ValueError(
            "Full replay requires every recorded frame; refusing to freeze or pad a failed trajectory"
        )
    if first_failure_step is not None and not 1 <= first_failure_step <= count:
        raise ValueError("Failure marker outside complete replay")


def render(
    xml,
    trace_path,
    receipt,
    case_index,
    title,
    path,
    camera,
    *,
    first_failure_step=None,
    require_complete_trace=False,
):
    model = make_model(xml)
    data = mujoco.MjData(model)
    joints = receipt["contract"]["joint_names"]
    addresses = []
    for name in joints:
        index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if index < 0:
            raise ValueError(f"Asset has no joint {name}")
        addresses.append(int(model.jnt_qposadr[index]))
    free = np.flatnonzero(model.jnt_type == int(mujoco.mjtJoint.mjJNT_FREE))
    if len(free) != 1:
        raise ValueError("Expected one floating root")
    root = int(model.jnt_qposadr[free[0]])
    with np.load(trace_path, allow_pickle=False) as source:
        trace = {
            k: np.array(source[k])
            for k in ("active", "root_xyz", "root_wxyz", "joint_pos")
        }
    active = trace["active"][:, case_index].astype(bool)
    ids = np.flatnonzero(active)
    if not len(ids):
        raise ValueError("No active trace frames")
    final = int(ids[-1])
    warmup = int(receipt["warmup_steps"])
    count = int(receipt["control_steps"])
    validate_render_timeline(
        active, warmup, count, first_failure_step, require_complete_trace
    )
    header = banner(title)
    ended_early = final < warmup + count - 1
    failure_time = max(0, final - warmup + 1) / FPS
    failure_banner = banner(
        f"STOPPED at {failure_time:.2f}s; final pose held", (115, 27, 33)
    )
    scored_failure_banner = (
        banner(
            f"FAILED at {first_failure_step / FPS:.2f}s; rollout continues",
            (115, 27, 33),
        )
        if first_failure_step is not None
        else None
    )
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = camera["lookat"]
    cam.distance = camera["distance"]
    cam.azimuth = camera["azimuth"]
    cam.elevation = camera["elevation"]
    option = mujoco.MjvOption()
    option.geomgroup[:] = 0
    option.geomgroup[0] = option.geomgroup[1] = 1
    renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)

    def frames():
        for t in range(count):
            at = min(warmup + t, final)
            xyz = trace["root_xyz"][at, case_index]
            quat = trace["root_wxyz"][at, case_index]
            q = trace["joint_pos"][at, case_index]
            if not (
                np.isfinite(xyz).all()
                and np.isfinite(quat).all()
                and np.isfinite(q).all()
            ):
                raise ValueError("Nonfinite recorded pose")
            if abs(float(np.linalg.norm(quat)) - 1) > 0.01:
                raise ValueError("Invalid WXYZ root quaternion")
            data.qpos[:] = model.qpos0
            data.qpos[root : root + 3] = xyz
            data.qpos[root + 3 : root + 7] = quat
            data.qpos[addresses] = q
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=cam, scene_option=option)
            image = renderer.render().copy()
            image[:28] = header
            if ended_early and warmup + t > final:
                image[-28:] = failure_banner
            if (
                scored_failure_banner is not None
                and t + 1 >= first_failure_step
            ):
                image[-28:] = scored_failure_banner
            yield image

    try:
        stream = encode_frames(frames(), path, count)
    finally:
        renderer.close()
    result = dict(
        video=Path(path).name,
        frames=count,
        fps=FPS,
        stream=stream,
        camera=camera,
        first_failure_time_s=(
            first_failure_step / FPS
            if first_failure_step is not None
            else failure_time
            if ended_early
            else None
        ),
        complete_trace_required=require_complete_trace,
        recorded_physics_only=True,
        policy_weights_loaded=False,
    )
    Path(str(path) + ".json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def placeholder(path, title, count=500):
    image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    image[:] = (24, 34, 49)
    image[:28] = banner(title)
    im = Image.fromarray(image)
    d = ImageDraw.Draw(im)
    d.text(
        (150, 160),
        "Awaiting checkpoint",
        font=ImageFont.truetype(FONT, 16),
        fill=(180, 190, 205),
    )
    image = np.asarray(im)
    return encode_frames((image for _ in range(count)), path, count)


def combine(paths, output, count=500):
    output = Path(output)
    temp = output.with_name(output.stem + ".partial.mp4")
    command = ["ffmpeg", "-y", "-v", "error", "-filter_complex_threads", "1"]
    for path in paths:
        command.extend(["-threads", "1", "-i", str(path)])
    if len(paths) != 6:
        raise ValueError("Expected Teacher, BC and four DAgger tiles")
    layout = f"0_0|{WIDTH}_0|{WIDTH * 2}_0|0_{HEIGHT}|{WIDTH}_{HEIGHT}|{WIDTH * 2}_{HEIGHT}"
    command += [
        "-filter_complex",
        f"xstack=inputs=6:layout={layout}:fill=black",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-preset",
        "fast",
        "-crf",
        "22",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temp),
    ]
    with output.with_suffix(".combine.log").open("w") as log:
        subprocess.run(
            command,
            stdout=subprocess.DEVNULL,
            stderr=log,
            check=True,
            timeout=240,
        )
    stream = verify_video(temp, count)
    temp.replace(output)
    return stream
