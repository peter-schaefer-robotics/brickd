import importlib
import subprocess

import numpy as np
import pytest

from scripts.fetch_assets import SIM_CACHE, SIM_DIR, SIM_REPO, SIM_REVISION, URDF


@pytest.mark.parametrize(
    "module",
    [
        "lerobot.datasets.lerobot_dataset",
        "lerobot.scripts.lerobot_train",
        "lerobot.robots.so_follower",
        "lerobot.policies.smolvla.modeling_smolvla",
        "lerobot.policies.diffusion.modeling_diffusion",
        "anomalib.deploy",
        "cv2",
        "skimage",
        "sklearn",
        "kornia",
        "torchvision",
        "transformers",
        "timm",
        "ultralytics",
        "nncf",
        "open3d",
        "trimesh",
        "huggingface_hub",
        "datasets",
        "pyarrow",
        "scipy",
        "pandas",
        "matplotlib",
        "plotly",
        "jupyterlab",
        "ipywidgets",
    ],
)
def test_imports(module):
    importlib.import_module(module)


def test_cpu_and_video(tmp_path):
    import av
    import torch
    from torchcodec.decoders import VideoDecoder

    assert torch.version.cuda is None
    assert torch.version.hip is None

    clip = tmp_path / "test.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=4",
            "-frames:v",
            "4",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(clip),
        ],
        check=True,
    )
    with av.open(str(clip)) as container:
        frames = [
            frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)
        ]
    decoded = VideoDecoder(str(clip), device="cpu")[0]
    assert len(frames) == 4
    assert frames[0].shape == (48, 64, 3)
    assert decoded.shape == (3, 48, 64)
    np.testing.assert_allclose(decoded.permute(1, 2, 0).numpy(), frames[0], atol=2)


def test_mujoco_camera():
    from lerobot.envs import make_env

    assert (SIM_DIR / "env.py").is_file(), "Run python scripts/fetch_assets.py first"
    suites = make_env(
        f"{SIM_REPO}@{SIM_REVISION}",
        trust_remote_code=True,
        hub_cache_dir=str(SIM_CACHE),
    )
    env = suites["so101_tabletop"][0]
    try:
        observation, _ = env.reset(seed=0)
        assert env.observation_space.contains(observation)
        for camera in ("front", "wrist"):
            image = observation["pixels"][camera]
            assert image.shape == (1, 480, 640, 3)
            assert image.dtype == np.uint8 and image.std() > 1
        observation, reward, _, _, _ = env.step(observation["agent_pos"])
        assert env.observation_space.contains(observation)
        assert 0 <= reward[0] <= 1
    finally:
        env.close()


def test_so101_kinematics():
    import pinocchio as pin
    from lerobot.model.kinematics import RobotKinematics

    assert URDF.is_file(), "Run python scripts/fetch_assets.py first"
    frame = "gripper_frame_link"
    kinematics = RobotKinematics(str(URDF), target_frame_name=frame)
    model = pin.buildModelFromUrdf(str(URDF))
    data = model.createData()
    assert model.nq == model.nv == len(kinematics.joint_names) == 6
    frame_id = model.getFrameId(frame)

    joints = dict(zip(kinematics.joint_names, [5, -20, 30, 10, 5, 20], strict=True))
    q_deg = np.array(list(joints.values()), dtype=float)
    q = np.array([np.deg2rad(joints[name]) for name in list(model.names)[1:]])
    target = kinematics.forward_kinematics(q_deg)
    pin.framesForwardKinematics(model, data, q)
    np.testing.assert_allclose(target, data.oMf[frame_id].homogeneous, atol=1e-8)

    initial = q_deg + np.array([2, -1, 1, -2, 1, 0])
    for _ in range(5):
        initial = kinematics.inverse_kinematics(initial, target, orientation_weight=1.0)
    np.testing.assert_allclose(
        kinematics.forward_kinematics(initial), target, atol=1e-4
    )

    jac = pin.computeFrameJacobian(model, data, q, frame_id, pin.LOCAL_WORLD_ALIGNED)
    assert jac.shape == (6, 6)
    step = np.zeros(model.nv)
    step[0] = 1e-6
    pin.framesForwardKinematics(model, data, pin.integrate(model, q, step))
    displacement = data.oMf[frame_id].translation - target[:3, 3]
    np.testing.assert_allclose(displacement / step[0], jac[:3, 0], atol=1e-6)


def test_openvino_cpu_inference():
    import onnx
    import onnxruntime as ort
    import openvino as ov

    x = onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 3])
    y = onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 3])
    node = onnx.helper.make_node("Relu", ["x"], ["y"])
    graph = onnx.helper.make_graph([node], "smoke", [x], [y])
    model = onnx.helper.make_model(
        graph, ir_version=9, opset_imports=[onnx.helper.make_opsetid("", 13)]
    ).SerializeToString()

    inputs = np.array([[-1, 2, -3]], dtype=np.float32)
    expected = np.maximum(inputs, 0)
    session = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    np.testing.assert_array_equal(session.run(None, {"x": inputs})[0], expected)

    core = ov.Core()
    compiled = core.compile_model(core.read_model(model=model), "CPU")
    np.testing.assert_array_equal(compiled([inputs])[compiled.output(0)], expected)


def test_rerun_recording(tmp_path):
    import rerun as rr

    path = tmp_path / "smoke.rrd"
    recording = rr.RecordingStream("intelhack-smoke")
    recording.save(path)
    recording.log("so101/state", rr.Scalars([0.0]))
    recording.log("so101/camera", rr.Image(np.zeros((8, 8, 3), dtype=np.uint8)))
    recording.log("so101/trajectory", rr.LineStrips3D([[[0, 0, 0], [0.1, 0, 0]]]))
    recording.flush()
    assert path.stat().st_size > 0
