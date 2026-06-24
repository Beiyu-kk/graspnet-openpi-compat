import argparse
import os
import sys

import numpy as np
import open3d as o3d
import scipy.io as scio
import torch
from PIL import Image
from graspnetAPI import GraspGroup


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(ROOT_DIR, "models"))
sys.path.append(os.path.join(ROOT_DIR, "utils"))

from collision_detector import ModelFreeCollisionDetector
from data_utils import CameraInfo, create_point_cloud_from_depth_image
from graspnet import GraspNet, pred_decode


def normalize_scene(scene):
    if isinstance(scene, int):
        return f"scene_{scene:04d}"
    if scene.isdigit():
        return f"scene_{int(scene):04d}"
    return scene


def normalize_frame(frame):
    if isinstance(frame, int):
        return f"{frame:04d}"
    if frame.isdigit():
        return f"{int(frame):04d}"
    return os.path.splitext(frame)[0]


def scene_frame_paths(dataset_root, scene, camera, frame):
    scene = normalize_scene(scene)
    frame = normalize_frame(frame)
    base = os.path.join(dataset_root, "scenes", scene, camera)
    return {
        "scene": scene,
        "frame": frame,
        "color": os.path.join(base, "rgb", f"{frame}.png"),
        "depth": os.path.join(base, "depth", f"{frame}.png"),
        "label": os.path.join(base, "label", f"{frame}.png"),
        "meta": os.path.join(base, "meta", f"{frame}.mat"),
        "camera_poses": os.path.join(base, "camera_poses.npy"),
        "align_mat": os.path.join(base, "cam0_wrt_table.npy"),
    }


def require_files(paths):
    required_keys = ["color", "depth", "label", "meta"]
    missing = [paths[key] for key in required_keys if not os.path.exists(paths[key])]
    if missing:
        raise FileNotFoundError("Missing required files:\n" + "\n".join(missing))


def load_net(checkpoint_path, num_view):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA is required because the PointNet2 operators used by GraspNet do not support CPU.")
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    min_free_bytes = 2 * 1024**3
    if free_bytes < min_free_bytes:
        free_gb = free_bytes / 1024**3
        total_gb = total_bytes / 1024**3
        raise RuntimeError(
            f"Not enough free GPU memory: {free_gb:.2f}GB free / {total_gb:.2f}GB total. "
            "Stop other GPU jobs first, then rerun inference."
        )
    net = GraspNet(
        input_feature_dim=0,
        num_view=num_view,
        num_angle=12,
        num_depth=4,
        cylinder_radius=0.05,
        hmin=-0.02,
        hmax_list=[0.01, 0.02, 0.03, 0.04],
        is_training=False,
    ).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    net.load_state_dict(checkpoint["model_state_dict"])
    net.eval()
    return net, device, checkpoint.get("epoch", "unknown")


def load_scene_frame(paths, num_point, device):
    color = np.array(Image.open(paths["color"]), dtype=np.float32) / 255.0
    depth = np.array(Image.open(paths["depth"]))
    seg = np.array(Image.open(paths["label"]))
    meta = scio.loadmat(paths["meta"])
    intrinsic = meta["intrinsic_matrix"]
    factor_depth = meta["factor_depth"]

    camera = CameraInfo(
        1280.0,
        720.0,
        intrinsic[0][0],
        intrinsic[1][1],
        intrinsic[0][2],
        intrinsic[1][2],
        factor_depth,
    )
    cloud = create_point_cloud_from_depth_image(depth, camera, organized=True)
    mask = depth > 0
    cloud_masked = cloud[mask]
    color_masked = color[mask]
    seg_masked = seg[mask]

    if len(cloud_masked) >= num_point:
        idxs = np.random.choice(len(cloud_masked), num_point, replace=False)
    else:
        idxs1 = np.arange(len(cloud_masked))
        idxs2 = np.random.choice(len(cloud_masked), num_point - len(cloud_masked), replace=True)
        idxs = np.concatenate([idxs1, idxs2], axis=0)

    end_points = {
        "point_clouds": torch.from_numpy(cloud_masked[idxs][np.newaxis].astype(np.float32)).to(device),
        "cloud_colors": color_masked[idxs],
    }

    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(cloud_masked.astype(np.float32))
    point_cloud.colors = o3d.utility.Vector3dVector(color_masked.astype(np.float32))
    return end_points, point_cloud, cloud_masked, seg_masked


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_root", default="/home/ubun/project/Dataset/graspnet")
    parser.add_argument("--checkpoint_path", default=os.path.join(ROOT_DIR, "logs", "log_rs", "checkpoint.tar"))
    parser.add_argument("--scene", default="scene_0100")
    parser.add_argument("--camera", default="realsense", choices=["realsense", "kinect"])
    parser.add_argument("--frame", default="0000")
    parser.add_argument("--num_point", type=int, default=20000)
    parser.add_argument("--num_view", type=int, default=300)
    parser.add_argument("--collision_thresh", type=float, default=0.01)
    parser.add_argument("--voxel_size", type=float, default=0.01)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--save_image", default=None)
    args = parser.parse_args()

    np.random.seed(0)
    torch.manual_seed(0)

    paths = scene_frame_paths(args.dataset_root, args.scene, args.camera, args.frame)
    require_files(paths)

    net, device, epoch = load_net(args.checkpoint_path, args.num_view)
    end_points, point_cloud, cloud_np, _ = load_scene_frame(paths, args.num_point, device)

    with torch.no_grad():
        end_points = net(end_points)
        grasp_preds = pred_decode(end_points)

    gg = GraspGroup(grasp_preds[0].detach().cpu().numpy())
    raw_count = len(gg)

    if args.collision_thresh > 0:
        detector = ModelFreeCollisionDetector(cloud_np, voxel_size=args.voxel_size)
        collision_mask = detector.detect(gg, approach_dist=0.05, collision_thresh=args.collision_thresh)
        gg = gg[~collision_mask]

    gg.nms()
    gg.sort_by_score()
    gg = gg[: args.top_k]

    print(f"dataset_root={args.dataset_root}")
    print(f"scene={paths['scene']}")
    print(f"camera={args.camera}")
    print(f"frame={paths['frame']}")
    print(f"checkpoint_epoch={epoch}")
    print(f"device={device}")
    print(f"raw_grasps={raw_count}")
    print(f"filtered_top_grasps={len(gg)}")
    print("top_grasps=")
    print(gg.grasp_group_array)

    geometries = None
    if args.visualize or args.save_image:
        grippers = gg.to_open3d_geometry_list()
        geometries = [point_cloud, *grippers]

    if args.save_image:
        vis = o3d.visualization.Visualizer()
        vis.create_window(window_name="GraspNet Scene", width=1280, height=720, visible=True)
        for geometry in geometries:
            vis.add_geometry(geometry)
        vis.poll_events()
        vis.update_renderer()
        vis.capture_screen_image(args.save_image, do_render=True)
        vis.destroy_window()
        print(f"saved_image={args.save_image}")

    if args.visualize:
        o3d.visualization.draw_geometries(geometries)


if __name__ == "__main__":
    main()
