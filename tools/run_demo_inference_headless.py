import argparse
import os
import sys

import numpy as np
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


def load_net(checkpoint_path, num_view):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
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


def load_demo_data(data_dir, num_point, device):
    color = np.array(Image.open(os.path.join(data_dir, "color.png")), dtype=np.float32) / 255.0
    depth = np.array(Image.open(os.path.join(data_dir, "depth.png")))
    workspace_mask = np.array(Image.open(os.path.join(data_dir, "workspace_mask.png")))
    meta = scio.loadmat(os.path.join(data_dir, "meta.mat"))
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
    mask = workspace_mask & (depth > 0)
    cloud_masked = cloud[mask]
    color_masked = color[mask]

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
    return end_points, cloud_masked


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_path", required=True)
    parser.add_argument("--data_dir", default=os.path.join(ROOT_DIR, "doc", "example_data"))
    parser.add_argument("--num_point", type=int, default=20000)
    parser.add_argument("--num_view", type=int, default=300)
    parser.add_argument("--collision_thresh", type=float, default=0.01)
    parser.add_argument("--voxel_size", type=float, default=0.01)
    parser.add_argument("--top_k", type=int, default=5)
    args = parser.parse_args()

    np.random.seed(0)
    torch.manual_seed(0)

    net, device, epoch = load_net(args.checkpoint_path, args.num_view)
    end_points, cloud = load_demo_data(args.data_dir, args.num_point, device)

    with torch.no_grad():
        end_points = net(end_points)
        grasp_preds = pred_decode(end_points)

    gg = GraspGroup(grasp_preds[0].detach().cpu().numpy())
    raw_count = len(gg)

    if args.collision_thresh > 0:
        detector = ModelFreeCollisionDetector(cloud, voxel_size=args.voxel_size)
        collision_mask = detector.detect(gg, approach_dist=0.05, collision_thresh=args.collision_thresh)
        gg = gg[~collision_mask]

    gg.nms()
    gg.sort_by_score()
    top = gg[: args.top_k]

    print(f"checkpoint_epoch={epoch}")
    print(f"device={device}")
    print(f"raw_grasps={raw_count}")
    print(f"filtered_grasps={len(gg)}")
    print(f"top_{args.top_k}_grasps=")
    print(top.grasp_group_array)


if __name__ == "__main__":
    main()
