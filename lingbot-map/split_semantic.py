"""Split semantic point cloud thành từng class riêng."""
import numpy as np
import open3d as o3d
import json
import os
import argparse

COCO_CLASSES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
    'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
    'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
    'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
    'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator',
    'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="semantic_output/semantic_map.ply")
    parser.add_argument("--output_dir", type=str, default="semantic_output/classes")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("Loading PLY file...")
    pcd = o3d.io.read_point_cloud(args.input)
    points = np.asarray(pcd.points)
    colors = np.asarray(pcd.colors)

    # Read labels from PLY
    import struct
    print("Reading labels from PLY...")
    labels = []
    with open(args.input, 'r') as f:
        header_ended = False
        num_vertices = 0
        for line in f:
            if 'element vertex' in line:
                num_vertices = int(line.split()[-1])
            if 'end_header' in line:
                header_ended = True
                continue
            if header_ended:
                parts = line.strip().split()
                labels.append(int(parts[-1]))
                if len(labels) >= num_vertices:
                    break

    labels = np.array(labels)
    print(f"Total: {len(points):,} points")

    # Lưu unlabeled points
    unlabeled = labels < 0
    if unlabeled.sum() > 0:
        pcd_u = o3d.geometry.PointCloud()
        pcd_u.points = o3d.utility.Vector3dVector(points[unlabeled])
        pcd_u.colors = o3d.utility.Vector3dVector(colors[unlabeled])
        pcd_u = pcd_u.voxel_down_sample(voxel_size=0.01)
        path = os.path.join(args.output_dir, "unlabeled.ply")
        o3d.io.write_point_cloud(path, pcd_u)
        print(f"  unlabeled: {unlabeled.sum():,} pts → {path}")

    # Lưu từng class
    unique_labels = np.unique(labels[labels >= 0])
    for cls_id in unique_labels:
        mask = labels == cls_id
        name = COCO_CLASSES[cls_id] if cls_id < len(COCO_CLASSES) else f'class_{cls_id}'
        count = mask.sum()

        pcd_cls = o3d.geometry.PointCloud()
        pcd_cls.points = o3d.utility.Vector3dVector(points[mask])
        pcd_cls.colors = o3d.utility.Vector3dVector(colors[mask])
        pcd_cls = pcd_cls.voxel_down_sample(voxel_size=0.01)

        path = os.path.join(args.output_dir, f"{name.replace(' ', '_')}.ply")
        o3d.io.write_point_cloud(path, pcd_cls)
        print(f"  {name}: {count:,} pts → {path}")

    print(f"\nDone! Files saved to {args.output_dir}/")

if __name__ == "__main__":
    main()

