#!/usr/bin/env python3
"""
Semantic 3D Map Builder using LingBot-Map + YOLO
=================================================
Pipeline: Images -> YOLO segmentation -> LingBot-Map 3D reconstruction -> Semantic point cloud

CRITICAL FIX: Uses depth-based unprojection with camera poses to get CORRECT world-space
coordinates. The model's raw `world_points` output is in camera-space (per-frame), NOT
world-space. Concatenating raw world_points across frames produces tiny incorrect coordinates.

Correct approach: unproject_depth_map_to_point_map(depth, w2c_extrinsics, intrinsics)
which properly transforms depth maps to world-space using camera poses.

CLI (backward compatible):
    python semantic_map.py \
        --model_path ~/lingbot-map-weights/lingbot-map-long.pt \
        --image_folder room_frames \
        --yolo_model yolo11s-seg.pt \
        --keyframe_interval 8 \
        --conf_threshold 1.5
"""

import argparse
import os
import sys
import time
import json
import numpy as np
import cv2
import torch
from pathlib import Path
from tqdm import tqdm

# YOLO
from ultralytics import YOLO

# LingBot-Map
from lingbot_map.utils.pose_enc import pose_encoding_to_extri_intri
from lingbot_map.utils.geometry import (
    unproject_depth_map_to_point_map,
    closed_form_inverse_se3_general,
)


# ============================================================
# Step 1: Load & preprocess images
# ============================================================
def load_images(image_folder, max_size=518, patch_size=14):
    """Load images from folder, resize so max dimension <= max_size, and ensure
    dimensions are multiples of patch_size (required by ViT patch embedding)."""
    print("=" * 60)
    print("Step 1: Loading images")
    print("=" * 60)

    exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
    paths = sorted([
        os.path.join(image_folder, f)
        for f in os.listdir(image_folder)
        if f.lower().endswith(exts)
    ])
    if not paths:
        print(f"ERROR: No images found in {image_folder}")
        sys.exit(1)

    print(f"Found {len(paths)} images")

    images = []
    for p in tqdm(paths, desc="Loading images"):
        img = cv2.imread(p)
        if img is None:
            print(f"  WARNING: Cannot read {p}, skipping")
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        images.append(img)

    if not images:
        print("ERROR: No valid images loaded")
        sys.exit(1)

    # Resize so max dim <= max_size
    h0, w0 = images[0].shape[:2]
    scale = max_size / max(h0, w0)
    if scale < 1.0:
        new_h, new_w = int(h0 * scale), int(w0 * scale)
    else:
        new_h, new_w = h0, w0

    # Ensure dimensions are multiples of patch_size (required by ViT)
    new_h = (new_h // patch_size) * patch_size
    new_w = (new_w // patch_size) * patch_size

    if new_h != h0 or new_w != w0:
        images = [cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA) for img in images]

    print(f"Preprocessed to {new_w}x{new_h}")
    return images, (new_h, new_w)


# ============================================================
# Step 2: YOLO detection
# ============================================================
def run_yolo(images, yolo_model_path, conf_threshold=0.25):
    """Run YOLO segmentation on all images. Returns per-pixel class labels."""
    print("=" * 60)
    print("Step 2: YOLO detection")
    print("=" * 60)

    model = YOLO(yolo_model_path)
    H, W = images[0].shape[:2]

    # Per-image class label maps (class_id per pixel, -1 = no detection)
    all_label_maps = np.full((len(images), H, W), -1, dtype=np.int32)
    all_class_names = {}  # class_id -> class_name

    print(f"Running YOLO on {len(images)} images...")
    for i, img in enumerate(tqdm(images, desc="YOLO")):
        results = model(img, conf=conf_threshold, verbose=False)
        if not results or results[0].masks is None:
            continue

        masks = results[0].masks.data.cpu().numpy()       # (N_instances, mask_H, mask_W)
        classes = results[0].boxes.cls.cpu().numpy().astype(int)  # (N_instances,)
        confs = results[0].boxes.conf.cpu().numpy()        # (N_instances,)

        # YOLO returns masks at its internal resolution (e.g. 384x640),
        # which may differ from the image resolution. Resize each mask
        # to match the original image dimensions.
        mask_h, mask_w = masks.shape[1], masks.shape[2]
        if mask_h != H or mask_w != W:
            resized_masks = np.zeros((len(masks), H, W), dtype=masks.dtype)
            for j in range(len(masks)):
                resized_masks[j] = cv2.resize(masks[j], (W, H), interpolation=cv2.INTER_LINEAR)
            masks = resized_masks

        for j in range(len(masks)):
            cls_id = int(classes[j])
            cls_name = results[0].names[cls_id]
            all_class_names[cls_id] = cls_name
            mask = masks[j] > 0.5
            all_label_maps[i][mask] = cls_id

    detected_classes = sorted(set(all_class_names.values()))
    print(f"  Detected {len(detected_classes)} classes: {detected_classes}")
    return all_label_maps, all_class_names


# ============================================================
# Step 3: LingBot-Map 3D reconstruction
# ============================================================
def run_lingbot_map(images, model_path, keyframe_interval=8):
    """Run LingBot-Map streaming inference. Returns model predictions."""
    print("=" * 60)
    print("Step 3: LingBot-Map 3D reconstruction")
    print("=" * 60)

    from lingbot_map.models.gct_stream import GCTStream

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build model with constructor (NOT from_pretrained which tries HuggingFace Hub)
    print("Building LingBot-Map model...")
    model = GCTStream(
        img_size=518,
        patch_size=14,
        enable_3d_rope=True,
        max_frame_num=1024,
        kv_cache_sliding_window=64,
        kv_cache_scale_frames=8,
        kv_cache_cross_frame_special=True,
        kv_cache_include_scale_frames=True,
        use_sdpa=False,
        camera_num_iterations=4,
    )

    # Load weights from local .pt checkpoint
    print(f"Loading checkpoint: {model_path}")
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    state_dict = ckpt.get("model", ckpt)  # handles {"model": ...} wrapper
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"  Missing keys: {len(missing)}")
    if unexpected:
        print(f"  Unexpected keys: {len(unexpected)}")
    print("  Checkpoint loaded.")

    model = model.to(device).eval()

    # Prepare input tensor: (S, 3, H, W), float32, [0,1]
    S = len(images)
    H, W = images[0].shape[:2]
    input_tensor = torch.zeros(S, 3, H, W, dtype=torch.float32)
    for i, img in enumerate(images):
        input_tensor[i] = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0

    print(f"Input: {S} frames, shape ({S}, 3, {H}, {W})")
    print(f"Keyframe interval: {keyframe_interval}")

    # Streaming inference
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    print(f"Running streaming inference...")

    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        predictions = model.inference_streaming(
            input_tensor.to(device),
            keyframe_interval=keyframe_interval,
        )

    elapsed = time.time() - t0
    peak_mem = torch.cuda.max_memory_allocated() / 1e9
    print(f"Inference done in {elapsed:.1f}s")
    print(f"  GPU peak: {peak_mem:.2f} GB")

    return predictions, (H, W)


# ============================================================
# Step 4: Postprocess - decode poses, build world-space point cloud
# ============================================================
def postprocess_predictions(predictions, img_size_hw):
    """
    Decode pose encodings from model predictions.

    Returns:
        depth:      (S, H, W)          - depth maps
        extrinsics_w2c: (S, 3, 4)      - world-to-camera extrinsics (OpenCV convention)
        intrinsics: (S, 3, 3)          - camera intrinsics (focal + principal point)
        depth_conf: (S, H, W)          - depth confidence
    """
    pose_enc = predictions["pose_enc"]   # (1, S, 9) or (B, S, 9)
    depth = predictions["depth"]          # (1, S, H, W, 1) or similar
    depth_conf = predictions.get("depth_conf", None)

    # Decode poses -> extrinsics (w2c) + intrinsics
    extrinsics_w2c, intrinsics = pose_encoding_to_extri_intri(
        pose_enc, image_size_hw=img_size_hw
    )
    # extrinsics_w2c: (B, S, 3, 4) - cam from world (w2c)
    # intrinsics:     (B, S, 3, 3)

    # --- CRITICAL: Squeeze batch dimension ---
    # pose_encoding_to_extri_intri returns (B, S, 3, 4) and (B, S, 3, 3)
    # but unproject_depth_map_to_point_map expects (S, 3, 4) and (S, 3, 3)
    # Check if there's a leading batch dim (B=1) that needs squeezing
    if extrinsics_w2c.dim() == 5:
        # (B, S, 3, 4) -> squeeze B
        extrinsics_w2c = extrinsics_w2c.squeeze(0)
        intrinsics = intrinsics.squeeze(0)
    elif extrinsics_w2c.dim() == 4 and extrinsics_w2c.shape[-2:] == (3, 4) and extrinsics_w2c.shape[0] == 1:
        # (1, S, 3, 4) - batch dim B=1 at front, squeeze it
        extrinsics_w2c = extrinsics_w2c.squeeze(0)
        intrinsics = intrinsics.squeeze(0)

    # Convert to numpy
    extrinsics_w2c = extrinsics_w2c.cpu().float().numpy()   # (S, 3, 4) w2c
    intrinsics = intrinsics.cpu().float().numpy()            # (S, 3, 3)

    # Process depth
    if isinstance(depth, torch.Tensor):
        depth = depth.cpu().float().numpy()
    # Squeeze batch and last dims: (1, S, H, W, 1) -> (S, H, W)
    while depth.ndim > 3:
        # Remove leading dim if size==1, or trailing dim if size==1
        if depth.shape[0] == 1:
            depth = depth[0]
        elif depth.shape[-1] == 1:
            depth = depth.squeeze(-1)
        else:
            break
    # Now depth should be (S, H, W)
    if depth.ndim != 3:
        print(f"  WARNING: depth shape after squeeze: {depth.shape}, trying reshape")
        # Fallback: just try to get to (S, H, W)
        depth = depth.reshape(-1, img_size_hw[0], img_size_hw[1])

    # Process depth confidence
    if depth_conf is not None:
        if isinstance(depth_conf, torch.Tensor):
            depth_conf = depth_conf.cpu().float().numpy()
        while depth_conf.ndim > 3:
            if depth_conf.shape[0] == 1:
                depth_conf = depth_conf[0]
            elif depth_conf.shape[-1] == 1:
                depth_conf = depth_conf.squeeze(-1)
            else:
                break
        if depth_conf.ndim != 3:
            depth_conf = depth_conf.reshape(-1, img_size_hw[0], img_size_hw[1])

    print(f"  Postprocessed shapes:")
    print(f"    depth:          {depth.shape}")
    print(f"    extrinsics_w2c: {extrinsics_w2c.shape}")
    print(f"    intrinsics:     {intrinsics.shape}")
    if depth_conf is not None:
        print(f"    depth_conf:     {depth_conf.shape}")

    # Sanity check
    S = depth.shape[0]
    assert extrinsics_w2c.shape == (S, 3, 4), f"Expected extrinsics ({S},3,4), got {extrinsics_w2c.shape}"
    assert intrinsics.shape == (S, 3, 3), f"Expected intrinsics ({S},3,3), got {intrinsics.shape}"

    return depth, extrinsics_w2c, intrinsics, depth_conf


def build_semantic_pointcloud(
    depth, extrinsics_w2c, intrinsics, depth_conf,
    label_maps, class_name_map,
    use_depth_unprojection=True,
    conf_threshold=1.5,
    voxelize=True,
    voxel_size=0.02,
):
    """
    Build semantic point cloud from LingBot-Map output + YOLO labels.

    IMPORTANT: depth_to_world_coords_points() expects w2c extrinsics and inverts
    them internally (w2c -> c2w). So we pass w2c extrinsics directly.
    Do NOT pre-convert to c2w.

    Args:
        depth:          (S, H, W) - depth maps
        extrinsics_w2c: (S, 3, 4) - world-to-camera extrinsics (OpenCV convention)
        intrinsics:     (S, 3, 3) - camera intrinsics
        depth_conf:     (S, H, W) or None - depth confidence
        label_maps:     (S, H, W) - per-pixel YOLO class labels (-1=none)
        class_name_map: dict {class_id: class_name}
        use_depth_unprojection: If True (CORRECT), use depth unprojection with poses.
                                If False (BUGGY), use raw world_points (camera-space only).
        conf_threshold: Minimum depth confidence to include point
        voxelize: Whether to voxel-downsample the point cloud
        voxel_size: Voxel size for downsampling (meters)
    """
    print("=" * 60)
    print("Step 4: Building semantic point cloud (FIXED world-space)")
    print("=" * 60)

    S, H, W = depth.shape
    print(f"Building semantic point cloud from {S} frames ({H}x{W})...")

    if use_depth_unprojection:
        print("  Using depth-based unprojection with camera poses (CORRECT world-space)")
        # unproject_depth_map_to_point_map expects:
        #   depth_map:     (S, H, W, 1) - it does squeeze(-1) per frame
        #   extrinsics_cam: (S, 3, 4) - w2c (cam from world)
        #   intrinsics_cam: (S, 3, 3)
        # It calls depth_to_world_coords_points which:
        #   1. Unprojects depth -> camera coords using intrinsics
        #   2. Inverts w2c -> c2w
        #   3. Transforms camera coords -> world coords
        depth_input = depth[..., np.newaxis]  # (S, H, W) -> (S, H, W, 1)
        world_points = unproject_depth_map_to_point_map(
            depth_input, extrinsics_w2c, intrinsics
        )  # -> (S, H, W, 3)
    else:
        # BUGGY: raw world_points are camera-space, not world-space
        print("  WARNING: Using raw world_points (BUGGY - camera-space only!)")
        raise NotImplementedError(
            "Raw world_points mode is deprecated. Use depth unprojection for correct world-space coords."
        )

    print(f"  world_points shape: {world_points.shape}")
    print(f"  world_points dtype: {world_points.dtype}")
    print(f"  world_points range: "
          f"X=[{world_points[...,0].min():.3f}, {world_points[...,0].max():.3f}], "
          f"Y=[{world_points[...,1].min():.3f}, {world_points[...,1].max():.3f}], "
          f"Z=[{world_points[...,2].min():.3f}, {world_points[...,2].max():.3f}]")

    # Confidence filtering
    if depth_conf is not None:
        conf_mask = depth_conf > conf_threshold
        print(f"  Confidence > {conf_threshold}: {conf_mask.sum()}/{conf_mask.size} pixels")
    else:
        conf_mask = np.ones((S, H, W), dtype=bool)

    # Valid depth mask
    valid_depth = depth > 1e-6
    combined_mask = conf_mask & valid_depth

    # Extract valid points
    pts = world_points[combined_mask]  # (N, 3)
    lbl = label_maps[combined_mask]    # (N,)

    # Get colors from images (need to re-access pixel colors)
    # We'll assign colors based on class for semantic visualization
    # Generate a distinct color per class
    np.random.seed(42)
    class_colors = {}
    for cls_id in sorted(class_name_map.keys()):
        class_colors[cls_id] = np.random.randint(50, 255, size=3, dtype=np.uint8)

    colors = np.zeros((len(pts), 3), dtype=np.uint8)
    for cls_id, color in class_colors.items():
        mask = lbl == cls_id
        colors[mask] = color

    print(f"  Total valid points: {len(pts)}")
    print(f"  Point cloud extent: "
          f"X=[{pts[:,0].min():.3f}, {pts[:,0].max():.3f}] ({pts[:,0].max()-pts[:,0].min():.3f}m), "
          f"Y=[{pts[:,1].min():.3f}, {pts[:,1].max():.3f}] ({pts[:,1].max()-pts[:,1].min():.3f}m), "
          f"Z=[{pts[:,2].min():.3f}, {pts[:,2].max():.3f}] ({pts[:,2].max()-pts[:,2].min():.3f}m)")

    # Per-class stats
    print(f"\n  Per-class point counts:")
    for cls_id in sorted(class_name_map.keys()):
        count = (lbl == cls_id).sum()
        if count > 0:
            cls_pts = pts[lbl == cls_id]
            print(f"    {class_name_map[cls_id]:20s}: {count:8d} pts  "
                  f"centroid=({cls_pts[:,0].mean():.2f}, {cls_pts[:,1].mean():.2f}, {cls_pts[:,2].mean():.2f})")

    # Voxelize to reduce density
    if voxelize and len(pts) > 0:
        pts, colors, lbl = voxelize_pointcloud(pts, colors, lbl, voxel_size)
        print(f"\n  After voxelization (size={voxel_size}m): {len(pts)} points")

    return pts, colors, lbl, class_name_map


def voxelize_pointcloud(points, colors, labels, voxel_size):
    """Voxel-grid downsampling: keep one point per voxel cell."""
    if len(points) == 0:
        return points, colors, labels

    # Quantize to voxel grid
    voxel_indices = np.floor(points / voxel_size).astype(np.int32)

    # Create voxel keys
    voxel_keys = (
        voxel_indices[:, 0].astype(np.int64) * 1000000 +
        voxel_indices[:, 1].astype(np.int64) * 1000 +
        voxel_indices[:, 2].astype(np.int64)
    )

    # Find unique voxels, keep first occurrence
    _, unique_idx = np.unique(voxel_keys, return_index=True)

    return points[unique_idx], colors[unique_idx], labels[unique_idx]


# ============================================================
# Step 5: Save outputs
# ============================================================
def save_ply(filepath, points, colors, labels, class_name_map):
    """Save point cloud as PLY with class labels."""
    print("=" * 60)
    print("Step 5: Saving outputs")
    print("=" * 60)

    # PLY file
    with open(filepath, "w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("property int label\n")
        f.write("end_header\n")
        for i in range(len(points)):
            f.write(f"{points[i,0]:.6f} {points[i,1]:.6f} {points[i,2]:.6f} "
                    f"{colors[i,0]} {colors[i,1]} {colors[i,2]} {labels[i]}\n")

    print(f"  Saved PLY: {filepath} ({len(points)} points)")

    # Class name mapping JSON
    json_path = filepath.replace(".ply", "_classes.json")
    class_info = {
        str(k): v for k, v in class_name_map.items()
    }
    with open(json_path, "w") as f:
        json.dump(class_info, f, indent=2)
    print(f"  Saved class mapping: {json_path}")


def save_object_positions(filepath, points, labels, class_name_map):
    """Extract and save per-object centroid positions."""
    obj_positions = {}
    for cls_id in sorted(class_name_map.keys()):
        mask = labels == cls_id
        if mask.sum() == 0:
            continue
        cls_pts = points[mask]
        centroid = cls_pts.mean(axis=0)
        obj_positions[class_name_map[cls_id]] = {
            "centroid": centroid.tolist(),
            "num_points": int(mask.sum()),
            "bbox_min": cls_pts.min(axis=0).tolist(),
            "bbox_max": cls_pts.max(axis=0).tolist(),
        }

    with open(filepath, "w") as f:
        json.dump(obj_positions, f, indent=2)
    print(f"  Saved object positions: {filepath}")

    # Print summary
    print(f"\n  Object positions (world-space, meters):")
    for name, info in obj_positions.items():
        c = info["centroid"]
        print(f"    {name:20s}: ({c[0]:7.3f}, {c[1]:7.3f}, {c[2]:7.3f})  "
              f"[{info['num_points']} pts]")


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Semantic 3D Map Builder (LingBot-Map + YOLO)")
    parser.add_argument("--model_path", type=str, default="~/lingbot-map-weights/lingbot-map-long.pt",
                        help="Path to LingBot-Map weights")
    parser.add_argument("--image_folder", type=str, default="room_frames",
                        help="Folder with input images")
    parser.add_argument("--yolo_model", type=str, default="yolo11s-seg.pt",
                        help="YOLO segmentation model")
    parser.add_argument("--keyframe_interval", type=int, default=8,
                        help="Keyframe interval for LingBot-Map streaming")
    parser.add_argument("--conf_threshold", type=float, default=1.5,
                        help="Depth confidence threshold (higher = stricter)")
    parser.add_argument("--yolo_conf", type=float, default=0.25,
                        help="YOLO detection confidence threshold")
    parser.add_argument("--output_dir", type=str, default="semantic_output",
                        help="Output directory")
    parser.add_argument("--voxel_size", type=float, default=0.02,
                        help="Voxel size for downsampling (meters)")
    parser.add_argument("--no_voxelize", action="store_true",
                        help="Skip voxelization")
    parser.add_argument("--visualize", action="store_true",
                        help="Launch viser viewer after building")
    args = parser.parse_args()

    # Expand paths
    args.model_path = os.path.expanduser(args.model_path)
    args.image_folder = os.path.expanduser(args.image_folder)
    os.makedirs(args.output_dir, exist_ok=True)

    # Step 1: Load images
    images, img_size_hw = load_images(args.image_folder)

    # Step 2: YOLO detection
    label_maps, class_name_map = run_yolo(images, args.yolo_model, conf_threshold=args.yolo_conf)

    # Step 3: LingBot-Map inference
    predictions, _ = run_lingbot_map(images, args.model_path, keyframe_interval=args.keyframe_interval)

    # Step 4a: Postprocess - decode poses
    depth, extrinsics_w2c, intrinsics, depth_conf = postprocess_predictions(
        predictions, img_size_hw
    )

    # Step 4b: Build semantic point cloud
    # NOTE: We pass w2c extrinsics (NOT c2w) because depth_to_world_coords_points()
    # inverts them internally. Passing c2w would cause double inversion.
    points, colors, labels, class_name_map = build_semantic_pointcloud(
        depth=depth,
        extrinsics_w2c=extrinsics_w2c,
        intrinsics=intrinsics,
        depth_conf=depth_conf,
        label_maps=label_maps,
        class_name_map=class_name_map,
        use_depth_unprojection=True,
        conf_threshold=args.conf_threshold,
        voxelize=not args.no_voxelize,
        voxel_size=args.voxel_size,
    )

    # Step 5: Save outputs
    ply_path = os.path.join(args.output_dir, "semantic_map.ply")
    save_ply(ply_path, points, colors, labels, class_name_map)

    obj_path = os.path.join(args.output_dir, "object_positions.json")
    save_object_positions(obj_path, points, labels, class_name_map)

    # Optional: visualize with viser
    if args.visualize:
        print("\nLaunching viser viewer...")
        try:
            import viser
            server = viser.ViserServer()
            server.scene.add_point_cloud(
                "semantic_cloud",
                points=points,
                colors=colors,
                point_size=0.01,
            )
            print("  Viewer running at http://localhost:8877")
            print("  Press Ctrl+C to exit")
            try:
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                pass
        except ImportError:
            print("  viser not installed. Install with: pip install viser")

    print("\nDone!")


if __name__ == "__main__":
    main()
