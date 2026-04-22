"""Capture RGB frames from OAK-D Pro W for LingBot-Map (DepthAI 2.x API)."""
import depthai as dai
import cv2
import os
import time
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default="oakd_frames")
    parser.add_argument("--num_frames", type=int, default=200)
    parser.add_argument("--fps", type=int, default=5)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    pipeline = dai.Pipeline()

    # DepthAI 2.x API - ổn định
    cam = pipeline.createColorCamera()
    cam.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
    cam.setInterleaved(False)
    cam.setColorOrder(dai.ColorCameraProperties.ColorOrder.BGR)
    cam.setFps(args.fps)

    xout = pipeline.createXLinkOut()
    xout.setStreamName("rgb")
    cam.video.link(xout.input)

    # Kết nối + start pipeline trong 1 bước
    with dai.Device(pipeline) as device:
        q = device.getOutputQueue(name="rgb", maxSize=4, blocking=False)

        frame_count = 0
        interval = 1.0 / args.fps
        last_time = time.time()

        print(f"Connected to OAK-D!")
        print(f"Capturing {args.num_frames} frames at {args.fps} FPS...")
        print("Move camera slowly around the scene!")

        while frame_count < args.num_frames:
            inFrame = q.tryGet()
            if inFrame is not None:
                now = time.time()
                if now - last_time >= interval:
                    frame = inFrame.getCvFrame()
                    path = os.path.join(args.output, f"{frame_count:06d}.jpg")
                    cv2.imwrite(path, frame)
                    frame_count += 1
                    last_time = now

                    if args.preview:
                        cv2.imshow("OAK-D", frame)
                        if cv2.waitKey(1) == ord('q'):
                            break

                    if frame_count % 20 == 0:
                        print(f"  Captured {frame_count}/{args.num_frames}")

        print(f"\nDone! {frame_count} frames saved to '{args.output}/'")
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()