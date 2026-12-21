#!/usr/bin/env python3
"""
Capture a continuous stream of images and save as video on stop.

Usage:
    python capture_video.py -o output.mp4
    python capture_video.py -o output.mp4 --interval 0.5 --max-frames 5000
    python capture_video.py -o output.mp4 --fps 24  # video playback speed
"""
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String
from cv_bridge import CvBridge
import cv2
import argparse
import time
import signal
import sys
from collections import deque


class VideoCapture(Node):
    def __init__(self, output_path, image_topic, stop_topic, interval, max_frames, fps):
        super().__init__('video_capture')
        self.bridge = CvBridge()
        self.output_path = output_path
        self.interval = interval
        self.max_frames = max_frames
        self.fps = fps
        self.frames = deque(maxlen=max_frames)  # auto-drops oldest if full
        self.last_capture_time = 0
        self.started = False

        camera_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        self.sub = self.create_subscription(
            Image, image_topic, self.image_callback, camera_qos
        )

        # Stop via ROS topic: `ros2 topic pub /capture_stop std_msgs/String "data: stop" --once`
        self.stop_sub = self.create_subscription(
            String, stop_topic, self.stop_callback, 10
        )

        self.get_logger().info(f"Subscribed to {image_topic}")
        self.get_logger().info(f"Capturing every {interval}s | max {max_frames} frames in memory")
        self.get_logger().info(f"Stop via: ros2 topic pub {stop_topic} std_msgs/String \"data: stop\" --once")
        self.get_logger().info("Or press Ctrl+C to stop and save.")

    def image_callback(self, msg):
        now = time.time()
        if now - self.last_capture_time < self.interval:
            return

        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self.frames.append(frame)
            self.last_capture_time = now

            if not self.started:
                self.started = True
                self.get_logger().info("Started capturing frames...")

            count = len(self.frames)
            if count % 10 == 0:
                self.get_logger().info(f"Frames in memory: {count}/{self.max_frames}")

        except Exception as e:
            self.get_logger().error(f"Error: {e}")

    def stop_callback(self, msg):
        if msg.data.strip().lower() in ('stop', 'save', 'done'):
            self.get_logger().info("Stop command received.")
            self.save_video()
            raise SystemExit(0)

    def save_video(self):
        if not self.frames:
            self.get_logger().warn("No frames captured, nothing to save.")
            return

        h, w = self.frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(self.output_path, fourcc, self.fps, (w, h))

        self.get_logger().info(f"Saving {len(self.frames)} frames to {self.output_path} @ {self.fps}fps...")
        for frame in self.frames:
            writer.write(frame)
        writer.release()

        duration = len(self.frames) / self.fps
        self.get_logger().info(f"Saved! Video duration: {duration:.1f}s")


def main():
    parser = argparse.ArgumentParser(
        description='Capture frames to memory and save as video on stop.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python capture_video.py -o output.mp4
  python capture_video.py -o output.mp4 -i 0.5 --fps 10
  python capture_video.py -o output.mp4 --max-frames 1000
        """
    )
    parser.add_argument('--output', '-o', type=str, default='output.mp4')
    parser.add_argument('--image-topic', '-t', type=str, default='/oakd/rgb/preview/image_raw')
    parser.add_argument('--stop-topic', type=str, default='/capture_stop')
    parser.add_argument('--interval', '-i', type=float, default=1.0,
                        help='Seconds between frame captures (default: 1.0)')
    parser.add_argument('--max-frames', '-m', type=int, default=10_000,
                        help='Max frames to keep in memory (default: 10,000)')
    parser.add_argument('--fps', type=float, default=5.0,
                        help='Playback FPS of the output video (default: 5.0)')
    args = parser.parse_args()

    rclpy.init()
    node = VideoCapture(
        args.output,
        args.image_topic,
        args.stop_topic,
        args.interval,
        args.max_frames,
        args.fps,
    )

    # Also handle Ctrl+C gracefully
    def shutdown(sig, frame):
        node.get_logger().info("Ctrl+C received.")
        node.save_video()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    try:
        rclpy.spin(node)
    except SystemExit:
        node.save_video()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
