#!/usr/bin/env python3
"""
Capture a goal image from the TurtleBot's camera (headless-compatible).

Usage:
    # Capture single frame immediately
    python capture_goal.py -o goal.jpg

    # Wait 5 seconds then capture (give yourself time to position)
    python capture_goal.py -o goal.jpg --delay 5

    # Capture multiple frames
    python capture_goal.py -o frame.jpg --count 5 --interval 2
"""
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import argparse
import time


class GoalCapture(Node):
    def __init__(self, output_path, image_topic, delay, count, interval):
        super().__init__('goal_capture')
        self.bridge = CvBridge()
        self.output_path = output_path
        self.delay = delay
        self.count = count
        self.interval = interval
        self.current_frame = None
        self.frames_saved = 0
        self.started = False
        self.start_time = None
        self.last_save_time = None

        # QoS for camera
        camera_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        self.sub = self.create_subscription(
            Image, image_topic, self.image_callback, camera_qos
        )
        self.get_logger().info(f"Subscribed to {image_topic}")

        if delay > 0:
            self.get_logger().info(f"Waiting {delay} seconds before capture...")

        # Timer to check and save
        self.timer = self.create_timer(0.1, self.check_and_save)

    def image_callback(self, msg):
        try:
            self.current_frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            if not self.started:
                self.started = True
                self.start_time = time.time()
                self.get_logger().info("Receiving images...")
        except Exception as e:
            self.get_logger().error(f"Error: {e}")

    def check_and_save(self):
        if self.current_frame is None or not self.started:
            return

        elapsed = time.time() - self.start_time

        # Wait for initial delay
        if elapsed < self.delay:
            remaining = self.delay - elapsed
            if int(remaining) != int(remaining + 0.1):  # Log every second
                self.get_logger().info(f"Capturing in {int(remaining)+1}...")
            return

        # Check if it's time to save
        if self.last_save_time is None or (time.time() - self.last_save_time) >= self.interval:
            # Generate filename
            if self.count > 1:
                base, ext = self.output_path.rsplit('.', 1)
                filename = f"{base}_{self.frames_saved:03d}.{ext}"
            else:
                filename = self.output_path

            # Save the frame
            cv2.imwrite(filename, self.current_frame)
            self.frames_saved += 1
            self.last_save_time = time.time()
            self.get_logger().info(f"Saved: {filename} ({self.frames_saved}/{self.count})")

            # Check if done
            if self.frames_saved >= self.count:
                self.get_logger().info("Done!")
                raise SystemExit(0)


def main():
    parser = argparse.ArgumentParser(
        description='Capture goal image from TurtleBot camera (headless)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python capture_goal.py -o goal.jpg              # Capture immediately
  python capture_goal.py -o goal.jpg --delay 5    # Wait 5s then capture
  python capture_goal.py -o img.jpg -n 3 -i 2     # Capture 3 images, 2s apart
        """
    )
    parser.add_argument('--output', '-o', type=str, default='goal.jpg',
                        help='Output filename (default: goal.jpg)')
    parser.add_argument('--image-topic', '-t', type=str, default='/oakd/rgb/preview/image_raw',
                        help='Camera topic')
    parser.add_argument('--delay', '-d', type=float, default=0,
                        help='Seconds to wait before capturing (default: 0)')
    parser.add_argument('--count', '-n', type=int, default=1,
                        help='Number of frames to capture (default: 1)')
    parser.add_argument('--interval', '-i', type=float, default=1,
                        help='Seconds between captures if count > 1 (default: 1)')
    args = parser.parse_args()

    rclpy.init()
    node = GoalCapture(
        args.output,
        args.image_topic,
        args.delay,
        args.count,
        args.interval
    )

    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
