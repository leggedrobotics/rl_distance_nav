#!/usr/bin/env python3
"""
ROS2 node for running RL navigation policy on TurtleBot 4.

This node:
- Subscribes to RGB camera images
- Tracks GPS/compass locally based on odometry
- Runs the RL policy to predict discrete actions
- Executes actions by publishing velocity commands

Usage:
    python rl_turtlebot_node.py --ckpt path/to/checkpoint.pth --goal-image path/to/goal.jpg

    # Multiple goals (processed sequentially; STOP switches to next goal)
    python rl_turtlebot_node.py --ckpt path/to/checkpoint.pth --goal-image goal1.jpg goal2.jpg goal3.jpg

    # Manual control (same discrete action space as the policy)
    python rl_turtlebot_node.py --manual --goal-image goal.jpg

    # Or with custom topics:
    python rl_turtlebot_node.py --ckpt path/to/checkpoint.pth --goal-image goal.jpg \
        --image-topic /oakd/rgb/preview/image_raw --cmd-vel-topic /cmd_vel
"""
import sys
from pathlib import Path

# Add repo root to sys.path if needed
REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist, TwistStamped
from nav_msgs.msg import Odometry
import math
import numpy as np
import torch
from cv_bridge import CvBridge
import cv2
import argparse
import time

# Import your RL policy
from agent.policy import PPOAgent

import os
import json
os.environ["TOKENIZERS_PARALLELISM"] = "false"


class RLTurtleBotNode(Node):
    """
    ROS2 node that runs an RL navigation policy on TurtleBot 4.

    The policy outputs discrete actions:
        0 - stop
        1 - forward 0.5m
        2 - turn left 30°
        3 - turn right 30°

    GPS and compass are tracked locally based on odometry feedback for closed-loop action execution.
    """
    
    FORWARD_STEP_DISTANCE = 0.5  # meters
    TURN_STEP_ANGLE = math.radians(30)  # 30 degrees in radians

    ACTION_SAFETY_TIMEOUT = 2.5 # seconds
    ACTION_EXECUTION_RATE = 2 # seconds per action (for timing purposes, not a strict limit)
    YAW_TOLERANCE = 2.0 # degrees
    CAMERA_SETTLE_TIME = 0.5  # seconds to wait after forward action

    MAX_EPISODE_STEPS = 500

    MAX_CONSECUTIVE_STUCK = 2
    EXPLORATION_STEPS_STUCK = 2

    REPETITION_THRESHOLD = 24
    EXPLORATION_STEPS_REPETITION = 5

    STOP_ACTION_ID = 0
    MOVE_FORWARD_ACTION_ID = 1
    TURN_LEFT_ACTION_ID = 2
    TURN_RIGHT_ACTION_ID = 3

    def __init__(self, checkpoint_path, goal_image_path=None,
                 image_topic='/oakd/rgb/preview/image_raw',
                 cmd_vel_topic='/cmd_vel',
                 debug=False,
                 use_fgprompt=False,
                 manual=False):
        super().__init__('rl_turtlebot_node')

        # Goal management (support multiple goals)
        if isinstance(goal_image_path, (list, tuple)):
            self.goal_image_paths = list(goal_image_path)
        elif goal_image_path is not None:
            self.goal_image_paths = [goal_image_path]
        else:
            self.goal_image_paths = []
        self.current_goal_index = 0
        self.current_goal_path = None

        # State variables
        self.current_image = None
        self.goal_image = None
        self.executing_action = False
        self.episode_done = False
        self.action_timer = None

        # Odometry for closed-loop control
        self.current_odom = None
        self.action_start_yaw = None
        self.action_start_pos = None
        self.target_yaw = None
        self.target_distance = None

        # Initial odometry pose (to compute relative GPS/compass)
        self.initial_odom_pos = None
        self.initial_odom_yaw = None

        # Debug mode
        self.debug = debug
        self.manual = manual
        self.distance_available = (not manual) and (not use_fgprompt)
        self.step_count = 0
        self.debug_dir = None
        
        # Exploration tracking
        self.consecutive_stuck_count = 0
        self.action_history = []
        self.exploration_steps_remaining = 0

        if self.debug:
            # Create debug directory based on FIRST goal image path
            # e.g., image_goals/goal_0.png -> image_goals/goal_0_episode/
            self.create_debug_dir()

        # Local tracking of pose (no odometry needed)
        # GPS: (x, y) position relative to start
        # Compass: heading angle relative to initial direction (radians)
        self.local_gps = np.array([0.0, 0.0], dtype=np.float32)
        self.local_compass = np.array([0.0], dtype=np.float32)  # Start facing "forward" = 0

        # Action parameters (must match policy config)
        self.forward_distance = self.FORWARD_STEP_DISTANCE  # meters
        self.turn_angle = self.TURN_STEP_ANGLE  # 30 degrees in radians

        # Robot velocity parameters for TurtleBot 4
        self.linear_speed = self.forward_distance / self.ACTION_EXECUTION_RATE  # m/s (conservative for safety)
        self.angular_speed = 2 * self.turn_angle / self.ACTION_EXECUTION_RATE  # rad/s (conservative for safety)

        # CV Bridge for image conversion
        self.bridge = CvBridge()

        # Load RL agent unless manual mode is requested
        self.agent = None
        if self.manual:
            self.get_logger().info("Manual mode enabled: awaiting human action selection.")
        else:
            self.get_logger().info(f"Loading RL agent from checkpoint: {checkpoint_path}")
            if use_fgprompt:
                try:
                    from fg_prompt_agent.agent import FGPromptAgent
                except ModuleNotFoundError as exc:
                    raise RuntimeError("The FGPrompt adapter is not part of this release.") from exc
                self.agent = FGPromptAgent.from_config(checkpoint_path)
            else:
                self.agent = PPOAgent.from_config(checkpoint_path)
            self.agent.actor_critic.eval()
            self.agent.reset()
            self.get_logger().info(f"Observation space: {list(self.agent.get_observation_space().keys())}")

        # Load goal image if provided
        if self.goal_image_paths:
            first_goal = self.goal_image_paths[0]
            self.load_goal_image(first_goal)
            if self.debug:
                self.save_goal_image_to_debug_dir()
            self.get_logger().info(
                f"Loaded initial goal image (1/{len(self.goal_image_paths)}): {first_goal}"
            )
        else:
            self.get_logger().warn("No goal image provided! Use --goal-image to specify one or more.")

        # QoS profile for camera (best effort for real camera streams)
        camera_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        # Subscriber for RGB images
        self.image_sub = self.create_subscription(
            Image, image_topic, self.image_callback, camera_qos
        )
        self.get_logger().info(f"Subscribed to image topic: {image_topic}")

        # Subscriber for odometry (closed-loop control)
        self.odom_sub = self.create_subscription(
            Odometry, '/odom', self.odom_callback, 10
        )
        self.get_logger().info("Subscribed to /odom for closed-loop control")

        # Publisher for velocity commands (TwistStamped for TurtleBot 4)
        self.cmd_vel_pub = self.create_publisher(TwistStamped, cmd_vel_topic, 10)
        self.get_logger().info(f"Publishing to cmd_vel topic: {cmd_vel_topic} (TwistStamped)")

        # Main loop timer (runs inference when not executing an action)
        self.main_timer = self.create_timer(0.1, self.main_loop)  # 10 Hz

        self.get_logger().info("RLTurtleBotNode initialized and ready!")
        self.get_logger().info(f"Local pose tracking: GPS={self.local_gps}, Compass={self.local_compass[0]:.2f} rad")

    def create_debug_dir(self):
        """Create a debug directory based on the first goal image path."""
        if not self.goal_image_paths:
            raise ValueError("Debug mode requires at least one goal image to create debug directory")
        
        goal_path = self.goal_image_paths[self.current_goal_index]
        base_path = goal_path.rsplit('.', 1)[0]
        self.debug_dir = f"{base_path}_episode"

        os.makedirs(self.debug_dir, exist_ok=True)
        self.get_logger().info(f"Debug mode ON - saving to: {self.debug_dir}")

    def save_goal_image_to_debug_dir(self):
        """Persist current goal image to debug dir immediately."""
        if self.debug_dir is None or self.goal_image is None:
            return
        goal_path = os.path.join(self.debug_dir, "goal.jpg")
        cv2.imwrite(goal_path, cv2.cvtColor(self.goal_image, cv2.COLOR_RGB2BGR))

    def load_goal_image(self, image_path):
        """Load goal image from file."""
        goal_img = cv2.imread(image_path)
        if goal_img is None:
            self.get_logger().error(f"Failed to load goal image from {image_path}")
            return

        # Resize to expected size (256x256)
        goal_img = cv2.resize(goal_img, (256, 256))
        goal_img = cv2.cvtColor(goal_img, cv2.COLOR_BGR2RGB)
        self.goal_image = goal_img.astype(np.uint8)
        self.current_goal_path = image_path
        self.get_logger().info(f"Goal image loaded from {image_path}")

    def has_more_goals(self):
        """Return True if there is another goal after the current one."""
        return (
            len(self.goal_image_paths) > 0
            and self.current_goal_index < len(self.goal_image_paths) - 1
        )

    def advance_to_next_goal(self):
        """Advance to the next goal image without resetting state."""
        if not self.has_more_goals():
            self.get_logger().info("No more goals to advance to.")
            return

        self.step_count = 0  # Reset step count for new goal
        self.current_goal_index += 1
        next_path = self.goal_image_paths[self.current_goal_index]
        self.load_goal_image(next_path)
        self.get_logger().info(
            f"Switched to next goal image "
            f"({self.current_goal_index + 1}/{len(self.goal_image_paths)}): {next_path}"
        )
        
        if self.debug:
            self.create_debug_dir()
            self.save_goal_image_to_debug_dir()

    def image_callback(self, msg):
        """Convert and store current RGB image."""
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='rgb8')
            # Resize to expected size (256x256)
            cv_image = cv2.resize(cv_image, (256, 256))
            self.current_image = cv_image.astype(np.uint8)
        except Exception as e:
            self.get_logger().error(f"Error converting image: {e}")

    def odom_callback(self, msg):
        """Store current odometry and update GPS/compass from real data."""
        self.current_odom = msg

        # Store initial pose on first odometry message
        if self.initial_odom_pos is None:
            self.initial_odom_pos = (
                msg.pose.pose.position.x,
                msg.pose.pose.position.y
            )
            self.initial_odom_yaw = self.get_yaw_from_quaternion(msg.pose.pose.orientation)
            self.get_logger().info(
                f"Initial odom pose set: ({self.initial_odom_pos[0]:.2f}, {self.initial_odom_pos[1]:.2f}), "
                f"yaw: {math.degrees(self.initial_odom_yaw):.1f}°"
            )

        # Update local GPS and compass from actual odometry
        self.update_gps_compass_from_odom()

    def get_yaw_from_quaternion(self, q):
        """Extract yaw angle from quaternion."""
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        return math.atan2(siny_cosp, cosy_cosp)

    def normalize_angle(self, angle):
        """Normalize angle to [-pi, pi]."""
        while angle > math.pi:
            angle -= 2.0 * math.pi
        while angle < -math.pi:
            angle += 2.0 * math.pi
        return angle

    def update_gps_compass_from_odom(self):
        """Update local GPS and compass from actual odometry data."""
        if self.current_odom is None or self.initial_odom_pos is None:
            return

        # Current position and yaw from odometry
        current_x = self.current_odom.pose.pose.position.x
        current_y = self.current_odom.pose.pose.position.y
        current_yaw = self.get_yaw_from_quaternion(self.current_odom.pose.pose.orientation)

        # GPS: displacement from initial position in the robot's initial frame
        # We need to rotate the displacement into the initial frame
        dx_world = current_x - self.initial_odom_pos[0]
        dy_world = current_y - self.initial_odom_pos[1]

        # Rotate into initial robot frame (robot started facing "forward" = +x in its frame)
        cos_init = math.cos(-self.initial_odom_yaw)
        sin_init = math.sin(-self.initial_odom_yaw)
        self.local_gps[0] = dx_world * cos_init - dy_world * sin_init
        self.local_gps[1] = dx_world * sin_init + dy_world * cos_init

        # Compass: relative yaw from initial heading
        self.local_compass[0] = self.normalize_angle(current_yaw - self.initial_odom_yaw)

    def create_observation(self):
        """Create observation dictionary for the RL agent."""
        if self.current_image is None:
            rgb = np.zeros((256, 256, 3), dtype=np.uint8)
        else:
            rgb = self.current_image

        if self.goal_image is None:
            imagegoal = np.zeros((256, 256, 3), dtype=np.uint8)
        else:
            imagegoal = self.goal_image

        observations = {
            "rgb": rgb,
            "imagegoal": imagegoal,
            "imagegoal_sensor_v2": imagegoal,  # Duplicate for compatibility with some policies
            "compass": self.local_compass.copy(),
            "gps": self.local_gps.copy(),
        }

        # Filter to only include keys expected by the agent
        if self.agent is None:
            return observations
        agent_obs = {k: observations[k] for k in self.agent.get_observation_space().keys()}
        return agent_obs

    def log_current_pose(self):
        """Log current GPS and compass values from odometry."""
        self.get_logger().info(
            f"Pose from odom: GPS ({self.local_gps[0]:.2f}, {self.local_gps[1]:.2f}), "
            f"Compass: {math.degrees(self.local_compass[0]):.1f}°"
        )

    def main_loop(self):
        """
        Main loop: run inference when not executing an action.
        """
        if self.executing_action:
            return

        if self.episode_done:
            self.main_timer.cancel()
            self.create_timer(0.5, lambda: rclpy.shutdown())
            return

        if self.current_image is None:
            self.get_logger().warn("Waiting for image data...", throttle_duration_sec=2.0)
            return

        if self.goal_image is None:
            self.get_logger().warn("No goal image set! Waiting...", throttle_duration_sec=2.0)
            return

        if self.step_count >= self.MAX_EPISODE_STEPS:
            self.get_logger().info(f"Max steps ({self.MAX_EPISODE_STEPS}) reached - stopping episode")
            if self.debug:
                self.generate_debug_video()
            self.episode_done = True
            self.stop_robot()
            return

        # Run inference
        self.run_inference()

    @torch.no_grad()
    def run_inference(self):
        """Run the RL policy to get and execute the next action."""
        if self.manual:
            action = self.get_manual_action()
            if action is None:
                return
            action_interpretation = self.action_interpretation(action)
            distance = -1.0
            self.get_logger().info(
                f"Manual action: {action} | {action_interpretation} | "
                f"GPS: ({self.local_gps[0]:.2f}, {self.local_gps[1]:.2f}) | "
                f"Compass: {math.degrees(self.local_compass[0]):.1f}°"
            )
        else:
            obs = self.create_observation()
            deterministic = self.exploration_steps_remaining <= 0
            if not deterministic:
                self.exploration_steps_remaining -= 1
                self.get_logger().info(
                    f"Exploration mode: {self.exploration_steps_remaining} steps remaining"
                )
            else:
                self.exploration_steps_remaining = 0

            action, distance = self.agent.act(obs, deterministic=deterministic, return_distance=True)
            if 0 < distance < 3:
                action = self.STOP_ACTION_ID  # Override to STOP if close to goal
            action_interpretation = self.action_interpretation(action)

            # Track action history for repetition detection
            self.action_history.append(int(action))
            if len(self.action_history) > self.REPETITION_THRESHOLD:
                self.action_history = self.action_history[-self.REPETITION_THRESHOLD:]

            # Detect repetition: all recent actions identical
            if (len(self.action_history) >= self.REPETITION_THRESHOLD and
                    self.action_history[-1] != self.MOVE_FORWARD_ACTION_ID and
                    len(set(self.action_history[-self.REPETITION_THRESHOLD:])) == 1):
                self.get_logger().warn(
                    f"Same action repeated {self.REPETITION_THRESHOLD}x — switching to exploration"
                )
                self.exploration_steps_remaining = self.EXPLORATION_STEPS_REPETITION
                self.action_history.clear()

            self.get_logger().info(
                f"Action: {action} | {action_interpretation} | "
                f"GPS: ({self.local_gps[0]:.2f}, {self.local_gps[1]:.2f}) | "
                f"Compass: {math.degrees(self.local_compass[0]):.1f}°"
            )
            if self.distance_available:
                self.get_logger().info(
                    f"Predicted distance to goal: {distance:.2f} step units"
                )

        # Save debug info if enabled
        if self.debug:
            obs_to_save = self.create_observation() if self.manual else obs
            self.save_debug_step(obs_to_save, action, action_interpretation, distance)

        # Execute the action
        self.execute_action(action, action_interpretation)
        self.step_count += 1

    def get_manual_action(self):
        """Get a discrete action ID from terminal input."""
        prompt = (
            "\nManual action [0=stop, 1=forward, 2=left, 3=right] "
            "(or q to quit): "
        )
        try:
            raw = input(prompt).strip().lower()
        except EOFError:
            raw = "q"
        except KeyboardInterrupt:
            raw = "q"

        if raw in ("q", "quit", "exit"):
            return self.STOP_ACTION_ID

        if raw not in ("0", "1", "2", "3"):
            self.get_logger().warn(f"Invalid manual action input: {raw!r}")
            return None

        return int(raw)

    def action_interpretation(self, action):
        """Convert action ID into the same interpretation format used by the agent."""
        if self.agent is not None:
            return self.agent.action_interpretation(action)
        if action == self.MOVE_FORWARD_ACTION_ID:
            return {"move_forward in meters": self.forward_distance}
        if action == self.TURN_LEFT_ACTION_ID:
            return {"turn_left in degrees": round(math.degrees(self.turn_angle), 2)}
        if action == self.TURN_RIGHT_ACTION_ID:
            return {"turn_right in degrees": round(math.degrees(self.turn_angle), 2)}
        if action == self.STOP_ACTION_ID:
            return {"stop": 1}
        return {"unknown_action": action}

    def save_debug_step(self, obs, action, action_interpretation, distance):
        """Save observation and action data for debugging."""
        if self.debug_dir is None:
            return

        # Create step directory
        step_dir = os.path.join(self.debug_dir, f"step_{self.step_count:03d}")
        os.makedirs(step_dir, exist_ok=True)

        # Save RGB observation
        if self.current_image is not None:
            rgb_path = os.path.join(step_dir, "rgb.jpg")
            # Convert RGB to BGR for cv2
            cv2.imwrite(rgb_path, cv2.cvtColor(self.current_image, cv2.COLOR_RGB2BGR))

        # Save goal image (only on first step)
        if self.step_count == 0 and self.goal_image is not None:
            goal_path = os.path.join(self.debug_dir, "goal.jpg")
            cv2.imwrite(goal_path, cv2.cvtColor(self.goal_image, cv2.COLOR_RGB2BGR))

        # Save all debug info to a single JSON file
        state_path = os.path.join(step_dir, "state.json")
        state_payload = {
            "gps": {
                "x": float(self.local_gps[0]),
                "y": float(self.local_gps[1])
            },
            "compass": {
                "radians": float(self.local_compass[0]),
                "degrees": float(math.degrees(self.local_compass[0]))
            },
        }
        if self.distance_available:
            state_payload["predicted_distance"] = float(distance)

        with open(state_path, 'w') as f:
            json.dump(state_payload, f, indent=2)
            
        action_path = os.path.join(step_dir, "action.json")
        with open(action_path, 'w') as f:
            json.dump({
                "action_id": int(action),
                "interpretation": action_interpretation
            }, f, indent=2)

        self.get_logger().info(f"Debug: saved step {self.step_count} to {step_dir}")

    def execute_action(self, action, action_interpretation):
        """
        Execute the discrete action using closed-loop control with odometry feedback.
        This ensures accurate rotation angles and forward distances.
        """
        if 'stop' in action_interpretation:
            self.get_logger().info("=" * 50)
            self.get_logger().info("STOP action received")
            self.get_logger().info(
                f"Final position: GPS ({self.local_gps[0]:.2f}, {self.local_gps[1]:.2f})"
            )
            if self.current_goal_path is not None:
                self.get_logger().info(
                    f"Goal considered reached for: {self.current_goal_path}"
                )
            self.get_logger().info("=" * 50)

            if self.debug:
                self.generate_debug_video()

            # If there are more goals, just switch to the next one and continue
            if self.has_more_goals():
                self.get_logger().info(
                    "More goal images remaining — switching to next goal without resetting state."
                )
                self.advance_to_next_goal()
                # Ensure we are stopped before proceeding to next goal
                self.stop_robot()
                
                # Reset agent's internal state
                if self.agent is not None:
                    self.agent.reset()
                self.local_gps = np.array([0.0, 0.0], dtype=np.float32)
                self.local_compass = np.array([0.0], dtype=np.float32)
                return

            # No more goals: finish episode and shut down as before
            self.get_logger().info("No more goals remaining — episode complete, shutting down.")
            self.episode_done = True
            self.stop_robot()
            return

        # Wait for odometry
        if self.current_odom is None:
            self.get_logger().warn("Waiting for odometry...")
            return

        self.executing_action = True
        self.current_action_id = action
        self.action_start_time = time.time()

        # Get current pose from odometry
        current_yaw = self.get_yaw_from_quaternion(self.current_odom.pose.pose.orientation)
        current_x = self.current_odom.pose.pose.position.x
        current_y = self.current_odom.pose.pose.position.y

        self.action_start_yaw = current_yaw
        self.action_start_pos = (current_x, current_y)

        if 'move_forward in meters' in action_interpretation:
            self.target_yaw = None  # No rotation target
            self.target_distance = self.forward_distance
            self.current_linear_x = self.linear_speed
            self.current_angular_z = 0.0
            action_name = f"forward {self.forward_distance}m"

        elif 'turn_left in degrees' in action_interpretation:
            self.target_yaw = self.normalize_angle(current_yaw + self.turn_angle)
            self.target_distance = None  # No distance target
            self.current_linear_x = 0.0
            self.current_angular_z = self.angular_speed  # positive = counter-clockwise
            action_name = "turn left 30°"

        elif 'turn_right in degrees' in action_interpretation:
            self.target_yaw = self.normalize_angle(current_yaw - self.turn_angle)
            self.target_distance = None  # No distance target
            self.current_linear_x = 0.0
            self.current_angular_z = -self.angular_speed  # negative = clockwise
            action_name = "turn right 30°"

        else:
            self.get_logger().warn(f"Unknown action: {action_interpretation}")
            self.executing_action = False
            return

        self.get_logger().info(f"Executing: {action_name} (closed-loop)")

        # Create a timer to publish commands at 20 Hz
        self.action_timer = self.create_timer(0.05, self.action_publish_callback)
    
    def action_publish_callback(self):
        """Timer callback for closed-loop action execution."""
        # Safety timeout
        elapsed = time.time() - self.action_start_time
        if elapsed > self.ACTION_SAFETY_TIMEOUT:
            self.consecutive_stuck_count += 1
            self.get_logger().warn(
                f"Action timeout ({self.consecutive_stuck_count}/{self.MAX_CONSECUTIVE_STUCK}) - stopping"
            )
            if self.consecutive_stuck_count >= self.MAX_CONSECUTIVE_STUCK:
                self.exploration_steps_remaining += self.EXPLORATION_STEPS_STUCK
                self.consecutive_stuck_count = 0
                self.get_logger().info("Too many timeouts — switching to exploration")
            self.finish_action()
            return

        if self.current_odom is None:
            return

        # Get current pose
        current_yaw = self.get_yaw_from_quaternion(self.current_odom.pose.pose.orientation)
        current_x = self.current_odom.pose.pose.position.x
        current_y = self.current_odom.pose.pose.position.y

        action_complete = False

        # Check if rotation target reached
        if self.target_yaw is not None:
            yaw_error = self.normalize_angle(self.target_yaw - current_yaw)
            if abs(yaw_error) < math.radians(self.YAW_TOLERANCE):  # degree tolerance
                actual_rotation = self.normalize_angle(current_yaw - self.action_start_yaw)
                self.get_logger().info(
                    f"Rotation complete! Target: {math.degrees(self.turn_angle):.1f}°, "
                    f"Actual: {abs(math.degrees(actual_rotation)):.1f}°"
                )
                action_complete = True

        # Check if distance target reached
        if self.target_distance is not None:
            dx = current_x - self.action_start_pos[0]
            dy = current_y - self.action_start_pos[1]
            distance_traveled = math.sqrt(dx*dx + dy*dy)
            if distance_traveled >= self.target_distance - 0.02:  # 2cm tolerance
                self.get_logger().info(
                    f"Forward complete! Target: {self.target_distance:.2f}m, "
                    f"Actual: {distance_traveled:.2f}m"
                )
                action_complete = True

        if action_complete:
            self.consecutive_stuck_count = 0
            self.finish_action()
            return

        # Publish velocity command
        cmd = TwistStamped()
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.header.frame_id = 'base_link'
        cmd.twist.linear.x = self.current_linear_x
        cmd.twist.angular.z = self.current_angular_z
        self.cmd_vel_pub.publish(cmd)

    def finish_action(self):
        """Clean up after action completion."""
        self.stop_robot()
        if self.action_timer is not None:
            self.action_timer.cancel()
            self.action_timer.destroy()
            self.action_timer = None

        self.log_current_pose()

        # After forward actions, wait for camera to settle before next inference
        if self.target_distance is not None:
            self.get_logger().info(
                f"Waiting {self.CAMERA_SETTLE_TIME}s for camera to stabilize..."
            )
            self.settle_timer = self.create_timer(
                self.CAMERA_SETTLE_TIME, self._settle_complete
            )
        else:
            self.executing_action = False

        self.get_logger().info("Action complete!")

    def _settle_complete(self):
        """Called after camera settle delay."""
        if hasattr(self, 'settle_timer') and self.settle_timer is not None:
            self.settle_timer.cancel()
            self.settle_timer.destroy()
            self.settle_timer = None
        self.executing_action = False
        self.get_logger().info("Camera settled - ready for next inference")

    def stop_robot(self):
        """Stop the robot by publishing zero velocity."""
        try:
            cmd = TwistStamped()
            cmd.header.stamp = self.get_clock().now().to_msg()
            cmd.header.frame_id = 'base_link'
            self.cmd_vel_pub.publish(cmd)
        except Exception:
            pass  # Context already shut down

    def reset_episode(self):
        """Reset for a new episode."""
        self.local_gps = np.array([0.0, 0.0], dtype=np.float32)
        self.local_compass = np.array([0.0], dtype=np.float32)
        self.episode_done = False
        self.step_count = 0

        # Reset initial odom reference to current position
        if self.current_odom is not None:
            self.initial_odom_pos = (
                self.current_odom.pose.pose.position.x,
                self.current_odom.pose.pose.position.y
            )
            self.initial_odom_yaw = self.get_yaw_from_quaternion(self.current_odom.pose.pose.orientation)

        if self.agent is not None:
            self.agent.reset()
        self.get_logger().info("Episode reset - ready for new navigation task")
        
    def generate_debug_video(self):
        """Generate a debug video showing RGB views and goal image (+distance when available)."""
        if self.debug_dir is None or self.step_count == 0:
            self.get_logger().warn("No debug data to generate video from")
            return

        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            from matplotlib.gridspec import GridSpec
        except ImportError:
            self.get_logger().error("matplotlib not installed - cannot generate debug video")
            return

        self.get_logger().info(f"Generating debug video from {self.step_count} steps...")

        def format_action_label(action_value):
            """Convert saved action interpretation to a short, readable label."""
            if isinstance(action_value, dict):
                if "move_forward in meters" in action_value:
                    return "forward"
                if "turn_left in degrees" in action_value:
                    return "left"
                if "turn_right in degrees" in action_value:
                    return "right"
                if "stop" in action_value:
                    return "stop"
                return "unknown"
            if isinstance(action_value, str):
                action_text = action_value.lower()
                if "move_forward in meters" in action_text:
                    return "forward"
                if "turn_left in degrees" in action_text:
                    return "left"
                if "turn_right in degrees" in action_text:
                    return "right"
                if "stop" in action_text:
                    return "stop"
            return "unknown"

        # Collect all step data
        steps_data = []
        for i in range(self.step_count):
            step_dir = os.path.join(self.debug_dir, f"step_{i:03d}")
            if not os.path.isdir(step_dir):
                continue

            rgb_path = os.path.join(step_dir, "rgb.jpg")
            state_path = os.path.join(step_dir, "state.json")
            action_path = os.path.join(step_dir, "action.json")

            rgb = cv2.imread(rgb_path)
            if rgb is not None:
                rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
            else:
                rgb = np.zeros((256, 256, 3), dtype=np.uint8)

            state = {}
            if os.path.exists(state_path):
                with open(state_path) as f:
                    state = json.load(f)

            action_info = {}
            if os.path.exists(action_path):
                with open(action_path) as f:
                    action_info = json.load(f)

            steps_data.append({
                "rgb": rgb,
                "distance": state.get("predicted_distance"),
                "gps": state.get("gps", {"x": 0, "y": 0}),
                "compass": state.get("compass", {"degrees": 0}),
                "action_label": format_action_label(action_info.get("interpretation", "unknown")),
            })

        if not steps_data:
            self.get_logger().warn("No valid steps found")
            return

        # Load goal image
        goal_path = os.path.join(self.debug_dir, "goal.jpg")
        if os.path.exists(goal_path):
            goal_img = cv2.cvtColor(cv2.imread(goal_path), cv2.COLOR_BGR2RGB)
        else:
            goal_img = np.zeros((256, 256, 3), dtype=np.uint8)

        show_distance = self.distance_available and all(
            s["distance"] is not None for s in steps_data
        )
        distances = [s["distance"] for s in steps_data] if show_distance else None

        # Video settings
        fps = 10
        video_path = os.path.join(self.debug_dir, "episode_debug.mp4")
        dpi = 100

        # Generate frames
        frames = []
        for step_idx, step in enumerate(steps_data):
            if show_distance:
                fig = plt.figure(figsize=(11.5, 4.3), dpi=dpi)
                gs = GridSpec(1, 3, width_ratios=[1, 1, 1.2], wspace=0.15)
            else:
                fig = plt.figure(figsize=(8.2, 4.3), dpi=dpi)
                gs = GridSpec(1, 2, width_ratios=[1, 1], wspace=0.12)

            # Panel 1: Current RGB view
            ax_rgb = fig.add_subplot(gs[0])
            ax_rgb.imshow(step["rgb"])
            ax_rgb.set_title(f'Action: {step["action_label"]}', fontsize=10, fontweight='bold', pad=6)
            ax_rgb.set_xlabel(
                f'GPS: ({step["gps"]["x"]:.2f}, {step["gps"]["y"]:.2f})  '
                f'Heading: {step["compass"]["degrees"]:.0f}°',
                fontsize=8
            )
            ax_rgb.set_xticks([])
            ax_rgb.set_yticks([])

            # Panel 2: Goal image
            ax_goal = fig.add_subplot(gs[1])
            ax_goal.imshow(goal_img)
            ax_goal.set_title('Goal Image', fontsize=10, fontweight='bold')
            ax_goal.set_xticks([])
            ax_goal.set_yticks([])

            if show_distance:
                ax_goal.set_xlabel(f'Pred. distance: {step["distance"]:.2f}', fontsize=8)
                # Panel 3: Distance evolution plot
                ax_dist = fig.add_subplot(gs[2])
                # Plot full trajectory in light gray
                ax_dist.plot(range(len(distances)), distances, color='lightgray', linewidth=1.5, zorder=1)
                # Plot up to current step in blue
                ax_dist.plot(
                    range(step_idx + 1), distances[:step_idx + 1],
                    color='#2196F3', linewidth=2.5, zorder=2
                )
                # Current point
                ax_dist.scatter(
                    [step_idx], [distances[step_idx]],
                    color='#F44336', s=80, zorder=3, edgecolors='white', linewidth=1.5
                )
                ax_dist.set_title('Predicted Distance to Goal', fontsize=10, fontweight='bold')
                ax_dist.set_xlabel('Step')
                ax_dist.set_ylabel('Distance (step units)')
                ax_dist.set_xlim(-0.5, len(distances) - 0.5)
                if max(distances) > min(distances):
                    margin = (max(distances) - min(distances)) * 0.1
                    ax_dist.set_ylim(min(distances) - margin, max(distances) + margin)
                ax_dist.grid(False)

            fig.suptitle(
                f'Step {step_idx}/{len(steps_data) - 1}',
                fontsize=11, fontweight='bold', y=0.96
            )
            fig.subplots_adjust(left=0.03, right=0.99, top=0.86, bottom=0.09, wspace=0.14)

            # Render to numpy array
            fig.canvas.draw()
            w, h = fig.canvas.get_width_height()
            frame = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
            frames.append(frame)
            plt.close(fig)

        # Write video with OpenCV
        if frames:
            h, w = frames[0].shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*('mp4v'))
            writer = cv2.VideoWriter(video_path, fourcc, fps, (w, h))

            for frame in frames:
                # Hold first and last frames longer
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

            # Hold last frame for 3 extra seconds
            for _ in range(fps * 3):
                writer.write(cv2.cvtColor(frames[-1], cv2.COLOR_RGB2BGR))

            writer.release()
            self.get_logger().info(f"Debug video saved to: {video_path}")
            self.get_logger().info(f"  {len(frames)} frames, {fps} fps, ~{len(frames)//fps + 3}s duration")
        else:
            self.get_logger().warn("No frames generated for video")


def main(args=None):
    parser = argparse.ArgumentParser(
        description='ROS2 node for RL-based TurtleBot 4 navigation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage with default TurtleBot 4 topics
  python rl_turtlebot_node.py --ckpt ../models/policies/vld_geonoise_policy.pth --goal-image goal.jpg

  # Manual mode with human-selected actions
  python rl_turtlebot_node.py --manual --goal-image goal.jpg

  # Multiple goals (STOP for one goal, then continue to next)
  python rl_turtlebot_node.py --ckpt ../models/policies/vld_geonoise_policy.pth --goal-image goal1.jpg goal2.jpg goal3.jpg

  # Custom topic names
  python rl_turtlebot_node.py --ckpt policy.pth --goal-image goal.jpg \\
      --image-topic /camera/image_raw --cmd-vel-topic /robot/cmd_vel
        """
    )
    parser.add_argument('--ckpt', type=str, default=None,
                        help='Path to trained RL policy checkpoint (.pth file); required unless --manual is set')
    parser.add_argument('--fgprompt', action='store_true', default=False,
                        help='Use FG-Prompt-based policy instead of standard PPO')
    parser.add_argument('--goal-image', '-g', type=str, nargs='+', default=None,
                        help='Path to goal image(s) for navigation (one or more paths)')
    parser.add_argument('--image-topic', '-t', type=str, default='/oakd/rgb/preview/image_raw',
                        help='ROS2 topic for RGB camera images (default: TurtleBot 4 OAK-D)')
    parser.add_argument('--cmd-vel-topic', '-c', type=str, default='/cmd_vel',
                        help='ROS2 topic for velocity commands (default: /cmd_vel)')
    parser.add_argument('--debug', action='store_true',
                        help='Enable debug mode - saves observations and actions to disk')
    parser.add_argument('--manual', action='store_true',
                        help='Use manual action selection (0/1/2/3) instead of policy inference')

    # Parse args (handle ROS2 args)
    parsed_args, ros_args = parser.parse_known_args()

    if not parsed_args.manual and not parsed_args.ckpt:
        parser.error("--ckpt is required unless --manual is specified")

    # Initialize ROS2
    rclpy.init(args=ros_args)

    # Create node
    node = RLTurtleBotNode(
        checkpoint_path=parsed_args.ckpt,
        goal_image_path=parsed_args.goal_image,
        image_topic=parsed_args.image_topic,
        cmd_vel_topic=parsed_args.cmd_vel_topic,
        debug=parsed_args.debug,
        use_fgprompt=parsed_args.fgprompt,
        manual=parsed_args.manual
    )

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutting down...")
    finally:
        node.stop_robot()
        node.destroy_node()
        try:
            rclpy.shutdown()
        except Exception:
            pass  # Already shut down


if __name__ == '__main__':
    main()
