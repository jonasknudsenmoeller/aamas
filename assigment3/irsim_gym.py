# irsim_gym.py
import gymnasium as gym
import numpy as np
import irsim
from gymnasium import spaces

class IRSimCircleEnv(gym.Env):
    """
    Gym wrapper for IR-SIM that trains a robot to follow a circle.
    Observation: lidar ranges (1-D array, length = N_beams)
    Action: [v, omega] continuous (linear velocity, angular velocity)
    Reward: negative radial error from desired circle radius, penalize close obstacles and collisions.
    """
    metadata = {'render.modes': ['human']}

    def __init__(self, yaml_path='robot_world.yaml',
                 robot_id=0,
                 lidar_id=0,
                 target_center=(0.0, 0.0),
                 target_radius=1.0,
                 dt=0.1,
                 max_steps=1000,
                 v_max=1.0,
                 omega_max=1.0):
        super().__init__()

        self.env = irsim.make(yaml_path)
        self.robot_id = robot_id
        self.lidar_id = lidar_id
        self.target_center = np.array(target_center, dtype=float)
        self.target_radius = float(target_radius)
        self.dt = dt
        self.max_steps = max_steps
        self.v_max = v_max
        self.omega_max = omega_max

        # query lidar config to set obs shape
        lidar_scan = self.env.get_lidar_scan()
        # lidar_scan format: {'ranges': array([...]), 'angles': ...}
        self.n_beams = len(lidar_scan.get('ranges', []))

        # Observation: normalized ranges (clipped to max range)
        obs_high = np.ones(self.n_beams, dtype=np.float32)  # normalized to [0,1]
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(self.n_beams,), dtype=np.float32)

        # Actions: continuous v, omega
        self.action_space = spaces.Box(low=np.array([-self.v_max, -self.omega_max], dtype=np.float32),
                                       high=np.array([self.v_max, self.omega_max], dtype=np.float32),
                                       dtype=np.float32)

        self._step_count = 0
        self._done = False
        
        # Episode tracking for better monitoring
        self._episode_count = 0
        self._episode_reward = 0.0
        self._episode_length = 0

        # get lidar properties (range_max) for normalization if available
        # try to get the lidar object info
        try:
            lidar_info = self.env.get_lidar_scan()
            # if lidar_info has 'range_max' use it; otherwise fallback to 10.0
            self.lidar_range_max = lidar_info.get('range_max', 10.0)
        except Exception:
            self.lidar_range_max = 10.0

    def reset(self, seed=None, options=None):
        # Handle seed for reproducibility
        if seed is not None:
            np.random.seed(seed)
            
        # Log previous episode if it existed
        if hasattr(self, '_episode_count') and self._episode_count > 0:
            print(f"Episode {self._episode_count}: Reward={self._episode_reward:.3f}, Length={self._episode_length}")
        
        # (re)load the environment from the same YAML (safe)
        self.env.reload()  # IR-SIM supports in-place reload; if not, make a new env
        self._step_count = 0
        self._done = False
        
        # Reset episode tracking
        self._episode_count += 1
        self._episode_reward = 0.0
        self._episode_length = 0

        # optionally randomize initial robot pose here if desired
        scan = self.env.get_lidar_scan()
        obs = self._process_scan(scan)
        info = {}
        return obs, info

    def _process_scan(self, scan):
        # scan['ranges'] expected as numpy array
        ranges = np.array(scan.get('ranges', []), dtype=np.float32)
        # clip and normalize
        ranges = np.clip(ranges, 0.0, self.lidar_range_max) / float(self.lidar_range_max)
        if len(ranges) != self.n_beams:
            # pad/truncate if necessary
            if len(ranges) < self.n_beams:
                pad = np.ones(self.n_beams - len(ranges), dtype=np.float32)
                ranges = np.concatenate([ranges, pad])
            else:
                ranges = ranges[:self.n_beams]
        return ranges

    def _get_robot_pose(self):
        # Use get_robot_state() to get current position [x, y, theta, ...]
        state = self.env.get_robot_state()
        if state is None or len(state) < 3:
            # fallback
            return np.array([0.0, 0.0, 0.0])
        return np.array([state[0], state[1], state[2]])

    def step(self, action):
        # clip actions
        v = float(np.clip(action[0], -self.v_max, self.v_max))
        omega = float(np.clip(action[1], -self.omega_max, self.omega_max))

        # Debug logging (remove after debugging)
        if self._step_count % 100 == 0:  # Log every 100 steps
            pose = self._get_robot_pose()
            x, y, theta = float(pose[0]), float(pose[1]), float(pose[2])
            print(f"Step {self._step_count}: Action=[{action[0]:.3f}, {action[1]:.3f}], Clipped=[{v:.3f}, {omega:.3f}], Pos=[{x:.2f}, {y:.2f}, {theta:.2f}]")

        # send action to IR-SIM
        # The correct way is to pass action to env.step() method
        # For differential robot: action = [linear_velocity, angular_velocity]
        action_for_robot = np.array([v, omega])
        
        # advance the sim by one step with the action
        self.env.step(action_for_robot, action_id=self.robot_id)
        self._step_count += 1

        # read sensors
        scan = self.env.get_lidar_scan()
        obs = self._process_scan(scan)

        # compute reward (pass current action for forward motion bonus)
        reward, done, info = self._compute_reward(obs, v, omega)
        
        # Track episode statistics
        self._episode_reward += reward
        self._episode_length += 1

        # termination (check max steps only if not already done)
        if not done and self._step_count >= self.max_steps:
            done = True
            info['timeout'] = True

        self._done = done
        
        # Convert done to terminated and truncated for new gymnasium API
        terminated = done and not info.get('timeout', False)  # Episode ended due to task completion/failure
        truncated = done and info.get('timeout', False)       # Episode ended due to time limit
        
        return obs, reward, terminated, truncated, info

    def _compute_reward(self, obs_normalized, v, omega):
        # obstacle distance: minimum actual range (unnormalized)
        min_norm = float(np.min(obs_normalized))
        min_dist = min_norm * self.lidar_range_max

        # robot position
        x, y, theta = self._get_robot_pose()
        pos = np.array([x, y])
        dist_to_center = np.linalg.norm(pos - self.target_center)
        radial_error = abs(dist_to_center - self.target_radius)

        # Improved reward design for circular motion around single obstacle:
        
        # 1. Strong radial reward: Keep robot on target circle
        # Exponential decay provides strong gradient when close to target
        r_radial = 0.8 * np.exp(-2.0 * radial_error)  # Stronger and sharper than before
        
        # 2. Obstacle avoidance reward
        safe_margin = 0.4   # Safe distance from obstacle
        danger_margin = 0.2  # Danger threshold
        
        if min_dist <= danger_margin:
            # Very close to obstacle - strong penalty
            r_obs = -1.0 * (1.0 - min_dist / danger_margin)
        elif min_dist < safe_margin:
            # Getting close - moderate penalty
            r_obs = -0.3 * (1.0 - (min_dist - danger_margin) / (safe_margin - danger_margin))
        else:
            # Safe distance - small positive reward
            r_obs = 0.1
        
        # 3. Movement encouragement
        r_alive = 0.01
        
        # 4. Exploration reward - encourage forward motion when robot can't see obstacles
        # This helps robot find the obstacle from any starting position
        lidar_readings = obs_normalized[2:]  # Skip position, extract lidar data
        min_lidar_normalized = np.min(lidar_readings)
        # Convert back to actual distance (lidar was normalized by max_range=4.0)
        min_lidar_actual = min_lidar_normalized * 4.0
        can_see_obstacle = min_lidar_actual < 3.5  # Can see something within 3.5m
        
        # 5. Circular motion reward - reward combination of forward motion AND staying on circle
        # Only reward forward motion when robot is close to target circle
        circle_tolerance = 0.8  # How close to circle to get motion reward
        
        if not can_see_obstacle:
            # Robot can't see obstacle - encourage exploration with forward motion
            if v > 0.1:
                r_motion = 0.3 * v  # Strong forward motion reward for exploration
            elif v > 0:
                r_motion = 0.1 * v
            else:
                r_motion = -0.3 * abs(v)  # Strong penalty for backward during exploration
        elif radial_error < circle_tolerance:
            # On or near circle - reward forward motion
            if v > 0.1:
                r_motion = 0.4 * v * np.exp(-radial_error)  # Forward motion bonus scaled by circle adherence
            elif v > 0:
                r_motion = 0.1 * v * np.exp(-radial_error)
            else:
                r_motion = -0.2 * abs(v)  # Penalty for backward motion
        else:
            # Far from circle but can see obstacle - small motion reward to encourage approach
            if v > 0:
                r_motion = 0.05 * v  # Very small forward bonus when far from circle
            else:
                r_motion = -0.1 * abs(v)  # Small backward penalty
        
        # 5. Angular motion reward - encourage turning when on circle (circular motion)
        if radial_error < 0.5 and v > 0.1:  # On circle and moving forward
            # Reward moderate angular velocity for circular motion
            optimal_omega = v / self.target_radius  # Ideal omega for circular motion
            omega_error = abs(abs(omega) - optimal_omega)
            r_angular = 0.3 * np.exp(-2.0 * omega_error)  # Reward optimal turning rate
        else:
            r_angular = 0.0

        reward = r_radial + r_obs + r_alive + r_motion + r_angular

        # Initialize info dictionary
        info = {}
        info['radial_error'] = radial_error
        info['min_dist'] = min_dist
        info['can_see_obstacle'] = can_see_obstacle
        info['min_lidar_actual'] = min_lidar_actual
        info['r_radial'] = r_radial
        info['r_obs'] = r_obs
        info['r_motion'] = r_motion
        info['r_angular'] = r_angular

        # Early termination for poor performance to improve sample efficiency
        done = False
        if dist_to_center > 6.0:  # Robot too far from origin (reduced from 8.0)
            done = True
            reward = -1.0  # Strong penalty for getting lost
            info['termination_reason'] = 'too_far_from_origin'
        elif radial_error > 3.0:  # Too far from target circle (reduced from 4.0)
            done = True  
            reward = -0.5  # Moderate penalty for poor circle following
            info['termination_reason'] = 'too_far_from_target'
        elif min_dist < 0.6:  # Too close to obstacle (single obstacle has radius 0.6)
            done = True
            reward = -0.8  # Strong penalty for getting too close to obstacle
            info['termination_reason'] = 'too_close_to_obstacle'

        # Debug logging for reward components (remove after debugging)
        if self._step_count % 100 == 0:  # Log every 100 steps
            print(f"  Reward components: radial={r_radial:.3f}, obs={r_obs:.3f}, alive={r_alive:.3f}, motion={r_motion:.3f}, angular={r_angular:.3f}")
            print(f"  Robot state: dist_to_center={dist_to_center:.2f}, radial_error={radial_error:.2f}, min_dist={min_dist:.2f}")
            print(f"  Velocities: v={v:.3f}, omega={omega:.3f}")

        # try to detect collision robustly
        robot_info = self.env.get_robot_info()
        # ObjectInfo object likely has collision as an attribute
        try:
            # Check for collision
            if hasattr(robot_info, 'collision') and robot_info.collision:
                done = True
                reward = -1.0  # Strong penalty for collision
                info['collision'] = True
                info['termination_reason'] = 'collision'
        except Exception:
            pass  # If collision detection fails, ignore
            
        return reward, done, info

        # Clip reward to reasonable range
        reward = np.clip(reward, -2.0, 1.0)
        
        return float(reward), done, info

    def render(self, mode='human'):
        # IR-SIM has env.render()
        try:
            self.env.render()
        except Exception:
            pass

    def close(self):
        try:
            self.env.end()
        except Exception:
            pass
