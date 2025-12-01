# Task description A:

Use RL or some other method to make two platoons cross an intersection. Each platoon has 2 robots. You
are expected to use and show your method with the Turtlebots. Define the quality metrics and evaluate your
method. Reflect on what it would take to implement your solution in the real-world.

## Plan for solution

Based on the task description, here is a possible implementation plan using IR-SIM and ROS:

### Environment Setup in IR-SIM

- Create the World: Design an intersection environment. This can be done by creating a .world file for Gazebo (which IR-SIM uses). The world should contain the intersection geometry, and you can add buildings or other obstacles for realism.

- **Spawn Robots:**
    - Launch your IR-SIM world.
    - Spawn four Turtlebot models into the simulation.
    - Give each robot a unique namespace (e.g., ``platoon1_leader``, ``platoon1_follower``, ``platoon2_leader``, ``platoon2_follower``) to ensure their ROS topics and services are separate.
    - Place the two platoons on different roads approaching the intersection.

### Control Strategy

You can choose between a Reinforcement Learning approach or a classical robotics approach.

**A. Reinforcement Learning (RL) Approach**

This would involve treating the IR-SIM simulation as the environment for an RL agent.

- **State Space:** The input to your RL model. It could include:
    - Position and velocity of each robot leader.
    - Distance of each leader to the center of the intersection.
    - State of the other platoon (e.g., approaching, crossing, waiting). This can be simplified to a single value.

- **Action Space:** The output of your RL model. A simple discrete action space for each platoon leader could be:
    - 0: STOP (set velocity to zero).
    - 1: GO (proceed at a predefined cruising speed).

- **Reward Function:** This is critical for training the desired behavior.
    - **Large positive reward:** For successfully crossing the intersection.
    - **Large negative reward:** For a collision between platoons.
    - **Small negative reward:** For every time step to encourage efficiency (i.e., crossing quickly).
    - **Negative reward:** For stopping unnecessarily at the intersection.
- **Implementation:**
    - You would write a Python script using a library like stable-baselines3.
    - This script would subscribe to ROS topics (like /odom or /tf) to get the state from IR-SIM.
    - It would publish to ROS topics (like /cmd_vel) to send actions (velocity commands) to the platoon leaders.
    - The follower robots would run a simple script to maintain a fixed distance behind their leader.

**B. Rule-Based (Finite State Machine) Approach**

This is a non-RL method and is often simpler to implement and debug.

1. **Define Zones:** Create a "control zone" around the intersection.

2. **Create a Central Coordinator Node:** This ROS node acts as the traffic manager.

3. **Logic:**
    - When a platoon leader enters the control zone, it requests permission to cross from the coordinator.
    - The coordinator grants permission based on a first-come, first-served basis. It will not grant permission if another platoon is already crossing.
    - Once a platoon has crossed and exited the zone, it notifies the coordinator, which can then grant access to the next waiting platoon.

### Platoon Formation

For both approaches, you need to manage the platoon formation. A simple leader-follower model is effective:

- **Leader:** Controlled by your RL agent or FSM.
- **Follower:** Runs a simple proportional controller.
    1. Subscribes to the odometry/position of its leader and its own position.
    2. Calculates the distance to the leader.
    3. Adjusts its own velocity to maintain a predefined following distance (e.g., 1 meter). If it's too far, it speeds up; if it's too close, it slows down or stops.

### Quality Metrics and Evaluation
To evaluate your method, you should run the simulation many times (e.g., 100) and measure:

- **Success Rate:** Percentage of runs where both platoons cross without any collisions.
- **Average Crossing Time:** The average time it takes from the first robot entering the intersection area to the last robot leaving it.
- **Total Time:** Average total time for all robots to complete their paths.
- **Deadlocks:** Number of times the platoons get stuck and cannot proceed.
- **Platoon Cohesion:** The standard deviation of the distance between the leader and follower in each platoon. A lower value means better formation keeping.

### Real-World Implementation Reflection

In your report, you can reflect on the following challenges of moving from IR-SIM to real Turtlebots:

- **Sensor Noise:** Real-world sensors (camera, LiDAR) have noise and inaccuracies not perfectly modeled in simulation.
- **Localization Errors:** GPS and odometry drift can cause the robot's estimated position to be different from its true position.
- **Communication Delays:** In a real-world multi-robot system, network latency (e.g., over Wi-Fi) can delay messages between robots and the coordinator.
- **Dynamic Obstacles:** The real world has unpredictable elements like people or other objects that are not part of the planned experiment.
- **The "Crossing" Problem:** The transition from simulation physics to real-world physics and robot dynamics can introduce unexpected behaviors.