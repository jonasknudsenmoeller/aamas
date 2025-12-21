import numpy as np
import irsim
from collections import defaultdict
import random
import matplotlib.pyplot as plt
import re
import jal_am_methods  # Register the custom behavior

# Enable interactive mode for matplotlib
plt.ion()

# JAL-AM implementation for Level Based Foraging

class JALAMAgent:
    def __init__(self, agent_id, num_agents, action_space, state_space):
        self.id = agent_id
        self.num_agents = num_agents
        self.action_space = action_space  # list of actions
        self.num_actions = len(action_space)
        
        # Q-table indexed by (state, joint_action_tuple)
        self.q_table = defaultdict(lambda: 0.0)
        
        # Action models: for each agent, track count of each action in each state
        self.action_counts = [defaultdict(lambda: np.ones(self.num_actions)) for _ in range(num_agents)]
        
        self.alpha = 0.15  # Learning rate
        self.gamma = 0.95  # Discount factor
        self.epsilon = 0.5  # Exploration rate
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.05
    
    def get_joint_action_probs(self, state):
        """Get probability distribution over other agents' actions based on action models"""
        probs = []
        for i in range(self.num_agents):
            if i == self.id:
                probs.append(None)  # Will be filled by own action
            else:
                counts = self.action_counts[i][state]
                total = np.sum(counts)
                probs.append(counts / total if total > 0 else np.ones(self.num_actions) / self.num_actions)
        return probs
    
    def predict_others_actions(self, state):
        """Predict what other agents will do"""
        predicted = []
        for i in range(self.num_agents):
            if i == self.id:
                predicted.append(None)
            else:
                probs = self.action_counts[i][state]
                predicted.append(self.action_space[np.argmax(probs)])
        return predicted
    
    def get_action(self, state, use_epsilon=True):
        """Select action using epsilon-greedy with joint action reasoning"""
        if use_epsilon and random.random() < self.epsilon:
            return random.choice(self.action_space)
        
        # Predict what others will do
        predicted_others = self.predict_others_actions(state)
        
        # Find best action given predictions
        best_action = None
        best_value = -np.inf
        
        for my_action in self.action_space:
            # Build joint action
            joint_action = list(predicted_others)
            joint_action[self.id] = my_action
            joint_action_tuple = tuple(joint_action)
            
            # Get Q-value for this joint action
            q_value = self.q_table[(state, joint_action_tuple)]
            
            if q_value > best_value:
                best_value = q_value
                best_action = my_action
        
        return best_action if best_action else random.choice(self.action_space)
    
    def update(self, state, joint_action, reward, next_state):
        """Update Q-values and action models"""
        # Update action models for all agents (including self)
        for i, action in enumerate(joint_action):
            action_idx = self.action_space.index(action)
            self.action_counts[i][state][action_idx] += 1.0
        
        # Q-learning update for joint action
        joint_action_tuple = tuple(joint_action)
        current_q = self.q_table[(state, joint_action_tuple)]
        
        # Find max Q-value in next state over possible joint actions
        predicted_next = self.predict_others_actions(next_state)
        max_next_q = -np.inf
        
        for my_next_action in self.action_space:
            next_joint = list(predicted_next)
            next_joint[self.id] = my_next_action
            next_q = self.q_table[(next_state, tuple(next_joint))]
            if next_q > max_next_q:
                max_next_q = next_q
        
        # Q-learning update
        self.q_table[(state, joint_action_tuple)] += self.alpha * (reward + self.gamma * max_next_q - current_q)
    
    def decay_epsilon(self):
        """Decay exploration rate over time"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

# Discretize position helper function
def discretize(pos, grid_size=5):
    """Discretize continuous position to grid cell"""
    idx = int(pos // (5.0 / grid_size))
    return max(0, min(idx, grid_size - 1))  # Clamp to valid range

def get_state_with_food_info(robots, obstacles, collected_food, grid_size=5):
    """Create state representation including robot positions and uncollected food info"""
    # Robot positions (discretized)
    robot_states = []
    for robot in robots:
        pos = robot.state[:2].flatten()
        disc_x = discretize(pos[0], grid_size)
        disc_y = discretize(pos[1], grid_size)
        robot_states.append((disc_x, disc_y))
    
    # Count uncollected food in each quadrant (simplified food state)
    quadrants = [0, 0, 0, 0]  # NW, NE, SW, SE
    for i, obs in enumerate(obstacles):
        if i not in collected_food:
            pos = obs.state[:2].flatten()
            if pos[0] > 0:  # Not hidden
                q_idx = (0 if pos[0] < 2.5 else 1) + (0 if pos[1] < 2.5 else 2)
                quadrants[q_idx] += 1
    
    # Combine into state tuple
    return tuple(robot_states + [tuple(quadrants)])

# Define actions
actions = ['up', 'down', 'left', 'right']
action_to_vel = {
    'up': np.array([[0], [1]]),
    'down': np.array([[0], [-1]]),
    'left': np.array([[-1], [0]]),
    'right': np.array([[1], [0]])
}
# Configuration
RENDER_TRAINING = False  # Set to False for faster training without visualization
TRAIN_EPISODES = 50  # Episodes for comparison experiments
TRAIN_STEPS = 100  # Steps per episode
EVAL_STEPS = 200  # Steps for final visualization
RUN_EXPERIMENTS = True  # Set to True to run multi-agent experiments

# Experiment with different numbers of agents (OPTIONAL)
if RUN_EXPERIMENTS:
    # Switch to non-interactive backend to prevent figure windows during experiments
    import matplotlib
    original_backend = matplotlib.get_backend()
    matplotlib.use('Agg')  # Non-interactive backend
    
    agent_counts = [2, 3, 4, 5, 6]
    performance_results = {}

    for num_agents_exp in agent_counts:
        print(f"\n{'='*50}")
        print(f"Training with {num_agents_exp} agents...")
        print(f"{'='*50}")
        
        # Update YAML with new agent count (only update robot number, not obstacle number)
        with open('jal-am.yaml', 'r') as f:
            lines = f.readlines()
        
        updated_lines = []
        in_robot_section = False
        for line in lines:
            if 'robot:' in line:
                in_robot_section = True
                updated_lines.append(line)
            elif in_robot_section and '  - number:' in line:
                updated_lines.append(f'  - number: {num_agents_exp}\n')
                in_robot_section = False
            else:
                updated_lines.append(line)
        
        with open('jal-am.yaml', 'w') as f:
            f.writelines(updated_lines)
        
        # Run experiment
        env = irsim.make('jal-am.yaml')
        robots = [obj for obj in env.objects if obj.role == 'robot']
        robots.sort(key=lambda r: r.id)  # Sort by ID to ensure consistent ordering
        obstacles = [obj for obj in env.objects if obj.role == 'obstacle']
        num_agents = len(robots)
        
        # Adjust food levels based on max agents
        food_levels = [1]*5 + [2]*3 + [3]*2
        if num_agents < 3:
            food_levels = [1]*5 + [2]*3  # no level 3 if <3 agents
        
        agents = [JALAMAgent(i, num_agents, actions, None) for i in range(num_agents)]
        
        # Training (no rendering for speed)
        episode_rewards = []
        for episode in range(TRAIN_EPISODES):
            env.reset()
            collected_food = set()
            done = False
            step_count = 0
            total_reward = 0
            prev_states = None
            while not done and step_count < TRAIN_STEPS:
                # Get current state with food information
                joint_state = get_state_with_food_info(robots, obstacles, collected_food)
                
                # Get joint action using JAL-AM
                joint_action = [agents[i].get_action(joint_state) for i in range(num_agents)]
                
                # Create action list for ALL objects (robots + obstacles)
                action_list = []
                for obj in env.objects:
                    if obj.role == 'robot':
                        robot_idx = robots.index(obj)
                        vel = action_to_vel[joint_action[robot_idx]]
                        action_list.append(vel)
                    else:
                        action_list.append(np.zeros((2, 1)))
                
                env.step(action_list)
                # Don't render during experiments to save time
                
                # Reward calculation with better shaping
                states = [robot.state[:2].flatten() for robot in robots]
                reward = 0
                movement_penalty = -0.05  # Smaller penalty
                reward += movement_penalty
                
                for i, obs in enumerate(obstacles):
                    food_pos = obs.state[:2].flatten()
                    level = food_levels[i] if i < len(food_levels) else 1
                    agents_near = sum(np.linalg.norm(states[j] - food_pos) < 0.5 for j in range(num_agents))
                    
                    if i in collected_food:
                        # Negative reward for being near already collected food
                        if agents_near > 0:
                            reward -= 2.0 * agents_near  # Discourage revisiting
                    else:
                        # Reward for collecting food
                        if agents_near >= level:
                            reward += 30 * level  # Big reward for collecting
                            collected_food.add(i)
                            print(f"    Collected level-{level} food! ({len(collected_food)} total)")
                        # Reward for being near uncollected food (encourage approaching)
                        elif agents_near > 0:
                            reward += 1.0 * agents_near
                
                total_reward += reward
                
                # Get next state with food information
                next_joint_state = get_state_with_food_info(robots, obstacles, collected_food)
                
                # Update each agent with the observed joint action (JAL-AM core)
                for i in range(num_agents):
                    agents[i].update(joint_state, joint_action, reward, next_joint_state)
                
                done = env.done()
                step_count += 1
            
            # Decay epsilon after each episode
            for agent in agents:
                agent.decay_epsilon()
            
            episode_rewards.append(total_reward)
            if (episode + 1) % 10 == 0:
                print(f"  Episode {episode+1}/{TRAIN_EPISODES}: Avg Reward = {np.mean(episode_rewards[-10:]):.2f}")
        
        avg_reward = np.mean(episode_rewards)
        performance_results[num_agents_exp] = avg_reward
        print(f"Agents: {num_agents_exp}, Average Training Reward: {avg_reward:.2f}")
        
        # Save the last trained agents for visualization
        if num_agents_exp == agent_counts[-1]:
            final_trained_agents = agents
            final_env = env
            final_robots = robots
            final_obstacles = obstacles
            final_num_agents = num_agents
            final_food_levels = food_levels
            # Don't close this environment, we'll reuse it
        # Don't close environments during Agg backend - will cause plt.pause() errors
        
        plt.close('all')  # Close all matplotlib figures

# Plot experiment results if we ran experiments
if RUN_EXPERIMENTS:
    print(f"\n{'='*50}")
    print("Experiment Complete - Generating Performance Plot")
    print(f"{'='*50}")
    
    fig = plt.figure(figsize=(8, 6))
    fig.canvas.manager.set_window_title('Performance Results')
    plt.plot(list(performance_results.keys()), list(performance_results.values()), marker='o')
    plt.xlabel('Number of Agents')
    plt.ylabel('Average Episode Reward')
    plt.title('JAL-AM Performance vs Number of Agents in Level Based Foraging')
    plt.grid(True)
    plt.savefig('jal_am_performance.png', dpi=150, bbox_inches='tight')
    print("Performance plot saved as 'jal_am_performance.png'")
    plt.close('all')
    
    # Switch back to interactive backend for visualization
    import matplotlib
    matplotlib.use(original_backend)
    plt.ion()
    
    # Use the trained agents from the last experiment
    print(f"\n{'='*50}")
    print(f"Visualization with Trained {final_num_agents} Agents")
    print(f"{'='*50}")
    env = final_env
    robots = final_robots
    obstacles = final_obstacles
    num_agents = final_num_agents
    food_levels = final_food_levels
    agents = final_trained_agents
    
else:
    # Main training with final visualization
    print(f"\n{'='*50}")
    print("Main Training Run with Visualization")
    print(f"{'='*50}")
    env = irsim.make('jal-am.yaml')

    robots = [obj for obj in env.objects if obj.role == 'robot']
    robots.sort(key=lambda r: r.id)  # Sort by ID to ensure consistent ordering
    obstacles = [obj for obj in env.objects if obj.role == 'obstacle']
    num_agents = len(robots)

    # Assign levels to food items - the YAML creates 4 of each type (12 total)
    # Level 1: first 4 obstacles, Level 2: next 4, Level 3: last 4
    food_levels = [1]*4 + [2]*4 + [3]*4
    print(f"Created {len(obstacles)} obstacles with food levels: {food_levels[:len(obstacles)]}")
    collected_food = set()

    agents = [JALAMAgent(i, num_agents, actions, None) for i in range(num_agents)]

    print(f"Training {num_agents} agents for {TRAIN_EPISODES} episodes...")
    # Training loop (no rendering for speed)
    episode_rewards = []
    for episode in range(TRAIN_EPISODES):
        env.reset()
        collected_food = set()  # reset collected food per episode
        done = False
        step_count = 0
        total_reward = 0
        prev_states = None
        while not done and step_count < TRAIN_STEPS:
            # Get current state with food info
            joint_state = get_state_with_food_info(robots, obstacles, collected_food)

            # Get joint actions using JAL-AM
            joint_action = [agents[i].get_action(joint_state) for i in range(num_agents)]

            # Apply actions - create action list for ALL objects
            action_list = []
            for obj in env.objects:
                if obj.role == 'robot':
                    robot_idx = robots.index(obj)
                    vel = action_to_vel[joint_action[robot_idx]]
                    action_list.append(vel)
                else:
                    action_list.append(np.zeros((2, 1)))

            env.step(action_list)
            # No rendering during training for speed

            # Get reward - level-based foraging with better shaping
            states = [robot.state[:2].flatten() for robot in robots]
            reward = -0.05  # Smaller step penalty
            
            for i, obs in enumerate(obstacles):
                food_pos = obs.state[:2].flatten()
                level = food_levels[i] if i < len(food_levels) else 1
                agents_near = sum(np.linalg.norm(states[j] - food_pos) < 0.5 for j in range(num_agents))
                
                if i in collected_food:
                    # Negative reward for being near already collected food
                    if agents_near > 0:
                        reward -= 2.0 * agents_near
                else:
                    # Reward for collecting
                    if agents_near >= level:
                        reward += 30 * level
                        collected_food.add(i)
                    # Reward for approaching uncollected food
                    elif agents_near > 0:
                        reward += 1.0 * agents_near

        # Update agents with JAL-AM
        next_joint_state = get_state_with_food_info(robots, obstacles, collected_food)

        for i in range(num_agents):
            agents[i].update(joint_state, joint_action, reward, next_joint_state)

        total_reward += reward

        done = env.done()
        step_count += 1
    
    # Decay epsilon after each episode
    for agent in agents:
        agent.decay_epsilon()
    
    episode_rewards.append(total_reward)
    if (episode + 1) % 10 == 0:
        print(f"  Episode {episode+1}/{TRAIN_EPISODES}: Total Reward = {total_reward:.2f}, Avg = {np.mean(episode_rewards[-10:]):.2f}")

print("\nTraining complete!")
print(f"Average reward over all episodes: {np.mean(episode_rewards):.2f}")
print(f"Best episode reward: {np.max(episode_rewards):.2f}")
print(f"\nNow running learned policy with visualization for {EVAL_STEPS} steps...")
print("Watch the simulation window animate. Close it or press Ctrl+C to end early.")

# After training, run with learned policy (WITH rendering for visualization)
env.reset()
collected_in_eval = set()

# Make sure plot is in interactive mode
plt.ion()
plt.show()

for step in range(EVAL_STEPS):
    # Get current state with food info
    joint_state = get_state_with_food_info(robots, obstacles, collected_in_eval)
    
    # Use greedy policy (no exploration) for evaluation
    joint_action = []
    for i in range(num_agents):
        action = agents[i].get_action(joint_state, use_epsilon=False)  # Greedy
        joint_action.append(action)
    
    action_list = []
    for obj in env.objects:
        if obj.role == 'robot':
            robot_idx = robots.index(obj)
            vel = action_to_vel[joint_action[robot_idx]]
            action_list.append(vel)
        else:
            action_list.append(np.zeros((2, 1)))
    
    env.step(action_list)
    
    # Track food collection during visualization
    states = [robot.state[:2].flatten() for robot in robots]
    for i, obs in enumerate(obstacles):
        food_pos = obs.state[:2].flatten()
        level = food_levels[i] if i < len(food_levels) else 1
        agents_near = sum(np.linalg.norm(states[j] - food_pos) < 0.5 for j in range(num_agents))
        
        if i not in collected_in_eval and agents_near >= level:
            collected_in_eval.add(i)
            print(f"  Step {step+1}: Collected level-{level} food ({len(collected_in_eval)}/{len(obstacles)} total)")
    
    # End early if all food collected
    if len(collected_in_eval) == len(obstacles):
        print(f"\n🎉 All food collected in {step+1} steps!")
        break
    
    # Simplified rendering to prevent slowdown
    try:
        env.render(0.01)
        plt.pause(0.001)  # Tiny pause to allow matplotlib to update
    except KeyboardInterrupt:
        print("\nStopped by user")
        break
    except Exception as e:
        if step == 0:
            print(f"Warning: Render issue - {e}")
            print("Continuing without visualization...")
    
    # Track food collection for evaluation
    for i, obs in enumerate(obstacles):
        if i not in collected_in_eval:
            food_pos = obs.state[:2].flatten()
            level = food_levels[i] if i < len(food_levels) else 1
            agents_near = sum(np.linalg.norm(states[j] - food_pos) < 0.5 for j in range(num_agents))
            if agents_near >= level:
                collected_in_eval.add(i)
                print(f"  Step {step+1}: Collected level-{level} food item at {food_pos} ({len(collected_in_eval)} total)")

print(f"\nEvaluation complete! Collected {len(collected_in_eval)}/{len(obstacles)} food items")

env.end(3)
