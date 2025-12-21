import numpy as np
from collections import defaultdict
import random

from irsim.lib import register_behavior
from irsim.util.util import WrapToPi, relative_position

# Global agents for simplicity
agents = []
num_agents = 3
actions = ['up', 'down', 'left', 'right']
action_to_vel = {
    'up': np.array([[0], [1]]),
    'down': np.array([[0], [-1]]),
    'left': np.array([[-1], [0]]),
    'right': np.array([[1], [0]])
}

def discretize(pos, grid_size=5):
    return int(pos // (5 / grid_size))  # world 5x5

@register_behavior("diff", "jal_am")
def beh_jal_am(ego_object, external_objects=None, **kwargs):
    if external_objects is None:
        external_objects = []
    
    agent_id = ego_object.id  # assume id is set
    if not agents:
        # Initialize agents if not done
        for i in range(num_agents):
            agents.append(JALAMAgent(i, num_agents, actions, None))
    
    # Get joint state
    robot_objects = [obj for obj in external_objects if obj.role == 'robot'] + [ego_object]
    robot_objects.sort(key=lambda x: x.id)
    states = [obj.state[:2].flatten() for obj in robot_objects]
    disc_states = [discretize(s[0]) * 5 + discretize(s[1]) for s in states]
    joint_state = tuple(disc_states)
    
    action = agents[agent_id].get_action(joint_state, joint_state)
    return action_to_vel[action]

class JALAMAgent:
    def __init__(self, agent_id, num_agents, action_space, state_space):
        self.id = agent_id
        self.num_agents = num_agents
        self.action_space = action_space
        self.state_space = state_space
        self.q_table = defaultdict(lambda: np.zeros(len(action_space)))
        self.action_models = [defaultdict(lambda: np.zeros(len(action_space))) for _ in range(num_agents)]
        self.alpha = 0.1
        self.gamma = 0.9
        self.epsilon = 0.1

    def get_action(self, state, joint_state):
        if random.random() < self.epsilon:
            return random.choice(self.action_space)
        else:
            # Simplified: use own Q
            actions = self.q_table[state]
            return self.action_space[np.argmax(actions)]

    def update(self, state, action, reward, next_state, next_joint_action):
        action_idx = self.action_space.index(action)
        current_q = self.q_table[state][action_idx]
        next_q = np.max(self.q_table[next_state])
        self.q_table[state][action_idx] += self.alpha * (reward + self.gamma * next_q - current_q)

        # Update action models
        for i in range(self.num_agents):
            if i != self.id:
                next_action_idx = self.action_space.index(next_joint_action[i])
                self.action_models[i][state][next_action_idx] += self.alpha