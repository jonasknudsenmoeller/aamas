# train_agent.py
import os
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv
from irsim_gym import IRSimCircleEnv

def make_env():
    # Robot starts at [7,5] with single central obstacle at [5,5]
    # Target circle: radius 1.8m around central obstacle (gives good clearance from 0.6m obstacle)
    return IRSimCircleEnv(yaml_path='robot_world.yaml',
                          target_center=(5.0, 5.0),  # Center where obstacle is located
                          target_radius=1.8,         # Circle around single obstacle  
                          max_steps=500,
                          v_max=1.0,      # Match IR-SIM robot limits
                          omega_max=1.0)  # Match IR-SIM robot limits

if __name__ == "__main__":
    algo = 'PPO'
    save_dir = 'models'
    os.makedirs(save_dir, exist_ok=True)

    env = DummyVecEnv([make_env])

    # Improved PPO hyperparameters for better learning with scaled rewards
    policy_kwargs = dict(net_arch=dict(pi=[64,64], vf=[64,64]))

    model = PPO(
        "MlpPolicy", 
        env, 
        verbose=1, 
        policy_kwargs=policy_kwargs,
        # Learning hyperparameters
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        # Value function and clipping
        vf_coef=0.5,  # Increase value function coefficient for better learning
        ent_coef=0.01,  # Entropy coefficient for exploration
        clip_range=0.2,
        # Training settings
        n_epochs=10,
        gae_lambda=0.95,
        max_grad_norm=0.5,
        # Other improvements
        normalize_advantage=True,
        target_kl=0.02
    )

    checkpoint_callback = CheckpointCallback(save_freq=5000, save_path=save_dir, name_prefix='ppo_irsim')

    print("Starting training with improved hyperparameters...")
    print(f"Target center: {env.envs[0].target_center}")
    print(f"Target radius: {env.envs[0].target_radius}")
    print(f"Max episode steps: {env.envs[0].max_steps}")
    print("="*50)

    # train (adjust total_timesteps based on your compute)
    total_timesteps = 200_000
    model.learn(total_timesteps=total_timesteps, callback=checkpoint_callback)

    model.save(os.path.join(save_dir, 'ppo_irsim_final'))
    print("Training finished and model saved")
