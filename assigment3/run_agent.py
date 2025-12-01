# run_agent.py
import time
import numpy as np
from stable_baselines3 import PPO
from irsim_gym import IRSimCircleEnv

if __name__ == "__main__":
    env = IRSimCircleEnv(yaml_path='robot_world.yaml', 
                         target_center=(5.0, 5.0),  # Center where small obstacle is
                         target_radius=1.8,         # Circle in corridor around obstacles
                         max_steps=1000)
    
    # Try to load the model, but handle case where it doesn't exist or isn't compatible
    try:
        model = PPO.load('models/ppo_irsim_final')
        print("✅ Loaded existing model: ppo_irsim_final_6")
    except Exception as e:
        print(f"❌ Could not load model: {e}")
        print("Trying with absolute path...")
        try:
            import os
            script_dir = os.path.dirname(os.path.abspath(__file__))
            model_path = os.path.join(script_dir, 'models', 'ppo_irsim_final_6')
            model = PPO.load(model_path)
            print(f"✅ Loaded model with absolute path: {model_path}")
        except Exception as e2:
            print(f"❌ Could not load model with absolute path: {e2}")
            print("Model file exists but cannot be loaded - possibly a compatibility issue")
            exit()

    obs, _ = env.reset()  # Handle Gymnasium API that returns (obs, info)
    done = False
    total_reward = 0.0
    step_count = 0
    
    print(f"Starting episode with max_steps: {env.max_steps}")
    
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, rew, terminated, truncated, info = env.step(action)  # Handle Gymnasium API (5 values)
        done = terminated or truncated  # Combine terminated and truncated into done
        total_reward += rew
        step_count += 1
        
        # Print termination reason when episode ends
        if done:
            if 'termination_reason' in info:
                print(f"Episode ended at step {step_count}: {info['termination_reason']}")
            elif 'timeout' in info:
                print(f"Episode ended at step {step_count}: timeout")
            else:
                print(f"Episode ended at step {step_count}: unknown reason")
        
        env.render()
        time.sleep(0.02)

    print("Run finished, total reward:", total_reward)
    env.close()
