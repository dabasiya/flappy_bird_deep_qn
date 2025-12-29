import gymnasium
import flappy_bird_gymnasium
import numpy as np

env = gymnasium.make("FlappyBird-v0", render_mode=None, use_lidar=False)

print("Testing environment with random actions and different sequences...")
for episode in range(10):
    state, _ = env.reset()
    done = False
    steps = 0
    actions = []
    
    while not done:
        action = env.action_space.sample()  # Random action
        actions.append(action)
        next_state, reward, terminated, _, info = env.step(action)
        steps += 1
        
        if terminated:
            done = True
    
    action_str = ''.join([str(a) for a in actions])
    print(f"Episode {episode}: steps={steps}, actions={action_str[:50]}...")

