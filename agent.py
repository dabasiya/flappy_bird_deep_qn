import flappy_bird_gymnasium
import gymnasium
import dqn
import torch
import replaybuffer
import yaml
import random
import torch.nn as nn

device = 'cuda' if torch.cuda.is_available() else 'cpu' 

import matplotlib.pyplot as plt

class Agent():


    def __init__(self, parameter_set):
        with open('parameters.yaml', 'r') as file:
            all_parameter_sets = yaml.safe_load(file)
            parameters = all_parameter_sets[parameter_set]

        self.replay_memory_size = parameters['replay_memory_size']
        self.batch_size = parameters['batch_size']
        self.epsilon_init = parameters['epsilon_init']
        self.epsilon_decay = parameters['epsilon_decay']
        self.epsilon_min = parameters['epsilon_min']
        self.env_id = parameters['env_id']
        self.learning_rate = parameters['learning_rate']
        self.discount_factor = parameters['discount_factor']
        self.step_count = parameters['step_count']

        self.loss = nn.MSELoss()
        self.optimizer = None

    def run(self, is_training=True, render=False):
        env = gymnasium.make(self.env_id, render_mode="human" if render else None, use_lidar=False)

        n_space = env.observation_space.shape[0]
        n_action = env.action_space.n

        reward_per_episode = []

        global_step_count = 0

        max_reward = 0.0

        policy_dqn = dqn.DQN(n_space, n_action).to(device)
        policy_dqn.load_state_dict(torch.load("dqn_flappy_bird.pth"))

        if not is_training:
            policy_dqn.load_state_dict(torch.load("dqn_flappy_bird.pth"))
    

        if is_training:
            memory = replaybuffer.ReplayBuffer(self.replay_memory_size)
            epsilon = self.epsilon_init
            target_dqn = dqn.DQN(n_space, n_action).to(device)
            target_dqn.load_state_dict(policy_dqn.state_dict())
            self.optimizer = torch.optim.Adam(policy_dqn.parameters(), lr=self.learning_rate)
            policy_dqn.train()
            target_dqn.eval()
        else:
            policy_dqn.eval()
            epsilon = 0

        for episode in range(100000):
            state, _ = env.reset()
            state = torch.tensor(state, dtype=torch.float).to(device)
            episode_reward = 0.0
            episode_length = 0
            actions_taken = []

            score = 0
            
            while True:
                
                if is_training and random.random() < epsilon:
                    action = env.action_space.sample()
                    is_random = True
                else:
                    with torch.no_grad():
                        q_values = policy_dqn(state.unsqueeze(dim=0)).squeeze()
                        action = q_values.argmax().item()
                    is_random = False
                
                actions_taken.append(action)
                action = torch.tensor(action, dtype=torch.int64).to(device)

                # Processing:
                next_state, reward, terminated, _, info = env.step(action.item())

                next_state = torch.tensor(next_state, dtype=torch.float).to(device)
                
               

                reward = torch.tensor(reward, dtype=torch.float).to(device)

                if is_training:
                    memory.push(state, action, reward, next_state, terminated)

                episode_reward += reward
                episode_length += 1

                global_step_count += 1
                state = next_state
                # Checking if the player is still alive
                if terminated:
                    break


            

            if episode % 1000 == 0:
                print(f"Episode: {episode}, Reward: {episode_reward}, Length: {episode_length}")

            if max_reward < episode_reward:
                max_reward = episode_reward
                print(f"New max reward: {max_reward} in episode {episode}")


            if episode % 100 == 0 and is_training:
                print(f"epsilon : {epsilon}")

            if is_training:
                if len(memory) > self.batch_size:
                    mini_batch = memory.sample(self.batch_size)
                    loss = self.optimize(mini_batch, policy_dqn, target_dqn)

              
                    if global_step_count % int(self.step_count) == 0:
                        target_dqn.load_state_dict(policy_dqn.state_dict())

            if is_training:
                epsilon *= self.epsilon_decay

                if epsilon < self.epsilon_min:
                    epsilon = self.epsilon_min
        
        torch.save(policy_dqn.state_dict(), "dqn_flappy_bird.pth")
        

    def optimize(self, mini_batch, policy_dqn, target_dqn):
        states = torch.stack([item[0] for item in mini_batch])
        actions = torch.stack([item[1] for item in mini_batch])
        rewards = torch.stack([item[2] for item in mini_batch])
        next_states = torch.stack([item[3] for item in mini_batch])
        terminateds = torch.tensor([item[4] for item in mini_batch], dtype=torch.float).to(device)

        with torch.no_grad():
            next_q_values = target_dqn(next_states).max(dim=1)[0]
            targets = rewards + (1 - terminateds) * self.discount_factor * next_q_values

        current_q_values = policy_dqn(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        loss = self.loss(current_q_values, targets)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss.item()


if __name__ == "__main__":
    agent = Agent(parameter_set='cartpole1')
    agent.run(is_training=False, render=False)