import numpy as np
import matplotlib.pyplot as plt
from environment import RideHailingEnv
from td3_agent import TD3Agent
import json

def train_dynamic_pricing(episodes=50, batch_size=64):
    """Train the TD3 agent for dynamic pricing"""
    
    env = RideHailingEnv(num_zones=16, num_vehicles=100)
    
    # Agent parameters
    state_dim = 16 + 16 + 16 + 1  # idle_vehicles + demand + prices + time
    action_dim = 16  # Price multiplier for each zone
    max_action = 1.5  # Max price multiplier (3.0 / 2.0)
    
    agent = TD3Agent(state_dim, action_dim, max_action)
    
    # Training tracking
    episode_rewards = []
    episode_metrics = []
    
    print("Starting Training...")
    print("=" * 60)
    
    for episode in range(episodes):
        state = env.reset()
        episode_reward = 0
        
        for step in range(1440):  # Full day
            # Select action
            action = agent.select_action(state, noise=0.1)
            
            # Step environment
            next_state, reward, done, _ = env.step(action)
            
            # Store in replay buffer
            agent.replay_buffer.add(state, action, reward, next_state, done)
            
            # Train agent
            agent.train(batch_size)
            
            episode_reward += reward
            state = next_state
            
            if done:
                break
        
        episode_rewards.append(episode_reward)
        metrics = env.get_metrics()
        episode_metrics.append(metrics)
        
        if (episode + 1) % 10 == 0:
            avg_reward = np.mean(episode_rewards[-10:])
            print(f"Episode {episode + 1}/{episodes} | Avg Reward: {avg_reward:.2f} | "
                  f"Rides: {metrics['rides_completed']} | Revenue: ${metrics['total_revenue']:.2f}")
    
    print("=" * 60)
    print("Training Complete!")
    
    # Save model
    agent.save('models/td3_pricing_agent.pth')
    
    # Plot results
    plot_training_results(episode_rewards, episode_metrics)
    
    return agent, episode_rewards, episode_metrics

def plot_training_results(rewards, metrics):
    """Plot training results"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Rewards over episodes
    axes[0, 0].plot(rewards)
    axes[0, 0].set_title('Episode Rewards')
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Total Reward')
    axes[0, 0].grid(True)
    
    # Rides completed
    rides = [m['rides_completed'] for m in metrics]
    axes[0, 1].plot(rides)
    axes[0, 1].set_title('Rides Completed per Episode')
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Number of Rides')
    axes[0, 1].grid(True)
    
    # Total revenue
    revenue = [m['total_revenue'] for m in metrics]
    axes[1, 0].plot(revenue)
    axes[1, 0].set_title('Total Revenue per Episode')
    axes[1, 0].set_xlabel('Episode')
    axes[1, 0].set_ylabel('Revenue ($)')
    axes[1, 0].grid(True)
    
    # Empty trips
    empty = [m['empty_trips'] for m in metrics]
    axes[1, 1].plot(empty)
    axes[1, 1].set_title('Empty Trips per Episode')
    axes[1, 1].set_xlabel('Episode')
    axes[1, 1].set_ylabel('Number of Empty Trips')
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig('results/training_results.png', dpi=300)
    print("✓ Results saved to results/training_results.png")

if __name__ == "__main__":
    agent, rewards, metrics = train_dynamic_pricing(episodes=50, batch_size=64)