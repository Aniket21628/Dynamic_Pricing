# evaluate.py
import numpy as np
import matplotlib.pyplot as plt
from environment import RideHailingEnv
from td3_agent import TD3Agent
import pandas as pd

class PricingStrategies:
    """Different pricing strategies to compare"""
    
    @staticmethod
    def static_pricing(state):
        """Static 1.0 multiplier (baseline)"""
        return np.ones(16)
    
    @staticmethod
    def surge_pricing(state, state_dim=16):
        """Simple surge pricing based on demand"""
        demand_start = 16  # Where demand state begins
        demand_per_zone = state[demand_start:demand_start+16]
        
        # Higher multiplier where demand is high
        multiplier = 1.0 + 0.5 * (demand_per_zone / (np.max(demand_per_zone) + 1))
        return np.clip(multiplier, 0.33, 3.0)
    
    @staticmethod
    def rl_pricing(state, agent):
        """RL-based pricing (learned)"""
        return agent.select_action(state, noise=0.0)

def evaluate_strategy(strategy_name, strategy_func, episodes=10, agent=None):
    """Evaluate a pricing strategy"""
    env = RideHailingEnv(num_zones=16, num_vehicles=100)
    
    all_metrics = []
    total_rewards = []
    
    print(f"\nEvaluating {strategy_name}...")
    print("-" * 50)
    
    for episode in range(episodes):
        state = env.reset()
        episode_reward = 0
        
        for step in range(1440):  # Full day
            # Get action based on strategy
            if strategy_name == "RL Agent":
                action = strategy_func(state, agent)
            else:
                action = strategy_func(state)
            
            # Step environment
            next_state, reward, done, _ = env.step(action)
            episode_reward += reward
            state = next_state
            
            if done:
                break
        
        metrics = env.get_metrics()
        all_metrics.append(metrics)
        total_rewards.append(episode_reward)
        
        print(f"Episode {episode + 1}: Revenue=${metrics['total_revenue']:.2f}, "
              f"Rides={metrics['rides_completed']}, Empty={metrics['empty_trips']}")
    
    # Calculate averages
    avg_revenue = np.mean([m['total_revenue'] for m in all_metrics])
    avg_rides = np.mean([m['rides_completed'] for m in all_metrics])
    avg_empty = np.mean([m['empty_trips'] for m in all_metrics])
    avg_reward = np.mean(total_rewards)
    
    result = {
        'strategy': strategy_name,
        'avg_revenue': avg_revenue,
        'avg_rides': avg_rides,
        'avg_empty': avg_empty,
        'avg_reward': avg_reward,
        'std_reward': np.std(total_rewards),
        'all_rewards': total_rewards,
        'all_metrics': all_metrics
    }
    
    print(f"\n{strategy_name} Results:")
    print(f"  Average Revenue: ${avg_revenue:.2f}")
    print(f"  Average Rides: {avg_rides:.1f}")
    print(f"  Average Empty Trips: {avg_empty:.1f}")
    print(f"  Average Reward: {avg_reward:.2f} ± {np.std(total_rewards):.2f}")
    
    return result

def compare_strategies(rl_agent_path='models/td3_pricing_agent.pth', episodes=10):
    """Compare all strategies"""
    
    print("\n" + "="*60)
    print("DYNAMIC PRICING STRATEGY COMPARISON")
    print("="*60)
    
    # Load trained agent
    print("Loading trained RL agent...")
    agent = TD3Agent(state_dim=49, action_dim=16, max_action=1.5)
    try:
        agent.load(rl_agent_path)
        print("✓ Agent loaded successfully")
    except FileNotFoundError:
        print("⚠ Agent not found, using untrained agent")
    
    results = {}
    
    # Evaluate strategies
    results['Static'] = evaluate_strategy(
        'Static Pricing (1.0x)',
        PricingStrategies.static_pricing,
        episodes=episodes
    )
    
    results['Surge'] = evaluate_strategy(
        'Demand-Based Surge Pricing',
        PricingStrategies.surge_pricing,
        episodes=episodes
    )
    
    results['RL'] = evaluate_strategy(
        'RL Agent',
        PricingStrategies.rl_pricing,
        episodes=episodes,
        agent=agent
    )
    
    # Create comparison table
    print("\n" + "="*60)
    print("COMPARISON SUMMARY")
    print("="*60)
    
    df_comparison = pd.DataFrame({
        'Strategy': [r['strategy'] for r in results.values()],
        'Avg Revenue ($)': [f"{r['avg_revenue']:.2f}" for r in results.values()],
        'Avg Rides': [f"{r['avg_rides']:.1f}" for r in results.values()],
        'Avg Empty Trips': [f"{r['avg_empty']:.1f}" for r in results.values()],
        'Avg Reward': [f"{r['avg_reward']:.2f}" for r in results.values()]
    })
    
    print(df_comparison.to_string(index=False))
    
    # Calculate improvements
    static_revenue = results['Static']['avg_revenue']
    surge_revenue = results['Surge']['avg_revenue']
    rl_revenue = results['RL']['avg_revenue']
    
    print("\n" + "="*60)
    print("IMPROVEMENTS OVER BASELINE (Static Pricing)")
    print("="*60)
    print(f"Surge Pricing: {((surge_revenue - static_revenue) / static_revenue * 100):+.2f}%")
    print(f"RL Agent:      {((rl_revenue - static_revenue) / static_revenue * 100):+.2f}%")
    
    # Visualization
    plot_comparison(results)
    
    return results

def plot_comparison(results):
    """Plot comparison results"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    strategies = [r['strategy'] for r in results.values()]
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    
    # Revenue comparison
    revenues = [r['avg_revenue'] for r in results.values()]
    axes[0, 0].bar(strategies, revenues, color=colors, alpha=0.8, edgecolor='black')
    axes[0, 0].set_title('Average Revenue per Episode', fontsize=12, fontweight='bold')
    axes[0, 0].set_ylabel('Revenue ($)')
    axes[0, 0].grid(axis='y', alpha=0.3)
    for i, v in enumerate(revenues):
        axes[0, 0].text(i, v + 10, f'${v:.0f}', ha='center', fontweight='bold')
    
    # Rides completed
    rides = [r['avg_rides'] for r in results.values()]
    axes[0, 1].bar(strategies, rides, color=colors, alpha=0.8, edgecolor='black')
    axes[0, 1].set_title('Average Rides Completed', fontsize=12, fontweight='bold')
    axes[0, 1].set_ylabel('Number of Rides')
    axes[0, 1].grid(axis='y', alpha=0.3)
    for i, v in enumerate(rides):
        axes[0, 1].text(i, v + 1, f'{v:.0f}', ha='center', fontweight='bold')
    
    # Empty trips
    empty = [r['avg_empty'] for r in results.values()]
    axes[1, 0].bar(strategies, empty, color=colors, alpha=0.8, edgecolor='black')
    axes[1, 0].set_title('Average Empty Trips', fontsize=12, fontweight='bold')
    axes[1, 0].set_ylabel('Number of Empty Trips')
    axes[1, 0].grid(axis='y', alpha=0.3)
    for i, v in enumerate(empty):
        axes[1, 0].text(i, v + 0.5, f'{v:.0f}', ha='center', fontweight='bold')
    
    # Reward distribution (box plot)
    reward_data = [r['all_rewards'] for r in results.values()]
    bp = axes[1, 1].boxplot(reward_data, labels=strategies, patch_artist=True)
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)
    axes[1, 1].set_title('Reward Distribution', fontsize=12, fontweight='bold')
    axes[1, 1].set_ylabel('Episode Reward')
    axes[1, 1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/strategy_comparison.png', dpi=300, bbox_inches='tight')
    print("\n✓ Comparison plot saved to results/strategy_comparison.png")
    plt.close()

def analyze_pricing_policy(agent, episodes=5):
    """Analyze and visualize the learned pricing policy"""
    print("\n" + "="*60)
    print("LEARNED PRICING POLICY ANALYSIS")
    print("="*60)
    
    env = RideHailingEnv(num_zones=16, num_vehicles=100)
    policy_data = []
    
    for episode in range(episodes):
        state = env.reset()
        
        for step in range(1440):
            # Get action
            action = agent.select_action(state, noise=0.0)
            
            # Record policy
            demand_start = 16
            demand_per_zone = state[demand_start:demand_start+16]
            idle_per_zone = state[:16]
            
            for zone in range(16):
                policy_data.append({
                    'zone': zone,
                    'price_multiplier': action[zone],
                    'demand': demand_per_zone[zone],
                    'idle_vehicles': idle_per_zone[zone],
                    'hour': (step % 1440) / 60
                })
            
            next_state, reward, done, _ = env.step(action)
            state = next_state
            
            if done:
                break
    
    df_policy = pd.DataFrame(policy_data)
    
    # Price vs Demand correlation
    correlation = df_policy['price_multiplier'].corr(df_policy['demand'])
    print(f"\nPrice vs Demand Correlation: {correlation:.4f}")
    
    # Hourly pricing pattern
    hourly_avg = df_policy.groupby('hour')['price_multiplier'].mean()
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Hourly pattern
    axes[0].plot(hourly_avg.index, hourly_avg.values, marker='o', linewidth=2, markersize=8)
    axes[0].set_title('Learned Hourly Pricing Pattern', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Hour of Day')
    axes[0].set_ylabel('Average Price Multiplier')
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim(0, 24)
    
    # Scatter: Price vs Demand
    axes[1].scatter(df_policy['demand'], df_policy['price_multiplier'], alpha=0.3, s=20)
    axes[1].set_title('Price Multiplier vs Demand', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Demand (number of requests)')
    axes[1].set_ylabel('Price Multiplier')
    axes[1].grid(True, alpha=0.3)
    
    # Add trend line
    z = np.polyfit(df_policy['demand'], df_policy['price_multiplier'], 2)
    p = np.poly1d(z)
    x_trend = np.linspace(df_policy['demand'].min(), df_policy['demand'].max(), 100)
    axes[1].plot(x_trend, p(x_trend), "r--", linewidth=2, label='Trend')
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig('results/policy_analysis.png', dpi=300, bbox_inches='tight')
    print("✓ Policy analysis saved to results/policy_analysis.png")
    plt.close()

def main():
    """Main evaluation function"""
    import os
    
    # Create results directory
    os.makedirs('results', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    
    # Compare strategies
    results = compare_strategies(episodes=10)
    
    # Analyze learned policy
    print("\n" + "="*60)
    print("Analyzing learned pricing policy...")
    agent = TD3Agent(state_dim=49, action_dim=16, max_action=1.5)
    try:
        agent.load('models/td3_pricing_agent.pth')
        analyze_pricing_policy(agent, episodes=3)
    except FileNotFoundError:
        print("⚠ Trained model not found, skipping policy analysis")
    
    print("\n" + "="*60)
    print("EVALUATION COMPLETE!")
    print("="*60)
    print("\nGenerated Files:")
    print("  - results/strategy_comparison.png")
    print("  - results/policy_analysis.png")

if __name__ == "__main__":
    main()