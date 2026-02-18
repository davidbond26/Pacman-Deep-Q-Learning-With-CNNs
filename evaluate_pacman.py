import gymnasium as gym
import ale_py
import numpy as np
import argparse
import os
from pacman_dqn import DQNAgent, FramePreprocessor, FrameStack, FRAME_STACK

gym.register_envs(ale_py)

def evaluate_checkpoint(checkpoint_path, num_episodes=5, render=False, record_video=False, video_dir=None):
    print("="*70)
    print(f"EVALUATING CHECKPOINT: {checkpoint_path}")
    print("="*70)

    if record_video and video_dir:
        env = gym.make('ALE/MsPacman-v5', render_mode='rgb_array', frameskip=1)
        env = gym.wrappers.RecordVideo(
            env,
            video_dir,
            episode_trigger=lambda x: True,
            name_prefix=os.path.basename(checkpoint_path).replace('.weights.h5', '')
        )
    elif render:
        env = gym.make('ALE/MsPacman-v5', render_mode='human', frameskip=1)
    else:
        env = gym.make('ALE/MsPacman-v5', frameskip=1)

    num_actions = env.action_space.n

    agent = DQNAgent(num_actions)

    if not os.path.exists(checkpoint_path):
        print(f"ERROR: Checkpoint not found: {checkpoint_path}")
        return None

    agent.load_weights(checkpoint_path)
    print(f"Loaded weights from: {checkpoint_path}")

    preprocessor = FramePreprocessor()

    episode_rewards = []
    episode_lengths = []

    print(f"\nRunning {num_episodes} episodes...")
    print("-"*70)

    for episode in range(num_episodes):
        frame, _ = env.reset()
        processed_frame = preprocessor.process(frame)
        frame_stack = FrameStack(FRAME_STACK)
        state = frame_stack.reset(processed_frame)

        done = False
        episode_reward = 0
        episode_length = 0

        while not done:
            action = agent.select_action(state, evaluation=True)

            frame, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            processed_frame = preprocessor.process(frame)
            next_state = frame_stack.add_frame(processed_frame)

            episode_reward += reward
            episode_length += 1
            state = next_state

        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)

        print(f"Episode {episode + 1}/{num_episodes}: "
              f"Reward = {episode_reward:6.1f}, Length = {episode_length:4d}")

    env.close()

    print("-"*70)
    print(f"Average Reward: {np.mean(episode_rewards):6.1f} ± {np.std(episode_rewards):.1f}")
    print(f"Max Reward: {np.max(episode_rewards):6.1f}")
    print(f"Min Reward: {np.min(episode_rewards):6.1f}")
    print(f"Average Length: {np.mean(episode_lengths):6.1f} ± {np.std(episode_lengths):.1f}")
    print("="*70)

    return {
        'rewards': episode_rewards,
        'lengths': episode_lengths,
        'avg_reward': np.mean(episode_rewards),
        'std_reward': np.std(episode_rewards),
        'max_reward': np.max(episode_rewards),
        'min_reward': np.min(episode_rewards)
    }


def compare_all_checkpoints():
    print("\n" + "="*70)
    print("COMPARING ALL CHECKPOINTS")
    print("="*70)

    checkpoints = [
        'checkpoints/checkpoint_25.weights.h5',
        'checkpoints/checkpoint_50.weights.h5',
        'checkpoints/checkpoint_75.weights.h5',
        'checkpoints/checkpoint_100.weights.h5'
    ]

    results = {}

    for checkpoint in checkpoints:
        if os.path.exists(checkpoint):
            checkpoint_name = os.path.basename(checkpoint).replace('.weights.h5', '')
            print(f"\nEvaluating {checkpoint_name}...")
            result = evaluate_checkpoint(checkpoint, num_episodes=10, render=False)
            if result:
                results[checkpoint_name] = result
        else:
            print(f"WARNING: {checkpoint} not found, skipping...")

    print("\n" + "="*70)
    print("CHECKPOINT COMPARISON")
    print("="*70)
    print(f"{'Checkpoint':<20} {'Avg Reward':<15} {'Max Reward':<15} {'Avg Length':<15}")
    print("-"*70)

    for name, result in results.items():
        print(f"{name:<20} {result['avg_reward']:>7.1f} ± {result['std_reward']:<5.1f} "
              f"{result['max_reward']:>7.1f}         "
              f"{np.mean(result['lengths']):>7.1f}")

    print("="*70)

    return results


def main():
    parser = argparse.ArgumentParser(description='Evaluate Pac-Man DQN checkpoints')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Path to checkpoint file (e.g., checkpoints/checkpoint_100.weights.h5)')
    parser.add_argument('--episodes', type=int, default=5,
                       help='Number of episodes to evaluate (default: 5)')
    parser.add_argument('--render', action='store_true',
                       help='Display the game window')
    parser.add_argument('--record', action='store_true',
                       help='Record video of evaluation')
    parser.add_argument('--compare-all', action='store_true',
                       help='Compare all available checkpoints')
    parser.add_argument('--video-dir', type=str, default='evaluation_videos',
                       help='Directory to save videos (default: evaluation_videos)')

    args = parser.parse_args()

    if args.compare_all:
        compare_all_checkpoints()
    elif args.checkpoint:
        evaluate_checkpoint(
            args.checkpoint,
            num_episodes=args.episodes,
            render=args.render,
            record_video=args.record,
            video_dir=args.video_dir
        )
    else:
        final_checkpoint = 'checkpoints/checkpoint_100.weights.h5'
        if os.path.exists(final_checkpoint):
            print("No checkpoint specified. Evaluating final checkpoint with visualization...\n")
            evaluate_checkpoint(final_checkpoint, num_episodes=3, render=True)
        else:
            print("ERROR: No checkpoint specified and final checkpoint not found.")
            print("\nUsage examples:")
            print("  python evaluate_pacman.py --checkpoint checkpoints/checkpoint_25.weights.h5 --render")
            print("  python evaluate_pacman.py --checkpoint checkpoints/checkpoint_100.weights.h5 --episodes 10")
            print("  python evaluate_pacman.py --compare-all")


if __name__ == "__main__":
    main()
