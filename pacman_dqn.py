import gymnasium as gym
import ale_py
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
from collections import deque
import random
import cv2
import os
from datetime import datetime

gym.register_envs(ale_py)

LEARNING_RATE = 0.00025
GAMMA = 0.99
EPSILON_START = 1.0
EPSILON_MIN = 0.1
EPSILON_DECAY_STEPS = 250_000
REPLAY_BUFFER_SIZE = 100_000
BATCH_SIZE = 32
TARGET_UPDATE_FREQ = 10_000
LEARNING_STARTS = 50_000
TOTAL_TIMESTEPS = 300_000
FRAME_STACK = 4
INPUT_SHAPE = (84, 84)

CHECKPOINT_PERCENTAGES = [0.25, 0.5, 0.75, 1.0]


class FramePreprocessor:
    def __init__(self, height=84, width=84):
        self.height = height
        self.width = width

    def process(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        resized = cv2.resize(gray, (self.width, self.height), interpolation=cv2.INTER_AREA)
        normalized = resized.astype(np.float32) / 255.0
        return normalized


class FrameStack:
    def __init__(self, num_frames=4):
        self.num_frames = num_frames
        self.frames = deque(maxlen=num_frames)

    def reset(self, frame):
        for _ in range(self.num_frames):
            self.frames.append(frame)
        return self.get_state()

    def add_frame(self, frame):
        self.frames.append(frame)
        return self.get_state()

    def get_state(self):
        return np.stack(self.frames, axis=-1)


class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards, dtype=np.float32),
            np.array(next_states),
            np.array(dones, dtype=np.float32)
        )

    def size(self):
        return len(self.buffer)


def build_cnn_network(input_shape, num_actions):
    inputs = layers.Input(shape=(*input_shape, FRAME_STACK))

    x = layers.Conv2D(32, kernel_size=8, strides=4, activation='relu',
                      kernel_initializer='he_normal')(inputs)

    x = layers.Conv2D(64, kernel_size=4, strides=2, activation='relu',
                      kernel_initializer='he_normal')(x)

    x = layers.Conv2D(64, kernel_size=3, strides=1, activation='relu',
                      kernel_initializer='he_normal')(x)

    x = layers.Flatten()(x)
    x = layers.Dense(512, activation='relu', kernel_initializer='he_normal')(x)

    outputs = layers.Dense(num_actions, kernel_initializer='he_normal')(x)

    model = keras.Model(inputs=inputs, outputs=outputs)
    return model


class DQNAgent:
    def __init__(self, num_actions):
        self.num_actions = num_actions
        self.epsilon = EPSILON_START

        self.q_network = build_cnn_network(INPUT_SHAPE, num_actions)
        self.target_network = build_cnn_network(INPUT_SHAPE, num_actions)

        self.target_network.set_weights(self.q_network.get_weights())

        self.optimizer = keras.optimizers.Adam(learning_rate=LEARNING_RATE)

        self.replay_buffer = ReplayBuffer(REPLAY_BUFFER_SIZE)

        self.training_step = 0
        self.losses = []

    def select_action(self, state, evaluation=False):
        if not evaluation and random.random() < self.epsilon:
            return random.randint(0, self.num_actions - 1)
        else:
            state_tensor = np.expand_dims(state, axis=0)
            q_values = self.q_network.predict(state_tensor, verbose=0)
            return np.argmax(q_values[0])

    def store_transition(self, state, action, reward, next_state, done):
        self.replay_buffer.add(state, action, reward, next_state, done)

    def train_step(self):
        if self.replay_buffer.size() < LEARNING_STARTS:
            return None

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(BATCH_SIZE)

        next_q_values = self.target_network.predict(next_states, verbose=0)
        max_next_q = np.max(next_q_values, axis=1)
        targets = rewards + (1 - dones) * GAMMA * max_next_q

        with tf.GradientTape() as tape:
            q_values = self.q_network(states, training=True)
            action_masks = tf.one_hot(actions, self.num_actions)
            q_action = tf.reduce_sum(q_values * action_masks, axis=1)
            loss = tf.reduce_mean(tf.square(targets - q_action))

        gradients = tape.gradient(loss, self.q_network.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.q_network.trainable_variables))

        self.training_step += 1
        self.losses.append(loss.numpy())

        if self.training_step % TARGET_UPDATE_FREQ == 0:
            self.target_network.set_weights(self.q_network.get_weights())
            print(f"  [Target network updated at step {self.training_step}]")

        return loss.numpy()

    def update_epsilon(self, step):
        self.epsilon = max(
            EPSILON_MIN,
            EPSILON_START - (EPSILON_START - EPSILON_MIN) * step / EPSILON_DECAY_STEPS
        )

    def save_weights(self, filepath):
        self.q_network.save_weights(filepath)

    def load_weights(self, filepath):
        self.q_network.load_weights(filepath)
        self.target_network.set_weights(self.q_network.get_weights())


def record_video(agent, env_name, num_episodes, video_path, checkpoint_name):
    print(f"  Recording video: {video_path}")

    env = gym.make(env_name, render_mode='rgb_array')
    env = gym.wrappers.RecordVideo(
        env,
        video_path,
        episode_trigger=lambda x: True,
        name_prefix=checkpoint_name
    )

    preprocessor = FramePreprocessor()

    for episode in range(num_episodes):
        frame, _ = env.reset()
        processed_frame = preprocessor.process(frame)
        frame_stack = FrameStack(FRAME_STACK)
        state = frame_stack.reset(processed_frame)

        done = False
        episode_reward = 0

        while not done:
            action = agent.select_action(state, evaluation=True)
            frame, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            processed_frame = preprocessor.process(frame)
            next_state = frame_stack.add_frame(processed_frame)

            episode_reward += reward
            state = next_state

        print(f"    Episode {episode + 1}/{num_episodes}: Reward = {episode_reward}")

    env.close()


def train_pacman():
    print("="*70)
    print("TRAINING PAC-MAN DQN FROM SCRATCH")
    print("="*70)
    print(f"Total Timesteps: {TOTAL_TIMESTEPS:,}")
    print(f"Learning Rate: {LEARNING_RATE}")
    print(f"Gamma: {GAMMA}")
    print(f"Epsilon: {EPSILON_START} → {EPSILON_MIN} over {EPSILON_DECAY_STEPS:,} steps")
    print(f"Replay Buffer: {REPLAY_BUFFER_SIZE:,}")
    print(f"Frame Stack: {FRAME_STACK}")
    print("="*70)

    env = gym.make('ALE/MsPacman-v5', frameskip=1)
    num_actions = env.action_space.n

    agent = DQNAgent(num_actions)
    preprocessor = FramePreprocessor()

    episode_rewards = []
    episode_lengths = []
    timesteps_per_episode = []

    os.makedirs('checkpoints', exist_ok=True)
    os.makedirs('videos', exist_ok=True)

    timestep = 0
    episode = 0
    checkpoints_recorded = set()

    print("\nStarting training...")
    print("-"*70)

    while timestep < TOTAL_TIMESTEPS:
        frame, _ = env.reset()
        processed_frame = preprocessor.process(frame)
        frame_stack = FrameStack(FRAME_STACK)
        state = frame_stack.reset(processed_frame)

        episode_reward = 0
        episode_length = 0
        episode_start_timestep = timestep
        done = False

        while not done and timestep < TOTAL_TIMESTEPS:
            action = agent.select_action(state)

            frame, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            processed_frame = preprocessor.process(frame)
            next_state = frame_stack.add_frame(processed_frame)

            clipped_reward = np.clip(reward, -1, 1)

            agent.store_transition(state, action, clipped_reward, next_state, done)

            loss = agent.train_step()

            agent.update_epsilon(timestep)

            state = next_state
            episode_reward += reward
            episode_length += 1
            timestep += 1

            progress = timestep / TOTAL_TIMESTEPS
            for checkpoint_pct in CHECKPOINT_PERCENTAGES:
                if progress >= checkpoint_pct and checkpoint_pct not in checkpoints_recorded:
                    checkpoint_name = f"checkpoint_{int(checkpoint_pct*100)}"
                    checkpoint_path = f"checkpoints/{checkpoint_name}.weights.h5"

                    print(f"\n{'='*70}")
                    print(f"CHECKPOINT: {int(checkpoint_pct*100)}% complete ({timestep:,}/{TOTAL_TIMESTEPS:,} steps)")
                    print(f"{'='*70}")

                    agent.save_weights(checkpoint_path)
                    print(f"  Saved: {checkpoint_path}")

                    video_dir = f"videos/{checkpoint_name}"
                    record_video(agent, 'ALE/MsPacman-v5', num_episodes=3,
                               video_path=video_dir, checkpoint_name=checkpoint_name)

                    checkpoints_recorded.add(checkpoint_pct)
                    print(f"{'='*70}\n")

        episode += 1
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        timesteps_per_episode.append(timestep)

        if episode % 10 == 0:
            avg_reward = np.mean(episode_rewards[-10:]) if len(episode_rewards) >= 10 else np.mean(episode_rewards)
            avg_length = np.mean(episode_lengths[-10:]) if len(episode_lengths) >= 10 else np.mean(episode_lengths)
            recent_loss = np.mean(agent.losses[-100:]) if len(agent.losses) >= 100 else 0

            print(f"Episode {episode:4d} | Timestep {timestep:7,}/{TOTAL_TIMESTEPS:,} | "
                  f"Reward: {episode_reward:6.1f} | Avg(10): {avg_reward:6.1f} | "
                  f"Length: {episode_length:4d} | Epsilon: {agent.epsilon:.3f} | "
                  f"Loss: {recent_loss:.4f}")

    env.close()

    print("\n" + "="*70)
    print("TRAINING COMPLETE!")
    print("="*70)

    return agent, episode_rewards, episode_lengths, timesteps_per_episode


def plot_training_results(episode_rewards, episode_lengths, timesteps_per_episode):
    print("\nGenerating training visualizations...")

    fig = plt.figure(figsize=(16, 10))

    ax1 = plt.subplot(2, 3, 1)
    ax1.plot(episode_rewards, alpha=0.3, color='blue', linewidth=0.5)
    if len(episode_rewards) >= 50:
        moving_avg = np.convolve(episode_rewards, np.ones(50)/50, mode='valid')
        ax1.plot(range(49, len(episode_rewards)), moving_avg,
                color='red', linewidth=2, label='50-episode MA')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Total Reward')
    ax1.set_title('Episode Rewards')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2 = plt.subplot(2, 3, 2)
    ax2.plot(timesteps_per_episode, episode_rewards, alpha=0.3, color='green', linewidth=0.5)
    if len(episode_rewards) >= 50:
        timesteps_ma = timesteps_per_episode[49:]
        ax2.plot(timesteps_ma, moving_avg, color='darkgreen', linewidth=2, label='50-episode MA')
    ax2.set_xlabel('Timesteps')
    ax2.set_ylabel('Total Reward')
    ax2.set_title('Rewards vs Training Steps')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    for pct in CHECKPOINT_PERCENTAGES:
        checkpoint_timestep = int(TOTAL_TIMESTEPS * pct)
        ax2.axvline(x=checkpoint_timestep, color='red', linestyle='--', alpha=0.5)
        ax2.text(checkpoint_timestep, ax2.get_ylim()[1]*0.95, f'{int(pct*100)}%',
                ha='center', fontsize=8, color='red')

    ax3 = plt.subplot(2, 3, 3)
    ax3.plot(episode_lengths, alpha=0.3, color='purple', linewidth=0.5)
    if len(episode_lengths) >= 50:
        lengths_ma = np.convolve(episode_lengths, np.ones(50)/50, mode='valid')
        ax3.plot(range(49, len(episode_lengths)), lengths_ma,
                color='darkviolet', linewidth=2, label='50-episode MA')
    ax3.set_xlabel('Episode')
    ax3.set_ylabel('Episode Length (frames)')
    ax3.set_title('Episode Lengths')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    ax4 = plt.subplot(2, 3, 4)
    window = 100
    if len(episode_rewards) >= window:
        num_windows = len(episode_rewards) // window
        avg_rewards = [np.mean(episode_rewards[i*window:(i+1)*window]) for i in range(num_windows)]
        max_rewards = [np.max(episode_rewards[i*window:(i+1)*window]) for i in range(num_windows)]
        min_rewards = [np.min(episode_rewards[i*window:(i+1)*window]) for i in range(num_windows)]

        x = np.arange(num_windows) * window
        ax4.plot(x, avg_rewards, 'o-', label='Mean', linewidth=2, markersize=4)
        ax4.fill_between(x, min_rewards, max_rewards, alpha=0.3, label='Min-Max Range')
        ax4.set_xlabel('Episode')
        ax4.set_ylabel('Reward')
        ax4.set_title(f'Performance Statistics (per {window} episodes)')
        ax4.legend()
        ax4.grid(True, alpha=0.3)

    ax5 = plt.subplot(2, 3, 5)
    quarters = [0.25, 0.5, 0.75, 1.0]
    quarter_labels = ['25%', '50%', '75%', '100%']
    quarter_rewards = []

    for q in quarters:
        start_idx = int(len(episode_rewards) * max(0, q - 0.25))
        end_idx = int(len(episode_rewards) * q)
        if end_idx > start_idx:
            quarter_rewards.append(np.mean(episode_rewards[start_idx:end_idx]))
        else:
            quarter_rewards.append(0)

    bars = ax5.bar(quarter_labels, quarter_rewards, color=['#ff9999', '#ffcc99', '#99ccff', '#99ff99'])
    ax5.set_xlabel('Training Progress')
    ax5.set_ylabel('Average Reward')
    ax5.set_title('Performance by Training Quarter')
    ax5.grid(True, alpha=0.3, axis='y')

    for bar in bars:
        height = bar.get_height()
        ax5.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.0f}', ha='center', va='bottom')

    ax6 = plt.subplot(2, 3, 6)
    ax6.axis('off')

    final_100_avg = np.mean(episode_rewards[-100:]) if len(episode_rewards) >= 100 else np.mean(episode_rewards)
    max_reward = np.max(episode_rewards)
    total_episodes = len(episode_rewards)

    stats_text = f"""
    TRAINING SUMMARY
    {'='*30}

    Total Episodes: {total_episodes}
    Total Timesteps: {TOTAL_TIMESTEPS:,}

    Final Avg (100 ep): {final_100_avg:.1f}
    Max Reward: {max_reward:.1f}

    Hyperparameters:
    - Learning Rate: {LEARNING_RATE}
    - Gamma: {GAMMA}
    - Buffer Size: {REPLAY_BUFFER_SIZE:,}
    - Batch Size: {BATCH_SIZE}
    - Frame Stack: {FRAME_STACK}
    """

    ax6.text(0.1, 0.5, stats_text, transform=ax6.transAxes,
            fontsize=10, verticalalignment='center', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

    plt.suptitle('Pac-Man DQN Training Results (From Scratch)',
                fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f'pacman_training_results_{timestamp}.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.savefig('pacman_training_results.png', dpi=300, bbox_inches='tight')

    print(f"Saved: {filename}")
    print(f"Saved: pacman_training_results.png")

    plt.show()


if __name__ == "__main__":
    agent, episode_rewards, episode_lengths, timesteps = train_pacman()

    plot_training_results(episode_rewards, episode_lengths, timesteps)

    print("\n" + "="*70)
    print("FILES GENERATED:")
    print("-"*70)
    print("Checkpoints:")
    print("  - checkpoints/checkpoint_25.weights.h5")
    print("  - checkpoints/checkpoint_50.weights.h5")
    print("  - checkpoints/checkpoint_75.weights.h5")
    print("  - checkpoints/checkpoint_100.weights.h5")
    print("\nVideos:")
    print("  - videos/checkpoint_25/*.mp4")
    print("  - videos/checkpoint_50/*.mp4")
    print("  - videos/checkpoint_75/*.mp4")
    print("  - videos/checkpoint_100/*.mp4")
    print("\nVisualization:")
    print("  - pacman_training_results.png")
    print("="*70)
