import numpy as np
import pickle
from sklearn.cluster import MiniBatchKMeans

class FrameHopperAgent:
    def __init__(self, state_size=9, action_size=30, learning_rate=0.1, 
                 discount_factor=0.9, exploration_rate=1.0):
        self.state_size = state_size
        self.action_size = action_size
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.exploration_rate = exploration_rate
        self.exploration_decay = 0.995
        self.min_exploration = 0.01
        
        # Initialize Q-table as dictionary for sparse states
        self.q_table = {}
        self.kmeans = MiniBatchKMeans(n_clusters=10, random_state=42)
        self.is_kmeans_fitted = False
        
    def get_state_id(self, state_vector):
        """Convert state vector to cluster ID"""
        if not self.is_kmeans_fitted:
            return str(state_vector)  # Use raw vector before clustering
            
        state_reshaped = state_vector.reshape(1, -1)
        return str(self.kmeans.predict(state_reshaped)[0])
    
    def choose_action(self, state_id, training=True):
        """Choose action using epsilon-greedy policy"""
        if training and np.random.random() < self.exploration_rate:
            # Exploration: random action
            return np.random.randint(1, self.action_size + 1)
        else:
            # Exploitation: best action from Q-table
            if state_id in self.q_table:
                q_values = self.q_table[state_id]
                # Return action with highest Q-value
                return max(q_values, key=q_values.get)
            else:
                # Initialize this state and return random action
                self.q_table[state_id] = {a: 0 for a in range(1, self.action_size + 1)}
                return np.random.randint(1, self.action_size + 1)
    
    def update_q_value(self, state_id, action, reward, next_state_id, next_action):
        """SARSA update rule"""
        if state_id not in self.q_table:
            self.q_table[state_id] = {a: 0 for a in range(1, self.action_size + 1)}
        if next_state_id not in self.q_table:
            self.q_table[next_state_id] = {a: 0 for a in range(1, self.action_size + 1)}
            
        current_q = self.q_table[state_id][action]
        next_q = self.q_table[next_state_id][next_action]
        
        # SARSA update
        new_q = current_q + self.learning_rate * (
            reward + self.discount_factor * next_q - current_q
        )
        
        self.q_table[state_id][action] = new_q
    
    def decay_exploration(self):
        """Decay exploration rate"""
        self.exploration_rate = max(
            self.min_exploration, 
            self.exploration_rate * self.exploration_decay
        )
    
    def save_models(self, path):
        """Save trained models"""
        with open(f'{path}/q_table.pkl', 'wb') as f:
            pickle.dump(self.q_table, f)
        with open(f'{path}/kmeans.pkl', 'wb') as f:
            pickle.dump(self.kmeans, f)
    
    def load_models(self, path):
        """Load trained models"""
        with open(f'{path}/q_table.pkl', 'rb') as f:
            self.q_table = pickle.load(f)
        with open(f'{path}/kmeans.pkl', 'rb') as f:
            self.kmeans = pickle.load(f)
        self.is_kmeans_fitted = True
