import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional
from enum import Enum
from collections import defaultdict


class TraderState(Enum):
    HOLDING = "holding"
    PANIC_BUY = "panic_buy"
    PANIC_SELL = "panic_sell"
    RATIONAL_BUY = "rational_buy"
    RATIONAL_SELL = "rational_sell"


class MarketRegime(Enum):
    EXTREME_FEAR = "extreme_fear"
    FEAR = "fear"
    NEUTRAL = "neutral"
    GREED = "greed"
    EXTREME_GREED = "extreme_greed"


@dataclass
class TraderAgent:
    id: int
    fear_threshold: float
    greed_threshold: float
    social_susceptibility: float
    rationality: float
    state: TraderState = TraderState.HOLDING
    state_history: List[TraderState] = field(default_factory=list)
    
    def __post_init__(self):
        self.state_history = [self.state]
    
    def decide(self, 
               fear_greed_index: float,
               social_pressure: float,
               market_return: float,
               neighbor_states: List[TraderState]) -> TraderState:
        neighbor_buy_pressure = sum(1 for s in neighbor_states 
                                     if s in [TraderState.PANIC_BUY, TraderState.RATIONAL_BUY])
        neighbor_sell_pressure = sum(1 for s in neighbor_states 
                                      if s in [TraderState.PANIC_SELL, TraderState.RATIONAL_SELL])
        
        if len(neighbor_states) > 0:
            herding_buy = neighbor_buy_pressure / len(neighbor_states)
            herding_sell = neighbor_sell_pressure / len(neighbor_states)
        else:
            herding_buy = herding_sell = 0
        
        fomo_signal = (
            (fear_greed_index - 50) / 50 * 0.4 +
            social_pressure * 0.3 +
            herding_buy * self.social_susceptibility * 0.3
        )
        
        fud_signal = (
            (50 - fear_greed_index) / 50 * 0.4 +
            (-social_pressure) * 0.3 +
            herding_sell * self.social_susceptibility * 0.3
        )
        
        emotional_noise = np.random.normal(0, 0.1 * (1 - self.rationality))
        
        fomo_threshold = (100 - self.greed_threshold) / 50
        fud_threshold = self.fear_threshold / 50
        
        if fud_signal + emotional_noise > 0.3 * (1 - fud_threshold):
            new_state = TraderState.PANIC_SELL
        elif fomo_signal + emotional_noise > 0.3 * (1 - fomo_threshold):
            new_state = TraderState.PANIC_BUY
        elif market_return > 0.01 and np.random.random() > 0.6:
            new_state = TraderState.RATIONAL_BUY
        elif market_return < -0.01 and np.random.random() > 0.6:
            new_state = TraderState.RATIONAL_SELL
        else:
            new_state = TraderState.HOLDING
        
        self.state = new_state
        self.state_history.append(new_state)
        return new_state


class SocialNetwork:
    def __init__(self, n_agents: int, avg_connections: int = 5, seed: int = 42):
        np.random.seed(seed)
        self.n_agents = n_agents
        self.adjacency = self._create_scale_free_network(n_agents, avg_connections)
        
    def _create_scale_free_network(self, n: int, m: int) -> Dict[int, List[int]]:
        adjacency = defaultdict(list)
        
        for i in range(m):
            for j in range(i + 1, m):
                adjacency[i].append(j)
                adjacency[j].append(i)
        
        degrees = [len(adjacency[i]) for i in range(m)]
        
        for new_node in range(m, n):
            if sum(degrees) == 0:
                targets = list(range(new_node))[:m]
            else:
                probs = np.array(degrees) / sum(degrees)
                targets = np.random.choice(
                    new_node, size=min(m, new_node), 
                    replace=False, p=probs
                )
            
            for target in targets:
                adjacency[new_node].append(target)
                adjacency[target].append(new_node)
            
            degrees.append(len(targets))
            for t in targets:
                degrees[t] += 1
        
        return dict(adjacency)
    
    def get_neighbors(self, agent_id: int) -> List[int]:
        return self.adjacency.get(agent_id, [])
    
    def get_influencers(self, top_n: int = 10) -> List[Tuple[int, int]]:
        degrees = [(i, len(self.adjacency.get(i, []))) for i in range(self.n_agents)]
        return sorted(degrees, key=lambda x: x[1], reverse=True)[:top_n]


class HerdingModel:
    def __init__(self, 
                 n_agents: int = 1000,
                 avg_connections: int = 5,
                 seed: int = 42):
        np.random.seed(seed)
        self.seed = seed
        self.n_agents = n_agents
        self.network = SocialNetwork(n_agents, avg_connections, seed)
        self.agents = self._create_agents()
        self.history = []
        
    def _create_agents(self) -> List[TraderAgent]:
        agents = []
        
        for i in range(self.n_agents):
            fear_threshold = np.clip(np.random.beta(2, 5) * 50, 5, 45)
            greed_threshold = np.clip(50 + np.random.beta(5, 2) * 50, 55, 95)
            social_susceptibility = np.random.beta(2, 2)
            rationality = np.random.beta(2, 2)
            
            agents.append(TraderAgent(
                id=i,
                fear_threshold=fear_threshold,
                greed_threshold=greed_threshold,
                social_susceptibility=social_susceptibility,
                rationality=rationality
            ))
        
        return agents
    
    def simulate(self,
                 fear_greed_series: pd.Series,
                 social_volume_series: pd.Series,
                 returns_series: pd.Series) -> pd.DataFrame:
        n_steps = len(fear_greed_series)
        
        social_normalized = (social_volume_series - social_volume_series.mean()) / social_volume_series.std()
        social_normalized = np.clip(social_normalized, -3, 3) / 3
        
        results = []
        
        for t in range(n_steps):
            fg_value = fear_greed_series.iloc[t]
            social_pressure = social_normalized.iloc[t]
            market_return = returns_series.iloc[t] if not pd.isna(returns_series.iloc[t]) else 0
            
            for agent in self.agents:
                neighbor_ids = self.network.get_neighbors(agent.id)
                neighbor_states = [self.agents[nid].state for nid in neighbor_ids]
                agent.decide(fg_value, social_pressure, market_return, neighbor_states)
            
            state_counts = defaultdict(int)
            for agent in self.agents:
                state_counts[agent.state.value] += 1
            
            results.append({
                'step': t,
                'fear_greed': fg_value,
                'social_pressure': social_pressure,
                'market_return': market_return,
                'holding': state_counts['holding'],
                'panic_buy': state_counts['panic_buy'],
                'panic_sell': state_counts['panic_sell'],
                'rational_buy': state_counts['rational_buy'],
                'rational_sell': state_counts['rational_sell'],
                'total_panic': state_counts['panic_buy'] + state_counts['panic_sell'],
                'panic_buy_pct': state_counts['panic_buy'] / self.n_agents * 100,
                'panic_sell_pct': state_counts['panic_sell'] / self.n_agents * 100,
                'herding_index': (state_counts['panic_buy'] + state_counts['panic_sell']) / self.n_agents * 100
            })
        
        self.history = pd.DataFrame(results)
        return self.history
    
    def analyze_thresholds(self) -> Dict:
        if self.history is None or len(self.history) == 0:
            raise ValueError("Must run simulation first")
        
        df = self.history
        
        high_fg = df[df['fear_greed'] >= 70]
        medium_fg = df[(df['fear_greed'] >= 40) & (df['fear_greed'] < 70)]
        low_fg = df[df['fear_greed'] < 40]
        
        fomo_analysis = {
            'extreme_greed_avg_panic_buy': high_fg['panic_buy_pct'].mean() if len(high_fg) > 0 else 0,
            'neutral_avg_panic_buy': medium_fg['panic_buy_pct'].mean() if len(medium_fg) > 0 else 0,
            'fear_avg_panic_buy': low_fg['panic_buy_pct'].mean() if len(low_fg) > 0 else 0
        }
        
        fud_analysis = {
            'extreme_fear_avg_panic_sell': low_fg['panic_sell_pct'].mean() if len(low_fg) > 0 else 0,
            'neutral_avg_panic_sell': medium_fg['panic_sell_pct'].mean() if len(medium_fg) > 0 else 0,
            'greed_avg_panic_sell': high_fg['panic_sell_pct'].mean() if len(high_fg) > 0 else 0
        }
        
        correlations = {
            'fg_panic_buy_corr': df['fear_greed'].corr(df['panic_buy_pct']),
            'fg_panic_sell_corr': df['fear_greed'].corr(df['panic_sell_pct']),
            'social_panic_buy_corr': df['social_pressure'].corr(df['panic_buy_pct']),
            'social_panic_sell_corr': df['social_pressure'].corr(df['panic_sell_pct'])
        }
        
        df_sorted = df.sort_values('fear_greed')
        rolling_panic = df_sorted['herding_index'].rolling(window=20).mean()
        
        gradient = np.gradient(rolling_panic.fillna(0))
        
        return {
            'fomo_analysis': fomo_analysis,
            'fud_analysis': fud_analysis,
            'correlations': correlations,
            'avg_herding_index': df['herding_index'].mean(),
            'max_herding_index': df['herding_index'].max(),
            'herding_volatility': df['herding_index'].std()
        }
    
    def get_cascade_events(self, threshold_pct: float = 30) -> pd.DataFrame:
        if self.history is None:
            raise ValueError("Must run simulation first")
        
        df = self.history
        
        cascades = df[df['herding_index'] > threshold_pct].copy()
        
        if len(cascades) > 0:
            cascades['cascade_type'] = cascades.apply(
                lambda x: 'FOMO' if x['panic_buy'] > x['panic_sell'] else 'FUD',
                axis=1
            )
        
        return cascades


class ComparativeAnalysis:
    def __init__(self, model: HerdingModel):
        self.model = model
        
    def compare_regimes(self) -> Dict:
        df = self.model.history
        
        bull_market = df[df['fear_greed'] >= 60]
        bear_market = df[df['fear_greed'] <= 40]
        
        comparison = {
            'bull_market': {
                'n_periods': len(bull_market),
                'avg_panic_buy': bull_market['panic_buy_pct'].mean() if len(bull_market) > 0 else 0,
                'avg_panic_sell': bull_market['panic_sell_pct'].mean() if len(bull_market) > 0 else 0,
                'max_panic_buy': bull_market['panic_buy_pct'].max() if len(bull_market) > 0 else 0,
                'avg_herding': bull_market['herding_index'].mean() if len(bull_market) > 0 else 0,
                'dominant_behavior': 'FOMO'
            },
            'bear_market': {
                'n_periods': len(bear_market),
                'avg_panic_buy': bear_market['panic_buy_pct'].mean() if len(bear_market) > 0 else 0,
                'avg_panic_sell': bear_market['panic_sell_pct'].mean() if len(bear_market) > 0 else 0,
                'max_panic_sell': bear_market['panic_sell_pct'].max() if len(bear_market) > 0 else 0,
                'avg_herding': bear_market['herding_index'].mean() if len(bear_market) > 0 else 0,
                'dominant_behavior': 'FUD'
            }
        }
        
        if len(bull_market) > 0 and len(bear_market) > 0:
            from scipy import stats
            
            t_stat, p_value = stats.ttest_ind(
                bull_market['herding_index'],
                bear_market['herding_index']
            )
            comparison['statistical_test'] = {
                't_statistic': t_stat,
                'p_value': p_value,
                'significant': p_value < 0.05
            }
        
        return comparison
    
    def analyze_contagion_speed(self) -> Dict:
        df = self.model.history
        
        df['panic_buy_change'] = df['panic_buy_pct'].diff()
        df['panic_sell_change'] = df['panic_sell_pct'].diff()
        
        greed_periods = df[df['fear_greed'] >= 60]
        fear_periods = df[df['fear_greed'] <= 40]
        
        return {
            'fomo_contagion': {
                'avg_spread_rate': greed_periods['panic_buy_change'].mean() if len(greed_periods) > 0 else 0,
                'max_spread_rate': greed_periods['panic_buy_change'].max() if len(greed_periods) > 0 else 0,
                'volatility': greed_periods['panic_buy_change'].std() if len(greed_periods) > 0 else 0
            },
            'fud_contagion': {
                'avg_spread_rate': fear_periods['panic_sell_change'].mean() if len(fear_periods) > 0 else 0,
                'max_spread_rate': fear_periods['panic_sell_change'].max() if len(fear_periods) > 0 else 0,
                'volatility': fear_periods['panic_sell_change'].std() if len(fear_periods) > 0 else 0
            }
        }


if __name__ == "__main__":
    import sys
    sys.path.append('src')
    from data_loader import load_or_generate_data
    
    market_df, fear_greed_df, social_df = load_or_generate_data(n_days=365)
    
    model = HerdingModel(n_agents=500, avg_connections=5, seed=42)
    
    results = model.simulate(
        fear_greed_series=fear_greed_df['fear_greed_value'],
        social_volume_series=social_df['total_social_volume'],
        returns_series=market_df['returns']
    )
    
    print("Simulation Results:")
    print(results.head(10))
    print(f"\nTotal steps: {len(results)}")
    
    thresholds = model.analyze_thresholds()
    print("\nThreshold Analysis:")
    for key, value in thresholds.items():
        print(f"  {key}: {value}")
    
    analysis = ComparativeAnalysis(model)
    comparison = analysis.compare_regimes()
    print("\nRegime Comparison:")
    print(f"  Bull Market: {comparison['bull_market']}")
    print(f"  Bear Market: {comparison['bear_market']}")
