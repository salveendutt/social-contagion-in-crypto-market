import pandas as pd
import numpy as np
import json
from datetime import datetime
from pathlib import Path


class DataLoader:
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        
    def load_btc_prices(self) -> pd.DataFrame:
        file_path = self.data_dir / "btc_prices.csv"
        
        df = pd.read_csv(file_path)
        df['date'] = pd.to_datetime(df['snapped_at'].str.replace(' UTC', '', regex=False))
        df = df.drop(columns=['snapped_at'])
        df = df.sort_values('date').reset_index(drop=True)
        
        df['returns'] = df['price'].pct_change()
        df['volatility'] = df['returns'].rolling(window=7).std()
        df['price_momentum'] = df['price'].pct_change(periods=7)
        
        df['ma50'] = df['price'].rolling(window=50).mean()
        df['regime'] = np.where(df['price'] > df['ma50'], 1, 0)
        df['regime_label'] = df['regime'].map({1: 'Bull', 0: 'Bear'})
        
        if 'total_volume' in df.columns:
            df['volume'] = df['total_volume']
        
        return df
    
    def load_fear_greed_index(self) -> pd.DataFrame:
        file_path = self.data_dir / "fear_greed_index.json"
        
        with open(file_path, 'r') as f:
            data = json.load(f)
        
        records = []
        for item in data['data']:
            records.append({
                'date': datetime.fromtimestamp(int(item['timestamp'])),
                'fear_greed_value': int(item['value']),
                'classification': item['value_classification']
            })
        
        df = pd.DataFrame(records)
        df = df.sort_values('date').reset_index(drop=True)
        df['date'] = df['date'].dt.normalize()
        
        return df
    
    def generate_synthetic_social_volume(self, n_days: int = 1000, seed: int = 42) -> pd.DataFrame:
        np.random.seed(seed)
        
        dates = pd.date_range(end='2025-12-31', periods=n_days, freq='D')
        
        base_activity = np.sin(np.arange(n_days) * 2 * np.pi / 7) * 0.2 + 1
        
        event_days = np.random.choice(n_days, size=int(n_days * 0.05), replace=False)
        events = np.zeros(n_days)
        events[event_days] = np.random.exponential(2, size=len(event_days))
        
        events_smoothed = pd.Series(events).rolling(window=3, min_periods=1).mean().values
        
        twitter_base = np.random.lognormal(mean=10, sigma=0.5, size=n_days)
        twitter_volume = twitter_base * base_activity * (1 + events_smoothed * 3)
        
        reddit_base = np.random.lognormal(mean=8, sigma=0.4, size=n_days)
        reddit_volume = reddit_base * base_activity * (1 + events_smoothed * 2)
        
        sentiment = np.zeros(n_days)
        sentiment[0] = np.random.uniform(-0.2, 0.2)
        
        for i in range(1, n_days):
            mean_reversion = -0.1 * sentiment[i-1]
            shock = np.random.normal(0, 0.15)
            event_impact = events_smoothed[i] * np.random.choice([-1, 1]) * 0.3
            
            sentiment[i] = np.clip(
                sentiment[i-1] + mean_reversion + shock + event_impact,
                -1, 1
            )
        
        return pd.DataFrame({
            'date': dates,
            'twitter_volume': twitter_volume.astype(int),
            'reddit_volume': reddit_volume.astype(int),
            'total_social_volume': (twitter_volume + reddit_volume).astype(int),
            'sentiment_score': sentiment,
            'sentiment_label': pd.cut(
                sentiment, 
                bins=[-1, -0.5, -0.2, 0.2, 0.5, 1],
                labels=['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed']
            )
        })
    
    def generate_synthetic_market_data(self, n_days: int = 1000, seed: int = 42) -> pd.DataFrame:
        np.random.seed(seed)
        
        dates = pd.date_range(end='2025-12-31', periods=n_days, freq='D')
        
        price = 30000.0
        prices = [price]
        
        regime = 1
        regime_history = [regime]
        
        for i in range(1, n_days):
            if regime == 1:
                switch_prob = 0.005
            else:
                switch_prob = 0.008
            
            if np.random.random() < switch_prob:
                regime = 1 - regime
            
            if regime == 1:
                mu = 0.001
                sigma = 0.03
            else:
                mu = -0.0005
                sigma = 0.04
            
            daily_return = np.random.normal(mu, sigma)
            price = price * (1 + daily_return)
            
            prices.append(price)
            regime_history.append(regime)
        
        df = pd.DataFrame({
            'date': dates,
            'price': prices,
            'regime': regime_history,
            'regime_label': ['Bull' if r == 1 else 'Bear' for r in regime_history]
        })
        
        df['returns'] = df['price'].pct_change()
        df['volatility'] = df['returns'].rolling(window=7).std()
        df['price_momentum'] = df['price'].pct_change(periods=7)
        df['volume'] = np.random.lognormal(mean=20, sigma=0.5, size=n_days) * (1 + np.abs(df['returns'].fillna(0)) * 10)
        
        return df
    
    def generate_fear_greed_from_market(self, market_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
        np.random.seed(seed)
        
        n = len(market_df)
        
        momentum_component = market_df['price_momentum'].fillna(0) * 500
        vol_component = -market_df['volatility'].fillna(0) * 1000
        regime_component = market_df['regime'].map({1: 15, 0: -15})
        
        base_value = 50 + momentum_component + vol_component + regime_component
        
        noise = np.random.normal(0, 5, n)
        fear_greed = np.clip(base_value + noise, 0, 100).astype(int)
        
        def classify(val):
            if val <= 20:
                return 'Extreme Fear'
            elif val <= 40:
                return 'Fear'
            elif val <= 60:
                return 'Neutral'
            elif val <= 80:
                return 'Greed'
            else:
                return 'Extreme Greed'
        
        return pd.DataFrame({
            'date': market_df['date'],
            'fear_greed_value': fear_greed,
            'classification': [classify(v) for v in fear_greed]
        })


def load_or_generate_data(use_real_data: bool = False, n_days: int = 1000):
    loader = DataLoader()
    
    if use_real_data:
        try:
            market_df = loader.load_btc_prices()
            fear_greed_df = loader.load_fear_greed_index()
            
            market_df['date'] = market_df['date'].dt.normalize()
            fear_greed_df['date'] = fear_greed_df['date'].dt.normalize()
            
            common_dates = pd.merge(market_df, fear_greed_df, on='date', how='inner')['date']
            start_date = common_dates.min()
            end_date = common_dates.max()
            
            market_df = market_df[(market_df['date'] >= start_date) & (market_df['date'] <= end_date)].reset_index(drop=True)
            fear_greed_df = fear_greed_df[(fear_greed_df['date'] >= start_date) & (fear_greed_df['date'] <= end_date)].reset_index(drop=True)
            
            vol_normalized = (market_df['volume'] - market_df['volume'].min()) / (market_df['volume'].max() - market_df['volume'].min())
            
            social_df = pd.DataFrame({
                'date': market_df['date'],
                'sentiment_score': (fear_greed_df['fear_greed_value'] - 50) / 50.0
            })
            
            base_vol = vol_normalized * 1000 + 500
            social_df['twitter_volume'] = (base_vol * np.random.normal(1, 0.2, len(base_vol))).astype(int)
            social_df['reddit_volume'] = (base_vol * 0.5 * np.random.normal(1, 0.2, len(base_vol))).astype(int)
            social_df['total_social_volume'] = social_df['twitter_volume'] + social_df['reddit_volume']
            
            social_df['sentiment_label'] = pd.cut(
                social_df['sentiment_score'], 
                bins=[-np.inf, -0.6, -0.2, 0.2, 0.6, np.inf],
                labels=['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed']
            )

            print(f"Loaded Real Data: {len(market_df)} days from {start_date.date()} to {end_date.date()}")
            return market_df, fear_greed_df, social_df
            
        except FileNotFoundError:
            print("Real data files not found. Falling back to synthetic data...")
        except Exception as e:
            print(f"Error processing real data: {e}. Falling back to synthetic data...")
    
    market_df = loader.generate_synthetic_market_data(n_days)
    fear_greed_df = loader.generate_fear_greed_from_market(market_df)
    social_df = loader.generate_synthetic_social_volume(n_days)
    
    return market_df, fear_greed_df, social_df


if __name__ == "__main__":
    market_df, fear_greed_df, social_df = load_or_generate_data(n_days=500)
    
    print("Market Data Sample:")
    print(market_df.head())
    print(f"\nShape: {market_df.shape}")
    
    print("\n\nFear & Greed Index Sample:")
    print(fear_greed_df.head())
    
    print("\n\nSocial Volume Sample:")
    print(social_df.head())
