# Social Contagion in Cryptocurrency Markets
## Modeling FOMO (Fear of Missing Out) vs FUD (Fear, Uncertainty, Doubt)

This project models **Herding Behavior** in cryptocurrency markets, comparing two types of social contagion:

1. **Panic Buying (Bull Market)** - Driven by FOMO (Fear of Missing Out)
2. **Panic Selling (Bear Market)** - Driven by FUD (Fear, Uncertainty, Doubt)

Based on research from: *"Herding Behavior in Cryptocurrency Markets"*

## 🎯 Project Overview

The model analyzes whether individuals decide to "hold" or "panic trade" based on:

1. **Social Volume**: The intensity of discussion on Twitter/Reddit, potentially predicting Bull vs Bear markets
2. **Emotional Thresholds**: Using the "Fear & Greed Index" to identify tipping points where rational trading collapses into herd behavior

## 📁 Project Structure

```
social/
├── data/
│   ├── btc_prices.csv           # Bitcoin price history
│   └── fear_greed_index.json    # Fear & Greed Index data
├── src/
│   ├── data_loader.py           # Data loading and synthetic generation
│   ├── herding_model.py         # Agent-based herding simulation
│   ├── visualizations.py        # Visualization module
│   └── main.py                  # Main analysis script
├── outputs/                     # Generated visualizations and results
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## 🚀 Quick Start

### Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

### Running the Analysis

```bash
# Run with default settings (1000 agents, 500 days)
python src/main.py

# Custom configuration
python src/main.py --agents 2000 --days 365 --seed 123

# Use real data (if available)
python src/main.py --real-data

# Run without displaying plots
python src/main.py --no-show
```

### Command Line Options

| Option | Description | Default |
|--------|-------------|---------|
| `--agents, -a` | Number of trader agents | 1000 |
| `--days, -d` | Number of simulation days | 500 |
| `--seed, -s` | Random seed | 42 |
| `--output, -o` | Output directory | outputs |
| `--real-data` | Use real data files | False |
| `--no-show` | Don't display plots | False |
| `--no-save` | Don't save plots | False |

## 🧠 Model Architecture

### Agent-Based Model

Each trader agent has:
- **Fear Threshold**: Point at which they panic sell (FUD)
- **Greed Threshold**: Point at which they panic buy (FOMO)
- **Social Susceptibility**: How much they're influenced by others
- **Rationality**: Tendency for rational vs emotional decisions

### Social Network

- **Scale-free network** (Barabási-Albert model)
- Simulates realistic social media connections
- Some traders have disproportionate influence (influencers)

### Decision Mechanism

Agents decide to trade based on:
1. Current Fear & Greed Index value
2. Social media volume/pressure
3. Recent market returns
4. Behavior of connected neighbors (herding)

## 📊 Outputs

### Visualizations

1. **Market Overview** - Price, Fear & Greed, Social Volume over time
2. **Herding Dynamics** - Agent state distribution and herding index
3. **Threshold Analysis** - Tipping points for FOMO/FUD behavior
4. **Cascade Events** - Major herding events identified
5. **Regime Comparison** - Bull vs Bear market behavior
6. **Agent Distribution** - Population characteristics
7. **Summary Dashboard** - Comprehensive overview

### Data Files

- `simulation_results.csv` - Full simulation time series
- `cascade_events.csv` - Identified cascade events
- `summary_statistics.json` - Key metrics and findings

## 📈 Key Findings

The model demonstrates:

1. **FOMO Dynamics**: Panic buying accelerates when Fear & Greed Index > 70
2. **FUD Dynamics**: Panic selling accelerates when Fear & Greed Index < 30
3. **Tipping Points**: Sentiment extremes predict herding behavior
4. **Social Amplification**: High social volume amplifies both FOMO and FUD
5. **Network Effects**: Influencers can trigger cascade events

## 🔬 Methodology

### Fear & Greed Index Interpretation

| Value | Classification | Typical Behavior |
|-------|---------------|------------------|
| 0-25 | Extreme Fear | High FUD, panic selling |
| 25-45 | Fear | Elevated FUD |
| 45-55 | Neutral | Balanced trading |
| 55-75 | Greed | Elevated FOMO |
| 75-100 | Extreme Greed | High FOMO, panic buying |

### Herding Index

The **Herding Index** measures the percentage of agents engaged in panic trading:

```
Herding Index = (Panic Buyers + Panic Sellers) / Total Agents × 100%
```

A high herding index (>30%) indicates a potential cascade event.

## 📚 References

- *Herding Behavior in Cryptocurrency Markets* - Research paper
- Fear & Greed Index - Alternative.me
- Barabási-Albert Model - Scale-free network generation

## 📝 License

This project is for educational and research purposes.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.
