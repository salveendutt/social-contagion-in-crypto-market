import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import seaborn as sns
from typing import Optional, Tuple, Dict
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


class HerdingVisualizer:
    def __init__(self, figsize: Tuple[int, int] = (14, 8)):
        self.figsize = figsize
        self.colors = {
            'fomo': '#2ecc71',
            'fud': '#e74c3c',
            'neutral': '#3498db',
            'greed': '#f39c12',
            'fear': '#9b59b6',
            'holding': '#95a5a6'
        }
    
    def plot_market_overview(self, 
                             market_df: pd.DataFrame,
                             fear_greed_df: pd.DataFrame,
                             social_df: pd.DataFrame,
                             save_path: Optional[str] = None) -> plt.Figure:
        fig, axes = plt.subplots(4, 1, figsize=(self.figsize[0], 12), sharex=True)
        
        dates = market_df['date'] if 'date' in market_df.columns else market_df.index
        ax1 = axes[0]
        ax1.plot(dates, market_df['price'], color='#2c3e50', linewidth=1.5)
        ax1.fill_between(dates, market_df['price'], alpha=0.3, color='#3498db')
        ax1.set_ylabel('BTC Price ($)', fontsize=11)
        ax1.set_title('Market Overview: Price, Sentiment & Social Activity', fontsize=14, fontweight='bold')
        ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
        
        if 'regime' in market_df.columns:
            for i in range(len(market_df) - 1):
                if market_df['regime'].iloc[i] == 1:
                    ax1.axvspan(dates.iloc[i], dates.iloc[i+1], alpha=0.1, color='green')
                else:
                    ax1.axvspan(dates.iloc[i], dates.iloc[i+1], alpha=0.1, color='red')
        
        ax2 = axes[1]
        fg_values = fear_greed_df['fear_greed_value']
        fg_dates = fear_greed_df['date'] if 'date' in fear_greed_df.columns else dates[:len(fg_values)]
        
        ax2.fill_between(fg_dates, 0, fg_values, 
                        where=(fg_values <= 25), color='#8e44ad', alpha=0.7, label='Extreme Fear')
        ax2.fill_between(fg_dates, 0, fg_values,
                        where=((fg_values > 25) & (fg_values <= 45)), color='#e74c3c', alpha=0.7, label='Fear')
        ax2.fill_between(fg_dates, 0, fg_values,
                        where=((fg_values > 45) & (fg_values <= 55)), color='#f39c12', alpha=0.7, label='Neutral')
        ax2.fill_between(fg_dates, 0, fg_values,
                        where=((fg_values > 55) & (fg_values <= 75)), color='#27ae60', alpha=0.7, label='Greed')
        ax2.fill_between(fg_dates, 0, fg_values,
                        where=(fg_values > 75), color='#16a085', alpha=0.7, label='Extreme Greed')
        
        ax2.axhline(y=50, color='black', linestyle='--', alpha=0.5)
        ax2.axhline(y=25, color='red', linestyle=':', alpha=0.5)
        ax2.axhline(y=75, color='green', linestyle=':', alpha=0.5)
        ax2.set_ylabel('Fear & Greed Index', fontsize=11)
        ax2.set_ylim(0, 100)
        ax2.legend(loc='upper right', ncol=5, fontsize=8)
        
        ax3 = axes[2]
        social_dates = social_df['date'] if 'date' in social_df.columns else dates[:len(social_df)]
        ax3.bar(social_dates, social_df['twitter_volume'], alpha=0.7, 
               label='Twitter', color='#1DA1F2', width=1)
        ax3.bar(social_dates, social_df['reddit_volume'], alpha=0.7,
               label='Reddit', color='#FF4500', width=1, bottom=social_df['twitter_volume'])
        ax3.set_ylabel('Social Volume', fontsize=11)
        ax3.legend(loc='upper right')
        
        ax4 = axes[3]
        sentiment = social_df['sentiment_score']
        colors = ['#e74c3c' if s < 0 else '#2ecc71' for s in sentiment]
        ax4.bar(social_dates, sentiment, color=colors, alpha=0.7, width=1)
        ax4.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        ax4.set_ylabel('Sentiment Score', fontsize=11)
        ax4.set_xlabel('Date', fontsize=11)
        ax4.set_ylim(-1, 1)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def plot_herding_dynamics(self,
                              simulation_results: pd.DataFrame,
                              save_path: Optional[str] = None) -> plt.Figure:
        fig, axes = plt.subplots(3, 1, figsize=(self.figsize[0], 10), sharex=True)
        
        steps = simulation_results['step']
        
        ax1 = axes[0]
        ax1.stackplot(steps,
                     simulation_results['holding'] / simulation_results['holding'].iloc[0] * 100 if simulation_results['holding'].iloc[0] > 0 else simulation_results['holding'],
                     simulation_results['panic_buy_pct'],
                     simulation_results['panic_sell_pct'],
                     labels=['Holding', 'Panic Buy (FOMO)', 'Panic Sell (FUD)'],
                     colors=[self.colors['holding'], self.colors['fomo'], self.colors['fud']],
                     alpha=0.8)
        ax1.set_ylabel('Agent Distribution (%)', fontsize=11)
        ax1.set_title('Social Contagion Dynamics: FOMO vs FUD', fontsize=14, fontweight='bold')
        ax1.legend(loc='upper right')
        ax1.set_ylim(0, 100)
        
        ax2 = axes[1]
        ax2.fill_between(steps, simulation_results['herding_index'], 
                        alpha=0.4, color='purple', label='Herding Index')
        ax2.plot(steps, simulation_results['herding_index'], 
                color='purple', linewidth=2)
        ax2.set_ylabel('Herding Index (%)', fontsize=11, color='purple')
        ax2.tick_params(axis='y', labelcolor='purple')
        
        ax2_twin = ax2.twinx()
        ax2_twin.plot(steps, simulation_results['fear_greed'], 
                     color='orange', linewidth=1.5, alpha=0.7, label='Fear & Greed')
        ax2_twin.set_ylabel('Fear & Greed Index', fontsize=11, color='orange')
        ax2_twin.tick_params(axis='y', labelcolor='orange')
        ax2_twin.set_ylim(0, 100)
        
        lines1, labels1 = ax2.get_legend_handles_labels()
        lines2, labels2 = ax2_twin.get_legend_handles_labels()
        ax2.legend(lines1 + lines2, labels1 + labels2, loc='upper right')
        
        ax3 = axes[2]
        ax3.plot(steps, simulation_results['panic_buy_pct'], 
                color=self.colors['fomo'], linewidth=2, label='FOMO (Panic Buy)')
        ax3.plot(steps, simulation_results['panic_sell_pct'],
                color=self.colors['fud'], linewidth=2, label='FUD (Panic Sell)')
        ax3.fill_between(steps, simulation_results['panic_buy_pct'], 
                        alpha=0.2, color=self.colors['fomo'])
        ax3.fill_between(steps, simulation_results['panic_sell_pct'],
                        alpha=0.2, color=self.colors['fud'])
        ax3.set_ylabel('Panic Trading (%)', fontsize=11)
        ax3.set_xlabel('Time Step', fontsize=11)
        ax3.legend(loc='upper right')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def plot_threshold_analysis(self,
                                simulation_results: pd.DataFrame,
                                save_path: Optional[str] = None) -> plt.Figure:
        fig, axes = plt.subplots(2, 2, figsize=self.figsize)
        
        df = simulation_results
        
        ax1 = axes[0, 0]
        scatter = ax1.scatter(df['fear_greed'], df['herding_index'],
                             c=df['social_pressure'], cmap='RdYlGn',
                             alpha=0.6, s=30)
        ax1.set_xlabel('Fear & Greed Index', fontsize=11)
        ax1.set_ylabel('Herding Index (%)', fontsize=11)
        ax1.set_title('Herding vs Market Sentiment', fontsize=12, fontweight='bold')
        plt.colorbar(scatter, ax=ax1, label='Social Pressure')
        
        z = np.polyfit(df['fear_greed'], df['herding_index'], 2)
        p = np.poly1d(z)
        x_line = np.linspace(df['fear_greed'].min(), df['fear_greed'].max(), 100)
        ax1.plot(x_line, p(x_line), 'r--', linewidth=2, label='Trend')
        
        ax2 = axes[0, 1]
        df['fg_bin'] = pd.cut(df['fear_greed'], bins=[0, 25, 45, 55, 75, 100],
                              labels=['Extreme\nFear', 'Fear', 'Neutral', 'Greed', 'Extreme\nGreed'])
        
        grouped = df.groupby('fg_bin', observed=True).agg({
            'panic_buy_pct': 'mean',
            'panic_sell_pct': 'mean'
        }).reset_index()
        
        x = np.arange(len(grouped))
        width = 0.35
        
        ax2.bar(x - width/2, grouped['panic_buy_pct'], width, 
               label='FOMO', color=self.colors['fomo'], alpha=0.8)
        ax2.bar(x + width/2, grouped['panic_sell_pct'], width,
               label='FUD', color=self.colors['fud'], alpha=0.8)
        ax2.set_xticks(x)
        ax2.set_xticklabels(grouped['fg_bin'])
        ax2.set_ylabel('Average Panic Trading (%)', fontsize=11)
        ax2.set_title('FOMO vs FUD by Market Sentiment', fontsize=12, fontweight='bold')
        ax2.legend()
        
        ax3 = axes[1, 0]
        
        df['fg_quantile'] = pd.qcut(df['fear_greed'], q=10, labels=False, duplicates='drop')
        df['social_quantile'] = pd.qcut(df['social_pressure'], q=10, labels=False, duplicates='drop')
        
        heatmap_data = df.pivot_table(
            values='herding_index',
            index='social_quantile',
            columns='fg_quantile',
            aggfunc='mean'
        )
        
        sns.heatmap(heatmap_data, ax=ax3, cmap='YlOrRd', 
                   cbar_kws={'label': 'Herding Index (%)'},
                   annot=True, fmt='.1f', annot_kws={'size': 8})
        ax3.set_xlabel('Fear & Greed Quantile', fontsize=11)
        ax3.set_ylabel('Social Pressure Quantile', fontsize=11)
        ax3.set_title('Herding Intensity Heatmap', fontsize=12, fontweight='bold')
        
        ax4 = axes[1, 1]
        
        extreme_fear = df[df['fear_greed'] <= 25]['herding_index']
        extreme_greed = df[df['fear_greed'] >= 75]['herding_index']
        neutral = df[(df['fear_greed'] > 40) & (df['fear_greed'] < 60)]['herding_index']
        
        data_to_plot = [extreme_fear, neutral, extreme_greed]
        labels_plot = ['Extreme Fear\n(FUD Zone)', 'Neutral', 'Extreme Greed\n(FOMO Zone)']
        
        bp = ax4.boxplot(data_to_plot, labels=labels_plot, patch_artist=True)
        colors_box = [self.colors['fud'], self.colors['neutral'], self.colors['fomo']]
        for patch, color in zip(bp['boxes'], colors_box):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        ax4.set_ylabel('Herding Index (%)', fontsize=11)
        ax4.set_title('Herding Distribution by Market Regime', fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def plot_cascade_events(self,
                            simulation_results: pd.DataFrame,
                            cascade_events: pd.DataFrame,
                            save_path: Optional[str] = None) -> plt.Figure:
        fig, ax = plt.subplots(figsize=self.figsize)
        
        steps = simulation_results['step']
        
        ax.fill_between(steps, simulation_results['herding_index'],
                       alpha=0.3, color='gray')
        ax.plot(steps, simulation_results['herding_index'],
               color='gray', linewidth=1, alpha=0.5)
        
        if len(cascade_events) > 0:
            fomo_cascades = cascade_events[cascade_events['cascade_type'] == 'FOMO']
            fud_cascades = cascade_events[cascade_events['cascade_type'] == 'FUD']
            
            ax.scatter(fomo_cascades['step'], fomo_cascades['herding_index'],
                      c=self.colors['fomo'], s=100, marker='^', 
                      label=f'FOMO Cascades (n={len(fomo_cascades)})', zorder=5)
            ax.scatter(fud_cascades['step'], fud_cascades['herding_index'],
                      c=self.colors['fud'], s=100, marker='v',
                      label=f'FUD Cascades (n={len(fud_cascades)})', zorder=5)
        
        ax.axhline(y=30, color='red', linestyle='--', alpha=0.5, label='Cascade Threshold')
        ax.set_xlabel('Time Step', fontsize=11)
        ax.set_ylabel('Herding Index (%)', fontsize=11)
        ax.set_title('Cascade Events: FOMO vs FUD Contagion', fontsize=14, fontweight='bold')
        ax.legend(loc='upper right')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def plot_regime_comparison(self,
                               comparison_results: Dict,
                               save_path: Optional[str] = None) -> plt.Figure:
        fig, axes = plt.subplots(1, 2, figsize=self.figsize)
        
        bull = comparison_results['bull_market']
        bear = comparison_results['bear_market']
        
        ax1 = axes[0]
        metrics = ['avg_panic_buy', 'avg_panic_sell', 'avg_herding']
        x = np.arange(len(metrics))
        width = 0.35
        
        bull_values = [bull['avg_panic_buy'], bull['avg_panic_sell'], bull['avg_herding']]
        bear_values = [bear['avg_panic_buy'], bear['avg_panic_sell'], bear['avg_herding']]
        
        bars1 = ax1.bar(x - width/2, bull_values, width, label='Bull Market (FOMO)',
                       color=self.colors['fomo'], alpha=0.8)
        bars2 = ax1.bar(x + width/2, bear_values, width, label='Bear Market (FUD)',
                       color=self.colors['fud'], alpha=0.8)
        
        ax1.set_ylabel('Percentage (%)', fontsize=11)
        ax1.set_title('Herding Metrics: Bull vs Bear Markets', fontsize=12, fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels(['Avg Panic\nBuy', 'Avg Panic\nSell', 'Avg Herding\nIndex'])
        ax1.legend()
        
        for bar in bars1:
            height = bar.get_height()
            ax1.annotate(f'{height:.1f}%',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=9)
        for bar in bars2:
            height = bar.get_height()
            ax1.annotate(f'{height:.1f}%',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=9)
        
        ax2 = axes[1]
        
        comparison_data = {
            'Metric': ['Periods', 'FOMO Rate', 'FUD Rate', 'Herding'],
            'Bull Market': [bull['n_periods'], f"{bull['avg_panic_buy']:.1f}%", 
                          f"{bull['avg_panic_sell']:.1f}%", f"{bull['avg_herding']:.1f}%"],
            'Bear Market': [bear['n_periods'], f"{bear['avg_panic_buy']:.1f}%",
                          f"{bear['avg_panic_sell']:.1f}%", f"{bear['avg_herding']:.1f}%"]
        }
        
        ax2.axis('off')
        table = ax2.table(cellText=list(zip(comparison_data['Metric'],
                                            comparison_data['Bull Market'],
                                            comparison_data['Bear Market'])),
                         colLabels=['Metric', 'Bull Market', 'Bear Market'],
                         loc='center',
                         cellLoc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1.2, 1.8)
        
        for i in range(3):
            table[(0, i)].set_facecolor('#34495e')
            table[(0, i)].set_text_props(color='white', fontweight='bold')
        
        ax2.set_title('Regime Comparison Summary', fontsize=12, fontweight='bold', pad=20)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def plot_agent_distribution(self,
                                model,
                                save_path: Optional[str] = None) -> plt.Figure:
        fig, axes = plt.subplots(2, 2, figsize=self.figsize)
        
        fear_thresholds = [a.fear_threshold for a in model.agents]
        greed_thresholds = [a.greed_threshold for a in model.agents]
        social_susceptibility = [a.social_susceptibility for a in model.agents]
        rationality = [a.rationality for a in model.agents]
        
        ax1 = axes[0, 0]
        ax1.hist(fear_thresholds, bins=30, color=self.colors['fud'], alpha=0.7, edgecolor='black')
        ax1.set_xlabel('Fear Threshold', fontsize=11)
        ax1.set_ylabel('Count', fontsize=11)
        ax1.set_title('Fear Threshold Distribution\n(Lower = More Prone to FUD)', fontsize=11)
        ax1.axvline(x=np.mean(fear_thresholds), color='red', linestyle='--', label=f'Mean: {np.mean(fear_thresholds):.1f}')
        ax1.legend()
        
        ax2 = axes[0, 1]
        ax2.hist(greed_thresholds, bins=30, color=self.colors['fomo'], alpha=0.7, edgecolor='black')
        ax2.set_xlabel('Greed Threshold', fontsize=11)
        ax2.set_ylabel('Count', fontsize=11)
        ax2.set_title('Greed Threshold Distribution\n(Higher = More Prone to FOMO)', fontsize=11)
        ax2.axvline(x=np.mean(greed_thresholds), color='green', linestyle='--', label=f'Mean: {np.mean(greed_thresholds):.1f}')
        ax2.legend()
        
        ax3 = axes[1, 0]
        ax3.hist(social_susceptibility, bins=30, color=self.colors['neutral'], alpha=0.7, edgecolor='black')
        ax3.set_xlabel('Social Susceptibility', fontsize=11)
        ax3.set_ylabel('Count', fontsize=11)
        ax3.set_title('Social Susceptibility Distribution\n(Higher = More Influenced by Others)', fontsize=11)
        ax3.axvline(x=np.mean(social_susceptibility), color='blue', linestyle='--', label=f'Mean: {np.mean(social_susceptibility):.2f}')
        ax3.legend()
        
        ax4 = axes[1, 1]
        ax4.hist(rationality, bins=30, color='#9b59b6', alpha=0.7, edgecolor='black')
        ax4.set_xlabel('Rationality', fontsize=11)
        ax4.set_ylabel('Count', fontsize=11)
        ax4.set_title('Rationality Distribution\n(Higher = More Rational Decisions)', fontsize=11)
        ax4.axvline(x=np.mean(rationality), color='purple', linestyle='--', label=f'Mean: {np.mean(rationality):.2f}')
        ax4.legend()
        
        plt.suptitle('Agent Population Characteristics', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def create_summary_dashboard(self,
                                 market_df: pd.DataFrame,
                                 fear_greed_df: pd.DataFrame,
                                 simulation_results: pd.DataFrame,
                                 comparison_results: Dict,
                                 save_path: Optional[str] = None) -> plt.Figure:
        fig = plt.figure(figsize=(16, 12))
        
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        ax1 = fig.add_subplot(gs[0, :2])
        dates = market_df['date'] if 'date' in market_df.columns else range(len(market_df))
        ax1.plot(dates, market_df['price'], color='#2c3e50', linewidth=1.5)
        ax1.set_ylabel('Price ($)', fontsize=10)
        ax1.set_title('BTC Price Movement', fontsize=11, fontweight='bold')
        ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
        
        ax2 = fig.add_subplot(gs[0, 2])
        current_fg = fear_greed_df['fear_greed_value'].iloc[-1]
        colors_gauge = ['#8e44ad', '#e74c3c', '#f39c12', '#27ae60', '#16a085']
        ax2.pie([25, 20, 10, 20, 25], colors=colors_gauge, startangle=90,
               wedgeprops=dict(width=0.3))
        ax2.text(0, 0, f'{current_fg}', ha='center', va='center', fontsize=24, fontweight='bold')
        ax2.set_title('Current Fear & Greed', fontsize=11, fontweight='bold')
        
        ax3 = fig.add_subplot(gs[1, :])
        steps = simulation_results['step']
        ax3.fill_between(steps, simulation_results['panic_buy_pct'], 
                        alpha=0.5, color=self.colors['fomo'], label='FOMO')
        ax3.fill_between(steps, -simulation_results['panic_sell_pct'],
                        alpha=0.5, color=self.colors['fud'], label='FUD')
        ax3.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        ax3.set_xlabel('Time Step', fontsize=10)
        ax3.set_ylabel('Panic Trading (%)', fontsize=10)
        ax3.set_title('FOMO vs FUD Dynamics Over Time', fontsize=11, fontweight='bold')
        ax3.legend(loc='upper right')
        
        ax4 = fig.add_subplot(gs[2, 0])
        bull = comparison_results['bull_market']
        bear = comparison_results['bear_market']
        
        metrics = ['FOMO Rate', 'FUD Rate', 'Herding']
        bull_vals = [bull['avg_panic_buy'], bull['avg_panic_sell'], bull['avg_herding']]
        bear_vals = [bear['avg_panic_buy'], bear['avg_panic_sell'], bear['avg_herding']]
        
        x = np.arange(len(metrics))
        width = 0.35
        ax4.bar(x - width/2, bull_vals, width, label='Bull', color=self.colors['fomo'])
        ax4.bar(x + width/2, bear_vals, width, label='Bear', color=self.colors['fud'])
        ax4.set_xticks(x)
        ax4.set_xticklabels(metrics, fontsize=9)
        ax4.set_ylabel('Percentage (%)', fontsize=10)
        ax4.set_title('Bull vs Bear Comparison', fontsize=11, fontweight='bold')
        ax4.legend()
        
        ax5 = fig.add_subplot(gs[2, 1])
        corr_data = simulation_results[['fear_greed', 'social_pressure', 
                                        'panic_buy_pct', 'panic_sell_pct', 'herding_index']].corr()
        sns.heatmap(corr_data, ax=ax5, cmap='coolwarm', center=0,
                   annot=True, fmt='.2f', annot_kws={'size': 8},
                   xticklabels=['F&G', 'Social', 'FOMO', 'FUD', 'Herd'],
                   yticklabels=['F&G', 'Social', 'FOMO', 'FUD', 'Herd'])
        ax5.set_title('Correlation Matrix', fontsize=11, fontweight='bold')
        
        ax6 = fig.add_subplot(gs[2, 2])
        ax6.axis('off')
        
        stats_text = f"""
        KEY STATISTICS
        ══════════════════════
        
        Total Periods: {len(simulation_results)}
        
        Bull Market Periods: {bull['n_periods']}
        Bear Market Periods: {bear['n_periods']}
        
        Max FOMO Rate: {simulation_results['panic_buy_pct'].max():.1f}%
        Max FUD Rate: {simulation_results['panic_sell_pct'].max():.1f}%
        
        Avg Herding Index: {simulation_results['herding_index'].mean():.1f}%
        Max Herding Index: {simulation_results['herding_index'].max():.1f}%
        
        F&G → FOMO Corr: {simulation_results['fear_greed'].corr(simulation_results['panic_buy_pct']):.3f}
        F&G → FUD Corr: {simulation_results['fear_greed'].corr(simulation_results['panic_sell_pct']):.3f}
        """
        ax6.text(0.1, 0.5, stats_text, transform=ax6.transAxes, 
                fontsize=10, verticalalignment='center',
                fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.suptitle('Social Contagion in Cryptocurrency Markets: FOMO vs FUD Analysis', 
                    fontsize=14, fontweight='bold', y=0.98)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig


if __name__ == "__main__":
    import sys
    sys.path.append('src')
    from data_loader import load_or_generate_data
    from herding_model import HerdingModel, ComparativeAnalysis
    
    market_df, fear_greed_df, social_df = load_or_generate_data(n_days=365)
    
    model = HerdingModel(n_agents=500, seed=42)
    results = model.simulate(
        fear_greed_series=fear_greed_df['fear_greed_value'],
        social_volume_series=social_df['total_social_volume'],
        returns_series=market_df['returns']
    )
    
    viz = HerdingVisualizer()
    
    viz.plot_market_overview(market_df, fear_greed_df, social_df)
    plt.show()
    
    viz.plot_herding_dynamics(results)
    plt.show()
