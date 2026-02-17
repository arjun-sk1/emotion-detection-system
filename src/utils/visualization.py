import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import json


class Visualizer:
    def __init__(self, save_path='outputs/visualizations/'):
        self.save_path = save_path
        Path(save_path).mkdir(parents=True, exist_ok=True)
        sns.set_style('whitegrid')

    def plot_confusion_matrix(self, cm, classes, save_name='confusion_matrix.png'):
        """Plot confusion matrix"""
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=classes, yticklabels=classes,
                    cbar_kws={'label': 'Count'})
        plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        plt.savefig(f'{self.save_path}{save_name}', dpi=300, bbox_inches='tight')
        plt.close()

    def plot_training_curves(self, history, save_name='training_curves.png'):
        """Plot training and validation curves"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))

        # Loss curve
        axes[0].plot(history['train_loss'], label='Train Loss', linewidth=2)
        axes[0].plot(history['val_loss'], label='Validation Loss', linewidth=2)
        axes[0].set_xlabel('Epoch', fontsize=12)
        axes[0].set_ylabel('Loss', fontsize=12)
        axes[0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Accuracy curve
        axes[1].plot(history['train_acc'], label='Train Accuracy', linewidth=2)
        axes[1].plot(history['val_acc'], label='Validation Accuracy', linewidth=2)
        axes[1].set_xlabel('Epoch', fontsize=12)
        axes[1].set_ylabel('Accuracy', fontsize=12)
        axes[1].set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f'{self.save_path}{save_name}', dpi=300, bbox_inches='tight')
        plt.close()

    def plot_sentiment_distribution(self, labels, counts, save_name='sentiment_distribution.png'):
        """Plot sentiment distribution"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))

        # Bar chart
        colors = plt.cm.Set3(range(len(labels)))
        axes[0].bar(labels, counts, color=colors, edgecolor='black', linewidth=1.5)
        axes[0].set_xlabel('Emotion', fontsize=12)
        axes[0].set_ylabel('Count', fontsize=12)
        axes[0].set_title('Emotion Distribution (Bar Chart)', fontsize=14, fontweight='bold')
        axes[0].tick_params(axis='x', rotation=45)
        axes[0].grid(axis='y', alpha=0.3)

        # Pie chart
        axes[1].pie(counts, labels=labels, autopct='%1.1f%%', colors=colors,
                    startangle=90, textprops={'fontsize': 10})
        axes[1].set_title('Emotion Distribution (Pie Chart)', fontsize=14, fontweight='bold')

        plt.tight_layout()
        plt.savefig(f'{self.save_path}{save_name}', dpi=300, bbox_inches='tight')
        plt.close()

    def plot_metrics_comparison(self, metrics_dict, save_name='metrics_comparison.png'):
        """Plot comparison of different metrics"""
        metrics = list(metrics_dict.keys())
        values = list(metrics_dict.values())

        plt.figure(figsize=(10, 6))
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A']
        bars = plt.bar(metrics, values, color=colors, edgecolor='black', linewidth=1.5)

        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2., height,
                     f'{height:.4f}',
                     ha='center', va='bottom', fontsize=11, fontweight='bold')

        plt.xlabel('Metrics', fontsize=12)
        plt.ylabel('Score', fontsize=12)
        plt.title('Model Performance Metrics', fontsize=14, fontweight='bold')
        plt.ylim(0, 1.1)
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(f'{self.save_path}{save_name}', dpi=300, bbox_inches='tight')
        plt.close()

    def plot_cross_validation_results(self, cv_scores, save_name='cv_results.png'):
        """Plot cross-validation results"""
        folds = [f'Fold {i + 1}' for i in range(len(cv_scores))]

        plt.figure(figsize=(10, 6))
        plt.plot(folds, cv_scores, marker='o', linewidth=2, markersize=8, color='#FF6B6B')
        plt.axhline(y=np.mean(cv_scores), color='green', linestyle='--',
                    linewidth=2, label=f'Mean: {np.mean(cv_scores):.4f}')
        plt.xlabel('Fold', fontsize=12)
        plt.ylabel('Accuracy', fontsize=12)
        plt.title('Cross-Validation Results', fontsize=14, fontweight='bold')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f'{self.save_path}{save_name}', dpi=300, bbox_inches='tight')
        plt.close()

    def create_interactive_sentiment_chart(self, predictions_df):
        """Create interactive Plotly chart for Streamlit"""
        fig = px.bar(predictions_df, x='emotion', y='confidence',
                     color='emotion',
                     title='Emotion Confidence Scores',
                     labels={'confidence': 'Confidence Score', 'emotion': 'Emotion'},
                     color_discrete_sequence=px.colors.qualitative.Set3)

        fig.update_layout(showlegend=False, height=400)
        return fig

    def create_pie_chart(self, labels, values):
        """Create interactive pie chart for Streamlit"""
        fig = go.Figure(data=[go.Pie(labels=labels, values=values, hole=0.3)])
        fig.update_layout(title='Emotion Distribution', height=400)
        return fig

    def save_metrics_json(self, metrics, filename='evaluation_metrics.json'):
        """Save metrics to JSON file"""
        filepath = f'outputs/metrics/{filename}'
        Path('outputs/metrics').mkdir(parents=True, exist_ok=True)

        with open(filepath, 'w') as f:
            json.dump(metrics, f, indent=4)

        print(f"Metrics saved to {filepath}")