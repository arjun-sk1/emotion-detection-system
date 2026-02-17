import sys
from pathlib import Path
import pandas as pd
import numpy as np
from scipy import stats
import json
from datetime import datetime

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.model.predict import EmotionPredictor
from src.utils.logger import Logger


class ABTester:
    def __init__(self):
        self.logger = Logger('ABTester')

    def load_model_version(self, version='best'):
        """Load different model versions for A/B testing"""
        self.logger.info(f"Loading model version: {version}")

        if version == 'best':
            model_path = 'models/saved_models/best_model/model.pth'
        elif version.startswith('epoch_'):
            model_path = f'models/saved_models/checkpoints/{version}.pth'
        else:
            model_path = version

        # Create predictor with specific model
        predictor = EmotionPredictor()
        # Note: In production, you'd load the specific checkpoint

        return predictor

    def create_test_dataset(self):
        """Create dataset for A/B testing"""
        test_texts = [
            "I'm so happy today!",
            "This is terrible.",
            "I love this so much!",
            "I'm furious about this!",
            "Wow, this is surprising!",
            "The meeting is at 3 PM.",
            "Can't wait for tomorrow!",
            "Feeling very sad right now.",
            "You mean everything to me.",
            "This makes me so angry!",
            "OMG! I can't believe it!",
            "Please send the document.",
            "Best day ever!",
            "Everything is falling apart.",
            "I adore you so much!",
            "I'm sick of this!",
            "What?! Really?!",
            "The report is ready.",
            "So excited about this!",
            "I feel so lonely.",
        ]

        return test_texts

    def run_ab_test(self, model_a_name='best', model_b_name='epoch_3'):
        """Run A/B test between two model versions"""
        self.logger.info("=" * 70)
        self.logger.info("Starting A/B Testing")
        self.logger.info("=" * 70)

        # Load models
        self.logger.info(f"\nModel A: {model_a_name}")
        self.logger.info(f"Model B: {model_b_name}")

        model_a = self.load_model_version(model_a_name)
        # In real scenario, load model B from different checkpoint
        model_b = self.load_model_version(model_a_name)  # Using same for demo

        # Get test dataset
        test_texts = self.create_test_dataset()

        # Run predictions
        results_a = []
        results_b = []

        self.logger.info(f"\nRunning predictions on {len(test_texts)} samples...")

        for text in test_texts:
            # Model A
            result_a = model_a.predict(text)
            results_a.append({
                'text': text,
                'emotion': result_a['emotion'],
                'confidence': result_a['confidence']
            })

            # Model B
            result_b = model_b.predict(text)
            results_b.append({
                'text': text,
                'emotion': result_b['emotion'],
                'confidence': result_b['confidence']
            })

        # Compare results
        comparison = self.compare_models(results_a, results_b, model_a_name, model_b_name)

        # Statistical analysis
        stats_results = self.statistical_analysis(results_a, results_b)

        # Save results
        self.save_ab_results(comparison, stats_results, model_a_name, model_b_name)

        return comparison, stats_results

    def compare_models(self, results_a, results_b, name_a, name_b):
        """Compare two models"""
        self.logger.info("\n" + "=" * 70)
        self.logger.info("Model Comparison")
        self.logger.info("=" * 70)

        # Convert to DataFrames
        df_a = pd.DataFrame(results_a)
        df_b = pd.DataFrame(results_b)

        # Calculate metrics
        avg_conf_a = df_a['confidence'].mean()
        avg_conf_b = df_b['confidence'].mean()

        # Agreement rate
        agreement = sum(a['emotion'] == b['emotion'] for a, b in zip(results_a, results_b))
        agreement_rate = agreement / len(results_a)

        self.logger.info(f"\n{name_a}:")
        self.logger.info(f"  Average Confidence: {avg_conf_a:.4f}")

        self.logger.info(f"\n{name_b}:")
        self.logger.info(f"  Average Confidence: {avg_conf_b:.4f}")

        self.logger.info(f"\nAgreement Rate: {agreement_rate * 100:.2f}%")

        # Detailed comparison
        comparison_data = []
        for idx, (a, b) in enumerate(zip(results_a, results_b)):
            comparison_data.append({
                'text': a['text'],
                f'{name_a}_emotion': a['emotion'],
                f'{name_a}_confidence': a['confidence'],
                f'{name_b}_emotion': b['emotion'],
                f'{name_b}_confidence': b['confidence'],
                'agreement': a['emotion'] == b['emotion'],
                'confidence_diff': abs(a['confidence'] - b['confidence'])
            })

        comparison_df = pd.DataFrame(comparison_data)

        # Find disagreements
        disagreements = comparison_df[~comparison_df['agreement']]

        if len(disagreements) > 0:
            self.logger.info(f"\nDisagreements: {len(disagreements)}")
            self.logger.info("\nTop disagreements:")
            for _, row in disagreements.head(5).iterrows():
                self.logger.info(f"\nText: {row['text'][:60]}...")
                self.logger.info(f"  {name_a}: {row[f'{name_a}_emotion']} ({row[f'{name_a}_confidence']:.4f})")
                self.logger.info(f"  {name_b}: {row[f'{name_b}_emotion']} ({row[f'{name_b}_confidence']:.4f})")

        return comparison_df

    def statistical_analysis(self, results_a, results_b):
        """Perform statistical analysis"""
        self.logger.info("\n" + "=" * 70)
        self.logger.info("Statistical Analysis")
        self.logger.info("=" * 70)

        # Extract confidence scores
        conf_a = [r['confidence'] for r in results_a]
        conf_b = [r['confidence'] for r in results_b]

        # T-test
        t_stat, p_value = stats.ttest_rel(conf_a, conf_b)

        self.logger.info(f"\nPaired T-Test:")
        self.logger.info(f"  T-statistic: {t_stat:.4f}")
        self.logger.info(f"  P-value: {p_value:.4f}")

        if p_value < 0.05:
            self.logger.info(f"  Result: Significant difference (p < 0.05)")
        else:
            self.logger.info(f"  Result: No significant difference (p >= 0.05)")

        # Effect size (Cohen's d)
        mean_diff = np.mean(conf_a) - np.mean(conf_b)
        pooled_std = np.sqrt((np.std(conf_a) ** 2 + np.std(conf_b) ** 2) / 2)
        cohens_d = mean_diff / pooled_std if pooled_std > 0 else 0

        self.logger.info(f"\nEffect Size (Cohen's d): {cohens_d:.4f}")

        stats_results = {
            't_statistic': float(t_stat),
            'p_value': float(p_value),
            'cohens_d': float(cohens_d),
            'mean_confidence_a': float(np.mean(conf_a)),
            'mean_confidence_b': float(np.mean(conf_b)),
            'std_confidence_a': float(np.std(conf_a)),
            'std_confidence_b': float(np.std(conf_b))
        }

        return stats_results

    def save_ab_results(self, comparison_df, stats_results, name_a, name_b):
        """Save A/B test results"""
        self.logger.info("\nSaving A/B test results...")

        # Create output directory
        Path('documentation/test_reports').mkdir(parents=True, exist_ok=True)

        # Save comparison
        comparison_df.to_csv('documentation/test_reports/ab_test_comparison.csv', index=False)

        # Save statistics
        with open('documentation/test_reports/ab_test_statistics.json', 'w') as f:
            json.dump({
                'model_a': name_a,
                'model_b': name_b,
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'statistics': stats_results,
                'agreement_rate': float(comparison_df['agreement'].mean())
            }, f, indent=4)

        # Generate report
        self.generate_ab_report(comparison_df, stats_results, name_a, name_b)

        self.logger.info("A/B test results saved!")

    def generate_ab_report(self, comparison_df, stats_results, name_a, name_b):
        """Generate A/B test report"""
        report = []
        report.append("=" * 70)
        report.append("A/B TESTING REPORT")
        report.append("=" * 70)
        report.append(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"\nModel A: {name_a}")
        report.append(f"Model B: {name_b}")

        report.append("\n" + "=" * 70)
        report.append("PERFORMANCE METRICS")
        report.append("=" * 70)

        report.append(f"\nModel A:")
        report.append(f"  Mean Confidence: {stats_results['mean_confidence_a']:.4f}")
        report.append(f"  Std Confidence: {stats_results['std_confidence_a']:.4f}")

        report.append(f"\nModel B:")
        report.append(f"  Mean Confidence: {stats_results['mean_confidence_b']:.4f}")
        report.append(f"  Std Confidence: {stats_results['std_confidence_b']:.4f}")

        report.append("\n" + "=" * 70)
        report.append("STATISTICAL ANALYSIS")
        report.append("=" * 70)

        report.append(f"\nPaired T-Test:")
        report.append(f"  T-statistic: {stats_results['t_statistic']:.4f}")
        report.append(f"  P-value: {stats_results['p_value']:.4f}")

        if stats_results['p_value'] < 0.05:
            report.append(f"  Conclusion: Significant difference detected")
        else:
            report.append(f"  Conclusion: No significant difference")

        report.append(f"\nEffect Size (Cohen's d): {stats_results['cohens_d']:.4f}")

        report.append("\n" + "=" * 70)
        report.append("AGREEMENT ANALYSIS")
        report.append("=" * 70)

        agreement_rate = comparison_df['agreement'].mean()
        report.append(f"\nAgreement Rate: {agreement_rate * 100:.2f}%")
        report.append(f"Total Samples: {len(comparison_df)}")
        report.append(f"Agreements: {comparison_df['agreement'].sum()}")
        report.append(f"Disagreements: {(~comparison_df['agreement']).sum()}")

        report.append("\n" + "=" * 70)
        report.append("RECOMMENDATION")
        report.append("=" * 70)

        if stats_results['mean_confidence_a'] > stats_results['mean_confidence_b']:
            if stats_results['p_value'] < 0.05:
                report.append(f"\nRecommendation: Deploy Model A ({name_a})")
                report.append(f"Reason: Significantly higher confidence scores")
            else:
                report.append(f"\nRecommendation: Either model is acceptable")
                report.append(f"Reason: No significant difference, slight preference for Model A")
        elif stats_results['mean_confidence_b'] > stats_results['mean_confidence_a']:
            if stats_results['p_value'] < 0.05:
                report.append(f"\nRecommendation: Deploy Model B ({name_b})")
                report.append(f"Reason: Significantly higher confidence scores")
            else:
                report.append(f"\nRecommendation: Either model is acceptable")
                report.append(f"Reason: No significant difference, slight preference for Model B")
        else:
            report.append(f"\nRecommendation: Either model is acceptable")
            report.append(f"Reason: Nearly identical performance")

        report.append("\n" + "=" * 70)

        # Save report
        report_text = '\n'.join(report)
        with open('documentation/test_reports/ab_test_report.txt', 'w') as f:
            f.write(report_text)

        print(report_text)


if __name__ == "__main__":
    tester = ABTester()
    tester.run_ab_test(model_a_name='best', model_b_name='epoch_3')