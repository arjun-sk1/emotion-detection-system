import torch
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
from torch.utils.data import DataLoader
from tqdm import tqdm
import json
from pathlib import Path
import pickle
from src.model.model_architecture import ModelBuilder
from src.model.train import EmotionDataset
from src.utils.logger import Logger
from src.utils.config import Config
from src.utils.visualization import Visualizer


class Evaluator:
    def __init__(self):
        self.config = Config()
        self.logger = Logger('Evaluator')
        self.visualizer = Visualizer()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_builder = ModelBuilder()

    def load_label_encoder(self):
        """Load label encoder"""
        with open('models/label_encoder.pkl', 'rb') as f:
            label_encoder = pickle.load(f)
        return label_encoder

    def load_test_data(self):
        """Load test dataset"""
        self.logger.info("Loading test data...")
        test_df = pd.read_csv('data/processed/test.csv')
        self.logger.info(f"Test samples: {len(test_df)}")
        return test_df

    def create_data_loader(self, df, tokenizer, batch_size=16):
        """Create data loader for evaluation"""
        dataset = EmotionDataset(
            texts=df['cleaned_text'].values,
            labels=df['label'].values,
            tokenizer=tokenizer,
            max_length=self.config.get('model.max_length', 128)
        )
        return DataLoader(dataset, batch_size=batch_size, shuffle=False)

    def get_predictions(self, model, data_loader):
        """Get predictions from model"""
        model.eval()
        predictions = []
        true_labels = []
        prediction_probs = []

        with torch.no_grad():
            for batch in tqdm(data_loader, desc='Predicting'):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)

                outputs = model(input_ids=input_ids, attention_mask=attention_mask)

                # Get probabilities
                probs = torch.softmax(outputs, dim=1)

                # Get predictions
                _, preds = torch.max(outputs, dim=1)

                predictions.extend(preds.cpu().numpy())
                true_labels.extend(labels.cpu().numpy())
                prediction_probs.extend(probs.cpu().numpy())

        return np.array(predictions), np.array(true_labels), np.array(prediction_probs)

    def calculate_metrics(self, true_labels, predictions):
        """Calculate evaluation metrics"""
        self.logger.info("Calculating metrics...")

        # Accuracy
        accuracy = accuracy_score(true_labels, predictions)

        # Precision, Recall, F1-score
        precision, recall, f1, support = precision_recall_fscore_support(
            true_labels, predictions, average='weighted'
        )

        # Per-class metrics
        precision_per_class, recall_per_class, f1_per_class, support_per_class = precision_recall_fscore_support(
            true_labels, predictions, average=None
        )

        metrics = {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'precision_per_class': precision_per_class.tolist(),
            'recall_per_class': recall_per_class.tolist(),
            'f1_per_class': f1_per_class.tolist(),
            'support_per_class': support_per_class.tolist()
        }

        return metrics

    def generate_classification_report(self, true_labels, predictions, label_encoder):
        """Generate detailed classification report"""
        self.logger.info("Generating classification report...")

        # Get class names
        class_names = label_encoder.classes_

        # Generate report
        report = classification_report(
            true_labels, predictions,
            target_names=class_names,
            digits=4
        )

        self.logger.info(f"\nClassification Report:\n{report}")

        # Save report
        with open('outputs/metrics/classification_report.txt', 'w') as f:
            f.write(report)

        return report

    def generate_confusion_matrix(self, true_labels, predictions, label_encoder):
        """Generate and visualize confusion matrix"""
        self.logger.info("Generating confusion matrix...")

        # Calculate confusion matrix
        cm = confusion_matrix(true_labels, predictions)

        # Get class names
        class_names = label_encoder.classes_

        # Visualize
        self.visualizer.plot_confusion_matrix(cm, class_names)

        self.logger.info("Confusion matrix saved")

        return cm

    def analyze_complex_scenarios(self, test_df, predictions, true_labels):
        """Analyze model performance on complex scenarios"""
        self.logger.info("Analyzing complex scenarios...")

        test_df['predictions'] = predictions
        test_df['correct'] = predictions == true_labels

        # Identify complex scenarios
        complex_keywords = {
            'sarcasm': ['great', 'perfect', 'wonderful', 'not'],
            'negation': ['not', 'never', 'no', 'neither', 'nobody', 'nothing'],
            'abbreviation': ['omg', 'lol', 'btw', 'idk', 'u', 'r', '2', '4']
        }

        results = {}

        for scenario, keywords in complex_keywords.items():
            # Find samples with these keywords
            mask = test_df['text'].str.lower().str.contains('|'.join(keywords), na=False)
            scenario_samples = test_df[mask]

            if len(scenario_samples) > 0:
                accuracy = scenario_samples['correct'].mean()
                results[scenario] = {
                    'count': len(scenario_samples),
                    'accuracy': float(accuracy)
                }
                self.logger.info(f"{scenario.capitalize()}: {len(scenario_samples)} samples, Accuracy: {accuracy:.4f}")
            else:
                results[scenario] = {
                    'count': 0,
                    'accuracy': 0.0
                }

        return results

    def analyze_misclassifications(self, test_df, predictions, true_labels, label_encoder, top_n=10):
        """Analyze top misclassifications"""
        self.logger.info("Analyzing misclassifications...")

        test_df['predictions'] = predictions
        test_df['true_labels'] = true_labels
        test_df['correct'] = predictions == true_labels

        # Get misclassified samples
        misclassified = test_df[~test_df['correct']]

        if len(misclassified) > 0:
            self.logger.info(f"\nTotal misclassifications: {len(misclassified)}")
            self.logger.info(f"Misclassification rate: {len(misclassified) / len(test_df) * 100:.2f}%")

            # Show top N misclassifications
            self.logger.info(f"\nTop {top_n} misclassifications:")

            for idx, row in misclassified.head(top_n).iterrows():
                true_emotion = label_encoder.inverse_transform([row['true_labels']])[0]
                pred_emotion = label_encoder.inverse_transform([row['predictions']])[0]

                self.logger.info(f"\nText: {row['text'][:100]}...")
                self.logger.info(f"True: {true_emotion}, Predicted: {pred_emotion}")

            # Save misclassifications
            misclassified_report = misclassified[['text', 'emotion', 'predictions']].copy()
            misclassified_report['predicted_emotion'] = label_encoder.inverse_transform(
                misclassified_report['predictions'])
            misclassified_report.to_csv('outputs/metrics/misclassifications.csv', index=False)

            self.logger.info("\nMisclassifications saved to outputs/metrics/misclassifications.csv")
        else:
            self.logger.info("No misclassifications found!")

        return misclassified

    def calculate_confidence_scores(self, prediction_probs, predictions):
        """Calculate confidence scores for predictions"""
        confidence_scores = []

        for prob, pred in zip(prediction_probs, predictions):
            confidence_scores.append(prob[pred])

        avg_confidence = np.mean(confidence_scores)

        self.logger.info(f"Average confidence score: {avg_confidence:.4f}")

        return confidence_scores, avg_confidence

    def evaluate_per_emotion(self, test_df, predictions, true_labels, label_encoder):
        """Evaluate performance per emotion"""
        self.logger.info("\nPer-Emotion Performance:")

        test_df['predictions'] = predictions
        test_df['true_labels'] = true_labels

        per_emotion_results = {}

        for emotion in label_encoder.classes_:
            label_idx = label_encoder.transform([emotion])[0]

            # Get samples for this emotion
            emotion_mask = test_df['true_labels'] == label_idx
            emotion_samples = test_df[emotion_mask]

            if len(emotion_samples) > 0:
                # Calculate accuracy for this emotion
                correct = (emotion_samples['predictions'] == emotion_samples['true_labels']).sum()
                accuracy = correct / len(emotion_samples)

                per_emotion_results[emotion] = {
                    'total_samples': len(emotion_samples),
                    'correct_predictions': int(correct),
                    'accuracy': float(accuracy)
                }

                self.logger.info(f"{emotion}: {len(emotion_samples)} samples, Accuracy: {accuracy:.4f}")

        return per_emotion_results

    def save_evaluation_results(self, metrics, complex_results, per_emotion_results, avg_confidence):
        """Save all evaluation results"""
        self.logger.info("Saving evaluation results...")

        results = {
            'overall_metrics': metrics,
            'complex_scenarios': complex_results,
            'per_emotion_performance': per_emotion_results,
            'average_confidence': float(avg_confidence)
        }

        # Save to JSON
        with open('outputs/metrics/evaluation_results.json', 'w') as f:
            json.dump(results, f, indent=4)

        # Visualize metrics
        metrics_dict = {
            'Accuracy': metrics['accuracy'],
            'Precision': metrics['precision'],
            'Recall': metrics['recall'],
            'F1-Score': metrics['f1_score']
        }
        self.visualizer.plot_metrics_comparison(metrics_dict)

        self.logger.info("Evaluation results saved")

    def run(self):
        """Run complete evaluation pipeline"""
        self.logger.info("=" * 50)
        self.logger.info("Starting Model Evaluation")
        self.logger.info("=" * 50)

        # Load label encoder
        label_encoder = self.load_label_encoder()

        # Load test data
        test_df = self.load_test_data()

        # Load tokenizer
        tokenizer = self.model_builder.load_tokenizer()

        # Create data loader
        test_loader = self.create_data_loader(test_df, tokenizer)

        # Load model
        model_path = 'models/saved_models/best_model/model.pth'
        model = self.model_builder.load_model(model_path)

        # Get predictions
        predictions, true_labels, prediction_probs = self.get_predictions(model, test_loader)

        # Calculate metrics
        metrics = self.calculate_metrics(true_labels, predictions)

        # Log overall metrics
        self.logger.info("\n" + "=" * 50)
        self.logger.info("Overall Performance Metrics:")
        self.logger.info(f"Accuracy: {metrics['accuracy']:.4f}")
        self.logger.info(f"Precision: {metrics['precision']:.4f}")
        self.logger.info(f"Recall: {metrics['recall']:.4f}")
        self.logger.info(f"F1-Score: {metrics['f1_score']:.4f}")
        self.logger.info("=" * 50)

        # Generate classification report
        report = self.generate_classification_report(true_labels, predictions, label_encoder)

        # Generate confusion matrix
        cm = self.generate_confusion_matrix(true_labels, predictions, label_encoder)

        # Analyze complex scenarios
        complex_results = self.analyze_complex_scenarios(test_df, predictions, true_labels)

        # Per-emotion evaluation
        per_emotion_results = self.evaluate_per_emotion(test_df, predictions, true_labels, label_encoder)

        # Calculate confidence scores
        confidence_scores, avg_confidence = self.calculate_confidence_scores(prediction_probs, predictions)

        # Analyze misclassifications
        misclassified = self.analyze_misclassifications(test_df, predictions, true_labels, label_encoder)

        # Save all results
        self.save_evaluation_results(metrics, complex_results, per_emotion_results, avg_confidence)

        self.logger.info("\nModel Evaluation Complete!")
        self.logger.info("=" * 50)

        return metrics


if __name__ == "__main__":
    evaluator = Evaluator()
    evaluator.run()