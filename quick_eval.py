import torch
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

from src.model.model_architecture import ModelBuilder, EmotionClassifier
from src.utils.logger import Logger


class QuickEvaluator:
    def __init__(self):
        self.logger = Logger('QuickEvaluator')
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.emotion_labels = ['happiness', 'sadness', 'love', 'anger', 'surprise', 'neutral']

    def load_model(self):
        """Load the saved model - FIXED path handling"""
        self.logger.info("Loading model...")

        # Build model architecture
        model = EmotionClassifier(
            num_labels=6,
            dropout=0.3,
            hidden_dim=256,
            freeze_layers=6
        )

        # Load weights - CORRECT path
        model_path = Path('models/saved_models/best_model/model.pth')

        if not model_path.exists():
            raise FileNotFoundError(f"Model not found at {model_path}")

        self.logger.info(f"Loading from {model_path}")
        model.load_state_dict(torch.load(model_path, map_location=self.device))
        model = model.to(self.device)
        model.eval()

        self.logger.info("✓ Model loaded successfully!")
        return model

    def load_tokenizer(self):
        """Load tokenizer"""
        from transformers import BertTokenizer
        tokenizer_path = Path('models/tokenizer')

        if not tokenizer_path.exists():
            self.logger.info("Building tokenizer...")
            tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
            tokenizer_path.mkdir(parents=True, exist_ok=True)
            tokenizer.save_pretrained(tokenizer_path)
        else:
            tokenizer = BertTokenizer.from_pretrained(tokenizer_path)

        return tokenizer

    def load_test_data(self):
        """Load test data"""
        self.logger.info("Loading test data...")
        test_df = pd.read_csv('data/processed/test.csv')
        self.logger.info(f"✓ Test samples: {len(test_df)}")
        return test_df

    def predict(self, model, tokenizer, texts, batch_size=32):
        """Make predictions"""
        predictions = []
        confidences = []

        model.eval()

        for i in tqdm(range(0, len(texts), batch_size), desc="Predicting"):
            batch_texts = texts[i:i + batch_size]

            encodings = tokenizer.batch_encode_plus(
                batch_texts,
                add_special_tokens=True,
                max_length=128,
                padding='max_length',
                truncation=True,
                return_attention_mask=True,
                return_tensors='pt'
            )

            input_ids = encodings['input_ids'].to(self.device)
            attention_mask = encodings['attention_mask'].to(self.device)

            with torch.no_grad():
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                probs = torch.softmax(outputs, dim=1)
                conf, preds = torch.max(probs, dim=1)

                predictions.extend(preds.cpu().numpy())
                confidences.extend(conf.cpu().numpy())

        return np.array(predictions), np.array(confidences)

    def evaluate(self):
        """Complete evaluation"""
        self.logger.info("=" * 70)
        self.logger.info("🎯 MODEL EVALUATION")
        self.logger.info("=" * 70)

        # Load components
        model = self.load_model()
        tokenizer = self.load_tokenizer()
        test_df = self.load_test_data()

        # Make predictions
        texts = test_df['cleaned_text'].tolist()
        true_labels = test_df['label'].values

        predictions, confidences = self.predict(model, tokenizer, texts)

        # Calculate metrics
        accuracy = np.mean(predictions == true_labels)

        self.logger.info(f"\n📊 RESULTS:")
        self.logger.info(f"Test Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
        self.logger.info(f"Average Confidence: {np.mean(confidences):.4f}")

        # Classification report
        report = classification_report(
            true_labels,
            predictions,
            target_names=self.emotion_labels,
            digits=4
        )

        print("\n" + "=" * 70)
        print("CLASSIFICATION REPORT:")
        print("=" * 70)
        print(report)

        # Save report
        Path('outputs/metrics').mkdir(parents=True, exist_ok=True)
        with open('outputs/metrics/classification_report.txt', 'w') as f:
            f.write(f"Test Accuracy: {accuracy:.4f}\n\n")
            f.write(report)

        # Confusion matrix
        cm = confusion_matrix(true_labels, predictions)

        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=self.emotion_labels,
                    yticklabels=self.emotion_labels)
        plt.title(f'Confusion Matrix\nAccuracy: {accuracy * 100:.2f}%')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()

        Path('outputs/visualizations').mkdir(parents=True, exist_ok=True)
        plt.savefig('outputs/visualizations/confusion_matrix.png', dpi=300)
        self.logger.info("✓ Confusion matrix saved")

        # Per-class metrics
        per_class_acc = []
        for i, emotion in enumerate(self.emotion_labels):
            mask = true_labels == i
            if mask.sum() > 0:
                acc = np.mean(predictions[mask] == i)
                per_class_acc.append(acc)
                self.logger.info(f"  {emotion}: {acc:.4f} ({acc * 100:.2f}%)")

        # Save results
        results = {
            'test_accuracy': float(accuracy),
            'avg_confidence': float(np.mean(confidences)),
            'per_class_accuracy': {
                emotion: float(acc)
                for emotion, acc in zip(self.emotion_labels, per_class_acc)
            }
        }

        import json
        with open('outputs/metrics/evaluation_results.json', 'w') as f:
            json.dump(results, f, indent=4)

        self.logger.info(f"\n✅ Evaluation complete!")
        self.logger.info(f"Results saved to outputs/metrics/")

        return accuracy


if __name__ == "__main__":
    evaluator = QuickEvaluator()
    accuracy = evaluator.evaluate()
    print(f"\n🎉 Final Test Accuracy: {accuracy * 100:.2f}%")