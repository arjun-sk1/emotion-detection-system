import torch
import numpy as np
import pickle
from pathlib import Path
from src.model.model_architecture import ModelBuilder
from src.utils.logger import Logger
from src.utils.config import Config


class EmotionPredictor:
    def __init__(self):
        self.config = Config()
        self.logger = Logger('Predictor')
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_builder = ModelBuilder()

        # Load model and tokenizer
        self.model = None
        self.tokenizer = None
        self.label_encoder = None

        self.load_components()

    def load_components(self):
        """Load model, tokenizer, and label encoder"""
        try:
            # Load model
            model_path = 'models/saved_models/best_model/model.pth'
            if Path(model_path).exists():
                self.model = self.model_builder.load_model(model_path)
                self.logger.info("Model loaded successfully")
            else:
                self.logger.error(f"Model not found at {model_path}")
                raise FileNotFoundError(f"Model not found at {model_path}")

            # Load tokenizer
            self.tokenizer = self.model_builder.load_tokenizer()
            self.logger.info("Tokenizer loaded successfully")

            # Load label encoder
            with open('models/label_encoder.pkl', 'rb') as f:
                self.label_encoder = pickle.load(f)
            self.logger.info("Label encoder loaded successfully")

        except Exception as e:
            self.logger.error(f"Error loading components: {str(e)}")
            raise

    def preprocess_text(self, text):
        """Preprocess input text"""
        # Basic preprocessing (similar to training)
        text = text.lower().strip()
        return text

    def predict(self, text):
        """Predict emotion for a single text"""
        # Preprocess
        processed_text = self.preprocess_text(text)

        # Tokenize
        encoding = self.tokenizer.encode_plus(
            processed_text,
            add_special_tokens=True,
            max_length=self.config.get('model.max_length', 128),
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )

        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)

        # Predict
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            probs = torch.softmax(outputs, dim=1)
            confidence, prediction = torch.max(probs, dim=1)

        # Convert to emotion label
        predicted_label = prediction.item()
        predicted_emotion = self.label_encoder.inverse_transform([predicted_label])[0]
        confidence_score = confidence.item()

        # Get all probabilities
        all_probs = probs.cpu().numpy()[0]
        emotion_probs = {
            emotion: float(prob)
            for emotion, prob in zip(self.label_encoder.classes_, all_probs)
        }

        result = {
            'text': text,
            'emotion': predicted_emotion,
            'confidence': confidence_score,
            'all_probabilities': emotion_probs
        }

        return result

    def predict_batch(self, texts):
        """Predict emotions for multiple texts"""
        results = []

        for text in texts:
            result = self.predict(text)
            results.append(result)

        return results

    def get_top_k_emotions(self, text, k=3):
        """Get top k emotions with probabilities"""
        result = self.predict(text)

        # Sort emotions by probability
        sorted_emotions = sorted(
            result['all_probabilities'].items(),
            key=lambda x: x[1],
            reverse=True
        )[:k]

        return {
            'text': text,
            'top_emotions': sorted_emotions
        }


if __name__ == "__main__":
    # Test predictor
    predictor = EmotionPredictor()

    # Test examples
    test_texts = [
        "I'm so happy today!",
        "This is terrible, I hate it!",
        "I love you so much!",
        "I can't believe this happened!",
        "The meeting is at 3 PM.",
        "I'm feeling very sad and lonely."
    ]

    print("\nTesting Emotion Predictor:")
    print("=" * 70)

    for text in test_texts:
        result = predictor.predict(text)
        print(f"\nText: {text}")
        print(f"Predicted Emotion: {result['emotion']}")
        print(f"Confidence: {result['confidence']:.4f}")
        print(f"All Probabilities: {result['all_probabilities']}")
        print("-" * 70)