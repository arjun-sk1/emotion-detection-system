import torch
import torch.nn as nn
from transformers import BertModel, BertTokenizer
from pathlib import Path
import pickle
from src.utils.logger import Logger
from src.utils.config import Config


class EmotionClassifier(nn.Module):
    """
    PROVEN STABLE MODEL:
    - Freeze only 6 layers (not 9) - More capacity
    - Lower dropout (0.3 not 0.5)
    - BiLSTM for sequential patterns
    """

    def __init__(self, num_labels=6, dropout=0.3, hidden_dim=256, freeze_layers=6):
        super(EmotionClassifier, self).__init__()

        self.num_labels = num_labels

        # BERT
        self.bert = BertModel.from_pretrained('bert-base-uncased')
        self.hidden_size = self.bert.config.hidden_size

        # FREEZE ONLY 6 LAYERS (middle ground)
        if freeze_layers > 0:
            for param in self.bert.embeddings.parameters():
                param.requires_grad = False

            for i, layer in enumerate(self.bert.encoder.layer):
                if i < freeze_layers:
                    for param in layer.parameters():
                        param.requires_grad = False

        # BiLSTM
        self.bilstm = nn.LSTM(
            input_size=self.hidden_size,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout
        )

        # Attention
        self.attention = nn.Linear(hidden_dim * 2, 1)

        # Classifier - MODERATE dropout
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 512),
            nn.ReLU(),
            nn.Dropout(dropout),  # 0.3
            nn.BatchNorm1d(512),

            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(256),

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout / 2),

            nn.Linear(128, num_labels)
        )

    def forward(self, input_ids, attention_mask):
        bert_outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=False
        )

        sequence_output = bert_outputs.last_hidden_state
        lstm_output, _ = self.bilstm(sequence_output)

        attention_scores = torch.softmax(self.attention(lstm_output), dim=1)
        context_vector = torch.sum(attention_scores * lstm_output, dim=1)

        logits = self.classifier(context_vector)

        return logits


class ModelBuilder:
    def __init__(self):
        self.config = Config()
        self.logger = Logger('ModelBuilder')
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def build_model(self, use_ensemble=False, use_attention=True):
        """Build PROVEN model"""
        self.logger.info("=" * 70)
        self.logger.info("🏗️  PROVEN STABLE MODEL")
        self.logger.info("=" * 70)
        self.logger.info("✓ BERT with 6 layers frozen (not 9)")
        self.logger.info("✓ BiLSTM (256 hidden)")
        self.logger.info("✓ Dropout 0.3 (moderate)")
        self.logger.info("✓ Attention mechanism")

        model = EmotionClassifier(
            num_labels=6,
            dropout=0.3,  # Moderate
            hidden_dim=256,
            freeze_layers=6  # Less freezing
        )

        model = model.to(self.device)

        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        self.logger.info(f"\n📊 Parameters:")
        self.logger.info(f"Total: {total_params:,}")
        self.logger.info(f"Trainable: {trainable_params:,}")
        self.logger.info(f"Frozen: {total_params - trainable_params:,}")
        self.logger.info(f"Trainable %: {100 * trainable_params / total_params:.1f}%")

        return model

    def build_tokenizer(self):
        tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        tokenizer_path = Path('models/tokenizer')
        tokenizer_path.mkdir(parents=True, exist_ok=True)
        tokenizer.save_pretrained(tokenizer_path)
        return tokenizer

    def load_tokenizer(self):
        tokenizer_path = Path('models/tokenizer')
        if not tokenizer_path.exists():
            return self.build_tokenizer()
        return BertTokenizer.from_pretrained(tokenizer_path)

    def save_model(self, model, path='models/saved_models/best_model'):
        model_path = Path(path)
        model_path.mkdir(parents=True, exist_ok=True)

        torch.save(model.state_dict(), model_path / 'model.pth')

        config = {'num_labels': model.num_labels, 'model_type': 'bert_bilstm_balanced'}
        with open(model_path / 'config.pkl', 'wb') as f:
            pickle.dump(config, f)

        self.logger.info(f"✓ Model saved")

    def load_model(self, path='models/saved_models/best_model'):
        model_path = Path(path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found at {model_path}")

        model = EmotionClassifier(num_labels=6, dropout=0.3, hidden_dim=256, freeze_layers=6)
        model.load_state_dict(torch.load(model_path / 'model.pth', map_location=self.device))
        model = model.to(self.device)
        model.eval()

        return model


if __name__ == "__main__":
    builder = ModelBuilder()
    model = builder.build_model()