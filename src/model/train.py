import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import get_linear_schedule_with_warmup
import pandas as pd
import numpy as np
from tqdm import tqdm
from pathlib import Path
import json
import warnings

warnings.filterwarnings('ignore')

from src.model.model_architecture import ModelBuilder
from src.utils.logger import Logger
from src.utils.config import Config
from src.utils.visualization import Visualizer


class EmotionDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]

        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }


class Trainer:
    def __init__(self):
        self.config = Config()
        self.logger = Logger('Trainer')
        self.visualizer = Visualizer()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_builder = ModelBuilder()

    def compute_class_weights(self, labels):
        unique, counts = np.unique(labels, return_counts=True)
        total = len(labels)
        weights = total / (len(unique) * counts)

        self.logger.info("\n📊 Class weights:")
        for label, weight in zip(unique, weights):
            self.logger.info(f"  Class {label}: {weight:.3f}")

        return torch.FloatTensor(weights).to(self.device)

    def load_data(self):
        self.logger.info("📂 Loading data...")
        train_df = pd.read_csv('data/processed/train.csv')
        val_df = pd.read_csv('data/processed/validation.csv')

        self.logger.info(f"✓ Train: {len(train_df):,}")
        self.logger.info(f"✓ Val: {len(val_df):,}")

        return train_df, val_df

    def create_data_loader(self, df, tokenizer, batch_size, shuffle=True):
        dataset = EmotionDataset(
            texts=df['cleaned_text'].values,
            labels=df['label'].values,
            tokenizer=tokenizer,
            max_length=128
        )
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)

    def train_epoch(self, model, data_loader, optimizer, scheduler, criterion, epoch):
        """Simple, stable training - NO MIXUP"""
        model.train()
        losses = []
        correct_predictions = 0
        total_samples = 0

        progress_bar = tqdm(data_loader, desc=f'Epoch {epoch + 1}')

        for batch in progress_bar:
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['labels'].to(self.device)

            # Simple forward pass - NO MIXUP!
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()

            # Conservative gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            scheduler.step()

            _, preds = torch.max(outputs, dim=1)
            correct_predictions += torch.sum(preds == labels)
            total_samples += labels.size(0)

            losses.append(loss.item())

            progress_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{correct_predictions.double().item() / total_samples:.4f}'
            })

        return np.mean(losses), correct_predictions.double().item() / total_samples

    def eval_model(self, model, data_loader, criterion):
        model.eval()
        losses = []
        correct_predictions = 0
        total_samples = 0

        with torch.no_grad():
            for batch in tqdm(data_loader, desc='Evaluating'):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)

                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(outputs, labels)

                _, preds = torch.max(outputs, dim=1)
                correct_predictions += torch.sum(preds == labels)
                total_samples += labels.size(0)

                losses.append(loss.item())

        return np.mean(losses), correct_predictions.double().item() / total_samples

    def train(self, model, train_loader, val_loader, class_weights, num_epochs=12):
        """ROCK SOLID training - SIMPLE & STABLE"""
        self.logger.info("\n" + "=" * 70)
        self.logger.info("🚀 ROCK SOLID TRAINING")
        self.logger.info("=" * 70)
        self.logger.info("Strategy: Balanced freezing + Moderate dropout + NO Mixup")

        # Get trainable parameters
        bert_params = []
        new_params = []

        for name, param in model.named_parameters():
            if param.requires_grad:
                if 'bert' in name:
                    bert_params.append(param)
                else:
                    new_params.append(param)

        # ULTRA CONSERVATIVE LRs
        optimizer = torch.optim.AdamW([
            {'params': bert_params, 'lr': 1e-5, 'weight_decay': 0.01},  # Standard BERT LR
            {'params': new_params, 'lr': 2e-5, 'weight_decay': 0.01}  # Slightly higher for new layers
        ])

        total_steps = len(train_loader) * num_epochs
        warmup_steps = int(total_steps * 0.1)

        self.logger.info(f"LR: BERT=1e-5, New=2e-5")
        self.logger.info(f"Warmup: {warmup_steps} steps (10%)")
        self.logger.info(f"NO Mixup, NO SWA - Pure stable training!")

        scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

        # Simple CrossEntropy - NO fancy losses
        criterion = nn.CrossEntropyLoss(weight=class_weights)

        history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'learning_rate': []}

        best_val_acc = 0
        patience = 5
        patience_counter = 0

        for epoch in range(num_epochs):
            self.logger.info(f"\n{'=' * 70}")
            self.logger.info(f"📚 Epoch {epoch + 1}/{num_epochs}")

            train_loss, train_acc = self.train_epoch(
                model, train_loader, optimizer, scheduler, criterion, epoch
            )

            val_loss, val_acc = self.eval_model(model, val_loader, criterion)

            gap = train_acc - val_acc

            self.logger.info(f"\n📊 Results:")
            self.logger.info(f"  Train: {train_loss:.4f} | {train_acc:.4f}")
            self.logger.info(f"  Val: {val_loss:.4f} | {val_acc:.4f}")
            self.logger.info(f"  Gap: {gap:.4f} ({gap * 100:.1f}%)")

            history['train_loss'].append(float(train_loss))
            history['train_acc'].append(float(train_acc))
            history['val_loss'].append(float(val_loss))
            history['val_acc'].append(float(val_acc))
            history['learning_rate'].append(float(scheduler.get_last_lr()[0]))

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                self.model_builder.save_model(model)
                self.logger.info(f"✅ Best: {val_acc:.4f} ({val_acc * 100:.2f}%)")
                patience_counter = 0
            else:
                patience_counter += 1
                self.logger.info(f"⏳ Patience: {patience_counter}/{patience}")

            if patience_counter >= patience:
                self.logger.info(f"\n⚠️  Early stop at epoch {epoch + 1}")
                break

        self.logger.info(f"\n🎉 Complete! Best: {best_val_acc:.4f} ({best_val_acc * 100:.2f}%)")

        self.visualizer.plot_training_curves(history)

        Path('outputs/metrics').mkdir(parents=True, exist_ok=True)
        with open('outputs/metrics/training_history.json', 'w') as f:
            json.dump(history, f, indent=4)

        return history, best_val_acc

    def run(self, use_ensemble=False, use_attention=True, num_epochs=12):
        self.logger.info("=" * 70)
        self.logger.info("🎯 ROCK SOLID PIPELINE")
        self.logger.info("=" * 70)

        train_df, val_df = self.load_data()
        class_weights = self.compute_class_weights(train_df['label'].values)

        tokenizer = self.model_builder.build_tokenizer()
        batch_size = 16

        train_loader = self.create_data_loader(train_df, tokenizer, batch_size, True)
        val_loader = self.create_data_loader(val_df, tokenizer, batch_size, False)

        model = self.model_builder.build_model()

        history, best_val_acc = self.train(model, train_loader, val_loader, class_weights, num_epochs)

        return model, history


if __name__ == "__main__":
    trainer = Trainer()
    model, history = trainer.run(num_epochs=12)