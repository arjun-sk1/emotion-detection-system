import pandas as pd
import numpy as np
import random
from pathlib import Path
import nltk
from nltk.corpus import wordnet
from src.utils.logger import Logger
from src.utils.config import Config

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)


class DataAugmenter:
    def __init__(self):
        self.config = Config()
        self.logger = Logger('DataAugmenter')
        self.random = random.Random(42)

    def get_synonyms(self, word):
        """Get synonyms"""
        synonyms = set()
        for syn in wordnet.synsets(word):
            for lemma in syn.lemmas():
                synonym = lemma.name().replace('_', ' ')
                if synonym.lower() != word.lower():
                    synonyms.add(synonym)
        return list(synonyms)

    def synonym_replacement(self, text, n=1):
        """Conservative synonym replacement"""
        words = text.split()
        if len(words) < 5:
            return text

        for _ in range(min(n, 1)):
            idx = self.random.randint(0, len(words) - 1)
            word = words[idx]

            if len(word) <= 3 or word.isdigit():
                continue

            synonyms = self.get_synonyms(word)
            if synonyms:
                words[idx] = self.random.choice(synonyms)

        return ' '.join(words)

    def random_swap(self, text, n=1):
        """Swap word positions"""
        words = text.split()
        if len(words) < 4:
            return text

        idx1 = self.random.randint(0, len(words) - 1)
        idx2 = self.random.randint(0, len(words) - 1)
        words[idx1], words[idx2] = words[idx2], words[idx1]

        return ' '.join(words)

    def random_deletion(self, text, p=0.1):
        """Delete words randomly"""
        words = text.split()
        if len(words) < 5:
            return text

        new_words = [word for word in words if self.random.random() > p]

        if len(new_words) < len(words) * 0.7:
            return text

        return ' '.join(new_words) if new_words else text

    def augment_dataframe(self, df, augmentation_factor=2):
        """
        Light 2x augmentation with QUALITY focus
        """
        self.logger.info(f"🔄 BEST FIX Augmentation (2x, high quality)...")
        self.logger.info(f"Original: {len(df):,} samples")

        augmented_data = [df.copy()]

        # Create ONE augmented version
        self.logger.info("Creating augmented version...")
        new_texts = []

        for idx, row in df.iterrows():
            text = row['text']

            # Randomly choose augmentation
            rand = self.random.random()
            if rand < 0.33:
                new_text = self.synonym_replacement(text)
            elif rand < 0.66:
                new_text = self.random_swap(text)
            else:
                new_text = self.random_deletion(text, p=0.1)

            new_texts.append(new_text)

            if (idx + 1) % 5000 == 0:
                self.logger.info(f"  {idx + 1:,}/{len(df):,}...")

        aug_df = df.copy()
        aug_df['text'] = new_texts
        augmented_data.append(aug_df)

        final_df = pd.concat(augmented_data, ignore_index=True)
        final_df = final_df.sample(frac=1, random_state=42).reset_index(drop=True)

        self.logger.info(f"✅ Final: {len(final_df):,} samples (2.0x)")

        return final_df

    def run(self, use_simple=False):
        """Run light augmentation"""
        self.logger.info("=" * 70)
        self.logger.info("🎯 BEST FIX - Light Augmentation (2x)")
        self.logger.info("=" * 70)

        train_df = pd.read_csv('data/processed/train.csv')
        self.logger.info(f"Loaded: {len(train_df):,} samples")

        augmented_df = self.augment_dataframe(train_df, augmentation_factor=2)

        output_path = 'data/augmented/augmented_data.csv'
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        augmented_df.to_csv(output_path, index=False)

        augmented_df.to_csv('data/processed/train.csv', index=False)
        self.logger.info(f"✅ Saved to {output_path}")

        self.logger.info(f"\n📊 Summary:")
        self.logger.info(f"Original: {len(train_df):,}")
        self.logger.info(f"Final: {len(augmented_df):,}")
        self.logger.info(f"Increase: {len(augmented_df) - len(train_df):,}")

        return augmented_df


if __name__ == "__main__":
    augmenter = DataAugmenter()
    augmenter.run()