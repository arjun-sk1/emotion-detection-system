import pandas as pd
import numpy as np
from pathlib import Path
from src.utils.logger import Logger
from src.utils.config import Config


class DataCollector:
    def __init__(self):
        self.config = Config()
        self.logger = Logger('DataCollector')

        # Unified emotion mapping
        self.emotion_to_label = {
            'happiness': 'happiness', 'joy': 'happiness', 'happy': 'happiness',
            'sadness': 'sadness', 'sad': 'sadness',
            'love': 'love', 'caring': 'love', 'admiration': 'love',
            'anger': 'anger', 'angry': 'anger', 'annoyance': 'anger', 'disgust': 'anger',
            'surprise': 'surprise', 'surprised': 'surprise', 'realization': 'surprise',
            'neutral': 'neutral', 'fear': 'sadness', 'others': 'neutral'
        }

        # GoEmotions mapping
        self.goemotions_mapping = {
            'joy': 'happiness', 'amusement': 'happiness', 'approval': 'happiness',
            'excitement': 'happiness', 'gratitude': 'happiness', 'optimism': 'happiness',
            'relief': 'happiness', 'pride': 'happiness',
            'sadness': 'sadness', 'disappointment': 'sadness', 'remorse': 'sadness',
            'grief': 'sadness', 'nervousness': 'sadness', 'embarrassment': 'sadness', 'fear': 'sadness',
            'love': 'love', 'caring': 'love', 'admiration': 'love', 'desire': 'love',
            'anger': 'anger', 'annoyance': 'anger', 'disapproval': 'anger', 'disgust': 'anger',
            'surprise': 'surprise', 'confusion': 'surprise', 'realization': 'surprise', 'curiosity': 'surprise',
            'neutral': 'neutral',
        }

        self.label_id_to_name = {
            0: 'admiration', 1: 'amusement', 2: 'anger', 3: 'annoyance',
            4: 'approval', 5: 'caring', 6: 'confusion', 7: 'curiosity',
            8: 'desire', 9: 'disappointment', 10: 'disapproval', 11: 'disgust',
            12: 'embarrassment', 13: 'excitement', 14: 'fear', 15: 'gratitude',
            16: 'grief', 17: 'joy', 18: 'love', 19: 'nervousness',
            20: 'optimism', 21: 'pride', 22: 'realization', 23: 'relief',
            24: 'remorse', 25: 'sadness', 26: 'surprise', 27: 'neutral'
        }

    def download_goemotions(self):
        """Download GoEmotions dataset"""
        self.logger.info("📥 Downloading GoEmotions...")
        try:
            from datasets import load_dataset
            dataset = load_dataset('google-research-datasets/go_emotions', 'simplified')
            self.logger.info(f"✓ GoEmotions loaded")
            return dataset
        except Exception as e:
            self.logger.error(f"✗ Failed: {str(e)}")
            return None

    def download_dair_emotion(self):
        """Download dair-ai/emotion dataset"""
        self.logger.info("📥 Downloading dair-ai/emotion...")
        try:
            from datasets import load_dataset
            dataset = load_dataset('dair-ai/emotion')
            self.logger.info(f"✓ dair-ai/emotion loaded")
            return dataset
        except Exception as e:
            self.logger.error(f"✗ Failed: {str(e)}")
            return None

    def download_isear(self):
        """Download ISEAR dataset"""
        self.logger.info("📥 Downloading ISEAR...")
        try:
            from datasets import load_dataset
            dataset = load_dataset('sarnthil/isear')
            self.logger.info(f"✓ ISEAR loaded")
            return dataset
        except Exception as e:
            self.logger.error(f"✗ Failed: {str(e)}")
            return None

    def process_goemotions(self, dataset):
        """Process GoEmotions"""
        self.logger.info("Processing GoEmotions...")
        all_data = []

        for split_name in ['train', 'validation', 'test']:
            for item in dataset[split_name]:
                try:
                    text = item['text']
                    labels = item['labels']

                    if not labels or len(labels) == 0:
                        emotion = 'neutral'
                    else:
                        label_id = labels[0]
                        emotion_name = self.label_id_to_name.get(label_id, 'neutral')
                        emotion = self.goemotions_mapping.get(emotion_name, 'neutral')

                    all_data.append({'text': text, 'emotion': emotion, 'source': 'goemotions'})
                except:
                    continue

        return pd.DataFrame(all_data)

    def process_dair_emotion(self, dataset):
        """Process dair-ai/emotion"""
        self.logger.info("Processing dair-ai/emotion...")
        label_map = {0: 'sadness', 1: 'happiness', 2: 'love', 3: 'anger', 4: 'sadness', 5: 'surprise'}
        all_data = []

        for split_name in ['train', 'validation', 'test']:
            for item in dataset[split_name]:
                try:
                    all_data.append({
                        'text': item['text'],
                        'emotion': label_map.get(item['label'], 'neutral'),
                        'source': 'dair_emotion'
                    })
                except:
                    continue

        return pd.DataFrame(all_data)

    def process_isear(self, dataset):
        """Process ISEAR"""
        self.logger.info("Processing ISEAR...")
        emotion_map = {
            'joy': 'happiness', 'fear': 'sadness', 'anger': 'anger',
            'sadness': 'sadness', 'disgust': 'anger', 'shame': 'sadness', 'guilt': 'sadness'
        }
        all_data = []

        for item in dataset['train']:
            try:
                emotion = emotion_map.get(item['label'].lower() if isinstance(item['label'], str) else '', 'neutral')
                all_data.append({'text': item['text'], 'emotion': emotion, 'source': 'isear'})
            except:
                continue

        return pd.DataFrame(all_data)

    def balance_dataset(self, df, samples_per_emotion=10000):
        """
        REDUCED BALANCING - 10k per emotion instead of 15k
        This reduces overfitting!
        """
        self.logger.info(f"\n⚖️  Balancing to {samples_per_emotion} per emotion (REDUCED to prevent overfitting)...")

        balanced_data = []
        for emotion in df['emotion'].unique():
            emotion_df = df[df['emotion'] == emotion]

            if len(emotion_df) > samples_per_emotion:
                emotion_df = emotion_df.sample(n=samples_per_emotion, random_state=42)
            elif len(emotion_df) < samples_per_emotion:
                needed = samples_per_emotion - len(emotion_df)
                oversampled = emotion_df.sample(n=needed, replace=True, random_state=42)
                emotion_df = pd.concat([emotion_df, oversampled], ignore_index=True)

            balanced_data.append(emotion_df)
            self.logger.info(f"  {emotion}: {len(emotion_df)} samples")

        final_df = pd.concat(balanced_data, ignore_index=True)
        final_df = final_df.sample(frac=1, random_state=42).reset_index(drop=True)

        return final_df

    def save_data(self, df, filepath='data/raw/collected_data.csv'):
        """Save data"""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        df['length'] = df['text'].apply(len)
        df['word_count'] = df['text'].apply(lambda x: len(str(x).split()))
        df.to_csv(filepath, index=False)
        self.logger.info(f"\n💾 Saved to {filepath}")

    def run(self, use_full_dataset=True):
        """Run OPTIMIZED multi-dataset collection"""
        self.logger.info("=" * 70)
        self.logger.info("🎯 BEST FIX - REDUCED DATASET (60K)")
        self.logger.info("=" * 70)

        all_dataframes = []

        # Download all 3 datasets
        goemotions_dataset = self.download_goemotions()
        if goemotions_dataset:
            all_dataframes.append(self.process_goemotions(goemotions_dataset))

        dair_dataset = self.download_dair_emotion()
        if dair_dataset:
            all_dataframes.append(self.process_dair_emotion(dair_dataset))

        isear_dataset = self.download_isear()
        if isear_dataset:
            all_dataframes.append(self.process_isear(isear_dataset))

        if not all_dataframes:
            self.logger.error("No datasets loaded!")
            return None

        combined_df = pd.concat(all_dataframes, ignore_index=True)

        self.logger.info(f"\n📊 Combined: {len(combined_df):,} samples")
        self.logger.info(f"Distribution:\n{combined_df['emotion'].value_counts()}")

        # Balance to 10k per emotion (REDUCED FROM 15K)
        balanced_df = self.balance_dataset(combined_df, samples_per_emotion=10000)

        self.logger.info(f"\n✅ Final: {len(balanced_df):,} samples")
        self.save_data(balanced_df)

        return balanced_df


if __name__ == "__main__":
    collector = DataCollector()
    collector.run()