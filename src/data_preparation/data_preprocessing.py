import pandas as pd
import numpy as np
import re
import string
from pathlib import Path
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pickle
from src.utils.logger import Logger
from src.utils.config import Config

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')


class DataPreprocessor:
    def __init__(self):
        self.config = Config()
        self.logger = Logger('DataPreprocessor')
        self.stop_words = set(stopwords.words('english'))
        self.label_encoder = LabelEncoder()

        # Abbreviation mapping
        self.abbreviations = {
            'omg': 'oh my god',
            'lol': 'laugh out loud',
            'lmao': 'laughing my ass off',
            'brb': 'be right back',
            'btw': 'by the way',
            'idk': 'i do not know',
            'imo': 'in my opinion',
            'tbh': 'to be honest',
            'smh': 'shaking my head',
            'wtf': 'what the fuck',
            'omw': 'on my way',
            'fyi': 'for your information',
            'asap': 'as soon as possible',
            'dm': 'direct message',
            'irl': 'in real life',
            'nvm': 'never mind',
            'tho': 'though',
            'thx': 'thanks',
            'pls': 'please',
            'plz': 'please',
            'r': 'are',
            'u': 'you',
            'ur': 'your',
            'b': 'be',
            'c': 'see',
            'd': 'the',
            'n': 'and',
            'w8': 'wait',
            '2mrw': 'tomorrow',
            '2day': 'today',
            '2nite': 'tonight',
            'nxt': 'next',
            'tym': 'time',
            'gud': 'good',
            'gr8': 'great',
            'l8r': 'later',
            'msg': 'message',
            'txt': 'text',
            'pic': 'picture',
            'rn': 'right now',
            'gtg': 'got to go',
            'ttyl': 'talk to you later',
            'jk': 'just kidding',
            'ik': 'i know',
            'ikr': 'i know right',
            'bc': 'because',
            'w': 'with',
            'luv': 'love',
            'srsly': 'seriously',
            'k': 'okay',
            'ok': 'okay',
            'yay': 'yay',
            'gonna': 'going to',
            'wanna': 'want to',
            'gotta': 'got to',
            'kinda': 'kind of',
            'sorta': 'sort of',
            'dunno': 'do not know',
            'ain\'t': 'am not',
            'won\'t': 'will not',
            'can\'t': 'cannot',
            'couldn\'t': 'could not',
            'shouldn\'t': 'should not',
            'wouldn\'t': 'would not',
        }

        # Slang mapping
        self.slang = {
            'lit': 'exciting',
            'dope': 'cool',
            'sick': 'awesome',
            'fire': 'excellent',
            'salty': 'upset',
            'savage': 'harsh',
            'slay': 'succeed',
            'goals': 'aspirational',
            'vibe': 'feeling',
            'lowkey': 'secretly',
            'highkey': 'obviously',
            'sus': 'suspicious',
            'cap': 'lie',
            'no cap': 'no lie',
            'flex': 'show off',
            'stan': 'support',
            'ship': 'relationship',
            'squad': 'group',
            'bae': 'baby',
            'fam': 'family',
            'bestie': 'best friend',
        }

    def load_data(self, filepath='data/raw/collected_data.csv'):
        """Load raw data"""
        self.logger.info(f"Loading data from {filepath}")
        df = pd.read_csv(filepath)
        self.logger.info(f"Loaded {len(df)} samples")
        return df

    def handle_abbreviations(self, text):
        """Convert abbreviations to full words"""
        words = text.lower().split()
        expanded_words = []

        for word in words:
            # Remove numbers if they're meant to replace letters (e.g., '2' for 'to')
            # Handle special cases first
            if word in self.abbreviations:
                expanded_words.append(self.abbreviations[word])
            elif word in self.slang:
                expanded_words.append(self.slang[word])
            else:
                # Handle numeric replacements (e.g., '2' -> 'to', '4' -> 'for')
                word = word.replace('2', 'to').replace('4', 'for')
                expanded_words.append(word)

        return ' '.join(expanded_words)

    def clean_text(self, text):
        """Clean text by removing noise"""
        # Convert to lowercase
        text = text.lower()

        # Handle abbreviations first
        text = self.handle_abbreviations(text)

        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)

        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)

        # Remove mentions and hashtags (but keep the text)
        text = re.sub(r'@\w+', '', text)
        text = re.sub(r'#(\w+)', r'\1', text)

        # Remove HTML tags
        text = re.sub(r'<.*?>', '', text)

        # Remove extra whitespace
        text = ' '.join(text.split())

        return text

    def remove_punctuation(self, text):
        """Remove punctuation while preserving sentence meaning"""
        # Keep emoticons and important punctuation for sentiment
        # Remove most punctuation but keep apostrophes for contractions
        text = text.translate(str.maketrans('', '', string.punctuation.replace("'", "")))
        return text

    def remove_stopwords(self, text, preserve_negations=True):
        """Remove stopwords but preserve negations"""
        words = word_tokenize(text)

        # Negation words to preserve
        negations = {'not', 'no', 'never', 'neither', 'nobody', 'none',
                     'nothing', 'nowhere', 'hardly', 'barely', 'scarcely'}

        if preserve_negations:
            filtered_words = [word for word in words
                              if word not in self.stop_words or word in negations]
        else:
            filtered_words = [word for word in words if word not in self.stop_words]

        return ' '.join(filtered_words)

    def normalize_text(self, text):
        """Complete text normalization pipeline"""
        # Clean text
        text = self.clean_text(text)

        # Remove punctuation
        text = self.remove_punctuation(text)

        # Remove stopwords (preserving negations for sentiment)
        text = self.remove_stopwords(text, preserve_negations=True)

        return text

    def handle_missing_values(self, df):
        """Handle missing values in dataset"""
        self.logger.info("Checking for missing values...")

        # Check for missing values
        missing = df.isnull().sum()
        self.logger.info(f"Missing values:\n{missing}")

        # Remove rows with missing text or emotion
        df = df.dropna(subset=['text', 'emotion'])

        self.logger.info(f"Rows after handling missing values: {len(df)}")
        return df

    def remove_duplicates(self, df):
        """Remove duplicate entries"""
        self.logger.info("Removing duplicates...")

        initial_count = len(df)
        df = df.drop_duplicates(subset=['text'], keep='first')
        final_count = len(df)

        self.logger.info(f"Removed {initial_count - final_count} duplicates")
        return df

    def handle_imbalanced_data(self, df):
        """Check and report class imbalance"""
        self.logger.info("Checking class distribution...")

        emotion_counts = df['emotion'].value_counts()
        self.logger.info(f"Class distribution:\n{emotion_counts}")

        # Calculate imbalance ratio
        max_count = emotion_counts.max()
        min_count = emotion_counts.min()
        imbalance_ratio = max_count / min_count

        self.logger.info(f"Imbalance ratio: {imbalance_ratio:.2f}")

        if imbalance_ratio > 2:
            self.logger.warning("Dataset is imbalanced. Consider using data augmentation.")

        return df

    def encode_labels(self, df):
        """Encode emotion labels"""
        self.logger.info("Encoding labels...")

        df['label'] = self.label_encoder.fit_transform(df['emotion'])

        # Save label encoder
        Path('models/').mkdir(parents=True, exist_ok=True)
        with open('models/label_encoder.pkl', 'wb') as f:
            pickle.dump(self.label_encoder, f)

        label_mapping = dict(zip(
            self.label_encoder.classes_,
            self.label_encoder.transform(self.label_encoder.classes_)
        ))
        self.logger.info(f"Label mapping: {label_mapping}")

        return df

    def split_data(self, df):
        """Split data into train, validation, and test sets"""
        self.logger.info("Splitting data...")

        train_size = self.config.get('data.train_size', 0.7)
        val_size = self.config.get('data.val_size', 0.15)
        test_size = self.config.get('data.test_size', 0.15)

        # First split: train and temp (val + test)
        train_df, temp_df = train_test_split(
            df,
            test_size=(val_size + test_size),
            stratify=df['emotion'],
            random_state=42
        )

        # Second split: val and test
        val_df, test_df = train_test_split(
            temp_df,
            test_size=test_size / (val_size + test_size),
            stratify=temp_df['emotion'],
            random_state=42
        )

        self.logger.info(f"Train size: {len(train_df)} ({len(train_df) / len(df) * 100:.1f}%)")
        self.logger.info(f"Validation size: {len(val_df)} ({len(val_df) / len(df) * 100:.1f}%)")
        self.logger.info(f"Test size: {len(test_df)} ({len(test_df) / len(df) * 100:.1f}%)")

        return train_df, val_df, test_df

    def save_processed_data(self, train_df, val_df, test_df):
        """Save processed datasets"""
        self.logger.info("Saving processed data...")

        output_path = self.config.get('data.processed_path', 'data/processed/')
        Path(output_path).mkdir(parents=True, exist_ok=True)

        train_df.to_csv(f'{output_path}train.csv', index=False)
        val_df.to_csv(f'{output_path}validation.csv', index=False)
        test_df.to_csv(f'{output_path}test.csv', index=False)

        self.logger.info(f"Data saved to {output_path}")

    def preprocess(self, df):
        """Complete preprocessing pipeline"""
        # Handle missing values
        df = self.handle_missing_values(df)

        # Remove duplicates
        df = self.remove_duplicates(df)

        # Normalize text
        self.logger.info("Normalizing text...")
        df['cleaned_text'] = df['text'].apply(self.normalize_text)

        # Check for empty texts after cleaning
        df = df[df['cleaned_text'].str.strip() != '']

        # Handle imbalanced data
        df = self.handle_imbalanced_data(df)

        # Encode labels
        df = self.encode_labels(df)

        self.logger.info("Preprocessing complete!")
        return df

    def run(self):
        """Run the complete preprocessing pipeline"""
        self.logger.info("=" * 50)
        self.logger.info("Starting Data Preprocessing")
        self.logger.info("=" * 50)

        # Load data
        df = self.load_data()

        # Preprocess
        df = self.preprocess(df)

        # Split data
        train_df, val_df, test_df = self.split_data(df)

        # Save processed data
        self.save_processed_data(train_df, val_df, test_df)

        self.logger.info("Data Preprocessing Complete!")
        self.logger.info("=" * 50)

        return train_df, val_df, test_df


if __name__ == "__main__":
    preprocessor = DataPreprocessor()
    preprocessor.run()