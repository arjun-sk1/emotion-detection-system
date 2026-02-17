import yaml
import os
from pathlib import Path


class Config:
    def __init__(self, config_path='config.yaml'):
        self.config_path = config_path
        self.config = self.load_config()

    def load_config(self):
        """Load configuration from YAML file"""
        if os.path.exists(self.config_path):
            with open(self.config_path, 'r') as f:
                return yaml.safe_load(f)
        else:
            raise FileNotFoundError(f"Config file not found: {self.config_path}")

    def get(self, key_path, default=None):
        """Get configuration value using dot notation"""
        keys = key_path.split('.')
        value = self.config

        for key in keys:
            if isinstance(value, dict):
                value = value.get(key)
                if value is None:
                    return default
            else:
                return default

        return value

    def create_directories(self):
        """Create all necessary directories"""
        directories = [
            'data/raw',
            'data/processed',
            'data/augmented',
            'models/saved_models/best_model',
            'models/saved_models/checkpoints',
            'models/tokenizer',
            'outputs/logs',
            'outputs/visualizations',
            'outputs/metrics',
            'outputs/screenshots',
            'documentation/test_documents',
            'documentation/test_reports',
            'documentation/project_document',
            'documentation/presentation',
            'tests/test_cases',
            'tests/ab_testing',
            'notebooks'
        ]

        for directory in directories:
            Path(directory).mkdir(parents=True, exist_ok=True)

        print("All directories created successfully!")