import logging
import os
from datetime import datetime
from pathlib import Path
import sys


class Logger:
    def __init__(self, name, log_file='outputs/logs/training_logs.log', level=logging.INFO):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)

        # Create logs directory if it doesn't exist
        Path(os.path.dirname(log_file)).mkdir(parents=True, exist_ok=True)

        # File handler with UTF-8 encoding
        fh = logging.FileHandler(log_file, encoding='utf-8')
        fh.setLevel(level)

        # Console handler with UTF-8 encoding for Windows
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(level)

        # Formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )

        fh.setFormatter(formatter)
        ch.setFormatter(formatter)

        # Add handlers if they don't exist
        if not self.logger.handlers:
            self.logger.addHandler(fh)
            self.logger.addHandler(ch)

    def info(self, message):
        # Replace special characters for Windows console
        safe_message = str(message).replace('✓', '[OK]').replace('✗', '[X]')
        self.logger.info(safe_message)

    def warning(self, message):
        safe_message = str(message).replace('✓', '[OK]').replace('✗', '[X]')
        self.logger.warning(safe_message)

    def error(self, message):
        safe_message = str(message).replace('✓', '[OK]').replace('✗', '[X]')
        self.logger.error(safe_message)

    def debug(self, message):
        safe_message = str(message).replace('✓', '[OK]').replace('✗', '[X]')
        self.logger.debug(safe_message)

    def critical(self, message):
        safe_message = str(message).replace('✓', '[OK]').replace('✗', '[X]')
        self.logger.critical(safe_message)


class DeploymentLogger:
    def __init__(self, log_file='outputs/logs/deployment_logs.log'):
        self.logger = Logger('Deployment', log_file)

    def log_prediction(self, text, prediction, confidence):
        self.logger.info(f"Text: {text[:50]}... | Prediction: {prediction} | Confidence: {confidence:.4f}")

    def log_error(self, error_message):
        self.logger.error(f"Prediction Error: {error_message}")

    def log_startup(self):
        self.logger.info("=" * 50)
        self.logger.info("Application Started")
        self.logger.info("=" * 50)

    def log_shutdown(self):
        self.logger.info("=" * 50)
        self.logger.info("Application Shutdown")
        self.logger.info("=" * 50)