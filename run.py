import argparse
from pathlib import Path
from src.utils.config import Config
from src.utils.logger import Logger
from src.data_preparation.data_collection import DataCollector
from src.data_preparation.data_preprocessing import DataPreprocessor
from src.data_preparation.data_augmentation import DataAugmenter
from src.model.train import Trainer
from src.model.evaluate import Evaluator
from tests.test_cases.test_execution import TestExecutor
from tests.ab_testing.ab_test import ABTester


def setup_directories():
    """Create all necessary directories"""
    config = Config()
    config.create_directories()
    print("✓ Directories created")


def run_data_pipeline(args):
    """Run data collection, preprocessing, and augmentation"""
    logger = Logger('DataPipeline')
    logger.info("Starting Data Pipeline")

    # Step 1: Data Collection
    if not args.skip_collection:
        logger.info("\n" + "=" * 70)
        logger.info("STEP 1: Data Collection")
        logger.info("=" * 70)
        collector = DataCollector()
        collector.run(use_full_dataset=True)  # Use full GoEmotions

    # Step 2: Data Preprocessing
    logger.info("\n" + "=" * 70)
    logger.info("STEP 2: Data Preprocessing")
    logger.info("=" * 70)
    preprocessor = DataPreprocessor()
    preprocessor.run()

    # Step 3: Data Augmentation
    if not args.skip_augmentation:
        logger.info("\n" + "=" * 70)
        logger.info("STEP 3: Data Augmentation")
        logger.info("=" * 70)
        augmenter = DataAugmenter()
        augmenter.run(use_simple=True)

    logger.info("\n✓ Data Pipeline Complete!")


def run_training(args):
    """Run enhanced model training"""
    logger = Logger('Training')
    logger.info("\n" + "=" * 70)
    logger.info("STEP 4: Enhanced Model Training")
    logger.info("=" * 70)

    trainer = Trainer()

    # Enhanced training with new parameters
    trainer.run(
        use_ensemble=args.use_ensemble,
        use_attention=True,  # Always use attention
        num_epochs=args.num_epochs
    )

    logger.info("\n✓ Training Complete!")


def run_evaluation(args):
    """Run model evaluation"""
    logger = Logger('Evaluation')
    logger.info("\n" + "=" * 70)
    logger.info("STEP 5: Model Evaluation")
    logger.info("=" * 70)

    evaluator = Evaluator()
    evaluator.run()

    logger.info("\n✓ Evaluation Complete!")


def run_testing(args):
    """Run test cases"""
    logger = Logger('Testing')
    logger.info("\n" + "=" * 70)
    logger.info("STEP 6: Test Execution")
    logger.info("=" * 70)

    executor = TestExecutor()
    executor.run_all_tests()

    logger.info("\n✓ Testing Complete!")


def run_ab_testing(args):
    """Run A/B testing"""
    logger = Logger('ABTesting')
    logger.info("\n" + "=" * 70)
    logger.info("STEP 7: A/B Testing")
    logger.info("=" * 70)

    tester = ABTester()
    tester.run_ab_test()

    logger.info("\n✓ A/B Testing Complete!")


def run_full_pipeline(args):
    """Run complete enhanced project pipeline"""
    logger = Logger('FullPipeline')
    logger.info("=" * 70)
    logger.info("STARTING ENHANCED PROJECT PIPELINE")
    logger.info("=" * 70)

    # Setup
    setup_directories()

    # Data Pipeline
    run_data_pipeline(args)

    # Training
    run_training(args)

    # Evaluation
    run_evaluation(args)

    # Testing
    run_testing(args)

    # A/B Testing (optional)
    if args.ab_testing:
        run_ab_testing(args)

    logger.info("\n" + "=" * 70)
    logger.info("✓ COMPLETE PIPELINE FINISHED SUCCESSFULLY!")
    logger.info("=" * 70)
    logger.info("\nNext steps:")
    logger.info("1. Review outputs in outputs/ directory")
    logger.info("2. Check test reports in documentation/test_reports/")
    logger.info("3. Run frontend: streamlit run src/frontend/app.py")


def main():
    parser = argparse.ArgumentParser(description='Enhanced Emotion Detection Project')

    parser.add_argument('--mode', type=str, default='full',
                        choices=['setup', 'data', 'train', 'evaluate', 'test', 'ab', 'full'],
                        help='Execution mode')

    parser.add_argument('--skip-collection', action='store_true',
                        help='Skip data collection (use existing data)')

    parser.add_argument('--skip-augmentation', action='store_true',
                        help='Skip data augmentation')

    # Enhanced training options
    parser.add_argument('--num-epochs', type=int, default=15,
                        help='Number of training epochs (default: 15)')

    parser.add_argument('--use-ensemble', action='store_true',
                        help='Use ensemble of 3 models (slower but better)')

    parser.add_argument('--ab-testing', action='store_true',
                        help='Perform A/B testing')

    args = parser.parse_args()

    # Execute based on mode
    if args.mode == 'setup':
        setup_directories()
    elif args.mode == 'data':
        run_data_pipeline(args)
    elif args.mode == 'train':
        run_training(args)
    elif args.mode == 'evaluate':
        run_evaluation(args)
    elif args.mode == 'test':
        run_testing(args)
    elif args.mode == 'ab':
        run_ab_testing(args)
    elif args.mode == 'full':
        run_full_pipeline(args)


if __name__ == "__main__":
    main()