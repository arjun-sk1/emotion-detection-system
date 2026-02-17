import sys
from pathlib import Path
import pandas as pd
import json
from datetime import datetime

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.model.predict import EmotionPredictor
from src.utils.logger import Logger


class TestExecutor:
    def __init__(self):
        self.logger = Logger('TestExecutor')
        self.predictor = EmotionPredictor()
        self.test_results = []

    def execute_test_case(self, test_case):
        """Execute a single test case"""
        try:
            # Get prediction
            result = self.predictor.predict(test_case['input_text'])

            # Check if prediction matches expected
            predicted_emotion = result['emotion']
            expected_emotion = test_case['expected_emotion']
            confidence = result['confidence']

            # Determine if test passed
            passed = predicted_emotion == expected_emotion

            # Check confidence threshold if specified
            if 'min_confidence' in test_case:
                confidence_check = confidence >= test_case['min_confidence']
                passed = passed and confidence_check
            else:
                confidence_check = True

            test_result = {
                'test_case_id': test_case['test_case_id'],
                'test_description': test_case['description'],
                'input_text': test_case['input_text'],
                'expected_emotion': expected_emotion,
                'predicted_emotion': predicted_emotion,
                'confidence': confidence,
                'expected_confidence': test_case.get('min_confidence', 'N/A'),
                'passed': passed,
                'confidence_check': confidence_check,
                'defect': 'N' if passed else 'Y',
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }

            return test_result

        except Exception as e:
            self.logger.error(f"Error executing test case {test_case['test_case_id']}: {str(e)}")
            return {
                'test_case_id': test_case['test_case_id'],
                'test_description': test_case['description'],
                'input_text': test_case['input_text'],
                'expected_emotion': test_case['expected_emotion'],
                'predicted_emotion': 'ERROR',
                'confidence': 0.0,
                'expected_confidence': test_case.get('min_confidence', 'N/A'),
                'passed': False,
                'confidence_check': False,
                'defect': 'Y',
                'error': str(e),
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }

    def create_test_cases(self):
        """Create comprehensive test cases"""
        test_cases = [
            # Happiness test cases
            {
                'test_case_id': 'TC01',
                'category': 'Happiness',
                'description': 'Detect positive sentiment from a simple positive statement',
                'input_text': "I'm so happy today!",
                'expected_emotion': 'happiness',
                'min_confidence': 0.7
            },
            {
                'test_case_id': 'TC02',
                'category': 'Happiness',
                'description': 'Detect happiness with excitement',
                'input_text': "This is the best day ever! I'm so excited!",
                'expected_emotion': 'happiness',
                'min_confidence': 0.7
            },
            {
                'test_case_id': 'TC03',
                'category': 'Happiness',
                'description': 'Detect happiness with abbreviations',
                'input_text': "omg this is gr8! so happy rn!",
                'expected_emotion': 'happiness',
                'min_confidence': 0.6
            },

            # Sadness test cases
            {
                'test_case_id': 'TC04',
                'category': 'Sadness',
                'description': 'Detect sadness from negative statement',
                'input_text': "I feel so sad and lonely.",
                'expected_emotion': 'sadness',
                'min_confidence': 0.7
            },
            {
                'test_case_id': 'TC05',
                'category': 'Sadness',
                'description': 'Detect sadness with strong negative emotion',
                'input_text': "Everything is falling apart. I can't take this anymore.",
                'expected_emotion': 'sadness',
                'min_confidence': 0.7
            },
            {
                'test_case_id': 'TC06',
                'category': 'Sadness',
                'description': 'Detect sadness with loss',
                'input_text': "Lost my pet today. Heartbroken.",
                'expected_emotion': 'sadness',
                'min_confidence': 0.6
            },

            # Love test cases
            {
                'test_case_id': 'TC07',
                'category': 'Love',
                'description': 'Detect love from affectionate statement',
                'input_text': "I love you so much!",
                'expected_emotion': 'love',
                'min_confidence': 0.7
            },
            {
                'test_case_id': 'TC08',
                'category': 'Love',
                'description': 'Detect love with romantic expression',
                'input_text': "You mean everything to me. My heart melts when I see you.",
                'expected_emotion': 'love',
                'min_confidence': 0.7
            },
            {
                'test_case_id': 'TC09',
                'category': 'Love',
                'description': 'Detect love with slang',
                'input_text': "luv u so much bae!",
                'expected_emotion': 'love',
                'min_confidence': 0.6
            },

            # Anger test cases
            {
                'test_case_id': 'TC10',
                'category': 'Anger',
                'description': 'Detect anger from aggressive statement',
                'input_text': "I'm so angry right now!",
                'expected_emotion': 'anger',
                'min_confidence': 0.7
            },
            {
                'test_case_id': 'TC11',
                'category': 'Anger',
                'description': 'Detect anger with frustration',
                'input_text': "This is completely unacceptable! I'm furious!",
                'expected_emotion': 'anger',
                'min_confidence': 0.7
            },
            {
                'test_case_id': 'TC12',
                'category': 'Anger',
                'description': 'Detect anger with strong language',
                'input_text': "wtf is happening! I'm so mad!",
                'expected_emotion': 'anger',
                'min_confidence': 0.6
            },

            # Surprise test cases
            {
                'test_case_id': 'TC13',
                'category': 'Surprise',
                'description': 'Detect surprise from exclamatory statement',
                'input_text': "OMG! I can't believe this!",
                'expected_emotion': 'surprise',
                'min_confidence': 0.7
            },
            {
                'test_case_id': 'TC14',
                'category': 'Surprise',
                'description': 'Detect surprise with shock',
                'input_text': "What?! This is totally unexpected!",
                'expected_emotion': 'surprise',
                'min_confidence': 0.7
            },
            {
                'test_case_id': 'TC15',
                'category': 'Surprise',
                'description': 'Detect surprise with amazement',
                'input_text': "Wow! Never saw that coming! Amazing!",
                'expected_emotion': 'surprise',
                'min_confidence': 0.6
            },

            # Neutral test cases
            {
                'test_case_id': 'TC16',
                'category': 'Neutral',
                'description': 'Detect neutral from factual statement',
                'input_text': "The meeting is scheduled for 3 PM tomorrow.",
                'expected_emotion': 'neutral',
                'min_confidence': 0.6
            },
            {
                'test_case_id': 'TC17',
                'category': 'Neutral',
                'description': 'Detect neutral from informational text',
                'input_text': "I need to buy groceries from the store.",
                'expected_emotion': 'neutral',
                'min_confidence': 0.6
            },
            {
                'test_case_id': 'TC18',
                'category': 'Neutral',
                'description': 'Detect neutral from simple instruction',
                'input_text': "Please send me the document by end of day.",
                'expected_emotion': 'neutral',
                'min_confidence': 0.5
            },

            # Complex scenarios - Sarcasm
            {
                'test_case_id': 'TC19',
                'category': 'Sarcasm',
                'description': 'Handle sarcastic negative statement',
                'input_text': "Oh great, another meeting. Just what I needed.",
                'expected_emotion': 'anger',  # or neutral, depending on model
                'min_confidence': 0.4
            },
            {
                'test_case_id': 'TC20',
                'category': 'Sarcasm',
                'description': 'Handle sarcastic positive statement',
                'input_text': "Wow, you're really helpful. Thanks for nothing.",
                'expected_emotion': 'anger',
                'min_confidence': 0.4
            },

            # Complex scenarios - Double negation
            {
                'test_case_id': 'TC21',
                'category': 'Negation',
                'description': 'Handle double negation',
                'input_text': "I'm not unhappy with the results.",
                'expected_emotion': 'neutral',  # or happiness
                'min_confidence': 0.4
            },
            {
                'test_case_id': 'TC22',
                'category': 'Negation',
                'description': 'Handle negative statement',
                'input_text': "I don't hate this, but I don't love it either.",
                'expected_emotion': 'neutral',
                'min_confidence': 0.4
            },

            # Complex scenarios - Mixed emotions
            {
                'test_case_id': 'TC23',
                'category': 'Mixed',
                'description': 'Handle mixed emotions',
                'input_text': "I'm happy but also nervous about tomorrow.",
                'expected_emotion': 'happiness',  # dominant emotion
                'min_confidence': 0.4
            },
            {
                'test_case_id': 'TC24',
                'category': 'Mixed',
                'description': 'Handle bittersweet emotion',
                'input_text': "It's wonderful news but I'm worried too.",
                'expected_emotion': 'happiness',
                'min_confidence': 0.4
            },

            # Edge cases
            {
                'test_case_id': 'TC25',
                'category': 'Edge',
                'description': 'Handle very short text',
                'input_text': "Happy!",
                'expected_emotion': 'happiness',
                'min_confidence': 0.5
            },
            {
                'test_case_id': 'TC26',
                'category': 'Edge',
                'description': 'Handle emoji-like text',
                'input_text': "yay yay yay!!!",
                'expected_emotion': 'happiness',
                'min_confidence': 0.5
            },
            {
                'test_case_id': 'TC27',
                'category': 'Edge',
                'description': 'Handle all caps',
                'input_text': "I LOVE THIS SO MUCH!!!",
                'expected_emotion': 'love',
                'min_confidence': 0.5
            },

            # Real-world scenarios
            {
                'test_case_id': 'TC28',
                'category': 'RealWorld',
                'description': 'Customer review - positive',
                'input_text': "This product is amazing! Best purchase ever!",
                'expected_emotion': 'happiness',
                'min_confidence': 0.6
            },
            {
                'test_case_id': 'TC29',
                'category': 'RealWorld',
                'description': 'Customer review - negative',
                'input_text': "Terrible product. Complete waste of money. Very disappointed.",
                'expected_emotion': 'anger',  # or sadness
                'min_confidence': 0.5
            },
            {
                'test_case_id': 'TC30',
                'category': 'RealWorld',
                'description': 'Social media post',
                'input_text': "cant believe i got the job! dream come true! so excited 2 start!",
                'expected_emotion': 'happiness',
                'min_confidence': 0.6
            },
        ]

        return test_cases

    def run_all_tests(self):
        """Run all test cases"""
        self.logger.info("=" * 70)
        self.logger.info("Starting Test Execution")
        self.logger.info("=" * 70)

        test_cases = self.create_test_cases()

        total_tests = len(test_cases)
        passed_tests = 0
        failed_tests = 0

        results = []

        for idx, test_case in enumerate(test_cases, 1):
            self.logger.info(f"\nExecuting Test {idx}/{total_tests}: {test_case['test_case_id']}")
            self.logger.info(f"Description: {test_case['description']}")

            result = self.execute_test_case(test_case)
            results.append(result)

            if result['passed']:
                passed_tests += 1
                self.logger.info(
                    f"✓ PASSED - Predicted: {result['predicted_emotion']}, Confidence: {result['confidence']:.4f}")
            else:
                failed_tests += 1
                self.logger.warning(
                    f"✗ FAILED - Expected: {result['expected_emotion']}, Got: {result['predicted_emotion']}")

        # Summary
        self.logger.info("\n" + "=" * 70)
        self.logger.info("Test Execution Summary")
        self.logger.info("=" * 70)
        self.logger.info(f"Total Tests: {total_tests}")
        self.logger.info(f"Passed: {passed_tests} ({passed_tests / total_tests * 100:.2f}%)")
        self.logger.info(f"Failed: {failed_tests} ({failed_tests / total_tests * 100:.2f}%)")
        self.logger.info("=" * 70)

        # Save results
        self.save_results(results)

        return results

    def save_results(self, results):
        """Save test results to file"""
        # Create DataFrame
        results_df = pd.DataFrame(results)

        # Save to CSV
        Path('documentation/test_reports').mkdir(parents=True, exist_ok=True)
        results_df.to_csv('documentation/test_reports/test_execution_results.csv', index=False)

        # Save to JSON
        with open('documentation/test_reports/test_execution_results.json', 'w') as f:
            json.dump(results, f, indent=4)

        self.logger.info("\nTest results saved to:")
        self.logger.info("- documentation/test_reports/test_execution_results.csv")
        self.logger.info("- documentation/test_reports/test_execution_results.json")

        # Generate summary report
        self.generate_summary_report(results_df)

    def generate_summary_report(self, results_df):
        """Generate summary report"""
        report = []
        report.append("=" * 70)
        report.append("TEST EXECUTION REPORT")
        report.append("=" * 70)
        report.append(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"\nTotal Test Cases: {len(results_df)}")
        report.append(f"Passed: {results_df['passed'].sum()}")
        report.append(f"Failed: {(~results_df['passed']).sum()}")
        report.append(f"Pass Rate: {results_df['passed'].mean() * 100:.2f}%")

        report.append("\n" + "=" * 70)
        report.append("RESULTS BY CATEGORY")
        report.append("=" * 70)

        # Group by category
        test_cases = self.create_test_cases()
        categories = {}
        for tc in test_cases:
            cat = tc['category']
            if cat not in categories:
                categories[cat] = []
            categories[cat].append(tc['test_case_id'])

        for category, test_ids in categories.items():
            cat_results = results_df[results_df['test_case_id'].isin(test_ids)]
            if len(cat_results) > 0:
                pass_rate = cat_results['passed'].mean() * 100
                report.append(f"\n{category}:")
                report.append(f"  Tests: {len(cat_results)}")
                report.append(f"  Passed: {cat_results['passed'].sum()}")
                report.append(f"  Pass Rate: {pass_rate:.2f}%")

        report.append("\n" + "=" * 70)
        report.append("FAILED TEST CASES")
        report.append("=" * 70)

        failed = results_df[~results_df['passed']]
        if len(failed) > 0:
            for _, row in failed.iterrows():
                report.append(f"\n{row['test_case_id']}: {row['test_description']}")
                report.append(f"  Input: {row['input_text'][:80]}...")
                report.append(f"  Expected: {row['expected_emotion']}")
                report.append(f"  Got: {row['predicted_emotion']}")
                report.append(f"  Confidence: {row['confidence']:.4f}")
        else:
            report.append("\nNo failed test cases!")

        report.append("\n" + "=" * 70)

        # Save report
        report_text = '\n'.join(report)
        with open('documentation/test_reports/test_summary_report.txt', 'w') as f:
            f.write(report_text)

        print(report_text)


if __name__ == "__main__":
    executor = TestExecutor()
    executor.run_all_tests()