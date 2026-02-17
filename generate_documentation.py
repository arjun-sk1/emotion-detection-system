import pandas as pd
from pathlib import Path
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from datetime import datetime


class DocumentationGenerator:
    def __init__(self):
        self.doc_path = Path('documentation/test_documents')
        self.doc_path.mkdir(parents=True, exist_ok=True)

    def create_test_scenario_template(self):
        """Create Test Scenario Template"""
        print("Creating Test Scenario Template...")

        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Test Scenarios"

        # Header styling
        header_fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
        header_font = Font(bold=True, color="FFFFFF", size=12)

        # Headers
        headers = ['Req Id', 'Test Scenario Id', 'Application/Screen',
                   'High Level Test Conditions/Test Scenarios', 'Expected Results', 'Priority']

        for col, header in enumerate(headers, 1):
            cell = ws.cell(row=1, column=col, value=header)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal='center', vertical='center')

        # Sample data
        sample_data = [
            ['REQ01', 'TS01', 'Model Frontend', 'Detect positive sentiment from simple statement',
             'Emotion: happiness, Confidence > 0.7', 'High'],
            ['REQ02', 'TS02', 'Model Frontend', 'Detect negative sentiment with sadness',
             'Emotion: sadness, Confidence > 0.7', 'High'],
            ['REQ03', 'TS03', 'Model Frontend', 'Handle sarcasm detection',
             'Correctly identify underlying emotion', 'Medium'],
            ['REQ04', 'TS04', 'Model Frontend', 'Handle abbreviations (omg, lol, etc)',
             'Expand and classify correctly', 'Medium'],
            ['REQ05', 'TS05', 'Model Frontend', 'Process neutral statements',
             'Emotion: neutral, Confidence > 0.6', 'High'],
        ]

        for row_idx, data in enumerate(sample_data, 2):
            for col_idx, value in enumerate(data, 1):
                ws.cell(row=row_idx, column=col_idx, value=value)

        # Adjust column widths
        ws.column_dimensions['A'].width = 12
        ws.column_dimensions['B'].width = 18
        ws.column_dimensions['C'].width = 20
        ws.column_dimensions['D'].width = 45
        ws.column_dimensions['E'].width = 35
        ws.column_dimensions['F'].width = 12

        wb.save(self.doc_path / 'Test_Scenario_Template.xlsx')
        print("✓ Test Scenario Template created")

    def create_test_case_template(self):
        """Create Test Case Template"""
        print("Creating Test Case Template...")

        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Test Cases"

        # Header styling
        header_fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
        header_font = Font(bold=True, color="FFFFFF", size=12)

        # Headers
        headers = ['Test Case #', 'Test Case Description', 'Application/Screen',
                   'Test Step #', 'Test Step Description', 'Expected Result',
                   'Pre-Requisites', 'Test Data (Input Sentence)',
                   'Test Case/Paragraph Description', 'Expected Result']

        for col, header in enumerate(headers, 1):
            cell = ws.cell(row=1, column=col, value=header)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)

        # Sample data
        sample_data = [
            ['TC01', 'Detect happiness from positive statement', 'Model Frontend',
             '1', 'Input positive text and analyze', 'Emotion: happiness, Confidence > 0.7',
             'Model trained and deployed', "I'm so happy today!",
             'Simple positive emotion detection', 'Emotion: happiness'],
            ['TC02', 'Detect sadness from negative statement', 'Model Frontend',
             '1', 'Input sad text and analyze', 'Emotion: sadness, Confidence > 0.7',
             'Model trained and deployed', 'I feel so lonely and sad.',
             'Simple negative emotion detection', 'Emotion: sadness'],
            ['TC03', 'Handle abbreviations correctly', 'Model Frontend',
             '1', 'Input text with abbreviations', 'Correctly expand and classify',
             'Model trained and deployed', 'omg this is gr8!',
             'Abbreviation handling test', 'Emotion: happiness or surprise'],
        ]

        for row_idx, data in enumerate(sample_data, 2):
            for col_idx, value in enumerate(data, 1):
                ws.cell(row=row_idx, column=col_idx, value=value)

        # Adjust column widths
        for i in range(1, 11):
            ws.column_dimensions[openpyxl.utils.get_column_letter(i)].width = 25

        wb.save(self.doc_path / 'Test_Case_Template.xlsx')
        print("✓ Test Case Template created")

    def create_test_design_document(self):
        """Create Test Design Document"""
        print("Creating Test Design Document...")

        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Test Design"

        # Header styling
        header_fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
        header_font = Font(bold=True, color="FFFFFF", size=11)

        # Headers
        headers = ['Test Case #', 'Test Step #', 'Application/Screen',
                   'Test Case/Paragraph Description', 'Expected Result from Model',
                   'Pre-Requisites', 'Input Paragraph/Sentence',
                   'Iteration #', 'Cross-Validation Method',
                   'Actual Result', 'Defect [Y/N]']

        for col, header in enumerate(headers, 1):
            cell = ws.cell(row=1, column=col, value=header)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)

        # Sample data
        sample_data = [
            ['TC01', '1', 'Model Frontend',
             'Detect positive sentiment from simple statement',
             "{'label': 'POSITIVE', 'score': > 0.9}",
             'Model trained and deployed locally',
             "I love this product!",
             '1', 'K-fold cross validation',
             "{'label': 'happiness', 'score': 0.95}", 'N'],
            ['TC02', '1', 'Model Frontend',
             'Detect sadness from negative statement',
             "{'label': 'SADNESS', 'score': > 0.8}",
             'Model trained and deployed locally',
             'I feel so sad today.',
             '1', 'K-fold cross validation',
             "{'label': 'sadness', 'score': 0.87}", 'N'],
        ]

        for row_idx, data in enumerate(sample_data, 2):
            for col_idx, value in enumerate(data, 1):
                ws.cell(row=row_idx, column=col_idx, value=value)

        # Adjust column widths
        for i in range(1, 12):
            ws.column_dimensions[openpyxl.utils.get_column_letter(i)].width = 22

        wb.save(self.doc_path / 'Test_Design_Document.xlsx')
        print("✓ Test Design Document created")

    def run(self):
        """Generate all documentation templates"""
        print("=" * 60)
        print("Generating Documentation Templates")
        print("=" * 60)

        self.create_test_scenario_template()
        self.create_test_case_template()
        self.create_test_design_document()

        print("\n✓ All documentation templates created!")
        print(f"Location: {self.doc_path}")
        print("=" * 60)


if __name__ == "__main__":
    generator = DocumentationGenerator()
    generator.run()