#!/usr/bin/env python3
"""
Test Generator Skill

This script generates comprehensive unit tests for a given Python script.
It analyzes the target script, identifies testable functions, and creates
pytest-based unit tests covering main functionality, edge cases, and error handling.

Usage:
    python test_generator.py <target_script.py> [--output-dir tests] [--framework pytest]

Arguments:
    target_script: Path to the Python script to generate tests for

Options:
    --output-dir: Directory to save generated tests (default: tests)
    --framework: Testing framework to use (default: pytest, options: pytest, unittest)
"""

import ast
import os
import sys
import argparse
from typing import List, Dict, Any
import inspect


class TestGenerator:
    def __init__(self, framework: str = 'pytest'):
        self.framework = framework
        self.imports = set()
        self.fixtures = []

    def analyze_script(self, script_path: str) -> Dict[str, Any]:
        """Analyze the target script to extract functions and classes."""
        with open(script_path, 'r', encoding='utf-8') as f:
            content = f.read()

        tree = ast.parse(content)

        functions = []
        classes = []

        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                functions.append({
                    'name': node.name,
                    'args': [arg.arg for arg in node.args.args],
                    'docstring': ast.get_docstring(node),
                    'line_no': node.lineno
                })
            elif isinstance(node, ast.ClassDef):
                classes.append({
                    'name': node.name,
                    'methods': []
                })

        # Extract imports
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.imports.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ''
                for alias in node.names:
                    self.imports.add(f"{module}.{alias.name}" if module else alias.name)

        return {
            'functions': functions,
            'classes': classes,
            'script_name': os.path.basename(script_path).replace('.py', ''),
            'content': content
        }

    def generate_test_for_function(self, func_info: Dict[str, Any]) -> str:
        """Generate test code for a single function."""
        func_name = func_info['name']
        args = func_info['args']

        test_code = f"\n    def test_{func_name}_normal_operation(self):\n"
        test_code += f"        \"\"\"Test {func_name} with normal inputs.\"\"\"\n"
        test_code += f"        # TODO: Implement test for normal operation\n"
        test_code += f"        # Example: result = {func_name}({', '.join(args)})\n"
        test_code += f"        # self.assertIsNotNone(result)\n"
        test_code += f"        pass\n"

        test_code += f"\n    def test_{func_name}_edge_cases(self):\n"
        test_code += f"        \"\"\"Test {func_name} with edge cases.\"\"\"\n"
        test_code += f"        # TODO: Test empty inputs, boundary values, None values\n"
        test_code += f"        pass\n"

        test_code += f"\n    def test_{func_name}_error_handling(self):\n"
        test_code += f"        \"\"\"Test {func_name} error handling.\"\"\"\n"
        test_code += f"        # TODO: Test invalid inputs, exceptions\n"
        test_code += f"        pass\n"

        return test_code

    def generate_test_file(self, analysis: Dict[str, Any]) -> str:
        """Generate the complete test file content."""
        script_name = analysis['script_name']
        functions = analysis['functions']

        if self.framework == 'pytest':
            test_content = f"""import pytest
import sys
import os

# Add the script's directory to the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import the module to test
import {script_name}

class Test{script_name.title()}:
    \"\"\"Unit tests for {script_name}.py\"\"\"

    @pytest.fixture
    def sample_data(self):
        \"\"\"Fixture providing sample test data.\"\"\"
        # TODO: Add appropriate sample data for your tests
        return {{
            'numbers': [1, 2, 3, 4, 5],
            'text': 'sample text',
            'empty': [],
            'none': None
        }}
"""

            for func in functions:
                test_content += self.generate_test_for_function(func)

            test_content += """

if __name__ == '__main__':
    pytest.main([__file__])
"""

        else:  # unittest
            test_content = f"""import unittest
import sys
import os

# Add the script's directory to the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import the module to test
import {script_name}

class Test{script_name.title()}(unittest.TestCase):
    \"\"\"Unit tests for {script_name}.py\"\"\"

    def setUp(self):
        \"\"\"Set up test fixtures.\"\"\"
        self.sample_data = {{
            'numbers': [1, 2, 3, 4, 5],
            'text': 'sample text',
            'empty': [],
            'none': None
        }}
"""

            for func in functions:
                test_content += self.generate_test_for_function(func)

            test_content += """

if __name__ == '__main__':
    unittest.main()
"""

        return test_content

    def save_test_file(self, test_content: str, script_name: str, output_dir: str):
        """Save the generated test file."""
        os.makedirs(output_dir, exist_ok=True)
        test_filename = f"test_{script_name}.py"
        test_path = os.path.join(output_dir, test_filename)

        with open(test_path, 'w', encoding='utf-8') as f:
            f.write(test_content)

        print(f"Generated test file: {test_path}")
        return test_path


def main():
    parser = argparse.ArgumentParser(description='Generate unit tests for Python scripts')
    parser.add_argument('target_script', help='Path to the Python script to test')
    parser.add_argument('--output-dir', default='tests', help='Output directory for tests')
    parser.add_argument('--framework', choices=['pytest', 'unittest'], default='pytest',
                       help='Testing framework to use')

    args = parser.parse_args()

    if not os.path.exists(args.target_script):
        print(f"Error: Target script '{args.target_script}' not found.")
        sys.exit(1)

    generator = TestGenerator(args.framework)

    print(f"Analyzing {args.target_script}...")
    analysis = generator.analyze_script(args.target_script)

    print(f"Found {len(analysis['functions'])} functions to test")
    print(f"Generating tests using {args.framework}...")

    test_content = generator.generate_test_file(analysis)
    test_path = generator.save_test_file(test_content, analysis['script_name'], args.output_dir)

    print(f"\nTest generation complete!")
    print(f"Next steps:")
    print(f"1. Review and customize the generated tests in {test_path}")
    print(f"2. Run tests with: {'pytest' if args.framework == 'pytest' else 'python -m unittest'} {test_path}")
    print(f"3. Add specific assertions and test data based on your script's logic")


if __name__ == '__main__':
    main()