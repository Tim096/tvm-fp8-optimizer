# Contributing to FP8 Quantization Research Project

Thank you for your interest in contributing! This project welcomes contributions of all kinds, from bug fixes to new features to documentation improvements.

## 🎯 Project Philosophy

This is a **learning-oriented project**. We value:
- **Understanding over shipping** - Take time to deeply understand before implementing
- **Quality over quantity** - Well-documented, tested code > rushing features
- **Honesty over hype** - Clear about what works and what doesn't
- **Collaboration over competition** - Learning together is the goal

## 🚀 Ways to Contribute

### 1. Code Contributions
- Implement missing features (see [ROADMAP.md](ROADMAP.md))
- Fix bugs
- Improve performance
- Add tests

**Priority Areas** (see [PROJECT_STATUS.md](PROJECT_STATUS.md)):
- **High Priority**: TVM Quantization Pass implementation
- **Medium Priority**: GPU kernel generation
- **Low Priority**: Advanced quantization strategies

### 2. Documentation
- Improve existing docs
- Write tutorials
- Add code examples
- Fix typos

### 3. Testing
- Add test cases
- Improve test coverage
- Report bugs
- Validate on different hardware

### 4. Research & Analysis
- Experiment with different quantization strategies
- Compare with other FP8 implementations
- Analyze accuracy-performance tradeoffs
- Share findings

## 📋 Getting Started

### Prerequisites
- Python 3.8+
- Basic understanding of deep learning
- (Optional) TVM experience for advanced contributions
- (Optional) CUDA GPU for kernel development

### Setup Development Environment

```bash
# 1. Fork and clone the repository
git clone https://github.com/yourusername/tvm-fp8-optimizer
cd tvm-fp8-optimizer

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Install development dependencies
pip install pytest pytest-cov black flake8 mypy

# 5. Run tests to verify setup
pytest tests/ -v
```

### For TVM Development (Optional)

```bash
# See LEARNING_PLAN.md for detailed TVM setup instructions
# Basic steps:
cd third_party/tvm
mkdir build && cd build
cmake .. -DUSE_CUDA=ON  # Optional: add GPU support
make -j$(nproc)

export TVM_HOME=$(pwd)/../..
export PYTHONPATH=$TVM_HOME/python:$PYTHONPATH
```

## 🔄 Development Workflow

### 1. Pick an Issue
- Check [GitHub Issues](https://github.com/yourusername/tvm-fp8-optimizer/issues)
- Look for `good-first-issue` or `help-wanted` labels
- Or create a new issue to discuss your idea

### 2. Create a Branch
```bash
git checkout -b feature/your-feature-name
# or
git checkout -b fix/bug-description
```

### 3. Make Changes
- Write clean, readable code
- Follow existing code style
- Add docstrings and comments
- Write tests for new features

### 4. Test Your Changes
```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_fp8_formats.py -v

# Check coverage
pytest tests/ --cov=src --cov-report=html

# Run linting
flake8 src/ tests/
black src/ tests/ --check
```

### 5. Commit Changes
```bash
# Stage changes
git add .

# Commit with clear message
git commit -m "Add: Brief description of changes"

# Good commit message examples:
# - "Add: FP8 quantization pass basic structure"
# - "Fix: Overflow handling in E4M3 encoding"
# - "Docs: Add FP8 emulator usage examples"
# - "Test: Add subnormal number test cases"
```

### 6. Push and Create Pull Request
```bash
git push origin feature/your-feature-name
```

Then create a Pull Request on GitHub with:
- Clear description of changes
- Link to related issue (if applicable)
- Test results
- Any breaking changes

## 📝 Code Style Guidelines

### Python Code Style
We follow PEP 8 with some adjustments:

```python
# Good: Clear variable names
def compute_scale_factor(tensor: np.ndarray, format: str) -> float:
    """Compute optimal scale factor for FP8 quantization.

    Args:
        tensor: Input tensor to quantize
        format: FP8 format ('e4m3' or 'e5m2')

    Returns:
        Optimal scale factor
    """
    max_val = np.abs(tensor).max()
    fp8_max = FP8_MAX_VALUES[format]
    return max_val / fp8_max

# Bad: Unclear names, no docstring
def compute(t, f):
    m = np.abs(t).max()
    return m / FP8_MAX_VALUES[f]
```

### Formatting
```bash
# Auto-format with black
black src/ tests/

# Check with flake8
flake8 src/ tests/ --max-line-length=100
```

### Type Hints
Use type hints for clarity:
```python
# Good
def quantize(value: float, format: str = 'e4m3') -> Tuple[int, float]:
    pass

# Less ideal
def quantize(value, format='e4m3'):
    pass
```

## ✅ Testing Guidelines

### Test Structure
```python
# tests/test_your_feature.py
import unittest
from src.your_module import YourClass

class TestYourFeature(unittest.TestCase):
    def setUp(self):
        """Set up test fixtures"""
        self.instance = YourClass()

    def test_basic_functionality(self):
        """Test basic functionality works"""
        result = self.instance.method()
        self.assertEqual(result, expected_value)

    def test_edge_case(self):
        """Test edge cases are handled"""
        with self.assertRaises(ValueError):
            self.instance.method(invalid_input)
```

### Test Coverage Goals
- **New Features**: Aim for >90% coverage
- **Bug Fixes**: Add test that reproduces the bug
- **Critical Paths**: 100% coverage (quantization core logic)

### Running Tests
```bash
# All tests
pytest tests/

# Specific file
pytest tests/test_fp8_formats.py

# With coverage
pytest tests/ --cov=src --cov-report=term-missing

# Verbose output
pytest tests/ -vv
```

## 📚 Documentation Guidelines

### Docstring Format
We use Google-style docstrings:

```python
def complex_function(param1: int, param2: str = "default") -> Dict[str, Any]:
    """Brief one-line description.

    More detailed description if needed. Can span multiple lines.

    Args:
        param1: Description of param1
        param2: Description of param2 (default: "default")

    Returns:
        Description of return value

    Raises:
        ValueError: When param1 is negative

    Example:
        >>> result = complex_function(42, "test")
        >>> print(result)
        {'status': 'success'}
    """
    pass
```

### README and Documentation
- Keep README.md concise and welcoming
- Put detailed docs in `docs/` directory
- Use clear examples
- Mark WIP/experimental features clearly

## 🐛 Reporting Bugs

When reporting bugs, please include:
1. **Description**: Clear description of the bug
2. **Steps to Reproduce**: Minimal code to reproduce
3. **Expected Behavior**: What should happen
4. **Actual Behavior**: What actually happens
5. **Environment**: Python version, OS, TVM version (if applicable)

**Example**:
```markdown
## Bug: FP8E4M3 overflow handling incorrect

**Description**: Values > 448 should saturate to 448, but return infinity

**Reproduce**:
```python
from src.fp8_emulator import FP8E4M3
val = FP8E4M3(1000.0)
print(val.value)  # Prints: inf, Expected: 448.0
```

**Environment**:
- Python 3.10
- Ubuntu 22.04
- Latest main branch
```

## 💬 Communication

### Where to Ask Questions
- **GitHub Discussions**: General questions, design discussions
- **GitHub Issues**: Bug reports, feature requests
- **Pull Request Comments**: Code-specific questions

### Response Time
This is a volunteer project, so response times may vary:
- **Simple questions**: Usually within 2-3 days
- **Complex issues**: May take a week or more
- **Pull reviews**: Aim for within 1 week

Please be patient and respectful!

## 🎓 Learning Resources

If you're new to FP8 quantization or TVM:

### FP8 Quantization
- [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433) (paper)
- Our `docs/FP8_EMULATOR_GUIDE.md`
- Our `docs/fp8_analysis.ipynb` (interactive)

### TVM
- [TVM Documentation](https://tvm.apache.org/docs/)
- Our `experiments/tvm_internals/` research notes
- Our `LEARNING_PLAN.md`

### Contributing to Open Source
- [How to Contribute to Open Source](https://opensource.guide/how-to-contribute/)
- [First Contributions](https://github.com/firstcontributions/first-contributions)

## 📜 Code of Conduct

### Our Standards
- **Be respectful**: Treat everyone with kindness and respect
- **Be constructive**: Provide helpful feedback
- **Be patient**: We're all learning
- **Be honest**: Admit when you don't know something

### Unacceptable Behavior
- Harassment or discrimination
- Trolling or insulting comments
- Publishing others' private information
- Other unprofessional conduct

### Enforcement
Violations will result in:
1. Warning
2. Temporary ban
3. Permanent ban

Report violations to [your contact email].

## 🙏 Recognition

Contributors will be:
- Listed in CONTRIBUTORS.md
- Credited in relevant documentation
- Acknowledged in project updates

## 📄 License

By contributing, you agree that your contributions will be licensed under the Apache License 2.0.

---

**Thank you for contributing to FP8 Quantization Research!**

Questions? Open a [GitHub Discussion](https://github.com/yourusername/tvm-fp8-optimizer/discussions) or check our [PROJECT_STATUS.md](PROJECT_STATUS.md).
