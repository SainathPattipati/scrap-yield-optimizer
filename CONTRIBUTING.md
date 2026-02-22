# Contributing to Scrap & Yield Optimizer

Thank you for your interest in improving this project!

## Development Setup

```bash
git clone https://github.com/SainathPattipati/scrap-yield-optimizer.git
cd scrap-yield-optimizer
python -m venv venv
source venv/bin/activate
pip install -e ".[dev]"
```

## Code Style

- Format code with `black`: `black src/ tests/`
- Lint with `ruff`: `ruff check src/`
- Type checking: `mypy src/`
- Line length: 100 characters

## Testing

```bash
pytest tests/ -v --cov=src
```

## Commits

Use conventional commits:
- `feat:` New feature
- `fix:` Bug fix
- `docs:` Documentation
- `refactor:` Code refactoring
- `test:` Test additions
- `chore:` Build, dependencies, etc.

## Pull Requests

1. Create feature branch: `git checkout -b feature/my-feature`
2. Commit with conventional messages
3. Push and create PR with clear description
4. Ensure CI passes
5. Request review from maintainers

## Reporting Issues

Include:
- Expected behavior
- Actual behavior
- Reproducible steps
- Environment details
