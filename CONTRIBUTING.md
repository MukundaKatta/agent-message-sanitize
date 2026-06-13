# Contributing to agent-message-sanitize

Thanks for your interest in contributing! This project sanitizes LLM message
lists (removing `None`/empty content, normalizing roles, filtering blocks, and
collapsing adjacent same-role messages) and aims to stay small, correct, and
dependency-free.

## Getting started

1. Fork the repository and clone your fork.
2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   source .venv/bin/activate        # On Windows: .venv\Scripts\activate
   ```

3. Install the package in editable mode with the development extras:

   ```bash
   python -m pip install --upgrade pip
   pip install -e ".[dev]"
   ```

This project targets Python 3.10+ and has **zero runtime dependencies**, so
please avoid adding any third-party runtime imports.

## Development workflow

Create a feature branch off `main`:

```bash
git checkout -b my-change
```

Before opening a pull request, run the same checks that CI runs:

```bash
ruff check src/ tests/
pytest -v --tb=short
```

CI runs against Python 3.10, 3.11, 3.12, and 3.13, so please make sure your
change works across those versions where practical.

## Pull requests

- Keep pull requests focused and reasonably small.
- Add or update tests in `tests/` for any behavior change.
- Update `README.md` if you change the public API.
- Make sure linting and tests pass locally before pushing.
- Write a clear PR description explaining the what and why of your change.

## Reporting issues

When filing an issue, please include:

- A short description of the problem or feature request.
- A minimal reproducible example (the input messages and the unexpected output).
- The Python version you are using.

## Code of conduct

Please be respectful and constructive in all interactions. We want this to be a
welcoming project for everyone.

## License

By contributing, you agree that your contributions will be licensed under the
[MIT License](LICENSE).
