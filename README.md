# midi-codecs

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

## Development

### Install

`uv sync` creates `.venv` and installs from the lockfile:

```bash
uv sync
cp .env.template .env
```

Fill in `.env` as needed.

Add a runtime dependency with `uv add <package>`. Add a dev dependency with `uv add --dev <package>`.

Run tools through uv so they use this project's environment:

```bash
uv run pytest
uv run ruff check --fix .
uv run ruff format .
uv run ty check
```

### Pre-commit hooks

Install [pre-commit](https://pre-commit.com/) once on the machine (`uv tool install pre-commit` or `brew install pre-commit`), then in each cloned project:

```bash
pre-commit install
```

That enables both commit and push hooks.

On **commit**, hooks fix trailing whitespace, check YAML, run Ruff (lint + format), and run ty. On **push**, pytest runs as well.

Run everything against the whole repo without committing:

```bash
pre-commit run --all-files
```

Run only the push-stage hooks (including pytest):

```bash
pre-commit run --all-files --hook-stage pre-push
```
