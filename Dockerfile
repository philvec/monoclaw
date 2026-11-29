# monoclaw agent container
FROM python:3.12-slim

# a deployment's extra system packages for its own tools (e.g. "fluidsynth fluid-soundfont-gm")
ARG EXTRA_APT_PACKAGES=""
RUN apt-get update && apt-get install -y --no-install-recommends \
    bash curl wget git ripgrep jq ca-certificates $EXTRA_APT_PACKAGES \
    && rm -rf /var/lib/apt/lists/*

RUN pip install uv --no-cache-dir

# set (e.g. 2.1.283) to install the Claude Code CLI for LLM__BACKEND=claude-cli
ARG CLAUDE_CODE_VERSION=""
RUN if [ -n "$CLAUDE_CODE_VERSION" ]; then \
      apt-get update && apt-get install -y --no-install-recommends nodejs npm \
      && npm install -g "@anthropic-ai/claude-code@$CLAUDE_CODE_VERSION" && npm cache clean --force \
      && rm -rf /var/lib/apt/lists/* && claude --version; \
    fi

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

COPY src/ ./src/

RUN mkdir -p /app/data/workspace /app/data/memory /app/data/archive

EXPOSE 8765

CMD ["uv", "run", "--no-dev", "python", "src/main.py"]