# Contributing

> **Note:** `Rust-build123D` is an experimental port and **active maintenance is not planned**. Issues, pull requests, and feature requests are welcome as community documentation and discussion — and **you are strongly encouraged to fork this repository** if you want to develop or maintain it actively.

## Fork-First Workflow

1. Fork `https://github.com/NotHM/Rust-build123D` on GitHub.
2. Create a topic branch from `main`.
3. Make your changes and run local verification (requires OCCT 8.0.2):

```bash
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace -- --test-threads=8
cargo run -p build123d --example filleted_bracket
cargo run -p build123d --example sheet_metal_bracket
```

4. Check documentation builds without warnings (no OCCT required):

```bash
B123D_OCCT_SKIP_CPP_BUILD=1 RUSTDOCFLAGS="-D warnings" \
  cargo doc --workspace --no-deps --exclude build123d-parity-harness
```

5. Open a pull request describing what changed, why, and how you tested it.

## Adding a Demo Project to the Showcase

The GitHub Pages site renders its **Demo Projects Showcase** directly from [`docs/projects.json`](docs/projects.json).

You can submit a project in either of two ways:
- Open an issue using the **Showcase Project** template, or
- Open a PR appending an entry to `docs/projects.json` matching the schema:

```json
{
  "title": "My CAD Project",
  "description": "Short 1–2 sentence summary of what it builds.",
  "url": "https://github.com/you/your-repo",
  "author": "your-github-handle",
  "tags": ["builder", "step", "sheet-metal"],
  "status": "community"
}
```
