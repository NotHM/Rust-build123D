## Summary

- What changed?
- Why?

## Note

`Rust-build123D` is experimental and unmaintained; thank you for contributing or sharing fixes with the community.

## Testing

- [ ] `cargo fmt --check`
- [ ] `cargo clippy --workspace --all-targets -- -D warnings`
- [ ] `cargo test --workspace -- --test-threads=8`
- [ ] `B123D_OCCT_SKIP_CPP_BUILD=1 RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --exclude build123d-parity-harness`
