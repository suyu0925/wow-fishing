# Repository Instructions

- Before changing architecture, module boundaries, persistent formats, model contracts, or runtime behavior, read `docs/overall-design.md`.
- Update `docs/overall-design.md` in the same change whenever implementation changes its documented behavior or resolves an open decision.
- Do not silently turn a proposed rule into an accepted decision. Add a dated entry to the decision log and preserve superseded decisions.
- Treat raw recording sessions as immutable. Express corrections through append-only events or reproducible derived artifacts.
- Preserve unrelated working-tree changes. The repository may be in the middle of a directory rename.
