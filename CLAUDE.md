# Claude Code Instructions

Follow **`AGENTS.md`** and read **`HANDOFF.md`** first before taking any action.

- Active branch: `trustno1-rtx5080` (branched from `trustno1/main` @ `0cef07e`; previous Scarlett/Wave 3 work preserved on `ultimate-rtx5080` @ `47672ba`)
- Hardware target: NVIDIA GeForce RTX 5080 16 GB (Blackwell, Wave32, Driver `617.14`), Ryzen 7 9800X3D (8C/16T), 64 GB RAM, Windows 11 (`HAGS = 2`)
- Before committing: always run `cargo xtask policy`, update `HANDOFF.md` (Work Tracker + Experiment Log + Latest Verified Commit), and commit cleanly on `trustno1-rtx5080`.
